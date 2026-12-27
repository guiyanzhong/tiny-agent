package main

// session.go: session ledger (jsonl), state ownership (Session/Run), events, message helpers.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const snapshotCompleteMarker = "SNAPSHOT_COMPLETE"

var compactPrompt = "The context is nearly full. Provide a comprehensive state snapshot in your response. " +
	"Do not call any tools; I will save your response to NOTES.md automatically. " +
	"Start with a short handoff: goal, current step, unresolved user corrections, next step, " +
	"and evidence paths; then add detailed appendix sections. " +
	"Include: (1) overall task and current status, " +
	"(2) key facts and exact numbers with source file paths, " +
	"(3) decisions already made, " +
	"(4) files created or modified, " +
	"(5) remaining work and concrete next steps. " +
	"Be detailed, not terse. A fresh session must be able to continue from this summary " +
	"without re-reading all prior files. " +
	"End with the exact final line " + snapshotCompleteMarker + "."

var compactRetryPrompt = "Your snapshot was empty, truncated, or missing its completion marker. " +
	"Provide the complete state snapshot as plain text now, starting with the short handoff " +
	"and ending with the exact final line " + snapshotCompleteMarker + "."

var contextPressureMsg = "<context-pressure>Context is nearly full. " +
	"If the current step is quick, finish it first, then run /compact to summarize the state into NOTES.md and start a fresh session.</context-pressure>"

const agentsStarter = "# AGENTS.md for tiny-agent\n\n" +
	"Edit this file to add project-specific instructions.\n" +
	"It is loaded on startup and appended to the system prompt.\n"

// asParts normalizes a content-parts list ([]any of map[string]any, or []map[string]any).
func asParts(content any) ([]any, bool) {
	switch c := content.(type) {
	case []any:
		return c, true
	case []map[string]any:
		out := make([]any, len(c))
		for i := range c {
			out[i] = c[i]
		}
		return out, true
	}
	return nil, false
}

// parseContentParts normalizes a string or OpenAI parts into (text, image count, structure-recognizable).
func parseContentParts(content any) (string, int, bool) {
	if s, ok := content.(string); ok {
		return s, 0, true
	}
	parts, ok := asParts(content)
	if !ok {
		return "", 0, false
	}
	texts := []string{}
	images := 0
	known := true
	for _, part := range parts {
		pm, ok := part.(map[string]any)
		if !ok {
			known = false
			continue
		}
		kind, _ := pm["type"].(string)
		if kind == "text" || kind == "input_text" {
			if t, ok := pm["text"].(string); ok {
				texts = append(texts, t)
			} else {
				known = false
			}
		} else if kind == "image_url" || kind == "input_image" || kind == "image_ref" {
			images++
		} else if _, has := pm["image_url"]; has {
			images++
		} else if _, has := pm["image_ref"]; has {
			images++
		} else {
			known = false
		}
	}
	return strings.Join(texts, "\n"), images, known
}

// contentDisplay is the unified display form of user content; pure images render as "images × N".
func contentDisplay(content any) string {
	text, images, _ := parseContentParts(content)
	text = strings.TrimSpace(text)
	if text != "" && images > 0 {
		return fmt.Sprintf("%s [images × %d]", text, images)
	}
	if images > 0 {
		return fmt.Sprintf("images × %d", images)
	}
	return text
}

// contentString returns the plain-string form of a message content ("" for non-strings).
func contentString(content any) string {
	if s, ok := content.(string); ok {
		return s
	}
	return ""
}

// isInjectedText recognizes mechanical injections by their fixed prefixes (legacy-log compatibility).
func isInjectedText(text string) bool {
	return strings.HasPrefix(text, "We are resuming in a fresh session") ||
		strings.HasPrefix(text, runeSlice(compactPrompt, 0, 40)) ||
		strings.HasPrefix(text, "<context-pressure>")
}

// ---------- session ledger ----------

// usageEventData is one LLM step's usage summary.
type usageEventData struct {
	Model      string
	Prompt     int
	Completion int
	Cached     int
	Reasoning  int
	Estimated  bool
	Dur        float64
	MsgIndex   int
	CtxBudget  int
}

// runUsageData is one round's usage summary.
type runUsageData struct {
	Model      string
	Steps      int
	Prompt     int
	Completion int
	Cached     int
	Reasoning  int
	Ctx        int
	CtxBudget  int
	Estimated  bool
	Dur        float64
	MsgIndex   int
}

type usageLogEvent struct {
	Type       string  `json:"type"`
	Ts         float64 `json:"ts"`
	Model      string  `json:"model"`
	Prompt     int     `json:"prompt"`
	Completion int     `json:"completion"`
	Cached     int     `json:"cached"`
	Reasoning  int     `json:"reasoning"`
	Estimated  bool    `json:"estimated"`
	Dur        float64 `json:"dur"`
	MsgIndex   int     `json:"msg_index"`
	CtxBudget  int     `json:"ctx_budget"`
}

type runUsageLogEvent struct {
	Type       string  `json:"type"`
	Ts         float64 `json:"ts"`
	Model      string  `json:"model"`
	Steps      int     `json:"steps"`
	Prompt     int     `json:"prompt"`
	Completion int     `json:"completion"`
	Cached     int     `json:"cached"`
	Reasoning  int     `json:"reasoning"`
	Ctx        int     `json:"ctx"`
	CtxBudget  int     `json:"ctx_budget"`
	Estimated  bool    `json:"estimated"`
	Dur        float64 `json:"dur"`
	MsgIndex   int     `json:"msg_index"`
}

// usageLine is the read-side shape of usage / run_usage event lines.
type usageLine struct {
	Type       string  `json:"type"`
	MsgIndex   *int    `json:"msg_index"`
	Model      string  `json:"model"`
	Prompt     int     `json:"prompt"`
	Completion int     `json:"completion"`
	Cached     int     `json:"cached"`
	Reasoning  int     `json:"reasoning"`
	Steps      int     `json:"steps"`
	Ctx        int     `json:"ctx"`
	CtxBudget  int     `json:"ctx_budget"`
	Estimated  bool    `json:"estimated"`
	Dur        float64 `json:"dur"`
}

// SessionLogger persists every message as JSONL lines into <dir>/sessions/.
//
// Each line = one event: {type: "meta"/"message"/"usage"/"run_usage", ...}.
// Appended item by item — crash/Ctrl+Z/kill loses nothing; replaying means reading
// the message field of type=="message" lines in order to restore the messages list.
type SessionLogger struct {
	Path        string
	Dir         string
	Enabled     bool
	ProjectRoot string
}

// Start creates a session file and writes the meta line (including working directory root) + system message.
func (l *SessionLogger) Start(systemPrompt, root string) {
	if !l.Enabled {
		return
	}
	_ = os.MkdirAll(filepath.Join(l.Dir, "sessions"), 0o755)
	now := time.Now()
	stamp := now.Format("20060102-150405") + fmt.Sprintf("-%09d", now.Nanosecond())
	l.Path = filepath.Join(l.Dir, "sessions", "session-"+stamp+".jsonl")
	meta := map[string]any{
		"type":       "meta",
		"ts":         nowSeconds(),
		"model":      MODEL,
		"base_url":   BASE_URL,
		"ctx_budget": CTX_BUDGET,
		"root":       root,
	}
	l.writeObj(meta)
	l.writeObj(map[string]any{
		"type":    "message",
		"message": Message{Role: "system", Content: systemPrompt},
	})
}

// writeObj appends one JSON line; returns whether persistence actually happened.
func (l *SessionLogger) writeObj(obj any) bool {
	if l.Path == "" {
		return true // disabled/not started doesn't count as failure
	}
	data, err := marshalNoEscape(obj)
	if err != nil {
		return false
	}
	f, err := os.OpenFile(l.Path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return false
	}
	_, werr := f.Write(append(data, '\n'))
	cerr := f.Close()
	return werr == nil && cerr == nil
}

// Message appends one message event (with the injected marker when it was a mechanical injection).
func (l *SessionLogger) Message(msg Message, injected bool) bool {
	ev := map[string]any{"type": "message", "message": msg}
	if injected {
		ev["injected"] = true
	}
	return l.writeObj(ev)
}

// Usage records one LLM step's usage summary (type:"usage" event line, msg_index linking its assistant message).
func (l *SessionLogger) Usage(u usageEventData) bool {
	return l.writeObj(usageLogEvent{
		Type: "usage", Ts: nowSeconds(), Model: u.Model, Prompt: u.Prompt, Completion: u.Completion,
		Cached: u.Cached, Reasoning: u.Reasoning, Estimated: u.Estimated, Dur: u.Dur,
		MsgIndex: u.MsgIndex, CtxBudget: u.CtxBudget,
	})
}

// RunUsage records one round's usage summary (type:"run_usage" event line).
func (l *SessionLogger) RunUsage(u runUsageData) bool {
	return l.writeObj(runUsageLogEvent{
		Type: "run_usage", Ts: nowSeconds(), Model: u.Model, Steps: u.Steps, Prompt: u.Prompt,
		Completion: u.Completion, Cached: u.Cached, Reasoning: u.Reasoning, Ctx: u.Ctx,
		CtxBudget: u.CtxBudget, Estimated: u.Estimated, Dur: u.Dur, MsgIndex: u.MsgIndex,
	})
}

// scanSessionFile returns (topic, real/empty/unknown). unknown is not treated as an empty session for cleanup.
func scanSessionFile(path string, maxLen int) (string, string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", "unknown"
	}
	sawValid := false
	damaged := false
	for _, raw := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(raw) == "" {
			continue
		}
		var ev struct {
			Type     string          `json:"type"`
			Injected bool            `json:"injected"`
			Message  json.RawMessage `json:"message"`
		}
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			damaged = true
			continue
		}
		if ev.Type != "meta" && ev.Type != "message" {
			continue
		}
		sawValid = true
		if ev.Type != "message" {
			continue
		}
		if len(ev.Message) == 0 || ev.Message[0] != '{' {
			damaged = true
			continue
		}
		var m Message
		if err := json.Unmarshal(ev.Message, &m); err != nil {
			damaged = true
			continue
		}
		if m.Role != "user" {
			continue
		}
		text, _, known := parseContentParts(m.Content)
		if ev.Injected || isInjectedText(text) {
			continue
		}
		if !known {
			damaged = true
			continue
		}
		display := contentDisplay(m.Content)
		if display != "" {
			topic := strings.Join(strings.Fields(display), " ")
			if runeLen(topic) > maxLen {
				return runeTrunc(topic, maxLen) + "…", "real"
			}
			return topic, "real"
		}
	}
	if damaged || !sawValid {
		return "", "unknown"
	}
	return "", "empty"
}

// Preview extracts the session topic: the first real user message (skipping mechanical injections).
func (l *SessionLogger) Preview(path string, maxLen int) string {
	topic, _ := scanSessionFile(path, maxLen)
	return topic
}

func realPathOf(p string) string {
	if r, err := filepath.EvalSymlinks(p); err == nil {
		return r
	}
	abs, err := filepath.Abs(p)
	if err == nil {
		return abs
	}
	return p
}

// Cleanup deletes expired sessions: real conversations by keepDays, empty sessions by keepEmptyDays.
// unknown (corrupt/unreadable/structure undetermined) is always kept. Returns (deleted count, bytes freed).
func (l *SessionLogger) Cleanup(directory string, keepDays, keepEmptyDays int, preserve string) (int, int) {
	sessDir := filepath.Join(directory, "sessions")
	if keepDays <= 0 && keepEmptyDays <= 0 {
		return 0, 0
	}
	entries, err := os.ReadDir(sessDir)
	if err != nil {
		return 0, 0
	}
	now := time.Now()
	cutoff := now.Add(-time.Duration(keepDays) * 24 * time.Hour)
	cutoffEmpty := now.Add(-time.Duration(keepEmptyDays) * 24 * time.Hour)
	preserveReal := ""
	if preserve != "" {
		preserveReal = realPathOf(preserve)
	}
	removed, freed := 0, 0
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl") {
			continue
		}
		p := filepath.Join(sessDir, e.Name())
		if preserve != "" && realPathOf(p) == preserveReal {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		_, state := scanSessionFile(p, 70)
		if state == "unknown" {
			continue
		}
		var limit time.Time
		if state == "real" {
			if keepDays <= 0 {
				continue
			}
			limit = cutoff
		} else {
			if keepEmptyDays <= 0 {
				continue
			}
			limit = cutoffEmpty
		}
		if info.ModTime().Before(limit) {
			freed += int(info.Size())
			if os.Remove(p) == nil {
				removed++
			}
		}
	}
	return removed, freed
}

// ListSessions lists session files by mtime descending; empty sessions excluded, unknown kept visible.
func (l *SessionLogger) ListSessions(directory string) []string {
	sessDir := filepath.Join(directory, "sessions")
	entries, err := os.ReadDir(sessDir)
	if err != nil {
		return nil
	}
	type item struct {
		path string
		mt   time.Time
	}
	var items []item
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl") {
			continue
		}
		p := filepath.Join(sessDir, e.Name())
		if _, state := scanSessionFile(p, 70); state == "empty" {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		items = append(items, item{p, info.ModTime()})
	}
	sort.SliceStable(items, func(i, j int) bool { return items[i].mt.After(items[j].mt) })
	out := make([]string, len(items))
	for i, it := range items {
		out[i] = it.path
	}
	return out
}

// LoadDetailed reads a session JSONL, returning (meta, messages, mechanical-injection message indices).
func (l *SessionLogger) LoadDetailed(path string) (map[string]any, []Message, map[int]bool) {
	meta := map[string]any{}
	msgs := []Message{}
	injected := map[int]bool{}
	data, err := os.ReadFile(path)
	if err != nil {
		return meta, msgs, injected
	}
	for _, raw := range strings.Split(string(data), "\n") {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			continue
		}
		var ev struct {
			Type     string          `json:"type"`
			Injected bool            `json:"injected"`
			Message  json.RawMessage `json:"message"`
		}
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			continue
		}
		switch ev.Type {
		case "meta":
			var m map[string]any
			if json.Unmarshal([]byte(raw), &m) == nil {
				meta = m
			}
		case "message":
			if len(ev.Message) == 0 || ev.Message[0] != '{' {
				continue
			}
			var msg Message
			if err := json.Unmarshal(ev.Message, &msg); err != nil {
				continue
			}
			if ev.Injected {
				injected[len(msgs)] = true
			}
			msgs = append(msgs, msg)
		}
	}
	return meta, msgs, injected
}

// Load reads a session JSONL returning (meta, messages).
func (l *SessionLogger) Load(path string) (map[string]any, []Message) {
	meta, msgs, _ := l.LoadDetailed(path)
	return meta, msgs
}

// LoadUsages reads usage event lines, returning (per-step {msg_index: usage}, per-round {msg_index: run_usage}).
func (l *SessionLogger) LoadUsages(path string) (map[int]usageLine, map[int]usageLine) {
	steps := map[int]usageLine{}
	runs := map[int]usageLine{}
	data, err := os.ReadFile(path)
	if err != nil {
		return steps, runs
	}
	for _, raw := range strings.Split(string(data), "\n") {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			continue
		}
		var ev usageLine
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			continue
		}
		if ev.MsgIndex == nil {
			continue
		}
		switch ev.Type {
		case "usage":
			steps[*ev.MsgIndex] = ev
		case "run_usage":
			runs[*ev.MsgIndex] = ev
		}
	}
	return steps, runs
}

// ---------- status ----------

// Status holds live status numbers (status line / session totals).
type Status struct {
	PromptTokens     int
	CompletionTokens int
	CachedTokens     int
	Messages         int
	TotalRounds      int
	TotalCalls       int
	TotalPrompt      int
	TotalCompletion  int
	TotalCached      int
}

// STATUS is the module-level status used by CLI runs.
var STATUS = &Status{}

func adoptRunUsage(status *Status, u runUsageData) {
	status.TotalRounds++
	status.TotalCalls += u.Steps
	status.TotalPrompt += u.Prompt
	status.TotalCompletion += u.Completion
	status.TotalCached += u.Cached
}

func runUsageMap(u runUsageData) map[string]any {
	return map[string]any{
		"model": u.Model, "steps": u.Steps, "prompt": u.Prompt, "completion": u.Completion,
		"cached": u.Cached, "reasoning": u.Reasoning, "ctx": u.Ctx, "ctx_budget": u.CtxBudget,
		"estimated": u.Estimated, "dur": u.Dur, "msg_index": u.MsgIndex,
	}
}

// ---------- session / run state ----------

// Session owns all persistent state of one project session.
type Session struct {
	Root          string
	Model         string
	CtxBudget     int
	Messages      []Message
	Logger        *SessionLogger
	Status        *Status
	LastRun       map[string]any
	Steers        []string
	SubagentDepth int
	Subscribers   []func(map[string]any)
	Run           *Run
}

// NewSession builds a session rooted at the given directory ("" = process cwd).
func NewSession(root string) *Session {
	if root == "" {
		if wd, err := os.Getwd(); err == nil {
			root = wd
		}
	}
	if abs, err := filepath.Abs(root); err == nil {
		root = abs
	}
	return &Session{Root: root, Model: MODEL, CtxBudget: CTX_BUDGET, Status: &Status{}}
}

// AddSteer queues a steering message during a run.
func (s *Session) AddSteer(text string) { s.Steers = append(s.Steers, text) }

// PendingSteers returns the queued steering count.
func (s *Session) PendingSteers() int { return len(s.Steers) }

// TakeSteers drains the queued steering messages.
func (s *Session) TakeSteers() []string {
	steers := s.Steers
	s.Steers = nil
	return steers
}

// adoptRunUsage persists round-level usage: last run snapshot + session totals.
func (s *Session) adoptRunUsage(u runUsageData) {
	s.LastRun = runUsageMap(u)
	adoptRunUsage(s.Status, u)
}

// restoreUsageFromFile restores usage state from the session file after load:
// round-level totals + last-step snapshot (prompt/cached_tokens). Safe to call repeatedly.
func (s *Session) restoreUsageFromFile(path string) {
	logger := &SessionLogger{}
	steps, runs := logger.LoadUsages(path)
	s.Status.TotalRounds = 0
	s.Status.TotalCalls = 0
	s.Status.TotalPrompt = 0
	s.Status.TotalCompletion = 0
	s.Status.TotalCached = 0
	keys := make([]int, 0, len(runs))
	for k := range runs {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	for _, k := range keys {
		r := runs[k]
		s.adoptRunUsage(runUsageData{
			Model: r.Model, Steps: r.Steps, Prompt: r.Prompt, Completion: r.Completion,
			Cached: r.Cached, Reasoning: r.Reasoning, Ctx: r.Ctx, CtxBudget: r.CtxBudget,
			Estimated: r.Estimated, Dur: r.Dur, MsgIndex: k,
		})
	}
	if len(steps) > 0 {
		maxK := -1
		for k := range steps {
			if k > maxK {
				maxK = k
			}
		}
		last := steps[maxK]
		s.Status.PromptTokens = last.Prompt
		s.Status.CompletionTokens = last.Completion
		s.Status.CachedTokens = last.Cached
	}
	s.Status.Messages = len(s.Messages)
}

// Run is the transient state of one run (RunTurn): cancellation, repeat counts, pressure flags.
type Run struct {
	Session        *Session
	RepeatCounts   map[string]int
	PressureWarned bool
	Cancelled      bool
	RunID          string
	Seq            int
	ended          bool
	T0             time.Time
	Steps          int
	SumPrompt      int
	SumCompletion  int
	SumCached      int
	SumReasoning   int
	LastPrompt     int
	EstimatedAny   bool
	Model          string
}

// NewRun creates a run attached to a session.
func NewRun(session *Session) *Run {
	return &Run{Session: session, RepeatCounts: map[string]int{}, RunID: newRunID(), T0: time.Now(), Model: session.Model}
}

func newRunID() string {
	b := make([]byte, 6)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%012x", time.Now().UnixNano())
	}
	return hex.EncodeToString(b)
}

// UsageSnapshot returns the round-level usage summary.
func (r *Run) UsageSnapshot() runUsageData {
	msgs := 0
	if r.Session != nil {
		msgs = len(r.Session.Messages)
	}
	return runUsageData{
		Model: r.Model, Steps: r.Steps, Prompt: r.SumPrompt, Completion: r.SumCompletion,
		Cached: r.SumCached, Reasoning: r.SumReasoning, Ctx: r.LastPrompt,
		CtxBudget: r.Session.CtxBudget, Estimated: r.EstimatedAny,
		Dur:      math.Round(time.Since(r.T0).Seconds()*10) / 10,
		MsgIndex: msgs - 1,
	}
}

// Emit emits a structured event: run_id/seq envelope + typed payload.
func (r *Run) Emit(typ string, data map[string]any) map[string]any {
	r.Seq++
	evt := map[string]any{"type": typ, "run_id": r.RunID, "seq": r.Seq, "ts": nowSeconds()}
	for k, v := range data {
		evt[k] = v
	}
	for _, sub := range r.Session.Subscribers {
		sub(evt)
	}
	return evt
}

// Finish is the single terminal state: one run emits exactly one run_end; repeat calls are no-ops.
func (r *Run) Finish(status string, extra map[string]any) {
	if r.ended {
		return
	}
	r.ended = true
	data := map[string]any{}
	for k, v := range extra {
		data[k] = v
	}
	if _, ok := data["usage"]; !ok {
		data["usage"] = runUsageMap(r.UsageSnapshot())
	}
	evData := map[string]any{"status": status}
	for k, v := range data {
		evData[k] = v
	}
	r.Emit("run_end", evData)
	if r.Session.Logger != nil {
		r.Session.Logger.RunUsage(r.UsageSnapshot())
	}
	r.Session.adoptRunUsage(r.UsageSnapshot())
}

// activeRuns registry: at most one active run per root at a time (concurrent conflicts are refused outright).
var activeRuns = struct {
	sync.Mutex
	m map[string]int
}{m: map[string]int{}}

func activeRunCount(root string) int {
	activeRuns.Lock()
	defer activeRuns.Unlock()
	return activeRuns.m[root]
}

func activeRunInc(root string) {
	activeRuns.Lock()
	activeRuns.m[root]++
	activeRuns.Unlock()
}

func activeRunDec(root string) {
	activeRuns.Lock()
	defer activeRuns.Unlock()
	activeRuns.m[root]--
	if activeRuns.m[root] <= 0 {
		delete(activeRuns.m, root)
	}
}

// ---------- tool-receipt repair ----------

// repairMissingReceipts backfills missing tool receipts (inserted in place), returning the how many were added.
//
// When the process dies before receipts (kill/power loss/crash), the log has an assistant with tool_calls
// but no corresponding tool messages. On restoration they're marked "result unknown, verify first".
func repairMissingReceipts(messages []Message) ([]Message, int) {
	answered := map[string]bool{}
	for _, m := range messages {
		if m.Role == "tool" && m.ToolCallID != "" {
			answered[m.ToolCallID] = true
		}
	}
	repaired := 0
	i := 0
	for i < len(messages) {
		m := messages[i]
		if m.Role != "assistant" || len(m.ToolCalls) == 0 {
			i++
			continue
		}
		j := i + 1
		for j < len(messages) && messages[j].Role == "tool" {
			j++
		}
		var missing []string
		for _, tc := range m.ToolCalls {
			if tc.ID != "" && !answered[tc.ID] {
				missing = append(missing, tc.ID)
			}
		}
		if len(missing) > 0 {
			ins := make([]Message, 0, len(missing))
			for _, id := range missing {
				ins = append(ins, Message{
					Role:       "tool",
					ToolCallID: id,
					Content: "Error: result unknown — the process exited before this tool call was " +
						"acknowledged. Verify side effects first (whether the file/command took effect); " +
						"do not assume success, and do not blindly replay write operations.",
				})
			}
			rest := append([]Message{}, messages[j:]...)
			messages = append(messages[:j], append(ins, rest...)...)
		}
		repaired += len(missing)
		i = j + len(missing)
	}
	return messages, repaired
}
