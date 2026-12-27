package main

// agent.go: the agent loop — stream step, tool calls, run turn, sub-agents, budgets, IO.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"
)

// ---------- IO ----------

// IO is the input/output abstraction. Default implementation = line-mode terminal (print/stdout).
type IO interface {
	Write(text, style string)
	Delta(text, kind string)
	DeltaEnd()
	SettleDelta(route string)
	ShowsReasoning() bool
	TakeSteers() []string
	PendingSteers() int
	AddSteer(text string)
	SetRunning(flag bool)
	Shutdown()
}

type steerQueue struct{ steers []string }

func (s *steerQueue) TakeSteers() []string {
	steers := s.steers
	s.steers = nil
	return steers
}
func (s *steerQueue) PendingSteers() int { return len(s.steers) }
func (s *steerQueue) AddSteer(text string) {
	s.steers = append(s.steers, text)
}

var ansiStyles = map[string]string{
	"dim": "2", "warn": "33", "err": "31",
	"tool": "36", "user": "33", "agent": "32", "ok": "32",
}

// stdIO is the line-mode terminal IO: writes go straight to stdout with ANSI styles.
type stdIO struct {
	steerQueue
	out           io.Writer
	showReasoning bool
}

func newStdIO(showReasoning bool) *stdIO {
	return &stdIO{out: os.Stdout, showReasoning: showReasoning}
}

func (s *stdIO) Write(text, style string) {
	if code, ok := ansiStyles[style]; ok {
		fmt.Fprintf(s.out, "\x1b[%sm%s\x1b[0m\n", code, text)
	} else {
		fmt.Fprintln(s.out, text)
	}
}

func (s *stdIO) Delta(text, kind string) {
	if kind == "reasoning" {
		fmt.Fprintf(s.out, "\x1b[2m%s\x1b[0m", text)
	} else {
		io.WriteString(s.out, text)
	}
}

func (s *stdIO) DeltaEnd()            {}
func (s *stdIO) SettleDelta(string)   {}
func (s *stdIO) ShowsReasoning() bool { return s.showReasoning }
func (s *stdIO) SetRunning(bool)      {}
func (s *stdIO) Shutdown()            {}

// printIO is the non-interactive `-p` output: stdout carries only the turn's final answer.
//
// Assistant text is buffered per streamed message and routed when it settles (SettleDelta):
// the final answer → stdout; intermediate narration → stderr; compact snapshot text → dropped.
type printIO struct {
	steerQueue
	pending []string
	out     io.Writer
	err     io.Writer
}

func newPrintIO() *printIO { return &printIO{out: os.Stdout, err: os.Stderr} }

func (p *printIO) Write(text, style string) {
	if (style == "err" || style == "warn") && text != "" {
		fmt.Fprintln(p.err, text)
	}
}

func (p *printIO) Delta(text, kind string) {
	if kind == "reasoning" {
		return
	}
	p.pending = append(p.pending, text)
}

func (p *printIO) DeltaEnd() {}

func (p *printIO) SettleDelta(route string) {
	text := strings.Join(p.pending, "")
	p.pending = nil
	if text == "" || route == "drop" {
		return
	}
	if route == "stdout" {
		io.WriteString(p.out, text)
	} else {
		io.WriteString(p.err, text)
	}
}

func (p *printIO) ShowsReasoning() bool { return false }
func (p *printIO) SetRunning(bool)      {}

// Shutdown is the teardown backstop: text still pending means the turn died in an unhandled window —
// keep it visible on stderr rather than silently losing output already produced.
func (p *printIO) Shutdown() {
	if len(p.pending) > 0 {
		io.WriteString(p.err, strings.Join(p.pending, ""))
		p.pending = nil
	}
}

type eventEmitter func(typ string, data map[string]any)

// ---------- stream step ----------

type stepResult struct {
	Msg          Message
	Usage        *Usage // nil on API error
	FinishReason string
	Canceled     bool
}

func stepErrorMsg(err error, out IO) Message {
	errText := apiErrorText(err)
	if runeLen(errText) > 300 {
		errText = runeTrunc(errText, 300) + "…"
	}
	out.Write(fmt.Sprintf("  [LLM error: %s]", errText), "err")
	return Message{Role: "assistant", Content: TextContent("Error: " + errText)}
}

func (c *Config) isOpenRouterEndpoint() bool {
	u, err := url.Parse(c.BaseURL)
	if err != nil {
		return false
	}
	host := u.Hostname()
	return host == "openrouter.ai" || strings.HasSuffix(host, ".openrouter.ai")
}

// brokenArgsReplacement returns "" when the arguments are valid JSON, otherwise the repaired string.
func brokenArgsReplacement(args string) string {
	if json.Valid([]byte(args)) {
		return ""
	}
	return "{}"
}

// streamStep runs one streaming LLM step, returning (assistant message, usage, finish reason).
// withTools=false sends no tools (for compact snapshots).
func streamStep(ctx context.Context, client ChatClient, cfg *Config, messages []Message, out IO, withTools bool, model string, emit eventEmitter) stepResult {
	view := fixedHistoryView(messages, out)
	req := ChatRequest{Model: model, Messages: view}
	if withTools {
		req.Tools = cfg.ToolsSpec
	}
	defer out.DeltaEnd()

	stream, err := client.CreateStream(ctx, req)
	if err != nil {
		return stepResult{Msg: stepErrorMsg(err, out)}
	}
	content := ""
	reasoning := ""
	reasoningFields := map[string]bool{}
	var reasoningDetails []any
	printedContentAfterReasoning := false
	type tcSlot struct{ id, name, args string }
	toolCalls := map[int]*tcSlot{}
	usage := &Usage{}
	finishReason := ""

	for {
		chunk, rerr := stream.Next()
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			_ = stream.Close()
			if ctx.Err() != nil {
				return stepResult{Canceled: true}
			}
			return stepResult{Msg: stepErrorMsg(rerr, out)}
		}
		if chunk.Usage != nil {
			*usage = *chunk.Usage
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		choice := chunk.Choices[0]
		if choice.FinishReason != "" {
			finishReason = choice.FinishReason
		}
		delta := choice.Delta
		rc := delta.ReasoningContent
		reasoningField := ""
		if rc != "" {
			reasoningField = "reasoning_content"
		} else if delta.Reasoning != "" {
			rc = delta.Reasoning
			reasoningField = "reasoning"
		}
		if len(delta.ReasoningDetails) > 0 {
			reasoningDetails = append(reasoningDetails, delta.ReasoningDetails...)
			if rc == "" {
				var sb strings.Builder
				for _, d := range delta.ReasoningDetails {
					dm, ok := d.(map[string]any)
					if !ok {
						continue
					}
					switch dm["type"] {
					case "reasoning.text":
						if s, ok := dm["text"].(string); ok {
							sb.WriteString(s)
						}
					case "reasoning.summary":
						if s, ok := dm["summary"].(string); ok {
							sb.WriteString(s)
						}
					}
				}
				if sb.Len() > 0 {
					rc = sb.String()
				}
			}
		}
		if rc != "" {
			reasoning += rc
			if reasoningField != "" {
				reasoningFields[reasoningField] = true
			}
			if emit != nil {
				emit("reasoning_delta", map[string]any{"text": rc})
			}
			if out.ShowsReasoning() {
				out.Delta(rc, "reasoning")
			}
		}
		if delta.Content != "" {
			if reasoning != "" && out.ShowsReasoning() && !printedContentAfterReasoning {
				out.Delta("\n", "content")
				printedContentAfterReasoning = true
			}
			content += delta.Content
			if emit != nil {
				emit("text_delta", map[string]any{"text": delta.Content})
			}
			out.Delta(delta.Content, "content")
		}
		for _, tc := range delta.ToolCalls {
			slot := toolCalls[tc.Index]
			if slot == nil {
				slot = &tcSlot{}
				toolCalls[tc.Index] = slot
			}
			if tc.ID != "" {
				slot.id = tc.ID
			}
			if tc.Name != "" {
				slot.name = tc.Name
			}
			if tc.Arguments != "" {
				slot.args += tc.Arguments
			}
		}
	}
	if content != "" {
		out.Delta("\n", "content")
	}

	msg := Message{Role: "assistant"}
	if content != "" {
		msg.Content = TextContent(content)
	}
	if len(reasoningDetails) > 0 && cfg.isOpenRouterEndpoint() {
		msg.ReasoningDetails = reasoningDetails
	} else if reasoning != "" {
		if reasoningFields["reasoning_content"] {
			msg.ReasoningContent = reasoning
		} else if reasoningFields["reasoning"] || cfg.isOpenRouterEndpoint() {
			msg.Reasoning = reasoning
		} else if len(reasoningDetails) > 0 {
			msg.ReasoningDetails = reasoningDetails
		}
	} else if len(reasoningDetails) > 0 {
		msg.ReasoningDetails = reasoningDetails
	}
	if len(toolCalls) > 0 {
		idx := make([]int, 0, len(toolCalls))
		for i := range toolCalls {
			idx = append(idx, i)
		}
		sort.Ints(idx)
		for _, i := range idx {
			slot := toolCalls[i]
			id := slot.id
			if id == "" {
				id = fmt.Sprintf("call_%d", i)
			}
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{
				ID: id, Type: "function",
				Function: ToolCallFunction{Name: slot.name, Arguments: slot.args},
			})
		}
	}
	return stepResult{Msg: msg, Usage: usage, FinishReason: finishReason}
}

// ---------- send-view (history repair) ----------

// expandImagesInMessage replaces image_ref parts with image_url data URLs; missing files degrade to a text marker.
func expandImagesInMessage(m Message) (Message, bool) {
	parts := m.Content.Parts
	hasRef := false
	for _, p := range parts {
		if p.Type == "image_ref" {
			hasRef = true
			break
		}
	}
	if !hasRef {
		return m, false
	}
	newParts := make([]ContentPart, 0, len(parts))
	for _, p := range parts {
		if p.Type != "image_ref" {
			newParts = append(newParts, p)
			continue
		}
		stored := ""
		if p.ImageRef != nil {
			stored = p.ImageRef.Path
		}
		dataURL, err := ImageDataURL(stored, 1536)
		if err != nil {
			newParts = append(newParts, ContentPart{
				Type: "text",
				Text: fmt.Sprintf("[attachment missing: %s (%v); image content unavailable — confirm with the user first]", stored, err),
			})
			continue
		}
		newParts = append(newParts, ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: dataURL}})
	}
	nm := m
	nm.Content = PartsContent(newParts...)
	return nm, true
}

// fixedHistoryView returns the send-view with broken arguments repaired and image refs expanded.
// Returns the input slice unchanged (zero-copy) when nothing needs fixing.
func fixedHistoryView(messages []Message, out IO) []Message {
	anyExpanded := false
	var expandedView []Message
	for i, m := range messages {
		nm, changed := expandImagesInMessage(m)
		if changed && !anyExpanded {
			anyExpanded = true
			expandedView = append([]Message(nil), messages...)
		}
		if anyExpanded {
			expandedView[i] = nm
		}
	}
	src := messages
	if anyExpanded {
		src = expandedView
	}

	broken := map[int]bool{}
	for i, m := range src {
		for _, tc := range m.ToolCalls {
			if brokenArgsReplacement(tc.Function.Arguments) != "" {
				broken[i] = true
				break
			}
		}
	}
	if len(broken) == 0 {
		return src
	}
	view := append([]Message(nil), src...)
	fixed := 0
	idxs := make([]int, 0, len(broken))
	for i := range broken {
		idxs = append(idxs, i)
	}
	sort.Ints(idxs)
	for _, i := range idxs {
		m := view[i]
		newTCs := make([]ToolCall, len(m.ToolCalls))
		for j, tc := range m.ToolCalls {
			ntc := tc
			if repl := brokenArgsReplacement(tc.Function.Arguments); repl != "" {
				ntc.Function.Arguments = repl
				fixed++
			}
			newTCs[j] = ntc
		}
		m.ToolCalls = newTCs
		view[i] = m
	}
	out.Write(fmt.Sprintf("  [send view: repaired broken arguments in %d historical tool_call(s); original log unchanged]", fixed), "warn")
	return view
}

// ---------- user message / attachments ----------

// storeAttachment copies user-referenced images into <root>/.tiny-agent/attachments/ (content-addressed, deduped).
func storeAttachment(path, root string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	sha := hex.EncodeToString(sum[:])[:16]
	dir := filepath.Join(root, ".tiny-agent", "attachments")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	dest := filepath.Join(dir, sha+"-"+filepath.Base(path))
	if st, err := os.Stat(dest); err != nil || st.IsDir() {
		tmp := dest + ".tmp"
		if err := os.WriteFile(tmp, data, 0o644); err != nil {
			return "", err
		}
		if err := os.Rename(tmp, dest); err != nil {
			return "", err
		}
	}
	return dest, nil
}

// buildUserMessage parses image paths in user input, building multimodal messages or plain text per configuration.
// With root given (multimodal): images are copied into attachments, messages hold stable image_ref references.
func buildUserMessage(cfg *Config, userInput, root string) Message {
	imagePaths := ExtractImagePaths(userInput)
	if len(imagePaths) == 0 {
		return Message{Role: "user", Content: TextContent(userInput)}
	}
	if cfg.Multimodal {
		parts := []ContentPart{{Type: "text", Text: userInput}}
		for _, pair := range imagePaths {
			path := pair[1]
			if root != "" {
				if stored, err := storeAttachment(path, root); err == nil && stored != "" {
					parts = append(parts, ContentPart{
						Type:     "image_ref",
						ImageRef: &ImageRef{Path: stored, Mime: "image/png", Source: path},
					})
					continue
				}
			}
			dataURL, err := ImageDataURL(path, 1536)
			if err != nil {
				dataURL = ""
			}
			parts = append(parts, ContentPart{
				Type:     "image_url",
				ImageURL: &ImageURL{URL: dataURL},
			})
		}
		return Message{Role: "user", Content: PartsContent(parts...)}
	}
	return Message{Role: "user", Content: TextContent(userInput)}
}

// ---------- compact / pressure helpers ----------

// snapshotFinishProblem validates snapshot publishability; returns "" when publishable.
func snapshotFinishProblem(content, finishReason string) string {
	if finishReason == "length" {
		return "output truncated (finish_reason=length)"
	}
	if strings.TrimSpace(content) == "" {
		return "empty reply"
	}
	if !strings.HasSuffix(strings.TrimRightFunc(content, unicode.IsSpace), snapshotCompleteMarker) {
		return "missing completion marker " + snapshotCompleteMarker
	}
	return ""
}

// trimNotesForResume keeps the head handoff and the tail next-steps, explicitly eliding the middle.
func trimNotesForResume(notes string, maxChars int) string {
	if runeLen(notes) <= maxChars {
		return notes
	}
	marker := "\n…[NOTES.md middle omitted]…\n"
	if maxChars <= runeLen(marker)+2 {
		return runeTrunc(notes, maxChars)
	}
	headLen := (maxChars - runeLen(marker)) * 3 / 4
	tailLen := maxChars - runeLen(marker) - headLen
	return runeSlice(notes, 0, headLen) + marker + runeSuffix(notes, tailLen)
}

// ---------- token estimation / budgets ----------

// estimateTokens roughly estimates request tokens (fallback when no usage): Chinese-heavy text at ~3 chars/token.
func estimateTokens(messages []Message) int {
	total := 0
	for _, m := range messages {
		total += 4
		if len(m.Content.Parts) == 0 {
			total += runeLen(m.Content.Text)/3 + 1
		} else {
			for _, p := range m.Content.Parts {
				switch p.Type {
				case "text":
					total += runeLen(p.Text)/3 + 1
				case "image_url", "image_ref":
					total += 1100 // rough visual token estimate
				}
			}
		}
		for _, tc := range m.ToolCalls {
			total += (runeLen(tc.Function.Name)+runeLen(tc.Function.Arguments))/3 + 6
		}
	}
	return total
}

func resultSize(r any) int {
	switch v := r.(type) {
	case string:
		return runeLen(v)
	case []ContentPart:
		total := 0
		for _, p := range v {
			if p.Type == "text" {
				total += runeLen(p.Text)
			}
		}
		return total
	}
	return 0
}

// contentFromResult converts a tool result to message content (string / parts / none).
func contentFromResult(r any) Content {
	switch v := r.(type) {
	case string:
		return TextContent(v)
	case []ContentPart:
		return PartsContent(v...)
	}
	return Content{}
}

// enforceBatchBudget shortens the longest results not yet in history when a whole batch overflows.
// Root is threaded through so spilled texts land under the session root (never the process cwd).
func enforceBatchBudget(cfg *Config, results []any, out IO, root string) []any {
	total := 0
	for _, r := range results {
		total += resultSize(r)
	}
	if total <= cfg.ToolBatchMaxChars || len(results) == 0 {
		return results
	}
	o := append([]any(nil), results...)
	floor := 500
	shrunk := 0
	for {
		sum := 0
		for _, r := range o {
			sum += resultSize(r)
		}
		if sum <= cfg.ToolBatchMaxChars {
			break
		}
		idx := 0
		maxSize := -1
		for i := range o {
			if sz := resultSize(o[i]); sz > maxSize {
				maxSize = sz
				idx = i
			}
		}
		s, ok := o[idx].(string)
		if !ok || resultSize(o[idx]) <= floor {
			break
		}
		target := resultSize(o[idx]) / 2
		if target < floor {
			target = floor
		}
		o[idx] = capOutput(s, target, "tool", root)
		shrunk++
	}
	if shrunk > 0 {
		out.Write(fmt.Sprintf("  [batch results exceed %d-char budget: shrunk %d, full text saved to overflow files]", cfg.ToolBatchMaxChars, shrunk), "dim")
	}
	return o
}

// ---------- tool-argument validation / summaries ----------

func strOfAny(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	if v == nil {
		return ""
	}
	return fmt.Sprintf("%v", v)
}

func isJSONInteger(v any) bool {
	switch x := v.(type) {
	case json.Number:
		return !strings.ContainsAny(x.String(), ".eE")
	case float64:
		return x == math.Trunc(x)
	case int:
		return true
	}
	return false
}

func isJSONNumber(v any) bool {
	switch v.(type) {
	case json.Number, float64, int:
		return true
	}
	return false
}

func (c *Config) validateToolArgsAny(name string, args any) string {
	m, ok := args.(map[string]any)
	if !ok {
		return fmt.Sprintf("Error: tool arguments must be a JSON object, got %s.", pyTypeName(args))
	}
	return c.validateToolArgs(name, m)
}

// validateToolArgs validates tool arguments before summarizing/counting/dispatching; returns error text or "".
func (c *Config) validateToolArgs(name string, args map[string]any) string {
	var spec *ToolSpec
	for i := range c.ToolsSpec {
		if c.ToolsSpec[i].Function.Name == name {
			spec = &c.ToolsSpec[i]
			break
		}
	}
	if spec == nil {
		return ""
	}
	params := spec.Function.Parameters
	for _, req := range params.Required {
		if _, ok := args[req]; !ok {
			return fmt.Sprintf("Error: missing required argument %s.", pyQuote(req))
		}
	}
	for key, value := range args {
		decl := params.Properties[key]
		jtype := decl.Type
		if jtype == "" {
			continue
		}
		ok := false
		switch jtype {
		case "string":
			_, ok = value.(string)
		case "integer":
			ok = isJSONInteger(value)
		case "number":
			ok = isJSONNumber(value)
		case "boolean":
			_, ok = value.(bool)
		case "object":
			_, ok = value.(map[string]any)
		case "array":
			_, ok = value.([]any)
		default:
			continue
		}
		if !ok {
			return fmt.Sprintf("Error: argument %s must be %s, got %s.", pyQuote(key), jtype, pyTypeName(value))
		}
	}
	return ""
}

func numText(v any) string {
	switch x := v.(type) {
	case json.Number:
		return x.String()
	case float64:
		return fmt.Sprintf("%v", x)
	case int:
		return fmt.Sprintf("%d", x)
	}
	return fmt.Sprintf("%v", v)
}

func numTruthy(v any) bool {
	switch x := v.(type) {
	case json.Number:
		s := x.String()
		return s != "0" && s != "0.0" && s != ""
	case float64:
		return x != 0
	case int:
		return x != 0
	case bool:
		return x
	case string:
		return x != ""
	case nil:
		return false
	}
	return true
}

// toolSummary is a one-line readable summary of a tool call — pick the most identifying primary argument.
func toolSummary(name string, args map[string]any) string {
	primary := ""
	hasPrimary := false
	switch name {
	case "bash":
		primary, hasPrimary = strOfAny(args["command"]), true
	case "read_file", "write_file", "edit_file":
		p := strOfAny(args["path"])
		if name == "write_file" {
			if content, ok := args["content"].(string); ok {
				p += fmt.Sprintf(" (%d chars)", runeLen(content))
			}
		} else if name == "read_file" {
			off, hasOff := args["offset"]
			lim, hasLim := args["limit"]
			offTruthy := hasOff && numTruthy(off)
			limTruthy := hasLim && numTruthy(lim)
			if offTruthy || limTruthy {
				offDisplay := "1"
				if offTruthy {
					offDisplay = numText(off)
				}
				limDisplay := "default"
				if limTruthy {
					limDisplay = numText(lim)
				}
				p += fmt.Sprintf(" (offset=%s, limit=%s)", offDisplay, limDisplay)
			}
		}
		primary, hasPrimary = p, true
	case "web_search":
		primary, hasPrimary = strOfAny(args["query"]), true
	case "web_fetch":
		primary, hasPrimary = strOfAny(args["url"]), true
	case "view_image":
		primary, hasPrimary = strOfAny(args["image_path"]), true
	case "load_skill":
		primary, hasPrimary = strOfAny(args["name"]), true
	case "spawn_subagent":
		primary, hasPrimary = strOfAny(args["task"]), true
	}
	if !hasPrimary {
		primary = jsonString(args)
	}
	primary = strings.Join(strings.Fields(primary), " ")
	if runeLen(primary) > 120 {
		return runeTrunc(primary, 120) + "…"
	}
	return primary
}

func canonicalArgs(args map[string]any) string {
	b, err := marshalNoEscape(args)
	if err != nil {
		return ""
	}
	return string(b)
}

// ---------- parallel-safety classification ----------

var parallelReadTools = map[string]bool{"read_file": true, "view_image": true, "web_search": true, "web_fetch": true}

// bash write-operation blocklist: a hit forces serial execution.
var bashMutatingRe = regexp.MustCompile(
	`\b(rm|mv|cp|mkdir|rmdir|touch|ln|chmod|chown|truncate|dd|tee|shred|patch)\b` +
		`|\bsed\b[^;|]*\s-i\b` +
		`|\b(git|svn|hg)\s+(add|commit|push|pull|merge|rebase|reset|restore|checkout|clean|apply|stash|am|cherry-pick|revert|init|clone|rm|mv)\b` +
		`|\b(apt|apt-get|dpkg|pip|pip3|uv\s+(pip|add|sync|remove)|npm|pnpm|yarn|bun|cargo\s+install|make|docker|kubectl|systemctl|service|sudo|su|wget|curl|sqlite3|psql|mysql)\b`)

var (
	bashRedirectStripRe = regexp.MustCompile(`\d*>&\d|\d?>>?\s*/dev/null|&>\s*/dev/null`)
	bashRedirectRe      = regexp.MustCompile(`>>?`)
)

// bashMayWrite conservatively judges whether a bash command may have write side effects.
func bashMayWrite(command string) bool {
	cleaned := bashRedirectStripRe.ReplaceAllString(command, "")
	if bashRedirectRe.MatchString(cleaned) {
		return true
	}
	return bashMutatingRe.MatchString(cleaned)
}

// toolCallParallelSafe reports whether a tool call may run in parallel with other read-only calls.
func toolCallParallelSafe(name string, args map[string]any) bool {
	if parallelReadTools[name] {
		return true
	}
	if name == "bash" {
		return truthy(args["read_only"]) && !bashMayWrite(strOfAny(args["command"]))
	}
	return false
}

// ---------- tool call execution ----------

type parsedTC struct {
	id   string
	name string
	args map[string]any
	err  string
}

type toolOutcome struct {
	result      any
	interrupted bool
}

func dispatchTool(ctx context.Context, client ChatClient, cfg *Config, name string, args map[string]any, out IO, session *Session) any {
	if session != nil && session.dispatch != nil {
		return session.dispatch(ctx, client, name, args, out, session)
	}
	var root string
	if session != nil {
		root = session.Root
	}
	switch name {
	case "load_skill":
		return cfg.loadSkill(strOfAny(args["name"]))
	case "spawn_subagent":
		if out == nil {
			out = newStdIO(cfg.ShowReasoning)
		}
		res, _ := spawnSubagent(ctx, client, cfg, strOfAny(args["task"]), strOfAny(args["context"]), out, session)
		return res
	case "bash":
		return RunBash(ctx, cfg, strOfAny(args["command"]), root)
	}
	return RunTool(ctx, cfg, name, args, root)
}

func registerDeliverable(root, path, tool string, run *Run, out IO) {
	var runID *string
	if run != nil {
		id := run.RunID
		runID = &id
	}
	entry, err := RegisterDeliverable(root, resolvePath(path, root), tool, runID)
	if err != nil {
		out.Write(fmt.Sprintf("  [deliverable registration failed: %s: %v]", path, err), "warn")
		return
	}
	if run != nil {
		run.Emit("file_delivered", map[string]any{"path": entry.OriginalPath, "tool": tool, "ref": entry.Ref, "version": entry.Version})
	}
}

// runOneGuarded executes a single tool call with crash isolation: any panic becomes an Error receipt.
func runOneGuarded(ctx context.Context, client ChatClient, cfg *Config, name string, args map[string]any, out IO, session *Session, tcID string) (oc toolOutcome) {
	var run *Run
	root := ""
	if session != nil {
		run = session.Run
		root = session.Root
	}
	emit := func(typ string, data map[string]any) {
		if run == nil {
			return
		}
		d := map[string]any{"tool_call_id": tcID, "name": name}
		for k, v := range data {
			d[k] = v
		}
		run.Emit(typ, d)
	}
	emit("tool_start", nil)
	var bashBefore map[string]time.Time
	if name == "bash" && root != "" {
		bashBefore = SnapshotMtimes(root)
	}
	var result any
	func() {
		defer func() {
			if r := recover(); r != nil {
				result = fmt.Sprintf("Error: tool crashed: %v", r)
			}
		}()
		result = dispatchTool(ctx, client, cfg, name, args, out, session)
	}()
	if ctx.Err() != nil {
		emit("tool_end", map[string]any{"error": "interrupted"})
		return toolOutcome{result: "Error: interrupted by user.", interrupted: true}
	}
	isError := false
	if s, ok := result.(string); ok && strings.HasPrefix(s, "Error") {
		isError = true
	}
	preview := "[structured content]"
	if s, ok := result.(string); ok {
		preview = runeTrunc(s, 200)
	}
	var errField any
	if isError {
		errField = true
	}
	emit("tool_end", map[string]any{"error": errField, "result_preview": preview})

	if !isError && root != "" {
		if _, isStr := result.(string); isStr {
			if key, ok := map[string]string{"write_file": "path", "edit_file": "path"}[name]; ok {
				if path, ok := args[key].(string); ok && path != "" {
					registerDeliverable(root, path, name, run, out)
				}
			}
		}
	}
	if !isError && name == "bash" && root != "" && bashBefore != nil {
		var runID *string
		if run != nil {
			id := run.RunID
			runID = &id
		}
		for _, entry := range RegisterScan(root, bashBefore, runID) {
			if run != nil {
				run.Emit("file_delivered", map[string]any{
					"path": entry.OriginalPath, "tool": "bash", "ref": entry.Ref, "version": entry.Version,
				})
			}
		}
	}
	return toolOutcome{result: result}
}

// runToolCalls executes one round of tool calls.
//
// When all are parallelizable, they run concurrently; results are appended in original order.
// On cancellation every unfinished tool_call_id gets an "interrupted" result (protocol intact).
// Returns "ok" | "runaway" | "interrupted".
func runToolCalls(ctx context.Context, client ChatClient, cfg *Config, tcs []ToolCall, repeatCounts map[string]int, appendResult func(Message), out IO, session *Session) string {
	if out == nil {
		out = newStdIO(cfg.ShowReasoning)
	}
	runaway := false
	interrupted := false
	parsed := make([]parsedTC, 0, len(tcs))
	results := make([]any, 0, len(tcs))

	for _, tc := range tcs {
		name := tc.Function.Name
		argsStr := tc.Function.Arguments
		if argsStr == "" {
			argsStr = "{}"
		}
		anyVal, jerr := decodeJSONArgs(argsStr)
		if jerr != nil {
			parsed = append(parsed, parsedTC{tc.ID, name, nil, "Error: tool arguments were not valid JSON. Retry with valid JSON."})
			continue
		}
		if errStr := cfg.validateToolArgsAny(name, anyVal); errStr != "" {
			out.Write(fmt.Sprintf("  → %s [invalid arguments: %s]", name, errStr), "tool")
			parsed = append(parsed, parsedTC{tc.ID, name, nil, errStr})
			continue
		}
		args := anyVal.(map[string]any)
		full := canonicalArgs(args)
		out.Write(fmt.Sprintf("  → %s %s", name, toolSummary(name, args)), "tool")
		key := name + "\x00" + full
		repeatCounts[key]++
		if cfg.RepeatLimit > 0 && repeatCounts[key] >= cfg.RepeatLimit {
			runaway = true
			parsed = append(parsed, parsedTC{tc.ID, name, nil, fmt.Sprintf(
				"Error: blocked — identical %s call repeated %d times in this turn; not executed.", name, repeatCounts[key])})
			continue
		}
		parsed = append(parsed, parsedTC{tc.ID, name, args, ""})
	}

	allParallel := len(parsed) > 1
	if allParallel {
		for _, p := range parsed {
			if p.args == nil || p.err != "" || !toolCallParallelSafe(p.name, p.args) {
				allParallel = false
				break
			}
		}
	}
	if allParallel {
		out.Write(fmt.Sprintf("  [%d read-only calls running in parallel]", len(parsed)), "dim")
		results = make([]any, len(parsed))
		done := make([]bool, len(parsed))
		var wg = make(chan struct{}, len(parsed))
		for i, p := range parsed {
			go func(i int, p parsedTC) {
				oc := runOneGuarded(ctx, client, cfg, p.name, p.args, out, session, p.id)
				results[i] = oc.result
				done[i] = true
				wg <- struct{}{}
			}(i, p)
		}
		for range parsed {
			<-wg
		}
		if ctx.Err() != nil {
			interrupted = true
			for i := range results {
				if !done[i] || results[i] == nil {
					results[i] = "Error: interrupted by user."
				}
			}
		}
	} else {
		for _, p := range parsed {
			if p.err != "" {
				results = append(results, p.err)
				continue
			}
			oc := runOneGuarded(ctx, client, cfg, p.name, p.args, out, session, p.id)
			results = append(results, oc.result)
			if oc.interrupted || ctx.Err() != nil {
				interrupted = true
				break
			}
		}
	}

	// backfill: interruption mid-parse / mid-execution must leave every tool_call with a result
	for i := len(parsed); i < len(tcs); i++ {
		parsed = append(parsed, parsedTC{tcs[i].ID, tcs[i].Function.Name, nil, ""})
	}
	for len(results) < len(parsed) {
		results = append(results, "Error: interrupted by user.")
	}
	var root string
	if session != nil {
		root = session.Root
	}
	results = enforceBatchBudget(cfg, results, out, root)
	for i, p := range parsed {
		appendResult(Message{Role: "tool", ToolCallID: p.id, Content: contentFromResult(results[i])})
	}
	if interrupted {
		return "interrupted"
	}
	if runaway {
		return "runaway"
	}
	return "ok"
}

func decodeJSONArgs(s string) (any, error) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	var rest any
	if err := dec.Decode(&rest); err != io.EOF {
		return nil, fmt.Errorf("trailing data")
	}
	return v, nil
}

// ---------- sub-agent ----------

var depthFallbackSubagentDepth int

// spawnSubagent runs a sub-task with a fresh context, returns the result (and whether it was interrupted).
func spawnSubagent(ctx context.Context, client ChatClient, cfg *Config, task, contextStr string, out IO, session *Session) (string, bool) {
	if session != nil {
		if session.SubagentDepth >= 1 {
			return "Error: sub-agent cannot spawn another sub-agent.", false
		}
		session.SubagentDepth++
		defer func() { session.SubagentDepth-- }()
	} else {
		if depthFallbackSubagentDepth >= 1 {
			return "Error: sub-agent cannot spawn another sub-agent.", false
		}
		depthFallbackSubagentDepth++
		defer func() { depthFallbackSubagentDepth-- }()
	}
	if out == nil {
		out = newStdIO(cfg.ShowReasoning)
	}
	subSys := "You are a sub-agent for a larger task. Complete the assigned sub-task " +
		"and return a concise summary of results. Do not ask questions. " +
		"Use tools to gather information, then provide the final result."
	subMsgs := []Message{{Role: "system", Content: TextContent(subSys)}}
	if contextStr != "" {
		subMsgs = append(subMsgs, Message{Role: "user", Content: TextContent("Context:\n" + contextStr)})
	}
	subMsgs = append(subMsgs, Message{Role: "user", Content: TextContent(task)})
	repeatCounts := map[string]int{}
	appendSub := func(m Message) { subMsgs = append(subMsgs, m) }
	for i := 0; i < 30; i++ {
		res := streamStep(ctx, client, cfg, subMsgs, out, true, cfg.Model, nil)
		out.SettleDelta("stderr") // sub-agent text is process material for the main agent
		if res.Canceled {
			return "Error: interrupted by user.", true
		}
		subMsgs = append(subMsgs, res.Msg)
		if len(res.Msg.ToolCalls) == 0 {
			if s := res.Msg.Content.Text; s != "" {
				return s, false
			}
			return "(no content)", false
		}
		status := runToolCalls(ctx, client, cfg, res.Msg.ToolCalls, repeatCounts, appendSub, out, session)
		if status == "interrupted" {
			return "Error: interrupted by user.", true
		}
		if status == "runaway" {
			return "(sub-agent stopped: repeated identical tool calls)", false
		}
	}
	return "(sub-agent reached iteration limit)", false
}

// ---------- run turn ----------

// RunTurn handles one user message: loop LLM → tools until the model stops calling tools.
//
// Returns the terminal status: "completed" | "interrupted" | "error" | "runaway" | "max_iters".
// A second RunTurn for the same root while one is active returns "rejected" (no queueing, no history mutation).
// compact=true: this round is a state snapshot — requested once without tools, the reply lands in NOTES.md.
func RunTurn(ctx context.Context, client ChatClient, session *Session, userInput string, out IO, compact bool) string {
	cfg := session.Cfg
	if out == nil {
		out = newStdIO(cfg.ShowReasoning)
	}
	logger := session.Logger
	if activeRunCount(session.Root) > 0 {
		out.Write(fmt.Sprintf("  [rejected: a run is already active for %s; only one run per project at a time]", session.Root), "warn")
		return "rejected"
	}
	activeRunInc(session.Root)
	run := NewRun(session)
	session.Run = run
	run.Emit("run_start", map[string]any{"input_preview": runeTrunc(userInput, 200), "compact": compact})
	out.SetRunning(true)
	logWarned := false
	terminal := "completed"

	appendMsg := func(msg Message, injected bool) {
		session.Messages = append(session.Messages, msg)
		if logger != nil && !logger.Message(msg, injected) && !logWarned {
			logWarned = true
			out.Write("  [log write failed: this turn's messages were not persisted and cannot be recovered after exit]", "warn")
		}
	}

	defer func() {
		out.SetRunning(false)
		for _, steer := range out.TakeSteers() {
			appendMsg(buildUserMessage(cfg, steer, session.Root), false)
		}
		run.Finish(terminal, nil)
		session.Run = nil
		activeRunDec(session.Root)
	}()

	toolRepeatCounts := map[string]int{}
	pressureWarned := false
	compacting := compact
	compactTries := 0

	appendMsg(buildUserMessage(cfg, userInput, session.Root), compact)
	for iter := 0; iter < cfg.MaxIters; iter++ {
		if compacting {
			compactTries++
			if compactTries > cfg.AutoCompactMaxIter {
				out.Write("  [compact retries exhausted; NOTES.md not written]", "warn")
				terminal = "error"
				return terminal
			}
		}

		// inject queued mid-run steering at iteration boundaries (not during compact teardown)
		if !compacting {
			for _, steer := range out.TakeSteers() {
				appendMsg(buildUserMessage(cfg, steer, session.Root), false)
				lines := strings.Split(steer, "\n")
				steerShown := steer
				if len(lines) > 8 {
					steerShown = strings.Join(lines[:6], "\n") + fmt.Sprintf("\n   … (%d lines)", len(lines))
				}
				out.Write(fmt.Sprintf("  ↑ [steer injected] %s", steerShown), "dim")
			}
		}

		preRequestLen := len(session.Messages)
		stepT0 := time.Now()
		res := streamStep(ctx, client, cfg, session.Messages, out, !compacting, session.Model, func(typ string, data map[string]any) {
			run.Emit(typ, data)
		})
		if res.Canceled {
			out.SettleDelta("stderr")
			out.Write("  [interrupted, control returned]", "warn")
			terminal = "interrupted"
			return terminal
		}
		if res.Usage == nil {
			// API error (already printed by streamStep): pseudo Error messages don't enter the session
			if compacting {
				out.SettleDelta("drop")
				appendMsg(Message{Role: "user", Content: TextContent("The previous request failed. " + compactRetryPrompt)}, true)
				continue
			}
			out.SettleDelta("stderr")
			terminal = "error"
			return terminal
		}
		appendMsg(res.Msg, false)
		promptTokens := res.Usage.Prompt
		completionTokens := res.Usage.Completion
		estimated := false
		if promptTokens <= 0 {
			// server doesn't return usage: use estimation for pressure judgment
			promptTokens = estimateTokens(session.Messages)
			estimated = true
		}
		session.Status.PromptTokens = promptTokens
		session.Status.CompletionTokens = completionTokens
		session.Status.CachedTokens = res.Usage.Cached
		session.Status.Messages = len(session.Messages)

		run.Emit("progress", map[string]any{
			"prompt": promptTokens, "completion": completionTokens,
			"cached": res.Usage.Cached, "ctx_budget": session.CtxBudget, "messages": len(session.Messages),
		})
		used := 0.0
		if session.CtxBudget > 0 {
			used = float64(promptTokens) / float64(session.CtxBudget)
		}
		uncached := promptTokens - res.Usage.Cached
		if uncached < 0 {
			uncached = 0
		}
		estNote := ""
		if estimated {
			estNote = " est"
		}
		out.Write(fmt.Sprintf("  [%s ctx: %d/%d = %.0f%%%s | in %d (cached %d + new %d) | out %d (reasoning %d + text %d)]",
			time.Now().Format("15:04:05"), promptTokens, session.CtxBudget, used*100, estNote,
			promptTokens, res.Usage.Cached, uncached,
			completionTokens, res.Usage.Reasoning, completionTokens-res.Usage.Reasoning), "dim")

		stepDur := math.Round(time.Since(stepT0).Seconds()*10) / 10
		stepUsage := usageEventData{
			Model: session.Model, Prompt: promptTokens, Completion: completionTokens,
			Cached: res.Usage.Cached, Reasoning: res.Usage.Reasoning, Estimated: estimated,
			Dur: stepDur, MsgIndex: len(session.Messages) - 1, CtxBudget: session.CtxBudget,
		}
		run.Steps++
		run.SumPrompt += promptTokens
		run.SumCompletion += completionTokens
		run.SumCached += res.Usage.Cached
		run.SumReasoning += res.Usage.Reasoning
		run.LastPrompt = promptTokens
		if estimated {
			run.EstimatedAny = true
		}
		run.Emit("usage", map[string]any{
			"model": session.Model, "prompt": promptTokens, "completion": completionTokens,
			"cached": res.Usage.Cached, "reasoning": res.Usage.Reasoning, "estimated": estimated,
			"dur": stepDur, "msg_index": len(session.Messages) - 1, "ctx_budget": session.CtxBudget,
		})
		if session.Logger != nil {
			session.Logger.Usage(stepUsage)
		}

		if compacting {
			out.SettleDelta("drop")
			content := res.Msg.Content.Text
			problem := snapshotFinishProblem(content, res.FinishReason)
			if problem == "" {
				result := RunTool(ctx, cfg, "write_file", map[string]any{"path": "NOTES.md", "content": content}, session.Root)
				if s, ok := result.(string); ok && strings.HasPrefix(s, "Wrote ") {
					out.Write("  [compact done; NOTES.md written, /new will auto-restore it]", "warn")
				} else {
					out.Write(fmt.Sprintf("  [compact failed to write NOTES.md: %v]", result), "warn")
				}
				return terminal
			}
			if res.FinishReason == "length" {
				out.Write(fmt.Sprintf("  [incomplete snapshot: %s; NOTES.md not overwritten]", problem), "warn")
				return terminal
			}
			out.Write(fmt.Sprintf("  [incomplete snapshot: %s; retrying]", problem), "warn")
			appendMsg(Message{Role: "user", Content: TextContent(compactRetryPrompt)}, true)
			continue
		}

		if res.FinishReason == "length" && len(res.Msg.ToolCalls) > 0 {
			for _, tc := range res.Msg.ToolCalls {
				appendMsg(Message{Role: "tool", ToolCallID: tc.ID, Content: TextContent("Error: model output truncated; tool call not executed.")}, false)
			}
			out.Write("  [model output truncated; tool call not executed; protocol repaired, control returned]", "warn")
			out.SettleDelta("stderr")
			terminal = "error"
			return terminal
		}

		if len(res.Msg.ToolCalls) == 0 {
			if !compacting && out.PendingSteers() > 0 {
				out.SettleDelta("stderr")
				continue
			}
			out.SettleDelta("stdout")
			return terminal
		}

		out.SettleDelta("stderr")
		status := runToolCalls(ctx, client, cfg, res.Msg.ToolCalls, toolRepeatCounts, func(m Message) {
			appendMsg(m, false)
		}, out, session)
		if status == "interrupted" {
			terminal = "interrupted"
			out.Write("  [interrupted; unfinished tool calls marked interrupted, control returned]", "warn")
			return terminal
		}
		if status == "runaway" {
			terminal = "runaway"
			out.Write(fmt.Sprintf("  [identical tool call (same arguments) repeated %d times; suspected runaway, control returned]", cfg.RepeatLimit), "warn")
			return terminal
		}

		// context pressure: project the next request — last prompt plus not-yet-counted new results
		var projected int
		if estimated {
			projected = estimateTokens(session.Messages)
		} else {
			projected = promptTokens + estimateTokens(session.Messages[preRequestLen:])
		}
		if session.CtxBudget > 0 && float64(projected)/float64(session.CtxBudget) >= cfg.PressureRatio() && !pressureWarned && !compacting {
			if cfg.AutoCompact {
				compacting = true
				appendMsg(Message{Role: "user", Content: TextContent(compactPrompt)}, true)
				out.Write("  [context pressure: auto-compact triggered, state will be written to NOTES.md]", "warn")
			} else {
				pressureWarned = true
				appendMsg(Message{Role: "user", Content: TextContent(contextPressureMsg)}, true)
				out.Write("  [context pressure warning injected]", "warn")
			}
		}
	}
	terminal = "max_iters"
	out.Write("  [max iterations reached, control returned]", "warn")
	return terminal
}
