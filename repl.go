package main

// repl.go: system-prompt assembly (skills / AGENTS.md / global memory), session restore,
// the interactive REPL, and the one-time session migration.

import (
	"archive/tar"
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/peterh/liner"
)

// REPL commands (starting with /)
var commands = []string{"/new", "/resume", "/paste", "/compact", "/skill", "/status", "/detect", "/help", "/exit", "/quit"}

var commandHelp = map[string]string{
	"/new":     "Start a new session",
	"/resume":  "Restore from a session log (/resume to list, /resume N, /resume <file>)",
	"/paste":   "Multi-line paste mode",
	"/compact": "Snapshot current state into NOTES.md, then stop",
	"/skill":   "List skills; /skill <name> loads one",
	"/status":  "Show current model/ctx/message count",
	"/detect":  "Re-detect llama-server model & context",
	"/help":    "Show command list",
	"/exit":    "Exit",
	"/quit":    "Exit",
}

// ---------- skills ----------

type skillEntry struct {
	path        string
	description string
	source      string
}

type scannedSkill struct {
	name        string
	path        string
	description string
}

var (
	skillFrontmatterRe = regexp.MustCompile(`(?s)^---\s*\n(.*?)\n---\s*\n`)
	skillNameRe        = regexp.MustCompile(`(?m)^name:\s*(.+)$`)
	skillDescRe        = regexp.MustCompile(`(?m)^description:\s*(.*)$`)
)

// scanSkillsDir scans one skills root directory, returning [{name,path,description}] (description capped at 240 chars).
// Only the Agent Skills format is recognized: <name>/SKILL.md with name/description frontmatter.
func scanSkillsDir(root string) []scannedSkill {
	out := []scannedSkill{}
	entries, err := os.ReadDir(root)
	if err != nil {
		return out
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	for _, dirname := range names {
		path := filepath.Join(root, dirname, "SKILL.md")
		st, err := os.Stat(path)
		if err != nil || st.IsDir() {
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		content := strings.TrimSpace(string(data))
		m := skillFrontmatterRe.FindStringSubmatchIndex(content)
		if m == nil {
			continue
		}
		frontmatter := content[m[2]:m[3]]
		name := ""
		if nm := skillNameRe.FindStringSubmatch(frontmatter); nm != nil {
			name = strings.TrimSpace(nm[1])
		}
		description := ""
		if dm := skillDescRe.FindStringSubmatchIndex(frontmatter); dm != nil {
			description = strings.TrimSpace(frontmatter[dm[2]:dm[3]])
			if description == "|" || description == ">" { // YAML multi-line block scalar
				lines := splitLines(frontmatter[dm[1]:])
				parts := []string{}
				for _, line := range lines {
					if strings.HasPrefix(line, " ") || strings.HasPrefix(line, "\t") {
						parts = append(parts, strings.TrimSpace(line))
					}
				}
				description = strings.Join(parts, " ")
			}
		}
		if name != "" && description != "" {
			out = append(out, scannedSkill{name: name, path: path, description: runeTrunc(description, 240)})
		}
	}
	return out
}

// skillCatalog scans built-in, user, and project skills; the prompt keeps only name/description.
// On a name collision the later root wins: built-in < user < project.
func (c *Config) skillCatalog(root string) string {
	base := root
	if base == "" {
		if wd, err := os.Getwd(); err == nil {
			base = wd
		}
	}
	exeDir := ""
	if exe, err := os.Executable(); err == nil {
		exeDir = filepath.Dir(exe)
	}
	roots := []struct{ source, dir string }{
		{"built-in", filepath.Join(exeDir, "skills")},
		{"user", expandUser("~/.agents/skills")},
		{"project", filepath.Join(base, ".tiny-agent", "skills")},
	}
	found := map[string]skillEntry{}
	order := []string{}
	for _, r := range roots {
		for _, sk := range scanSkillsDir(r.dir) {
			if _, exists := found[sk.name]; !exists {
				order = append(order, sk.name)
			}
			found[sk.name] = skillEntry{path: sk.path, description: sk.description, source: r.source}
		}
	}
	c.skills = found
	c.skillOrder = order
	if len(found) == 0 {
		return ""
	}
	lines := []string{"\n\nAvailable skills (load only when relevant with load_skill):"}
	for _, name := range order {
		e := found[name]
		lines = append(lines, fmt.Sprintf("- %s: %s [%s]", name, e.description, e.source))
	}
	return strings.Join(lines, "\n") + "\n"
}

// loadSkill reads a single skill already discovered in a directory; arbitrary path reads refused.
func (c *Config) loadSkill(name string) string {
	entry, ok := c.skills[name]
	if !ok {
		return fmt.Sprintf("Error: unknown skill %s. Use only a skill listed in the system prompt.", pyQuote(name))
	}
	data, err := os.ReadFile(entry.path)
	if err != nil {
		return fmt.Sprintf("Error: cannot load skill %s: %v", pyQuote(name), err)
	}
	content := strings.TrimSpace(string(data))
	return fmt.Sprintf("Loaded skill %s from %s (skill dir: %s):\n\n%s",
		pyQuote(name), entry.source, filepath.Dir(entry.path), content)
}

// ---------- AGENTS.md / global memory / system prompt ----------

// loadAgentsMd loads project-level AGENTS.md (root defaults to process cwd).
// Priority: <root>/.tiny-agent/AGENTS.md > <root>/AGENTS.md > ~/.tiny-agent/AGENTS.md
func (c *Config) loadAgentsMd(root string) string {
	base := root
	if base == "" {
		if wd, err := os.Getwd(); err == nil {
			base = wd
		}
	}
	candidates := []string{
		filepath.Join(base, ".tiny-agent", "AGENTS.md"),
		filepath.Join(base, "AGENTS.md"),
		filepath.Join(c.Home, "AGENTS.md"),
	}
	for _, p := range candidates {
		st, err := os.Stat(p)
		if err != nil || st.IsDir() {
			continue
		}
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		stripped := strings.TrimSpace(string(data))
		if stripped == "" || stripped == strings.TrimSpace(agentsStarter) {
			continue // empty files / starter templates don't count as conventions
		}
		return fmt.Sprintf("\n\nProject-specific instructions from %s:\n%s", p, stripped)
	}
	// create the starter template only when no AGENTS.md exists anywhere (never enters the prompt)
	if _, err := os.Stat(candidates[0]); os.IsNotExist(err) {
		_ = os.MkdirAll(filepath.Dir(candidates[0]), 0o755)
		_ = os.WriteFile(candidates[0], []byte(agentsStarter), 0o644)
	}
	return ""
}

// loadGlobalMemory appends the user-level memory file ~/.tiny-agent/MEMORY.md to the system prompt.
func (c *Config) loadGlobalMemory() string {
	if !c.MemoryEnabled {
		return ""
	}
	path := filepath.Join(c.Home, "MEMORY.md")
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	content := strings.TrimSpace(string(data))
	if content == "" {
		return ""
	}
	if runeLen(content) > memoryMaxChars {
		content = strings.TrimRightFunc(runeTrunc(content, memoryMaxChars), unicode.IsSpace) +
			fmt.Sprintf("\n… [MEMORY.md truncated at %d chars — consolidate it]", memoryMaxChars)
	}
	return fmt.Sprintf("\n\nMemory from %s (what you have learned about this user across projects):\n%s", path, content)
}

// SystemPrompt generates the system prompt from the current context budget and vision capability,
// appending the skill catalog, project AGENTS.md and global memory.
func (c *Config) SystemPrompt(root string) string {
	return makeSystemPrompt(c.CtxBudget, c.Multimodal, c.Model, c.MemoryEnabled) +
		c.skillCatalog(root) + c.loadAgentsMd(root) + c.loadGlobalMemory()
}

// ---------- history echo ----------

func echoMessages(msgs []Message, lastN int, out IO, injectedIndexes map[int]bool) {
	if lastN <= 0 {
		return
	}
	if injectedIndexes == nil {
		injectedIndexes = map[int]bool{}
	}
	type item struct {
		kind  string
		msg   Message
		names []string
	}
	var items []item
	var run []string
	flushRun := func() {
		if len(run) > 0 {
			items = append(items, item{kind: "noise", names: run})
			run = nil
		}
	}
	for index, m := range msgs {
		switch m.Role {
		case "system":
			flushRun()
			items = append(items, item{kind: "system", msg: m})
		case "user":
			text, _, _ := m.Content.parseParts()
			if injectedIndexes[index] || isInjectedText(text) {
				continue
			}
			if m.Content.display() == "" {
				continue
			}
			flushRun()
			items = append(items, item{kind: "user", msg: m})
		case "assistant":
			c := m.Content.Text
			if c != "" && strings.TrimSpace(c) != "" {
				flushRun()
				items = append(items, item{kind: "agent", msg: m})
			}
			for _, tc := range m.ToolCalls {
				run = append(run, tc.Function.Name)
			}
		}
		// role == "tool": folded into the run, ignored
	}
	flushRun()

	realPositions := []int{}
	for i, it := range items {
		if it.kind == "user" || it.kind == "agent" {
			realPositions = append(realPositions, i)
		}
	}
	hidden := len(realPositions) - lastN
	if hidden < 0 {
		hidden = 0
	}
	start := 0
	if hidden > 0 {
		start = realPositions[hidden]
		hiddenTools := 0
		for _, it := range items[:start] {
			if it.kind == "noise" {
				hiddenTools += len(it.names)
			}
		}
		note := fmt.Sprintf("%d earlier messages omitted", hidden)
		if hiddenTools > 0 {
			note += fmt.Sprintf(", %d tool calls", hiddenTools)
		}
		out.Write(fmt.Sprintf("  …[%s]…", note), "dim")
	}

	clip := func(s string, n int) string {
		s = strings.TrimSpace(s)
		if runeLen(s) <= n {
			return s
		}
		return runeTrunc(s, n) + "…"
	}
	fmtNames := func(names []string) string {
		counts := map[string]int{}
		var order []string
		for _, nm := range names {
			if counts[nm] == 0 {
				order = append(order, nm)
			}
			counts[nm]++
		}
		parts := []string{}
		for _, nm := range order {
			if counts[nm] == 1 {
				parts = append(parts, nm)
			} else {
				parts = append(parts, fmt.Sprintf("%s×%d", nm, counts[nm]))
			}
		}
		return strings.Join(parts, ", ")
	}

	for _, it := range items[start:] {
		switch it.kind {
		case "system":
			out.Write(fmt.Sprintf("  [system prompt: %d chars]", runeLen(it.msg.Content.Text)), "dim")
		case "noise":
			suffix := "s"
			if len(it.names) == 1 {
				suffix = ""
			}
			out.Write(fmt.Sprintf("  → %d tool call%s (%s)", len(it.names), suffix, fmtNames(it.names)), "tool")
		case "user":
			out.Write(fmt.Sprintf("  you> %s", clip(it.msg.Content.display(), 200)), "user")
		case "agent":
			out.Write(fmt.Sprintf("  agent> %s", clip(it.msg.Content.Text, 300)), "agent")
		}
	}
}

// ---------- restore session ----------

// restoreSession loads a session file, repairs missing receipts, restores usage stats and echoes recent messages.
func restoreSession(cfg *Config, target string, logger *SessionLogger, out IO, status *Status) ([]Message, error) {
	meta, restored, injected := logger.LoadDetailed(target)
	if len(restored) == 0 {
		return nil, fmt.Errorf("session file is empty or has an unrecognized format")
	}
	var repaired int
	restored, repaired = repairMissingReceipts(restored)
	if repaired > 0 {
		out.Write(fmt.Sprintf("  [note: %d tool call(s) were interrupted before their results were received;"+
			" marked as unknown; verify side effects before retrying]", repaired), "warn")
	}
	logger.Path = target
	root := ""
	if r, ok := meta["root"].(string); ok && r != "" {
		root = r
	}
	if root == "" {
		if wd, err := os.Getwd(); err == nil {
			root = wd
		}
	}
	logger.ProjectRoot = root
	status.PromptTokens = 0
	status.CachedTokens = 0
	status.Messages = len(restored)
	status.TotalRounds = 0
	status.TotalCalls = 0
	status.TotalPrompt = 0
	status.TotalCompletion = 0
	status.TotalCached = 0
	steps, runs := logger.LoadUsages(target)
	keys := make([]int, 0, len(runs))
	for k := range runs {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	for _, k := range keys {
		r := runs[k]
		adoptRunUsage(status, runUsageData{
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
		status.PromptTokens = last.Prompt
		status.CompletionTokens = last.Completion
		status.CachedTokens = last.Cached
	}
	out.Write(fmt.Sprintf("  [restored %d messages: %s; recent messages echoed below]", len(restored), filepath.Base(target)), "")
	echoMessages(restored, cfg.ResumePrintN, out, injected)
	if model, ok := meta["model"].(string); ok && model != "" && model != cfg.Model {
		out.Write(fmt.Sprintf("  [note: session was created with model=%s, current=%s; prefix cache may be invalidated]", model, cfg.Model), "warn")
	}
	return restored, nil
}

// ---------- `!cmd` direct shell ----------

// shellDirect runs a shell command directly for the user; output does not enter model context.
func shellDirect(ctx context.Context, cfg *Config, command string, out IO) {
	text, rc, status := RunShellCollect(ctx, command, cfg.ShellTimeout, "")
	if ctx.Err() != nil {
		out.Write("  [interrupted]", "warn")
		return
	}
	text = strings.TrimRightFunc(text, unicode.IsSpace)
	if text != "" {
		lines := strings.Split(text, "\n")
		for i := range lines {
			lines[i] = "  " + lines[i]
		}
		out.Write(strings.Join(lines, "\n"), "")
	}
	if status == "timeout" {
		out.Write(fmt.Sprintf("  [command timed out after %ss; process tree stopped]", secondsText(cfg.ShellTimeout)), "warn")
		return
	}
	if text == "" {
		out.Write("  (no output)", "")
	}
	if rc != 0 {
		out.Write(fmt.Sprintf("  [exit code: %d]", rc), "warn")
	}
}

// ---------- REPL ----------

// replInput abstracts the interactive input side (prompting + signal notifications).
type replInput interface {
	// Prompt writes the prompt and reads one line; ok=false means EOF or Ctrl+C at the prompt (exit).
	Prompt(prompt string) (line string, ok bool)
	// Signals delivers interrupt signals arriving while a turn runs.
	Signals() <-chan os.Signal
}

// termReplInput is the real terminal input: a liner prompt (line editing, history,
// tab completion) plus a SIGINT channel for interrupting a running turn.
type termReplInput struct {
	cfg    *Config
	l      *liner.State
	hist   *os.File
	reader *bufio.Reader // fallback for non-terminal stdin
	sigCh  chan os.Signal
	out    io.Writer
}

func newTermReplInput(cfg *Config) *termReplInput {
	t := &termReplInput{cfg: cfg, sigCh: make(chan os.Signal, 1), out: os.Stdout}
	signal.Notify(t.sigCh, os.Interrupt)
	if liner.TerminalSupported() {
		l := liner.NewLiner()
		l.SetCtrlCAborts(true)
		l.SetCompleter(func(text string) []string { return replCompleter(cfg, text) })
		// history lives next to the project (same location the Python version used)
		histPath := filepath.Join(".tiny-agent", "history")
		_ = os.MkdirAll(filepath.Dir(histPath), 0o755)
		if f, err := os.OpenFile(histPath, os.O_RDWR|os.O_CREATE, 0o644); err == nil {
			_, _ = l.ReadHistory(f)
			t.hist = f
		}
		t.l = l
	} else {
		t.reader = bufio.NewReader(os.Stdin)
	}
	return t
}

// replCompleter returns full-line replacement candidates for the text typed so far.
func replCompleter(cfg *Config, text string) []string {
	text = strings.TrimLeft(text, " \t")
	switch {
	case strings.HasPrefix(text, "/skill "):
		typed := strings.TrimPrefix(text, "/skill ")
		cfg.skillCatalog("") // refresh newly added user skills
		out := []string{}
		for _, name := range cfg.skillOrder {
			if strings.HasPrefix(name, typed) {
				out = append(out, "/skill "+name)
			}
		}
		return out
	case strings.HasPrefix(text, "/resume "):
		typed := strings.TrimPrefix(text, "/resume ")
		out := []string{}
		files := (&SessionLogger{}).ListSessions(cfg.Home)
		for i, p := range files {
			_ = p
			if i >= 10 {
				break
			}
			num := fmt.Sprintf("%d", i+1)
			if strings.HasPrefix(num, typed) {
				out = append(out, "/resume "+num)
			}
		}
		return out
	case strings.HasPrefix(text, "/"):
		out := []string{}
		for _, cmd := range commands {
			if strings.HasPrefix(cmd, text) {
				out = append(out, cmd)
			}
		}
		return out
	}
	return nil
}

func (t *termReplInput) Prompt(prompt string) (string, bool) {
	if t.l == nil {
		// non-terminal fallback: plain cooked-mode line reading
		fmt.Fprint(t.out, prompt)
		line, err := t.reader.ReadString('\n')
		if err != nil && line == "" {
			return "", false
		}
		return strings.TrimRight(line, "\r\n"), true
	}
	line, err := t.l.Prompt(prompt)
	if err != nil {
		// ErrPromptAborted (Ctrl+C) and io.EOF (Ctrl+D) at the prompt both mean exit
		return "", false
	}
	line = strings.TrimRight(line, "\r\n")
	if prompt == "you> " && strings.TrimSpace(line) != "" {
		t.l.AppendHistory(line)
		if t.hist != nil {
			if _, err := t.hist.Seek(0, io.SeekStart); err == nil {
				_ = t.hist.Truncate(0)
				_, _ = t.l.WriteHistory(t.hist)
			}
		}
	}
	return line, true
}

func (t *termReplInput) Signals() <-chan os.Signal { return t.sigCh }

// Close restores the terminal and closes the history file.
func (t *termReplInput) Close() {
	if t.l != nil {
		t.l.Close()
		t.l = nil
	}
	if t.hist != nil {
		_ = t.hist.Close()
		t.hist = nil
	}
}

// runTurnInterruptible runs one turn in a goroutine; a signal cancels its context.
func runTurnInterruptible(client ChatClient, session *Session, input string, out IO, in replInput, compact bool) string {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan string, 1)
	go func() { done <- RunTurn(ctx, client, session, input, out, compact) }()
	var sig <-chan os.Signal
	if in != nil {
		sig = in.Signals()
	}
	select {
	case status := <-done:
		return status
	case <-sig:
		cancel()
		return <-done
	}
}

func shellDirectInterruptible(cfg *Config, cmd string, out IO, in replInput) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		shellDirect(ctx, cfg, cmd, out)
	}()
	var sig <-chan os.Signal
	if in != nil {
		sig = in.Signals()
	}
	select {
	case <-done:
	case <-sig:
		cancel()
		<-done
	}
}

func readPasteLines(in replInput, out IO) string {
	out.Write("  [paste mode, empty line to submit]", "")
	lines := []string{}
	for {
		line, ok := in.Prompt("... ")
		if !ok {
			break
		}
		if line == "" {
			break
		}
		lines = append(lines, line)
	}
	return strings.Join(lines, "\n")
}

func lineCount(path string) int {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	return len(strings.Split(string(data), "\n"))
}

// replLoop is the REPL main loop: read input → dispatch command / run a turn.
func replLoop(client ChatClient, session *Session, out IO, in replInput, sysPrompt string) {
	cfg := session.Cfg
	for {
		line, ok := in.Prompt("you> ")
		if !ok {
			out.Write("", "")
			return
		}
		userInput := strings.TrimSpace(line)
		if userInput == "" {
			continue
		}
		if strings.HasPrefix(userInput, "!") {
			cmd := strings.TrimSpace(userInput[1:])
			if cmd != "" {
				shellDirectInterruptible(cfg, cmd, out, in)
			}
			continue
		}
		if userInput == "/exit" || userInput == "/quit" {
			return
		}
		if userInput == "/help" {
			out.Write("Commands:", "")
			for _, cmd := range commands {
				out.Write(fmt.Sprintf("  %-10s %s", cmd, commandHelp[cmd]), "")
			}
			out.Write(fmt.Sprintf("  %-10s run a shell command directly (output does not enter the model context)", "!cmd"), "")
			continue
		}
		if userInput == "/skill" || strings.HasPrefix(userInput, "/skill ") {
			cfg.skillCatalog("") // refresh newly added user skills without changing the current system prompt
			name := strings.TrimSpace(strings.TrimPrefix(userInput, "/skill"))
			if name == "" {
				if len(cfg.skills) == 0 {
					out.Write("  [no skills found]", "")
				} else {
					out.Write("  Available skills (use /skill <name> to load):", "")
					for _, skillName := range cfg.skillOrder {
						e := cfg.skills[skillName]
						out.Write(fmt.Sprintf("  %-24s %s [%s]", skillName, e.description, e.source), "")
					}
				}
				continue
			}
			loaded := cfg.loadSkill(name)
			if strings.HasPrefix(loaded, "Error:") {
				out.Write(fmt.Sprintf("  [%s]", loaded), "")
				continue
			}
			msg := Message{Role: "user", Content: TextContent("User explicitly activated a skill.\n\n" + loaded)}
			session.Messages = append(session.Messages, msg)
			if session.Logger != nil {
				session.Logger.Message(msg, true)
			}
			session.Status.Messages = len(session.Messages)
			out.Write(fmt.Sprintf("  [skill loaded: %s]", name), "")
			continue
		}
		if userInput == "/status" {
			out.Write(fmt.Sprintf("  base=%s  model=%s  ctx=%d  pressure=%.0f%%  messages=%d",
				cfg.BaseURL, cfg.Model, cfg.CtxBudget, cfg.PressureRatio()*100, len(session.Messages)), "")
			continue
		}
		if userInput == "/detect" {
			out.Write("  [detect: re-detecting llama-server model & context]", "")
			dctx, dmodel := detectServerProps(cfg.BaseURL, 3*time.Second)
			if dctx == nil && (dmodel == nil || *dmodel == "") {
				out.Write("  [detect failed, keeping current settings]", "")
			} else {
				if dctx != nil {
					cfg.CtxBudget = *dctx
					cfg.SetCtxBudget(cfg.CtxBudget)
				}
				if dmodel != nil && *dmodel != "" {
					cfg.Model = *dmodel
				}
				out.Write(fmt.Sprintf("  detect OK: model=%s  ctx=%d  pressure=%.0f%%", cfg.Model, cfg.CtxBudget, cfg.PressureRatio()*100), "")
				if len(session.Messages) > 2 {
					out.Write("  [note: current session still active; /new is recommended to fit the new context]", "")
				}
			}
			continue
		}
		if userInput == "/resume" || strings.HasPrefix(userInput, "/resume ") {
			arg := strings.TrimSpace(strings.TrimPrefix(userInput, "/resume"))
			files := session.Logger.ListSessions(cfg.Home)
			if arg == "" {
				if len(files) == 0 {
					out.Write("  [no sessions to restore]", "")
					continue
				}
				out.Write("  Recent sessions (newest first; enter /resume <N>):", "")
				for i, p := range files {
					if i >= 10 {
						break
					}
					info, err := os.Stat(p)
					if err != nil {
						continue
					}
					n := lineCount(p) - 1
					topic := session.Logger.Preview(p, 70)
					out.Write(fmt.Sprintf("   %2d. %s %4d msgs %4dK | %s",
						i+1, info.ModTime().Format("01-02 15:04"), n, info.Size()/1024, topic), "")
				}
				continue
			}
			target := ""
			if n, err := strconvAtoi(arg); err == nil && n >= 1 && n <= 10 {
				if n <= len(files) {
					target = files[n-1]
				}
			} else if st, err := os.Stat(arg); err == nil && !st.IsDir() {
				target = arg
			} else {
				cands := []string{}
				for _, p := range files {
					if strings.Contains(filepath.Base(p), arg) {
						cands = append(cands, p)
					}
				}
				if len(cands) == 1 {
					target = cands[0]
				} else if len(cands) > 1 {
					out.Write("  [multiple sessions matched; use the full filename or a number]", "")
					continue
				}
			}
			if target == "" {
				out.Write("  [no matching session found]", "")
				continue
			}
			restored, err := restoreSession(cfg, target, session.Logger, out, session.Status)
			if err != nil {
				out.Write(fmt.Sprintf("  [failed to read: %v]", err), "")
				continue
			}
			session.Messages = restored
			session.Root = session.Logger.ProjectRoot
			continue
		}
		if userInput == "/new" {
			wd, _ := os.Getwd()
			newPrompt := cfg.SystemPrompt(wd)
			session.Messages = []Message{{Role: "system", Content: TextContent(newPrompt)}}
			session.Logger.Start(cfg, newPrompt, wd)
			session.Status.PromptTokens = 0
			session.Status.CachedTokens = 0
			session.Status.Messages = len(session.Messages)
			notesPath := "NOTES.md"
			notesLoaded := false
			if st, err := os.Stat(notesPath); err == nil && !st.IsDir() && st.Size() > 0 {
				notes := ""
				if data, err := os.ReadFile(notesPath); err == nil {
					notes = strings.TrimSpace(string(data))
				}
				if notes != "" {
					notes = trimNotesForResume(notes, resumeMaxChars)
					msg := Message{Role: "user", Content: TextContent("We are resuming in a fresh session. The previous state is summarized below. " +
						"Continue from where we left off and execute the next concrete step.\n\n--- " + notesPath + " ---\n" + notes)}
					session.Messages = append(session.Messages, msg)
					session.Logger.Message(msg, true)
					session.Status.Messages = len(session.Messages)
					notesLoaded = true
					out.Write(fmt.Sprintf("  [auto-restored from %s (%d chars)]", notesPath, runeLen(notes)), "")
				}
			}
			if notesLoaded {
				out.Write("Session reset: the model no longer sees previous messages; summary restored from NOTES.md.", "")
			} else {
				out.Write("Session reset: the model no longer sees previous messages; no recoverable NOTES.md found.", "")
			}
			continue
		}
		if userInput == "/paste" {
			userInput = strings.TrimSpace(readPasteLines(in, out))
			if userInput == "" {
				continue
			}
		}
		if userInput == "/compact" {
			out.Write("  [compact: asking the model to snapshot current state into NOTES.md]", "")
			status := runTurnInterruptible(client, session, compactPrompt, out, in, true)
			if status == "interrupted" {
				out.Write("  [compact interrupted; session kept]", "warn")
			}
			continue
		}
		status := runTurnInterruptible(client, session, userInput, out, in, false)
		if status == "interrupted" {
			out.Write("  [current turn interrupted; session kept]", "warn")
		}
	}
}

func strconvAtoi(s string) (int, error) {
	n := 0
	if s == "" {
		return 0, fmt.Errorf("empty")
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return 0, fmt.Errorf("not a number")
		}
		n = n*10 + int(r-'0')
	}
	return n, nil
}

// ---------- one-time session migration ----------

func createTarGz(backup, srcDir, arcBase string) error {
	f, err := os.Create(backup)
	if err != nil {
		return err
	}
	defer f.Close()
	gz := gzip.NewWriter(f)
	defer gz.Close()
	tw := tar.NewWriter(gz)
	defer tw.Close()
	return filepath.WalkDir(srcDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return nil
		}
		rel, _ := filepath.Rel(srcDir, path)
		name := arcBase
		if rel != "." {
			name = arcBase + "/" + filepath.ToSlash(rel)
		}
		info, ierr := d.Info()
		if ierr != nil {
			return nil
		}
		hdr, herr := tar.FileInfoHeader(info, "")
		if herr != nil {
			return nil
		}
		hdr.Name = name
		if terr := tw.WriteHeader(hdr); terr != nil {
			return terr
		}
		if d.IsDir() {
			return nil
		}
		data, rerr := os.ReadFile(path)
		if rerr != nil {
			return nil
		}
		_, _ = tw.Write(data)
		return nil
	})
}

// migrateSessions moves <sourceRoot>/.tiny-agent/sessions/ into the global ~/.tiny-agent/sessions/.
// tar backup before moving; meta gets root=sourceRoot backfilled; same-name files skipped.
func migrateSessions(cfg *Config, sourceRoot string) {
	srcDir := filepath.Join(sourceRoot, ".tiny-agent", "sessions")
	if st, err := os.Stat(srcDir); err != nil || !st.IsDir() {
		fmt.Printf("nothing to migrate: %s does not exist\n", srcDir)
		return
	}
	_ = os.MkdirAll(cfg.Home, 0o755)
	dstDir := filepath.Join(cfg.Home, "sessions")
	_ = os.MkdirAll(dstDir, 0o755)
	backup := filepath.Join(sourceRoot, ".tiny-agent", "sessions-backup-"+time.Now().Format("20060102-150405")+".tar.gz")
	_ = createTarGz(backup, srcDir, "sessions")
	moved, skipped := 0, 0
	entries, _ := os.ReadDir(srcDir)
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".jsonl") {
			continue
		}
		src := filepath.Join(srcDir, name)
		dst := filepath.Join(dstDir, name)
		if _, err := os.Stat(dst); err == nil {
			skipped++
			continue
		}
		data, err := os.ReadFile(src)
		if err != nil {
			continue
		}
		lines := strings.Split(string(data), "\n")
		if len(lines) > 0 && strings.TrimSpace(lines[0]) != "" {
			var meta map[string]any
			if json.Unmarshal([]byte(lines[0]), &meta) == nil && meta["type"] == "meta" {
				if _, has := meta["root"]; !has {
					meta["root"] = sourceRoot
					if b, err := marshalNoEscape(meta); err == nil {
						lines[0] = string(b)
					}
				}
			}
		}
		if err := os.WriteFile(dst, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
			continue
		}
		_ = os.Remove(src)
		moved++
	}
	_ = os.Remove(srcDir)
	fmt.Printf("migrated %d session(s) to %s (skipped %d existing); backup: %s\n", moved, dstDir, skipped, backup)
}
