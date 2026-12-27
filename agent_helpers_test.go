package main

// agent_helpers_test.go: port of tests/test_agent_helpers.py — parallel classification, bash blocklist,
// pressure thresholds, skill scanning, SessionLogger, AGENTS.md, global memory.

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// ---------- bash write-operation blocklist ----------

func TestBashMayWrite(t *testing.T) {
	cases := []struct {
		command  string
		mayWrite bool
	}{
		{"ls -la", false},
		{"git status && git log --oneline -5", false},
		{"pytest tests -q 2>/dev/null | tail", false},
		{"grep -rn foo . | head", false},
		{"cat a.txt 2>&1 | wc -l", false},
		{"cat out.txt > copy.txt", true},
		{"echo hi >> log.txt", true},
		{"rm -rf tmp/", true},
		{"sed -i s/a/b/ f.txt", true},
		{"sed -n '1,5p' f.txt", false},
		{"git add .", true},
		{"git diff HEAD~1", false},
		{"pip install x", true},
		{"docker ps", true},
		{"mkdir -p out", true},
		{"python3 -c 'print(1+1)'", false},
	}
	for _, c := range cases {
		if got := bashMayWrite(c.command); got != c.mayWrite {
			t.Errorf("bashMayWrite(%q) = %v, want %v", c.command, got, c.mayWrite)
		}
	}
}

// ---------- parallel-safety classification ----------

func TestToolCallParallelSafe(t *testing.T) {
	cases := []struct {
		name string
		args map[string]any
		want bool
	}{
		{"bash", map[string]any{"command": "ls", "read_only": true}, true},
		{"bash", map[string]any{"command": "rm x", "read_only": true}, false},
		{"bash", map[string]any{"command": "ls"}, false},
		{"read_file", map[string]any{"path": "a"}, true},
		{"view_image", map[string]any{"image_path": "a.png"}, true},
		{"web_search", map[string]any{"query": "q"}, true},
		{"web_fetch", map[string]any{"url": "https://x"}, true},
		{"write_file", map[string]any{"path": "a", "content": "x"}, false},
		{"edit_file", map[string]any{"path": "a", "old_string": "x", "new_string": "y"}, false},
		{"spawn_subagent", map[string]any{"task": "t"}, false},
		{"load_skill", map[string]any{"name": "s"}, false},
	}
	for _, c := range cases {
		if got := toolCallParallelSafe(c.name, c.args); got != c.want {
			t.Errorf("toolCallParallelSafe(%s, %v) = %v, want %v", c.name, c.args, got, c.want)
		}
	}
}

// ---------- runToolCalls batching ----------

func tcOf(callID, name, arguments string) ToolCall {
	return ToolCall{ID: callID, Type: "function", Function: ToolCallFunction{Name: name, Arguments: arguments}}
}

func toolArgs(fields map[string]any) string {
	b, _ := json.Marshal(fields)
	return string(b)
}

func TestRunToolCallsParallelOrderAndSpeed(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "aaa")
	mustWrite(t, "b.txt", "bbb")
	tcs := []ToolCall{
		tcOf("c0", "read_file", `{"path": "a.txt"}`),
		tcOf("c1", "read_file", `{"path": "b.txt"}`),
		tcOf("c2", "bash", `{"command": "sleep 0.5; echo z", "read_only": true}`),
	}
	var results []Message
	t0 := time.Now()
	status := runToolCalls(context.Background(), nil, testConfig(), tcs, map[string]int{}, func(m Message) { results = append(results, m) }, nil, nil)
	dt := time.Since(t0)
	if status != "ok" {
		t.Fatalf("status = %s", status)
	}
	if len(results) != 3 || results[0].ToolCallID != "c0" || results[1].ToolCallID != "c1" || results[2].ToolCallID != "c2" {
		t.Fatalf("order: %v", results)
	}
	if !strings.Contains(contentOfAny(results[0]), "aaa") || !strings.Contains(contentOfAny(results[1]), "bbb") {
		t.Fatalf("contents: %v", results)
	}
	if strings.TrimSpace(contentOfAny(results[2])) != "z" {
		t.Fatalf("bash result: %q", contentOfAny(results[2]))
	}
	if dt > 1500*time.Millisecond {
		t.Fatalf("parallel batch too slow: %v", dt)
	}
}

func TestRunToolCallsBadJSONFallsBackSerial(t *testing.T) {
	t.Chdir(t.TempDir())
	tcs := []ToolCall{
		{ID: "bad", Type: "function", Function: ToolCallFunction{Name: "read_file", Arguments: "{oops"}},
		tcOf("ok", "read_file", `{"path": "x.txt"}`),
	}
	var results []Message
	runToolCalls(context.Background(), nil, testConfig(), tcs, map[string]int{}, func(m Message) { results = append(results, m) }, nil, nil)
	if !strings.Contains(contentOfAny(results[0]), "not valid JSON") {
		t.Fatalf("bad json result: %q", contentOfAny(results[0]))
	}
	if !strings.HasPrefix(contentOfAny(results[1]), "Error:") {
		t.Fatalf("serial path: %q", contentOfAny(results[1]))
	}
}

func TestRunToolCallsMixedBatchSerial(t *testing.T) {
	t.Chdir(t.TempDir())
	tcs := []ToolCall{
		tcOf("r", "read_file", `{"path": "x.txt"}`),
		tcOf("w", "write_file", `{"path": "x.txt", "content": "v"}`),
	}
	var results []Message
	runToolCalls(context.Background(), nil, testConfig(), tcs, map[string]int{}, func(m Message) { results = append(results, m) }, nil, nil)
	if !strings.HasPrefix(contentOfAny(results[1]), "Wrote") {
		t.Fatalf("write result: %q", contentOfAny(results[1]))
	}
	if got := mustRead(t, "x.txt"); got != "v" {
		t.Fatalf("content: %q", got)
	}
}

func TestRunToolCallsRunaway(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.RepeatLimit = 2
	tcs := []ToolCall{
		tcOf("a", "bash", `{"command": "ls"}`),
		tcOf("b", "bash", `{"command": "ls"}`),
	}
	if status := runToolCalls(context.Background(), nil, cfg, tcs, map[string]int{}, func(m Message) {}, nil, nil); status != "runaway" {
		t.Fatalf("status = %s", status)
	}
}

func TestRunToolCallsInterruptKeepsProtocol(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "aaa")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	n := 0
	sess := NewSession(testConfig(), "")
	sess.dispatch = func(c context.Context, client ChatClient, name string, args map[string]any, out IO, session *Session) any {
		n++
		if n == 2 {
			cancel()
		}
		return fmt.Sprintf("result-%d", n)
	}
	tcs := []ToolCall{
		tcOf("c0", "read_file", `{"path": "a.txt"}`),
		tcOf("c1", "read_file", `{"path": "b.txt"}`),
		tcOf("c2", "write_file", `{"path": "c.txt", "content": "x"}`),
	}
	var results []Message
	status := runToolCalls(ctx, nil, sess.Cfg, tcs, map[string]int{}, func(m Message) { results = append(results, m) }, nil, sess)
	if status != "interrupted" {
		t.Fatalf("status = %s", status)
	}
	if len(results) != 3 || results[0].ToolCallID != "c0" || results[1].ToolCallID != "c1" || results[2].ToolCallID != "c2" {
		t.Fatalf("ids: %v", results)
	}
	if contentOfAny(results[0]) != "result-1" {
		t.Fatalf("first result: %q", contentOfAny(results[0]))
	}
	if !strings.Contains(contentOfAny(results[1]), "interrupted") || !strings.Contains(contentOfAny(results[2]), "interrupted") {
		t.Fatalf("interrupted receipts: %q | %q", contentOfAny(results[1]), contentOfAny(results[2]))
	}
}

func TestRunToolCallsInterruptDuringParse(t *testing.T) {
	t.Chdir(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sess := NewSession(testConfig(), "")
	sess.dispatch = func(c context.Context, client ChatClient, name string, args map[string]any, out IO, session *Session) any {
		cancel()
		return "r"
	}
	tcs := []ToolCall{
		tcOf("c0", "read_file", `{"path": "a"}`),
		tcOf("c1", "read_file", `{"path": "b"}`),
	}
	var results []Message
	status := runToolCalls(ctx, nil, sess.Cfg, tcs, map[string]int{}, func(m Message) { results = append(results, m) }, nil, sess)
	if status != "interrupted" {
		t.Fatalf("status = %s", status)
	}
	if len(results) != 2 || results[0].ToolCallID != "c0" || results[1].ToolCallID != "c1" {
		t.Fatalf("ids: %v", results)
	}
}

// ---------- pressure thresholds / extra_body ----------

func TestAdaptivePressureRatio(t *testing.T) {
	if math.Abs(adaptivePressureRatio(8192)-0.5) > 1e-9 {
		t.Fatalf("8192: %v", adaptivePressureRatio(8192))
	}
	if math.Abs(adaptivePressureRatio(49152)-0.8) > 0.01 {
		t.Fatalf("49152: %v", adaptivePressureRatio(49152))
	}
	if math.Abs(adaptivePressureRatio(1000000)-0.8) > 1e-9 {
		t.Fatalf("1000000: %v", adaptivePressureRatio(1000000))
	}
	if adaptivePressureRatio(0) != 0.8 {
		t.Fatalf("0: %v", adaptivePressureRatio(0))
	}
}

func TestParseExtraBody(t *testing.T) {
	m, err := parseExtraBody(`{"a": 1}`)
	if err != nil || m["a"].(json.Number).String() != "1" {
		t.Fatalf("valid body: %v %v", m, err)
	}
	if m, err := parseExtraBody(""); err != nil || len(m) != 0 {
		t.Fatalf("empty body: %v %v", m, err)
	}
	if _, err := parseExtraBody("{bad"); err == nil {
		t.Fatalf("bad json must error")
	}
	if _, err := parseExtraBody("[1,2]"); err == nil {
		t.Fatalf("non-object must error")
	}
}

// ---------- skills ----------

func mkSkill(t *testing.T, root, name, desc, extraFrontmatter string) {
	t.Helper()
	d := filepath.Join(root, name)
	if err := os.MkdirAll(d, 0o755); err != nil {
		t.Fatal(err)
	}
	content := fmt.Sprintf("---\nname: %s\ndescription: %s\n%s---\n\n# body\n", name, desc, extraFrontmatter)
	if err := os.WriteFile(filepath.Join(d, "SKILL.md"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func skillByManed(skills []scannedSkill, name string) (scannedSkill, bool) {
	for _, s := range skills {
		if s.name == name {
			return s, true
		}
	}
	return scannedSkill{}, false
}

func TestScanSkillsDir(t *testing.T) {
	root := filepath.Join(t.TempDir(), "skills")
	mkSkill(t, root, "a-skill", "does A", "")
	mkSkill(t, root, "b-skill", "|\n  multi-line\n  description text", "")
	if err := os.MkdirAll(filepath.Join(root, "no-frontmatter"), 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(root, "no-frontmatter", "SKILL.md"), "# no frontmatter\n")
	if err := os.MkdirAll(filepath.Join(root, "empty-dir"), 0o755); err != nil {
		t.Fatal(err)
	}
	found := scanSkillsDir(root)
	a, ok := skillByManed(found, "a-skill")
	if !ok || a.description != "does A" {
		t.Fatalf("a-skill: %+v", found)
	}
	b, ok := skillByManed(found, "b-skill")
	if !ok || !strings.Contains(b.description, "multi-line") {
		t.Fatalf("b-skill: %+v", b)
	}
	if _, ok := skillByManed(found, "no-frontmatter"); ok {
		t.Fatalf("no-frontmatter should be skipped")
	}
	if len(scanSkillsDir(filepath.Join(t.TempDir(), "missing"))) != 0 {
		t.Fatalf("missing dir should yield empty")
	}
}

func TestScanSkillsDirDescriptionTruncated(t *testing.T) {
	root := filepath.Join(t.TempDir(), "skills")
	mkSkill(t, root, "long", strings.Repeat("x", 500), "")
	sk, ok := skillByManed(scanSkillsDir(root), "long")
	if !ok {
		t.Fatalf("long skill missing")
	}
	if runeLen(sk.description) != 240 {
		t.Fatalf("description length: %d", runeLen(sk.description))
	}
}

func TestLoadSkill(t *testing.T) {
	tmp := t.TempDir()
	root := filepath.Join(tmp, "skills")
	mkSkill(t, root, "audit", "audit desc", "")
	cfg := testConfig()
	cfg.skills = map[string]skillEntry{}
	for _, sk := range scanSkillsDir(root) {
		cfg.skills[sk.name] = skillEntry{path: sk.path, description: sk.description, source: "test"}
	}
	if out := cfg.loadSkill("nope"); !strings.Contains(out, "Error: unknown skill") {
		t.Fatalf("unknown: %q", out)
	}
	out := cfg.loadSkill("audit")
	if !strings.Contains(out, "Loaded skill 'audit'") || !strings.Contains(out, "# body") {
		t.Fatalf("load: %q", out)
	}
	if !strings.Contains(out, fmt.Sprintf("skill dir: %s", filepath.Join(root, "audit"))) {
		t.Fatalf("skill dir line: %q", out)
	}
}

func TestSkillCatalogProjectRoot(t *testing.T) {
	tmp := t.TempDir()
	project := filepath.Join(tmp, "proj")
	mkSkill(t, filepath.Join(project, ".tiny-agent", "skills"), "proj-skill", "project scoped skill", "")
	cfg := testConfig()
	text := cfg.skillCatalog(project)
	if !strings.Contains(text, "proj-skill") || !strings.Contains(text, "[project]") {
		t.Fatalf("catalog: %q", text)
	}
	if cfg.skills["proj-skill"].source != "project" {
		t.Fatalf("source: %q", cfg.skills["proj-skill"].source)
	}
	if out := cfg.loadSkill("proj-skill"); !strings.Contains(out, "Loaded skill 'proj-skill' from project") {
		t.Fatalf("load: %q", out)
	}
}

func TestSkillCatalogDefaultsToCwd(t *testing.T) {
	t.Chdir(t.TempDir())
	mkSkill(t, filepath.Join(".tiny-agent", "skills"), "cwd-skill", "cwd scoped skill", "")
	cfg := testConfig()
	if text := cfg.skillCatalog(""); !strings.Contains(text, "cwd-skill") {
		t.Fatalf("catalog: %q", text)
	}
}

// ---------- SessionLogger ----------

func TestSessionLoggerRoundtrip(t *testing.T) {
	dir := t.TempDir()
	cfg := testConfig()
	log := &SessionLogger{Dir: dir, Enabled: true}
	log.Start(cfg, "sys prompt", "")
	log.Message(Message{Role: "user", Content: TextContent("真实问题")}, false)
	assistant := Message{
		Role: "assistant", Content: TextContent("回答"), Reasoning: "思考",
		ReasoningDetails: []any{map[string]any{"type": "reasoning.text", "text": "思考", "signature": "sig"}},
	}
	log.Message(assistant, false)
	meta, msgs := log.Load(log.Path)
	if meta["model"] != cfg.Model {
		t.Fatalf("meta model: %v", meta["model"])
	}
	if !equalStrings(rolesOf(msgs), []string{"system", "user", "assistant"}) {
		t.Fatalf("roles: %v", rolesOf(msgs))
	}
	if jsonString(msgs[len(msgs)-1]) != jsonString(assistant) {
		t.Fatalf("assistant roundtrip: %s", jsonString(msgs[len(msgs)-1]))
	}
	if got := log.Preview(log.Path, 70); got != "真实问题" {
		t.Fatalf("preview: %q", got)
	}
}

func TestSessionLoggerMultimodalPreviewAndLoad(t *testing.T) {
	t.Chdir(t.TempDir())
	dir, _ := os.Getwd()
	cfg := testConfig()
	log := &SessionLogger{Dir: dir, Enabled: true}
	log.Start(cfg, "sys prompt", "")
	imageOnly := PartsContent(ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/png;base64,AA"}})
	mixed := PartsContent(
		ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/png;base64,BB"}},
		ContentPart{Type: "text", Text: "看图核对"},
	)
	log.Message(Message{Role: "user", Content: imageOnly}, false)
	_, msgs := log.Load(log.Path)
	if jsonString(msgs[len(msgs)-1].Content) != jsonString(imageOnly) {
		t.Fatalf("content roundtrip")
	}
	if got := log.Preview(log.Path, 70); got != "images × 1" {
		t.Fatalf("preview: %q", got)
	}
	if got := log.ListSessions(dir); len(got) != 1 || got[0] != log.Path {
		t.Fatalf("list: %v", got)
	}

	log2 := &SessionLogger{Dir: filepath.Join(dir, "other"), Enabled: true}
	log2.Start(cfg, "sys prompt", "")
	log2.Message(Message{Role: "user", Content: mixed}, false)
	if got := log2.Preview(log2.Path, 70); got != "看图核对 [images × 1]" {
		t.Fatalf("preview2: %q", got)
	}
}

func TestMultimodalSessionSurvivesEmptyCleanup(t *testing.T) {
	dir := t.TempDir()
	cfg := testConfig()
	log := &SessionLogger{Dir: dir, Enabled: true}
	log.Start(cfg, "sys", "")
	log.Message(Message{Role: "user", Content: PartsContent(
		ContentPart{Type: "text"},
		ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/png;base64,AA"}},
	)}, false)
	old := time.Now().Add(-8 * 24 * time.Hour)
	_ = os.Chtimes(log.Path, old, old)
	removed, _ := log.Cleanup(dir, 30, 7, "")
	if removed != 0 {
		t.Fatalf("removed = %d", removed)
	}
	if _, err := os.Stat(log.Path); err != nil {
		t.Fatalf("session should survive")
	}
}

func TestCorruptSessionIsUnknownNotEmptyCleanup(t *testing.T) {
	dir := t.TempDir()
	sessDir := filepath.Join(dir, "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	bad := filepath.Join(sessDir, "session-bad.jsonl")
	mustWrite(t, bad, "{\"type\":\"meta\",\"ts\":1}\n{not-json\n")
	old := time.Now().Add(-8 * 24 * time.Hour)
	_ = os.Chtimes(bad, old, old)
	log := &SessionLogger{Dir: dir, Enabled: true}
	removed, _ := log.Cleanup(dir, 30, 7, "")
	if removed != 0 {
		t.Fatalf("removed = %d", removed)
	}
	if _, err := os.Stat(bad); err != nil {
		t.Fatalf("corrupt session should be kept")
	}
	if got := log.ListSessions(dir); len(got) != 1 || got[0] != bad {
		t.Fatalf("list: %v", got)
	}
}

func TestInjectedUserMessageDoesNotCountAsRealInput(t *testing.T) {
	dir := t.TempDir()
	cfg := testConfig()
	log := &SessionLogger{Dir: dir, Enabled: true}
	log.Start(cfg, "sys", "")
	log.Message(Message{Role: "user", Content: TextContent("Continue from summary")}, true)
	if got := log.Preview(log.Path, 70); got != "" {
		t.Fatalf("preview: %q", got)
	}
	if got := log.ListSessions(dir); len(got) != 0 {
		t.Fatalf("list should exclude injected-only session: %v", got)
	}
	_, msgs, injected := log.LoadDetailed(log.Path)
	if !injected[1] || contentOfAny(msgs[1]) != "Continue from summary" {
		t.Fatalf("injected detail: %v %v", injected, msgs)
	}
}

func TestEchoMessagesMultimodalAndInjected(t *testing.T) {
	io := newFakeIO()
	msgs := []Message{
		{Role: "system", Content: TextContent("sys")},
		{Role: "user", Content: PartsContent(
			ContentPart{Type: "text", Text: "先图后文"},
			ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/png;base64,AA"}},
			ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/png;base64,BB"}},
		)},
		{Role: "user", Content: TextContent("We are resuming in a fresh session. The previous state is summarized below.")},
		{Role: "assistant", Content: TextContent("回答")},
	}
	echoMessages(msgs, 10, io, nil)
	joined := strings.Join(io.lines, "\n")
	if !strings.Contains(joined, "先图后文 [images × 2]") {
		t.Fatalf("multimodal echo missing: %q", joined)
	}
	if strings.Contains(joined, "We are resuming") {
		t.Fatalf("injected text should be skipped: %q", joined)
	}
	if !strings.Contains(joined, "agent> 回答") {
		t.Fatalf("agent echo missing: %q", joined)
	}
}

func TestSessionCleanup(t *testing.T) {
	cfg := testConfig()
	dirA := filepath.Join(t.TempDir(), "a")
	dirB := filepath.Join(t.TempDir(), "b")
	log := &SessionLogger{Dir: dirA, Enabled: true}
	log.Start(cfg, "sys", "")
	log.Message(Message{Role: "user", Content: TextContent("有内容")}, false)
	empty := &SessionLogger{Dir: dirB, Enabled: true}
	empty.Start(cfg, "sys", "")
	if err := os.MkdirAll(filepath.Join(dirA, "sessions"), 0o755); err != nil {
		t.Fatal(err)
	}
	moved := filepath.Join(dirA, "sessions", filepath.Base(empty.Path))
	data, err := os.ReadFile(empty.Path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(moved, data, 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.Remove(empty.Path)
	old := time.Now().Add(-100 * 24 * time.Hour)
	_ = os.Chtimes(log.Path, old, old)
	_ = os.Chtimes(moved, old, old)
	removed, _ := log.Cleanup(dirA, 120, 7, "")
	if removed != 1 {
		t.Fatalf("removed = %d", removed)
	}
	if _, err := os.Stat(log.Path); err != nil {
		t.Fatalf("content session should stay")
	}
	if _, err := os.Stat(moved); err == nil {
		t.Fatalf("empty session should be deleted")
	}
}

func TestSessionLoggerDisabled(t *testing.T) {
	log := &SessionLogger{Dir: t.TempDir(), Enabled: false}
	log.Start(testConfig(), "sys", "")
	if log.Path != "" {
		t.Fatalf("disabled logger must not create a path")
	}
}

// ---------- AGENTS.md / global memory ----------

func TestAgentsMdStarterDoesNotShadowRoot(t *testing.T) {
	t.Chdir(t.TempDir())
	isolateHome(t)
	if err := os.MkdirAll(".tiny-agent", 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, ".tiny-agent/AGENTS.md", agentsStarter)
	mustWrite(t, "AGENTS.md", "项目约定:先跑测试再提交")
	cfg := testConfig()
	out := cfg.loadAgentsMd("")
	if !strings.Contains(out, "项目约定") || !strings.Contains(out, "AGENTS.md") {
		t.Fatalf("root AGENTS.md should be loaded: %q", out)
	}
}

func TestAgentsMdRealUserContentShadowsRoot(t *testing.T) {
	t.Chdir(t.TempDir())
	isolateHome(t)
	if err := os.MkdirAll(".tiny-agent", 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, ".tiny-agent/AGENTS.md", "覆盖级约定")
	mustWrite(t, "AGENTS.md", "根级约定")
	cfg := testConfig()
	out := cfg.loadAgentsMd("")
	if !strings.Contains(out, "覆盖级约定") || strings.Contains(out, "根级约定") {
		t.Fatalf("priority: %q", out)
	}
}

func TestAgentsMdOnlyStarterNotLoaded(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := isolateHome(t)
	if err := os.MkdirAll(".tiny-agent", 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, ".tiny-agent/AGENTS.md", agentsStarter)
	if out := cfg.loadAgentsMd(""); out != "" {
		t.Fatalf("starter must not enter the prompt: %q", out)
	}
}

func TestGlobalMemoryIsAppendedToSystemPrompt(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := isolateHome(t)
	_ = os.MkdirAll(cfg.Home, 0o755)
	mustWrite(t, filepath.Join(cfg.Home, "MEMORY.md"), "- prefers pytest over unittest [source: s1; added: 2026-12-25]\n")
	out := cfg.SystemPrompt("")
	if !strings.Contains(out, "prefers pytest over unittest") || !strings.Contains(out, "MEMORY.md") {
		t.Fatalf("memory not in prompt")
	}
}

func TestGlobalMemoryIsCapped(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := isolateHome(t)
	_ = os.MkdirAll(cfg.Home, 0o755)
	mustWrite(t, filepath.Join(cfg.Home, "MEMORY.md"), strings.Repeat("x", memoryMaxChars*2))
	out := cfg.loadGlobalMemory()
	if !strings.Contains(out, "truncated") {
		t.Fatalf("expected truncation notice: %q", out[:100])
	}
	if runeLen(out) >= memoryMaxChars*2 {
		t.Fatalf("not capped: %d", runeLen(out))
	}
}

func TestGlobalMemoryAbsentIsEmpty(t *testing.T) {
	cfg := isolateHome(t)
	if out := cfg.loadGlobalMemory(); out != "" {
		t.Fatalf("absent memory should be empty: %q", out)
	}
}

func TestGlobalMemoryCanBeDisabled(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := isolateHome(t)
	_ = os.MkdirAll(cfg.Home, 0o755)
	mustWrite(t, filepath.Join(cfg.Home, "MEMORY.md"), "- secret preference [source: s1; added: 2026-12-25]\n")
	cfg.MemoryEnabled = false
	if out := cfg.loadGlobalMemory(); out != "" {
		t.Fatalf("disabled memory should be empty: %q", out)
	}
	prompt := cfg.SystemPrompt("")
	if strings.Contains(prompt, "secret preference") || strings.Contains(prompt, "MEMORY.md") {
		t.Fatalf("disabled memory leaked into prompt")
	}
}
