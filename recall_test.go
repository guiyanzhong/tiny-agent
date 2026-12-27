package main

// recall_test.go: port of tests/test_recall.py — the global session memory tool (list/search/read).

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func mkRecallSession(t *testing.T, cfg *Config, root, ask, reply string) string {
	t.Helper()
	logger := &SessionLogger{Dir: cfg.Home, Enabled: true}
	logger.Start(cfg, "sys", root)
	logger.Message(Message{Role: "user", Content: TextContent(ask)}, false)
	logger.Message(Message{Role: "assistant", Content: TextContent(reply)}, false)
	return filepath.Base(logger.Path)
}

func TestRecallListsSessionsWithRootAndFirstAsk(t *testing.T) {
	cfg := isolateHome(t)
	dir := t.TempDir()
	name := mkRecallSession(t, cfg, filepath.Join(dir, "projA"), "how did we fix the footer bug", "we made it per-round")
	mkRecallSession(t, cfg, filepath.Join(dir, "projB"), "cooking: 青椒炒鸡蛋怎么做", "少油中火")
	out := recall(cfg, map[string]any{"mode": "list"}, "")
	if !strings.Contains(out, name) {
		t.Fatalf("session name missing: %q", out)
	}
	if !strings.Contains(out, "projA") || !strings.Contains(out, "how did we fix the footer bug") {
		t.Fatalf("projA missing: %q", out)
	}
	if !strings.Contains(out, "projB") || !strings.Contains(out, "青椒炒鸡蛋") {
		t.Fatalf("projB missing: %q", out)
	}
}

func TestRecallSearchFindsTextWithSessionRef(t *testing.T) {
	cfg := isolateHome(t)
	dir := t.TempDir()
	name := mkRecallSession(t, cfg, filepath.Join(dir, "projA"), "how did we fix the footer bug", "we made it per-round")
	mkRecallSession(t, cfg, filepath.Join(dir, "projB"), "unrelated", "nothing here")
	out := recall(cfg, map[string]any{"mode": "search", "query": "FOOTER BUG"}, "")
	if !strings.Contains(out, name) {
		t.Fatalf("session ref missing: %q", out)
	}
	if !strings.Contains(out, "[user]") || !strings.Contains(strings.ToLower(out), "footer bug") {
		t.Fatalf("hit line malformed: %q", out)
	}
}

func TestRecallReadDigestExcludesOtherSessions(t *testing.T) {
	cfg := isolateHome(t)
	dir := t.TempDir()
	nameA := mkRecallSession(t, cfg, filepath.Join(dir, "projA"), "how did we fix the footer bug", "we made it per-round")
	mkRecallSession(t, cfg, filepath.Join(dir, "projB"), "cooking question", "少油中火")
	out := recall(cfg, map[string]any{"mode": "read", "name": nameA}, "")
	if !strings.Contains(out, "USER: how did we fix the footer bug") {
		t.Fatalf("user line missing: %q", out)
	}
	if !strings.Contains(out, "ASSISTANT: we made it per-round") {
		t.Fatalf("assistant line missing: %q", out)
	}
	if strings.Contains(out, "青椒炒鸡蛋") {
		t.Fatalf("other session leaked: %q", out)
	}
}

func TestRecallReadDigestIncludesToolCallsWhenPresent(t *testing.T) {
	cfg := isolateHome(t)
	logger := &SessionLogger{Dir: cfg.Home, Enabled: true}
	logger.Start(cfg, "sys", filepath.Join(t.TempDir(), "projA"))
	logger.Message(Message{Role: "user", Content: TextContent("write it")}, false)
	logger.Message(Message{Role: "assistant", Content: TextContent(""), ToolCalls: []ToolCall{{
		ID: "c1", Type: "function",
		Function: ToolCallFunction{Name: "write_file", Arguments: `{"path": "a.txt", "content": "AAA"}`},
	}}}, false)
	name := filepath.Base(logger.Path)
	out := recall(cfg, map[string]any{"mode": "read", "name": name}, "")
	if !strings.Contains(out, "→ write_file(") || !strings.Contains(out, "a.txt") {
		t.Fatalf("tool call line missing: %q", out)
	}
}

func TestRecallReadRejectsTraversal(t *testing.T) {
	cfg := isolateHome(t)
	mkRecallSession(t, cfg, filepath.Join(t.TempDir(), "projA"), "ask", "reply")
	out := recall(cfg, map[string]any{"mode": "read", "name": "../escape.jsonl"}, "")
	if !strings.HasPrefix(out, "Error: invalid session name") {
		t.Fatalf("traversal not rejected: %q", out)
	}
}

func TestRecallReadBigSessionOverflows(t *testing.T) {
	cfg := isolateHome(t)
	dir := t.TempDir()
	proj := filepath.Join(dir, "projA")
	logger := &SessionLogger{Dir: cfg.Home, Enabled: true}
	logger.Start(cfg, "sys", proj)
	big := strings.Repeat("x", 300)
	for i := 0; i < 40; i++ {
		logger.Message(Message{Role: "user", Content: TextContent(big)}, false)
		logger.Message(Message{Role: "assistant", Content: TextContent(big)}, false)
	}
	name := filepath.Base(logger.Path)
	out := RunTool(context.Background(), cfg, "recall", map[string]any{"mode": "read", "name": name}, proj)
	s := strOfAny(out)
	if !strings.Contains(s, "digest truncated") || !strings.Contains(s, "full transcript written to") {
		t.Fatalf("overflow expected: %q", s)
	}
}
