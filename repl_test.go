package main

// repl_test.go: REPL tab-completion (replCompleter) — commands, /skill names, /resume numbers.

import (
	"path/filepath"
	"strings"
	"testing"
)

func containsStrIn(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}

func TestReplCompleterCommands(t *testing.T) {
	cfg := testConfig()
	if got := replCompleter(cfg, "/sk"); !containsStrIn(got, "/skill") {
		t.Fatalf("command completion: %v", got)
	}
	if got := replCompleter(cfg, "/"); len(got) != len(commands) {
		t.Fatalf("expected all commands, got %v", got)
	}
	if got := replCompleter(cfg, "hello"); got != nil {
		t.Fatalf("non-slash line should not complete: %v", got)
	}
}

func TestReplCompleterSkillNames(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	mkSkill(t, filepath.Join(".tiny-agent", "skills"), "audit", "audit desc", "")
	mkSkill(t, filepath.Join(".tiny-agent", "skills"), "deploy", "deploy desc", "")
	got := replCompleter(cfg, "/skill au")
	if !containsStrIn(got, "/skill audit") {
		t.Fatalf("skill completion: %v", got)
	}
	all := replCompleter(cfg, "/skill ")
	if !containsStrIn(all, "/skill audit") || !containsStrIn(all, "/skill deploy") {
		t.Fatalf("all skills completion: %v", all)
	}
	for _, s := range got {
		if !strings.HasPrefix(s, "/skill ") {
			t.Fatalf("candidate should be a full replacement line: %q", s)
		}
	}
}

func TestReplCompleterResumeNumbers(t *testing.T) {
	cfg := isolateHome(t)
	dir := t.TempDir()
	mkRecallSession(t, cfg, filepath.Join(dir, "projA"), "ask a", "reply a")
	mkRecallSession(t, cfg, filepath.Join(dir, "projB"), "ask b", "reply b")
	if got := replCompleter(cfg, "/resume 1"); !containsStrIn(got, "/resume 1") {
		t.Fatalf("resume completion: %v", got)
	}
	if got := replCompleter(cfg, "/resume "); len(got) != 2 {
		t.Fatalf("expected two session numbers, got %v", got)
	}
}
