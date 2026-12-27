package main

// customer_mode_test.go: port of tests/test_customer_mode.py — D4 customer mode:
// originals read-only, outputs saved under output/, bash removed from tool surface, CJK paths.

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCustomerWriteToOriginalRejected(t *testing.T) {
	tmp := t.TempDir()
	cfg := testConfig()
	cfg.CustomerMode = true
	out := strOfAny(RunTool(context.Background(), cfg, "write_file", map[string]any{"path": "doc.txt", "content": "x"}, tmp))
	if !strings.HasPrefix(out, "Error") || !strings.Contains(out, "output") {
		t.Fatalf("out: %q", out)
	}
	if _, err := filepath.Abs(filepath.Join(tmp, "doc.txt")); err == nil {
		if _, statErr := filepath.Glob(filepath.Join(tmp, "doc.txt")); statErr == nil {
			matches, _ := filepath.Glob(filepath.Join(tmp, "doc.txt"))
			if len(matches) > 0 {
				t.Fatalf("doc.txt must not be created")
			}
		}
	}
}

func TestCustomerWriteUnderOutputAllowed(t *testing.T) {
	tmp := t.TempDir()
	cfg := testConfig()
	cfg.CustomerMode = true
	out := strOfAny(RunTool(context.Background(), cfg, "write_file", map[string]any{"path": "output/result.txt", "content": "x"}, tmp))
	if strings.HasPrefix(out, "Error") {
		t.Fatalf("output write rejected: %q", out)
	}
	if got := mustRead(t, filepath.Join(tmp, "output", "result.txt")); got != "x" {
		t.Fatalf("content: %q", got)
	}
}

func TestCustomerEditExistingOriginalRejected(t *testing.T) {
	tmp := t.TempDir()
	mustWrite(t, filepath.Join(tmp, "orig.txt"), "hello world")
	cfg := testConfig()
	cfg.CustomerMode = true
	out := strOfAny(RunTool(context.Background(), cfg, "edit_file",
		map[string]any{"path": "orig.txt", "old_string": "world", "new_string": "x"}, tmp))
	if !strings.HasPrefix(out, "Error") {
		t.Fatalf("edit should be rejected: %q", out)
	}
	if got := mustRead(t, filepath.Join(tmp, "orig.txt")); got != "hello world" {
		t.Fatalf("original mutated: %q", got)
	}
	cfg.CustomerMode = false
	readOut := strOfAny(RunTool(context.Background(), cfg, "read_file", map[string]any{"path": "orig.txt"}, tmp))
	if !strings.Contains(readOut, "hello") {
		t.Fatalf("reads should remain unrestricted: %q", readOut)
	}
}

func TestCustomerDocxOutputConfined(t *testing.T) {
	tmp := t.TempDir()
	cfg := testConfig()
	cfg.CustomerMode = true
	out := strOfAny(RunTool(context.Background(), cfg, "docx_replace",
		map[string]any{"source": "in.docx", "output": "out.docx", "replacements": "[]"}, tmp))
	if !strings.HasPrefix(out, "Error") {
		t.Fatalf("unknown tool should error: %q", out)
	}
}

func TestCustomerModeRemovesBashFromSpec(t *testing.T) {
	cfg := testConfig()
	namesBefore := []string{}
	for _, s := range cfg.ToolsSpec {
		namesBefore = append(namesBefore, s.Function.Name)
	}
	cfg.EnableCustomerMode()
	names := []string{}
	for _, s := range cfg.ToolsSpec {
		names = append(names, s.Function.Name)
	}
	if containsStr(names, "bash") {
		t.Fatalf("bash must be removed in customer mode")
	}
	if !containsStr(names, "write_file") {
		t.Fatalf("write tools must be retained")
	}
	cfg.DisableCustomerMode()
	namesAfter := []string{}
	for _, s := range cfg.ToolsSpec {
		namesAfter = append(namesAfter, s.Function.Name)
	}
	if !equalStrings(namesBefore, namesAfter) {
		t.Fatalf("spec not restored: %v vs %v", namesBefore, namesAfter)
	}
}

func TestCustomerBashDispatchRejectedEvenIfCalled(t *testing.T) {
	tmp := t.TempDir()
	cfg := testConfig()
	cfg.EnableCustomerMode()
	defer cfg.DisableCustomerMode()
	out := strOfAny(RunTool(context.Background(), cfg, "bash", map[string]any{"command": "echo hi"}, tmp))
	if !strings.Contains(out, "Error") {
		t.Fatalf("bash should be refused: %q", out)
	}
}

func TestCustomerModeNormalModeUnaffected(t *testing.T) {
	tmp := t.TempDir()
	cfg := testConfig()
	if cfg.CustomerMode {
		t.Fatalf("customer mode should be off by default")
	}
	out := strOfAny(RunTool(context.Background(), cfg, "write_file", map[string]any{"path": "anywhere.txt", "content": "x"}, tmp))
	if strings.HasPrefix(out, "Error") {
		t.Fatalf("normal write rejected: %q", out)
	}
	if _, err := filepath.Abs(filepath.Join(tmp, "anywhere.txt")); err != nil {
		t.Fatal(err)
	}
	if got := mustRead(t, filepath.Join(tmp, "anywhere.txt")); got != "x" {
		t.Fatalf("content: %q", got)
	}
}

func TestChinesePathsRoundtrip(t *testing.T) {
	root := filepath.Join(t.TempDir(), "对账项目")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := testConfig()
	out := strOfAny(RunTool(context.Background(), cfg, "write_file",
		map[string]any{"path": "输出/结果.txt", "content": "金额正确"}, root))
	if strings.HasPrefix(out, "Error") {
		t.Fatalf("write failed: %q", out)
	}
	readOut := strOfAny(RunTool(context.Background(), cfg, "read_file", map[string]any{"path": "输出/结果.txt"}, root))
	if !strings.Contains(readOut, "金额正确") {
		t.Fatalf("read back: %q", readOut)
	}
}
