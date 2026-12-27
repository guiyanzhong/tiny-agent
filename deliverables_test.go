package main

// deliverables_test.go: port of tests/test_deliverables.py — content-addressed snapshots, versions,
// provenance; stable image references; legacy log compatibility.

import (
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func makeTestPNG(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for x := 0; x < 8; x++ {
		for y := 0; y < 8; y++ {
			img.Set(x, y, color.RGBA{R: 128, G: 64, B: 32, A: 255})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestRegisterSnapshotsContentAddressed(t *testing.T) {
	root := t.TempDir()
	f := filepath.Join(root, "report.md")
	mustWrite(t, f, "version-1")
	r1 := "r1"
	e1, err := RegisterDeliverable(root, f, "write_file", &r1)
	if err != nil {
		t.Fatal(err)
	}
	if e1.Version != 1 || e1.Sha256 == "" || e1.Type == "" || e1.Source != "write_file" {
		t.Fatalf("entry: %+v", e1)
	}
	if _, err := os.Stat(filepath.Join(root, e1.Ref)); err != nil {
		t.Fatalf("snapshot missing: %v", err)
	}
	mustWrite(t, f, "version-2")
	r2 := "r2"
	e2, err := RegisterDeliverable(root, f, "edit_file", &r2)
	if err != nil {
		t.Fatal(err)
	}
	if e2.Version != 2 || e2.Sha256 == e1.Sha256 {
		t.Fatalf("second entry: %+v", e2)
	}
	if got := mustRead(t, filepath.Join(root, e1.Ref)); got != "version-1" {
		t.Fatalf("old snapshot mutated: %q", got)
	}
	if got := mustRead(t, filepath.Join(root, e2.Ref)); got != "version-2" {
		t.Fatalf("new snapshot: %q", got)
	}
}

func TestRegisterSameContentDedupesButVersions(t *testing.T) {
	root := t.TempDir()
	f := filepath.Join(root, "a.txt")
	mustWrite(t, f, "same")
	e1, err := RegisterDeliverable(root, f, "write_file", nil)
	if err != nil {
		t.Fatal(err)
	}
	e2, err := RegisterDeliverable(root, f, "write_file", nil)
	if err != nil {
		t.Fatal(err)
	}
	if e1.Ref != e2.Ref {
		t.Fatalf("same content should dedupe: %s vs %s", e1.Ref, e2.Ref)
	}
	if e2.Version != 2 {
		t.Fatalf("version: %d", e2.Version)
	}
}

func TestIndexJSONLPersistent(t *testing.T) {
	root := t.TempDir()
	f := filepath.Join(root, "x.csv")
	mustWrite(t, f, "a,b\n1,2")
	r9 := "r9"
	if _, err := RegisterDeliverable(root, f, "write_file", &r9); err != nil {
		t.Fatal(err)
	}
	index := filepath.Join(root, ".tiny-agent", "deliverables", "index.jsonl")
	data, err := os.ReadFile(index)
	if err != nil {
		t.Fatal(err)
	}
	var rows []map[string]any
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatal(err)
		}
		rows = append(rows, m)
	}
	if len(rows) != 1 || rows[0]["run_id"] != "r9" || rows[0]["type"] != "text/csv" {
		t.Fatalf("index rows: %v", rows)
	}
}

func TestListingReadsIndexOnly(t *testing.T) {
	root := t.TempDir()
	f := filepath.Join(root, "gone.txt")
	mustWrite(t, f, "x")
	if _, err := RegisterDeliverable(root, f, "write_file", nil); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(f); err != nil {
		t.Fatal(err)
	}
	rows := ListDeliverables(root)
	if len(rows) != 1 || !strings.HasSuffix(rows[0].OriginalPath, "gone.txt") {
		t.Fatalf("rows: %v", rows)
	}
}

func TestWriteToolAutoRegisters(t *testing.T) {
	t.Chdir(t.TempDir())
	root, _ := os.Getwd()
	sess := NewSession(root)
	var events []map[string]any
	sess.Subscribers = append(sess.Subscribers, func(ev map[string]any) { events = append(events, ev) })
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", `{"path": "out.txt", "content": "v1"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	rows := ListDeliverables(root)
	if len(rows) != 1 || !strings.HasSuffix(rows[0].OriginalPath, "out.txt") {
		t.Fatalf("rows: %v", rows)
	}
	var delivered []map[string]any
	for _, e := range events {
		if e["type"] == "file_delivered" {
			delivered = append(delivered, e)
		}
	}
	if len(delivered) == 0 {
		t.Fatalf("no file_delivered event")
	}
	if v, _ := delivered[0]["version"].(int); v != 1 {
		t.Fatalf("version: %v", delivered[0]["version"])
	}
	if s, _ := delivered[0]["ref"].(string); s == "" {
		t.Fatalf("ref missing")
	}
}

func TestBashGeneratedFilesRegistered(t *testing.T) {
	t.Chdir(t.TempDir())
	root, _ := os.Getwd()
	sess := NewSession(root)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "bash", `{"command": "echo data > script-output.csv"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	rows := ListDeliverables(root)
	found := false
	for _, r := range rows {
		if strings.HasSuffix(r.OriginalPath, "script-output.csv") && r.Source == "bash" {
			found = true
		}
	}
	if !found {
		t.Fatalf("bash-generated file not registered: %v", rows)
	}
}

func TestBashScanIgnoresNoiseAndStore(t *testing.T) {
	t.Chdir(t.TempDir())
	root, _ := os.Getwd()
	if err := os.MkdirAll(filepath.Join(root, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(root, ".git", "config"), "x")
	if err := os.MkdirAll(filepath.Join(root, "node_modules"), 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(root, "node_modules", "pkg.js"), "x")
	pre := filepath.Join(root, "pre-existing.txt")
	mustWrite(t, pre, "old")
	old := time.Now().Add(-3600 * time.Second)
	_ = os.Chtimes(pre, old, old)

	sess := NewSession(root)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "bash", `{"command": "true"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	rows := ListDeliverables(root)
	for _, r := range rows {
		if strings.Contains(r.OriginalPath, ".git") || strings.Contains(r.OriginalPath, "node_modules") ||
			strings.Contains(r.OriginalPath, ".tiny-agent") {
			t.Fatalf("noise registered: %s", r.OriginalPath)
		}
		if strings.HasSuffix(r.OriginalPath, "pre-existing.txt") {
			t.Fatalf("unmodified old file should not be registered")
		}
	}
}

// ---------- image attachments: stable references ----------

func TestUserImageStoredAsRefNotInline(t *testing.T) {
	t.Chdir(t.TempDir())
	root, _ := os.Getwd()
	saveGlobal(t, &MULTIMODAL)
	MULTIMODAL = true
	img := filepath.Join(root, "photo.png")
	makeTestPNG(t, img)
	msg := buildUserMessage("看这 photo.png", root)
	parts, ok := asParts(msg.Content)
	if !ok {
		t.Fatalf("expected multimodal content parts: %v", msg.Content)
	}
	var imgPart map[string]any
	for _, p := range parts {
		if pm, ok := p.(map[string]any); ok && pm["type"] == "image_ref" {
			imgPart = pm
		}
	}
	if imgPart == nil {
		t.Fatalf("should store as image_ref: %v", parts)
	}
	ref := imgPart["image_ref"].(map[string]any)
	refPath, _ := ref["path"].(string)
	if !strings.Contains(refPath, ".tiny-agent") || !strings.Contains(refPath, "attachments") {
		t.Fatalf("stored path: %q", refPath)
	}
	if _, err := os.Stat(refPath); err != nil {
		t.Fatalf("stored attachment missing: %v", err)
	}
	if strings.Contains(jsonString(msg), "data:image") {
		t.Fatalf("inline base64 should not be in the message")
	}
}

func TestSendViewExpandsImageRefToDataURL(t *testing.T) {
	t.Chdir(t.TempDir())
	root, _ := os.Getwd()
	stored := filepath.Join(root, ".tiny-agent", "attachments", "x.png")
	makeTestPNG(t, stored)
	msg := Message{Role: "user", Content: []any{
		map[string]any{"type": "text", "text": "hi"},
		map[string]any{"type": "image_ref", "image_ref": map[string]any{"path": stored, "mime": "image/png"}},
	}}
	view := fixedHistoryView([]Message{msg}, newFakeIO())
	parts := view[0].Content.([]any)
	var url string
	for _, p := range parts {
		if pm, ok := p.(map[string]any); ok && pm["type"] == "image_url" {
			url = pm["image_url"].(map[string]any)["url"].(string)
		}
	}
	if !strings.HasPrefix(url, "data:image/png;base64,") {
		t.Fatalf("expanded url: %q", url)
	}
	orig := msg.Content.([]any)[1].(map[string]any)
	if orig["type"] != "image_ref" {
		t.Fatalf("original object mutated")
	}
}

func TestOldLogInlineDataURLStillLoads(t *testing.T) {
	msg := Message{Role: "user", Content: []any{
		map[string]any{"type": "text", "text": "old"},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,aGVsbG8="}},
	}}
	view := fixedHistoryView([]Message{msg}, newFakeIO())
	if view[0].Content.([]any)[1].(map[string]any)["type"] != "image_url" {
		t.Fatalf("legacy inline data URL should pass through")
	}
	echoMessages([]Message{msg}, 5, newFakeIO(), nil) // must not crash
}

func TestMissingAttachmentFileVisibleNotCrash(t *testing.T) {
	miss := filepath.Join(t.TempDir(), "nope.png")
	msg := Message{Role: "user", Content: []any{
		map[string]any{"type": "image_ref", "image_ref": map[string]any{"path": miss, "mime": "image/png"}},
	}}
	view := fixedHistoryView([]Message{msg}, newFakeIO())
	rendered := jsonString(view[0].Content)
	if !strings.Contains(rendered, "nope.png") && !strings.Contains(strings.ToLower(rendered), "missing") {
		t.Fatalf("missing attachment not visible: %s", rendered)
	}
}
