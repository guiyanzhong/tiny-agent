package main

// tools_test.go: port of tests/test_tools.py — file tools, bash, truncation, image paths, dispatch, tools spec.

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func mustRead(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// ---------- read/write/edit ----------

func TestWriteAndReadFile(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	if out := writeFile(cfg, "a/b/x.txt", "hello", ""); !strings.HasPrefix(out, "Wrote 5 chars") {
		t.Fatalf("writeFile: %q", out)
	}
	if got := mustRead(t, "a/b/x.txt"); got != "hello" {
		t.Fatalf("read back %q", got)
	}
	out := readFile("a/b/x.txt", 1, cfg.ReadDefaultLimit, nil, nil, "")
	if !strings.Contains(out, "hello") || !strings.Contains(out, "1\thello") {
		t.Fatalf("readFile: %q", out)
	}
}

func TestReadFilePagingAndLineNumbers(t *testing.T) {
	t.Chdir(t.TempDir())
	var lines []string
	for i := 1; i <= 100; i++ {
		lines = append(lines, fmt.Sprintf("line%d", i))
	}
	writeFile(testConfig(), "big.txt", strings.Join(lines, "\n"), "")
	out := readFile("big.txt", 51, 10, nil, nil, "")
	if !strings.Contains(out, " 51\tline51") || !strings.Contains(out, " 60\tline60") {
		t.Fatalf("paging head: %q", out)
	}
	if strings.Contains(out, "line61") {
		t.Fatalf("line61 leaked: %q", out)
	}
	if !strings.Contains(out, "file has 100 lines; continue with offset=61") {
		t.Fatalf("offset hint missing: %q", out)
	}
}

func TestReadFileMissing(t *testing.T) {
	t.Chdir(t.TempDir())
	if out := readFile("nope.txt", 1, testConfig().ReadDefaultLimit, nil, nil, ""); !strings.HasPrefix(out, "Error:") {
		t.Fatalf("want error, got %q", out)
	}
}

func TestReadFileLongLineTruncated(t *testing.T) {
	t.Chdir(t.TempDir())
	writeFile(testConfig(), "long.txt", strings.Repeat("x", READ_MAX_LINE_CHARS+50), "")
	out := readFile("long.txt", 1, testConfig().ReadDefaultLimit, nil, nil, "")
	if !strings.Contains(out, "[truncated]") {
		t.Fatalf("expected truncation: %q", out)
	}
}

func TestEditFileUniqueReplace(t *testing.T) {
	t.Chdir(t.TempDir())
	writeFile(testConfig(), "e.txt", "foo bar foo", "")
	if got := editFile(testConfig(), "e.txt", "foo bar", "baz", ""); got != "Edited e.txt" {
		t.Fatalf("editFile: %q", got)
	}
	if got := mustRead(t, "e.txt"); got != "baz foo" {
		t.Fatalf("content: %q", got)
	}
}

func TestEditFileNotFoundAndAmbiguous(t *testing.T) {
	t.Chdir(t.TempDir())
	writeFile(testConfig(), "e.txt", "foo foo", "")
	if out := editFile(testConfig(), "e.txt", "zzz", "y", ""); !strings.Contains(out, "not found") {
		t.Fatalf("not found msg: %q", out)
	}
	if out := editFile(testConfig(), "e.txt", "foo", "y", ""); !strings.Contains(out, "appears 2 times") {
		t.Fatalf("ambiguous msg: %q", out)
	}
}

func TestWriteFileRejectsNoneBeforeTouchingExistingFile(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "atomic.txt", "original-bytes")
	out := RunTool(context.Background(), testConfig(), "write_file", map[string]any{"path": "atomic.txt", "content": nil}, "")
	s, _ := out.(string)
	if !strings.HasPrefix(s, "Error:") {
		t.Fatalf("want error, got %q", s)
	}
	if got := mustRead(t, "atomic.txt"); got != "original-bytes" {
		t.Fatalf("original mutated: %q", got)
	}
}

func TestAtomicWriteFailurePreservesOriginalAndCleansTemp(t *testing.T) {
	t.Chdir(t.TempDir())
	dir := filepath.Join(t.TempDir(), "sub")
	mustWrite(t, filepath.Join(dir, "atomic.txt"), "original-bytes")
	if err := os.Chmod(dir, 0o500); err != nil {
		t.Skipf("chmod: %v", err)
	}
	defer os.Chmod(dir, 0o755)
	out := writeFile(testConfig(), filepath.Join(dir, "atomic.txt"), "new", "")
	if !strings.HasPrefix(out, "Error:") {
		t.Skipf("environment allows writes in read-only dir: %q", out)
	}
	if got := mustRead(t, filepath.Join(dir, "atomic.txt")); got != "original-bytes" {
		t.Fatalf("original mutated: %q", got)
	}
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".atomic.txt.") {
			t.Fatalf("temp file leaked: %s", e.Name())
		}
	}
}

func TestAtomicReplaceFailurePreservesOriginalAndCleansTemp(t *testing.T) {
	t.Chdir(t.TempDir())
	// an existing directory in place of the file makes the atomic replace impossible
	if err := os.Mkdir("atomic.txt", 0o755); err != nil {
		t.Fatal(err)
	}
	out := writeFile(testConfig(), "atomic.txt", "new", "")
	if !strings.HasPrefix(out, "Error:") {
		t.Fatalf("want error, got %q", out)
	}
	if st, err := os.Stat("atomic.txt"); err != nil || !st.IsDir() {
		t.Fatalf("original dir should be intact: %v", err)
	}
	entries, _ := os.ReadDir(".")
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".atomic.txt.") {
			t.Fatalf("temp file leaked: %s", e.Name())
		}
	}
}

func TestAtomicEditPreservesModeAndUntouchedCRLFBytes(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "atomic.txt", "foo\r\nbar")
	if err := os.Chmod("atomic.txt", 0o640); err != nil {
		t.Fatal(err)
	}
	if got := editFile(testConfig(), "atomic.txt", "foo", "baz", ""); got != "Edited atomic.txt" {
		t.Fatalf("editFile: %q", got)
	}
	if got := mustRead(t, "atomic.txt"); got != "baz\r\nbar" {
		t.Fatalf("bytes: %q", got)
	}
	st, err := os.Stat("atomic.txt")
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode().Perm() != 0o640 {
		t.Fatalf("mode changed: %o", st.Mode().Perm())
	}
	entries, _ := os.ReadDir(".")
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".atomic.txt.") {
			t.Fatalf("temp file leaked: %s", e.Name())
		}
	}
}

func TestWriteFileReplacesSymlinkInsteadOfWritingTarget(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "target.txt", "target")
	if err := os.Symlink("target.txt", "link.txt"); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	if got := writeFile(testConfig(), "link.txt", "new", ""); got != "Wrote 3 chars to link.txt" {
		t.Fatalf("writeFile: %q", got)
	}
	if st, err := os.Lstat("link.txt"); err != nil || st.Mode()&os.ModeSymlink != 0 {
		t.Fatalf("link should be replaced by a regular file")
	}
	if got := mustRead(t, "link.txt"); got != "new" {
		t.Fatalf("link content: %q", got)
	}
	if got := mustRead(t, "target.txt"); got != "target" {
		t.Fatalf("target mutated: %q", got)
	}
}

// ---------- bash ----------

func TestBashEchoAndExitCode(t *testing.T) {
	t.Chdir(t.TempDir())
	if got := RunBash(context.Background(), testConfig(), "echo hi", ""); got != "hi" {
		t.Fatalf("echo: %q", got)
	}
	out := RunBash(context.Background(), testConfig(), "echo oops >&2; exit 3", "")
	if !strings.Contains(out, "oops") || !strings.Contains(out, "[exit code: 3]") {
		t.Fatalf("stderr/exit: %q", out)
	}
}

func TestBashStdinClosedNoHang(t *testing.T) {
	t.Chdir(t.TempDir())
	if got := RunBash(context.Background(), testConfig(), "cat", ""); got != "(no output)" {
		t.Fatalf("cat should exit immediately: %q", got)
	}
}

func TestBashTimeout(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.BashTimeout = 1 * time.Second
	if out := RunBash(context.Background(), cfg, "sleep 5", ""); !strings.Contains(out, "timed out") {
		t.Fatalf("want timeout: %q", out)
	}
}

func TestBashCancelKillsProcess(t *testing.T) {
	t.Chdir(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan string, 1)
	go func() { done <- RunBash(ctx, testConfig(), "sleep 30", "") }()
	time.Sleep(200 * time.Millisecond)
	t0 := time.Now()
	cancel()
	<-done
	if time.Since(t0) > 5*time.Second {
		t.Fatalf("cancel took too long: %v", time.Since(t0))
	}
}

func TestBashTimeoutStopsProcessTreeAndPreservesPartialOutput(t *testing.T) {
	t.Chdir(t.TempDir())
	command := "echo ready; bash -c 'sleep 0.8; echo late > late.txt' & sleep 5"
	t0 := time.Now()
	text, _, status := RunShellCollect(context.Background(), command, 200*time.Millisecond, "")
	dt := time.Since(t0)
	if status != "timeout" {
		t.Fatalf("status = %q", status)
	}
	if !strings.Contains(text, "ready") {
		t.Fatalf("partial output lost: %q", text)
	}
	if dt > 1500*time.Millisecond {
		t.Fatalf("timeout path too slow: %v", dt)
	}
	time.Sleep(900 * time.Millisecond)
	if _, err := os.Stat("late.txt"); err == nil {
		t.Fatalf("late write happened: process tree not stopped")
	}
}

func TestBashTimeoutResultIncludesPartialOutput(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.BashTimeout = 200 * time.Millisecond
	command := "echo ready; bash -c 'sleep 0.8; echo late > late2.txt' & sleep 5"
	t0 := time.Now()
	out := RunBash(context.Background(), cfg, command, "")
	if !strings.Contains(out, "ready") || !strings.Contains(out, "timed out") {
		t.Fatalf("out: %q", out)
	}
	if time.Since(t0) > 1500*time.Millisecond {
		t.Fatalf("timeout path too slow")
	}
}

func TestBashCancelStopsProcessTreeWithoutLateWrite(t *testing.T) {
	t.Chdir(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	command := "bash -c 'sleep 0.8; echo late > cancel-late.txt' & sleep 30"
	done := make(chan struct{})
	go func() {
		defer close(done)
		RunShellCollect(ctx, command, 30*time.Second, "")
	}()
	time.Sleep(200 * time.Millisecond)
	t0 := time.Now()
	cancel()
	<-done
	if time.Since(t0) > 1500*time.Millisecond {
		t.Fatalf("cancel too slow")
	}
	time.Sleep(900 * time.Millisecond)
	if _, err := os.Stat("cancel-late.txt"); err == nil {
		t.Fatalf("late write happened after cancel")
	}
}

// ---------- truncation / overflow ----------

func TestTruncateBashOverflow(t *testing.T) {
	t.Chdir(t.TempDir())
	lines := make([]string, 5000)
	for i := range lines {
		lines[i] = fmt.Sprintf("l%d", i)
	}
	big := strings.Join(lines, "\n")
	out := capOutput(big, testConfig().BashMaxChars, "bash", "")
	if !strings.Contains(out, "output truncated") {
		t.Fatalf("notice missing")
	}
	if !strings.Contains(out, "l0") || !strings.Contains(out, "l4999") {
		t.Fatalf("head/tail missing")
	}
	if runeLen(out) > testConfig().BashMaxChars {
		t.Fatalf("budget exceeded: %d > %d", runeLen(out), testConfig().BashMaxChars)
	}
	entries, _ := os.ReadDir(OVERFLOW_DIR)
	var saved []string
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "bash-") {
			saved = append(saved, e.Name())
		}
	}
	if len(saved) != 1 {
		t.Fatalf("expected 1 overflow file, got %d", len(saved))
	}
	if got := mustRead(t, filepath.Join(OVERFLOW_DIR, saved[0])); got != big {
		t.Fatalf("overflow content mismatch")
	}
}

func TestCleanupOutputs(t *testing.T) {
	t.Chdir(t.TempDir())
	if err := os.MkdirAll(OVERFLOW_DIR, 0o755); err != nil {
		t.Fatal(err)
	}
	newF := filepath.Join(OVERFLOW_DIR, "web-new.txt")
	oldF := filepath.Join(OVERFLOW_DIR, "bash-old.txt")
	mustWrite(t, newF, "x")
	mustWrite(t, oldF, "x")
	past := time.Now().Add(-30 * 24 * time.Hour)
	_ = os.Chtimes(oldF, past, past)
	if got := CleanupOutputs(OVERFLOW_DIR, 7); got != 1 {
		t.Fatalf("removed = %d", got)
	}
	if _, err := os.Stat(newF); err != nil {
		t.Fatalf("new file should stay")
	}
	if _, err := os.Stat(oldF); err == nil {
		t.Fatalf("old file should be removed")
	}
	if got := CleanupOutputs(OVERFLOW_DIR, 0); got != 0 {
		t.Fatalf("keep_days=0 should disable cleanup")
	}
}

func TestTruncateBashParallelUniqueFilenames(t *testing.T) {
	t.Chdir(t.TempDir())
	big := strings.Repeat("x\n", 5000)
	capOutput(big, testConfig().BashMaxChars, "bash", "")
	capOutput(big, testConfig().BashMaxChars, "bash", "")
	entries, _ := os.ReadDir(OVERFLOW_DIR)
	count := 0
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "bash-") {
			count++
		}
	}
	if count != 2 {
		t.Fatalf("expected 2 unique files, got %d", count)
	}
}

// ---------- image paths / tools spec ----------

func TestExtractImagePaths(t *testing.T) {
	dir := t.TempDir()
	img := filepath.Join(dir, "shot.png")
	if err := os.WriteFile(img, []byte("\x89PNG"), 0o644); err != nil {
		t.Fatal(err)
	}
	found := ExtractImagePaths(fmt.Sprintf("看图 %s 和 ./missing.png", img))
	foundRaw := false
	for _, pair := range found {
		if pair[0] == img && pair[1] == img {
			foundRaw = true
		}
		if strings.Contains(pair[1], "missing") {
			t.Fatalf("missing image should not be found")
		}
	}
	if !foundRaw {
		t.Fatalf("image not found: %v", found)
	}
}

func TestMakeToolsSpecModes(t *testing.T) {
	spec := makeToolsSpec(true, false, 300)
	hasView := false
	for _, s := range spec {
		if s.Function.Name == "view_image" {
			hasView = true
			if _, has := s.Function.Parameters.Properties["question"]; has {
				t.Fatalf("view_image should not have a question property")
			}
		}
	}
	if !hasView {
		t.Fatalf("view_image missing in multimodal spec")
	}
	for _, s := range makeToolsSpec(false, false, 300) {
		if s.Function.Name == "view_image" {
			t.Fatalf("view_image must be absent without multimodal")
		}
	}
}

func TestMakeToolsSpecWebGate(t *testing.T) {
	for _, s := range makeToolsSpec(false, false, 300) {
		if s.Function.Name == "web_search" || s.Function.Name == "web_fetch" {
			t.Fatalf("web tools must be gated off")
		}
	}
	names := map[string]bool{}
	for _, s := range makeToolsSpec(false, true, 300) {
		names[s.Function.Name] = true
	}
	if !names["web_search"] || !names["web_fetch"] {
		t.Fatalf("web tools missing: %v", names)
	}
}

func TestWebSearchRequiresKey(t *testing.T) {
	cfg := testConfig()
	cfg.TavilyAPIKey = ""
	if out := webSearch(cfg, "test query", ""); !strings.Contains(out, "TAVILY_API_KEY") {
		t.Fatalf("out: %q", out)
	}
}

func TestWebFetchSchemeCheck(t *testing.T) {
	if out := webFetch("file:///etc/passwd"); !strings.Contains(out, "must start with") {
		t.Fatalf("file scheme: %q", out)
	}
	if out := webFetch("ftp://x"); !strings.Contains(out, "must start with") {
		t.Fatalf("ftp scheme: %q", out)
	}
}

func TestExtractReadableText(t *testing.T) {
	html := "<html><head><title>T &amp; X</title><style>x{}</style></head>" +
		"<body><script>evil()</script><nav>menu</nav><p>Hello <b>world</b> &amp; all</p></body></html>"
	title, text := extractReadableText(html)
	if title != "T & X" {
		t.Fatalf("title: %q", title)
	}
	if !strings.Contains(text, "Hello world & all") {
		t.Fatalf("text: %q", text)
	}
	if strings.Contains(text, "evil") || strings.Contains(text, "menu") {
		t.Fatalf("stripped regions leaked: %q", text)
	}
}

func TestWebFetchLargePageOverflow(t *testing.T) {
	t.Chdir(t.TempDir())
	body := strings.Repeat("<p>filler content </p>", 5000) + "<p>sha256: deadbeefcafe</p>"
	raw := "<html><head><title>Big</title></head><body>" + body + "</body></html>"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte(raw))
	}))
	defer srv.Close()
	out := webFetch(srv.URL + "/big")
	if !strings.Contains(out, "full text saved to") {
		t.Fatalf("expected spill notice: %q", out[:200])
	}
	if strings.Contains(out, "<img") || strings.Contains(out, "<p>") {
		t.Fatalf("raw tags leaked into extracted text")
	}
	entries, _ := os.ReadDir(OVERFLOW_DIR)
	var saved []string
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "web-") {
			saved = append(saved, e.Name())
		}
	}
	if len(saved) != 1 {
		t.Fatalf("expected 1 web overflow file, got %d", len(saved))
	}
	if got := mustRead(t, filepath.Join(OVERFLOW_DIR, saved[0])); !strings.Contains(got, "deadbeefcafe") {
		t.Fatalf("tail value lost in spilled text")
	}
}

func TestRunToolDispatchErrors(t *testing.T) {
	if out := RunTool(context.Background(), testConfig(), "nope", map[string]any{}, ""); !strings.Contains(strOfAny(out), "unknown tool") {
		t.Fatalf("unknown tool: %v", out)
	}
	if out := RunTool(context.Background(), testConfig(), "read_file", map[string]any{}, ""); !strings.Contains(strOfAny(out), "missing required argument") {
		t.Fatalf("missing arg: %v", out)
	}
}

func TestCapOutputSingleLongLineWithinBudget(t *testing.T) {
	t.Chdir(t.TempDir())
	before := map[string]bool{}
	if entries, err := os.ReadDir(OVERFLOW_DIR); err == nil {
		for _, e := range entries {
			before[e.Name()] = true
		}
	}
	big := strings.Repeat("x", 20000)
	out := capOutput(big, testConfig().BashMaxChars, "bash", "")
	if runeLen(out) > testConfig().BashMaxChars {
		t.Fatalf("budget exceeded: %d", runeLen(out))
	}
	marked := "HEAD" + strings.Repeat("m", 19992) + "TAIL"
	out2 := capOutput(marked, testConfig().BashMaxChars, "bash", "")
	if runeLen(out2) > testConfig().BashMaxChars {
		t.Fatalf("budget exceeded: %d", runeLen(out2))
	}
	if !strings.Contains(out2, "HEAD") || !strings.Contains(out2, "TAIL") {
		t.Fatalf("markers lost")
	}
	if strings.Count(out2, strings.Repeat("m", 5000)) > 1 {
		t.Fatalf("middle duplicated (head/tail overlap)")
	}
	var newFiles []string
	if entries, err := os.ReadDir(OVERFLOW_DIR); err == nil {
		for _, e := range entries {
			if !before[e.Name()] {
				newFiles = append(newFiles, e.Name())
			}
		}
	}
	if len(newFiles) == 0 {
		t.Fatalf("expected overflow files")
	}
	found := false
	for _, f := range newFiles {
		if mustRead(t, filepath.Join(OVERFLOW_DIR, f)) == marked {
			found = true
		}
	}
	if !found {
		t.Fatalf("marked content not found in overflow files")
	}
}

func TestCapOutputShortTextUnchanged(t *testing.T) {
	if got := capOutput("small", testConfig().BashMaxChars, "bash", ""); got != "small" {
		t.Fatalf("got %q", got)
	}
}

func TestCapOutputNoticeAndPathCountTowardBudget(t *testing.T) {
	t.Chdir(t.TempDir())
	big := strings.Repeat("y", 50000)
	out := capOutput(big, testConfig().BashMaxChars, "bash", "")
	if runeLen(out) > testConfig().BashMaxChars {
		t.Fatalf("budget exceeded: %d", runeLen(out))
	}
	if !strings.Contains(out, "full output saved to") {
		t.Fatalf("notice missing")
	}
}

func TestRunBashStreamingMemoryBounded(t *testing.T) {
	t.Chdir(t.TempDir())
	before := map[string]bool{}
	if entries, err := os.ReadDir(OVERFLOW_DIR); err == nil {
		for _, e := range entries {
			before[e.Name()] = true
		}
	}
	run := func(n int) string {
		return RunBash(context.Background(), testConfig(), fmt.Sprintf(`python3 -c "print('z' * %d, end='')"`, n), "")
	}
	out := ""
	out = run(500000)
	run(5000000)
	if runeLen(out) > testConfig().BashMaxChars+100 {
		t.Fatalf("result not strictly bounded: %d", runeLen(out))
	}
	entries, _ := os.ReadDir(OVERFLOW_DIR)
	var saved []string
	for _, e := range entries {
		if !before[e.Name()] && strings.HasPrefix(e.Name(), "bash-") {
			saved = append(saved, e.Name())
		}
	}
	if len(saved) == 0 {
		t.Fatalf("expected spilled overflow file")
	}
	// pick the latest by name (names embed the millisecond stamp then a zero-padded seq)
	last := saved[0]
	for _, s := range saved {
		if s > last {
			last = s
		}
	}
	if got := mustRead(t, filepath.Join(OVERFLOW_DIR, last)); got != strings.Repeat("z", 5000000) {
		t.Fatalf("overflow content mismatch (len %d)", len(got))
	}
}

func TestRunBashPartialOutputOnTimeoutAlsoSpilled(t *testing.T) {
	t.Chdir(t.TempDir())
	before := map[string]bool{}
	if entries, err := os.ReadDir(OVERFLOW_DIR); err == nil {
		for _, e := range entries {
			before[e.Name()] = true
		}
	}
	cfg := testConfig()
	cfg.BashTimeout = 1 * time.Second
	out := RunBash(context.Background(), cfg, `python3 -c "print('p' * 100000, end=''); import time; time.sleep(30)"`, "")
	if runeLen(out) > testConfig().BashMaxChars+100 {
		t.Fatalf("not bounded: %d", runeLen(out))
	}
	if !strings.Contains(out, "timed out") {
		t.Fatalf("want timeout notice: %q", out)
	}
	entries, _ := os.ReadDir(OVERFLOW_DIR)
	var saved []string
	for _, e := range entries {
		if !before[e.Name()] && strings.HasPrefix(e.Name(), "bash-") {
			saved = append(saved, e.Name())
		}
	}
	if len(saved) == 0 {
		t.Fatalf("expected overflow file")
	}
	last := saved[0]
	for _, s := range saved {
		if s > last {
			last = s
		}
	}
	if got := mustRead(t, filepath.Join(OVERFLOW_DIR, last)); got != strings.Repeat("p", 100000) {
		t.Fatalf("overflow content mismatch")
	}
}

func TestReadFileCharRange(t *testing.T) {
	t.Chdir(t.TempDir())
	var sb strings.Builder
	for i := 0; i < 6000; i++ {
		sb.WriteString(fmt.Sprintf("%05d", i))
	}
	line := sb.String() // 30k chars, position-encoded
	writeFile(testConfig(), "one-line.txt", line, "")
	co, cl := 10001, 100
	out := readFile("one-line.txt", 1, testConfig().ReadDefaultLimit, &co, &cl, "")
	if !strings.Contains(out, "[chars 10001–10100 of 30000]") {
		t.Fatalf("header: %q", out[:60])
	}
	if !strings.Contains(out, line[10000:10100]) {
		t.Fatalf("segment missing")
	}
	if !strings.Contains(out, "continue with char_offset=10101") {
		t.Fatalf("continue hint missing")
	}
	outLines := readFile("one-line.txt", 1, testConfig().ReadDefaultLimit, nil, nil, "")
	if !strings.Contains(outLines, "[truncated]") {
		t.Fatalf("line mode should truncate")
	}
	if strings.Contains(outLines, line[10000:10010]) {
		t.Fatalf("line mode retrieved the middle?!")
	}
}

func TestReadFileCharRangeTail(t *testing.T) {
	t.Chdir(t.TempDir())
	writeFile(testConfig(), "t.txt", "abcdef", "")
	co, cl := 4, 10
	out := readFile("t.txt", 1, testConfig().ReadDefaultLimit, &co, &cl, "")
	if !strings.Contains(out, "def") {
		t.Fatalf("tail slice: %q", out)
	}
	if strings.Contains(out, "continue with char_offset") {
		t.Fatalf("should be at the end: %q", out)
	}
}

func TestWebFetchInputByteCapIsDisclosed(t *testing.T) {
	t.Chdir(t.TempDir())
	raw := "<html><body><p>" + strings.Repeat("filler ", webRawBytesCap) + "</p></body></html>"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte(raw))
	}))
	defer srv.Close()
	out := webFetch(srv.URL + "/huge")
	if !strings.Contains(out, "not the complete page") {
		t.Fatalf("input cap must be disclosed")
	}
}

func TestFileToolsResolveAgainstExplicitRoot(t *testing.T) {
	t.Chdir(t.TempDir())
	proj := t.TempDir()
	mustWrite(t, filepath.Join(proj, "x.txt"), "rooted")
	out := RunTool(context.Background(), testConfig(), "read_file", map[string]any{"path": "x.txt"}, proj)
	if !strings.Contains(strOfAny(out), "rooted") {
		t.Fatalf("read via root: %v", out)
	}
	r := RunTool(context.Background(), testConfig(), "write_file", map[string]any{"path": "sub/new.txt", "content": "abc"}, proj)
	if !strings.HasPrefix(strOfAny(r), "Wrote ") {
		t.Fatalf("write via root: %v", r)
	}
	if got := mustRead(t, filepath.Join(proj, "sub", "new.txt")); got != "abc" {
		t.Fatalf("content: %q", got)
	}
	if _, err := os.Stat("sub/new.txt"); err == nil {
		t.Fatalf("process cwd should be untouched")
	}
}

func TestBashRunsInRootCwd(t *testing.T) {
	t.Chdir(t.TempDir())
	proj := filepath.Join(t.TempDir(), "proj")
	if err := os.MkdirAll(proj, 0o755); err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(proj, "marker.txt"), "here")
	out := RunBash(context.Background(), testConfig(), "cat marker.txt && pwd", proj)
	if !strings.Contains(out, "here") || !strings.Contains(out, proj) {
		t.Fatalf("root cwd: %q", out)
	}
}

func TestBashDefaultCwdUnchanged(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "local-marker.txt", "x")
	if out := RunBash(context.Background(), testConfig(), "cat local-marker.txt", ""); !strings.Contains(out, "x") {
		t.Fatalf("default cwd: %q", out)
	}
}

func TestOverflowWrittenUnderRoot(t *testing.T) {
	t.Chdir(t.TempDir())
	proj := filepath.Join(t.TempDir(), "proj")
	if err := os.MkdirAll(proj, 0o755); err != nil {
		t.Fatal(err)
	}
	big := strings.Repeat("z", 20000)
	out := capOutput(big, testConfig().BashMaxChars, "bash", proj)
	if !strings.Contains(out, "full output saved to") {
		t.Fatalf("notice missing")
	}
	overflow := filepath.Join(proj, ".tiny-agent", "outputs")
	entries, err := os.ReadDir(overflow)
	if err != nil {
		t.Fatalf("overflow dir missing: %v", err)
	}
	found := false
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "bash-") {
			found = true
		}
	}
	if !found {
		t.Fatalf("no bash overflow file under root")
	}
}

func TestPathEscapeOutsideRootAllowedButExplicit(t *testing.T) {
	t.Chdir(t.TempDir())
	outside := filepath.Join(t.TempDir(), "outside.txt")
	mustWrite(t, outside, "out")
	proj := filepath.Join(t.TempDir(), "proj")
	if err := os.MkdirAll(proj, 0o755); err != nil {
		t.Fatal(err)
	}
	out := RunTool(context.Background(), testConfig(), "read_file", map[string]any{"path": outside}, proj)
	if !strings.Contains(strOfAny(out), "out") {
		t.Fatalf("absolute path read: %v", out)
	}
}

func TestSetCtxBudgetScalesToolLimits(t *testing.T) {
	cfg := testConfig()
	cfg.SetCtxBudget(49152)
	if cfg.BashMaxChars != 8000 || cfg.ReadDefaultLimit != 300 {
		t.Fatalf("small budget: %d / %d", cfg.BashMaxChars, cfg.ReadDefaultLimit)
	}
	cfg.SetCtxBudget(1000000)
	if cfg.BashMaxChars != 64000 || cfg.ReadDefaultLimit != 1000 {
		t.Fatalf("large budget: %d / %d", cfg.BashMaxChars, cfg.ReadDefaultLimit)
	}
	var desc string
	for _, s := range cfg.ToolsSpec {
		if s.Function.Name == "read_file" {
			desc = s.Function.Parameters.Properties["limit"].Description
		}
	}
	if !strings.Contains(desc, "Default 1000") {
		t.Fatalf("read_file limit description not updated: %q", desc)
	}
}
