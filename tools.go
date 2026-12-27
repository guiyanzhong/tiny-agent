package main

// tiny-agent tool layer: bash / read_file / write_file / edit_file + truncation logic.
//
// Truncation philosophy: local prefill is slow — every 1K tokens of tool output is 2-10 seconds of waiting,
// so thresholds are squeezed far harder than cloud agents. Oversized bash output is spilled to disk in full; the model can page it back.

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"html"
	"image"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unicode"
	"unicode/utf8"

	_ "image/gif"

	_ "golang.org/x/image/bmp"
	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"
)

// multimodal config, set by agent calling ConfigureTools()
var toolsMultimodal = false

// customer mode state; managed by EnableCustomerMode/DisableCustomerMode
var (
	toolsCustomerMode       = false
	toolsCustomerSpecBackup []ToolSpec
	tavilyAPIKey            string
)

// ---- truncation parameters (tune against measured prefill speed after running a bench) ----
var (
	BASH_MAX_CHARS     = 8000 // hard budget for bash output (chars, ~2K tokens); notice and path count toward it
	READ_DEFAULT_LIMIT = 300  // default max lines returned by read_file
	BASH_TIMEOUT       = 600 * time.Second
)

const (
	READ_MAX_LINE_CHARS = 300 // truncation for a single over-long line
	OVERFLOW_DIR        = ".tiny-agent/outputs"
)

var overflowSeq int64 // avoids spill filename collisions under parallelism

func overflowDir(root string) string {
	if root != "" {
		return filepath.Join(root, OVERFLOW_DIR)
	}
	return OVERFLOW_DIR
}

// writeOverflow spills full output to disk, returns the path (shared by bash/web).
func writeOverflow(kind, text, root string) string {
	dir := overflowDir(root)
	_ = os.MkdirAll(dir, 0o755)
	seq := atomic.AddInt64(&overflowSeq, 1) - 1
	path := filepath.Join(dir, fmt.Sprintf("%s-%d-%06d.txt", kind, time.Now().UnixMilli(), seq))
	_ = os.WriteFile(path, []byte(text), 0o644)
	return path
}

// CleanupOutputs deletes overflow output files (bash-*/web-*.txt) older than keepDays days. keepDays<=0 disables cleanup.
func CleanupOutputs(directory string, keepDays int) int {
	if keepDays <= 0 {
		return 0
	}
	entries, err := os.ReadDir(directory)
	if err != nil {
		return 0
	}
	cutoff := time.Now().Add(-time.Duration(keepDays) * 24 * time.Hour)
	removed := 0
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		path := filepath.Join(directory, e.Name())
		info, err := e.Info()
		if err != nil {
			continue
		}
		if info.ModTime().Before(cutoff) {
			if os.Remove(path) == nil {
				removed++
			}
		}
	}
	return removed
}

// image path recognition
var imageExts = map[string]bool{".png": true, ".jpg": true, ".jpeg": true, ".gif": true, ".webp": true, ".bmp": true}

var imagePathRe = regexp.MustCompile(`(?i)(?:"([^"]+?)")|(?:'([^']+?)')|(\S+?\.(?:png|jpg|jpeg|gif|webp|bmp))`)

// expandUser mimics Python's os.path.expanduser for the "~"/"~/..." forms.
func expandUser(path string) string {
	if path == "~" {
		if h, err := os.UserHomeDir(); err == nil {
			return h
		}
		return path
	}
	if strings.HasPrefix(path, "~/") {
		if h, err := os.UserHomeDir(); err == nil {
			return filepath.Join(h, path[2:])
		}
	}
	return path
}

var envVarRe = regexp.MustCompile(`\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)`)

// expandEnvVars mimics os.path.expandvars for $VAR / ${VAR}.
func expandEnvVars(s string) string {
	return envVarRe.ReplaceAllStringFunc(s, func(m string) string {
		if strings.HasPrefix(m, "${") {
			return os.Getenv(m[2 : len(m)-1])
		}
		return os.Getenv(m[1:])
	})
}

// expandPath expands ~ and env vars, so '~/foo' from the model works too.
func expandPath(path string) string {
	return expandEnvVars(expandUser(path))
}

// resolvePath expands ~ and env vars; relative paths resolve under root (root="" = process cwd).
//
// Absolute paths are not confined by root — this is a personal tool, not a pretend sandbox.
func resolvePath(path, root string) string {
	p := expandPath(path)
	if root != "" && !filepath.IsAbs(p) {
		return filepath.Join(root, p)
	}
	return p
}

// ExtractImagePaths extracts image file paths from user input, returning [(raw token, expanded path)].
func ExtractImagePaths(text string) [][2]string {
	found := [][2]string{}
	for _, m := range imagePathRe.FindAllStringSubmatch(text, -1) {
		raw := m[1]
		if raw == "" {
			raw = m[2]
		}
		if raw == "" && m[3] != "" {
			raw = strings.Trim(m[3], "：:，,。.?!;；）)\"'")
		}
		if raw == "" {
			continue
		}
		expanded := expandUser(raw)
		if _, err := os.Stat(expanded); err != nil {
			continue
		}
		if imageExts[strings.ToLower(filepath.Ext(expanded))] {
			found = append(found, [2]string{raw, expanded})
		}
	}
	return found
}

// ImageDataURL converts an image file to a data URL, with resizing and format conversion.
func ImageDataURL(imagePath string, maxSize int) (string, error) {
	path := expandPath(imagePath)
	ext := strings.ToLower(filepath.Ext(path))
	mime := "image/png"
	if ext == ".jpg" || ext == ".jpeg" {
		mime = "image/jpeg"
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return "", err
	}
	if maxSize <= 0 {
		maxSize = 1536
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w > maxSize || h > maxSize {
		var nw, nh int
		if w >= h {
			nw = maxSize
			nh = h * maxSize / w
		} else {
			nh = maxSize
			nw = w * maxSize / h
		}
		if nw < 1 {
			nw = 1
		}
		if nh < 1 {
			nh = 1
		}
		dst := image.NewRGBA(image.Rect(0, 0, nw, nh))
		draw.CatmullRom.Scale(dst, dst.Bounds(), img, b, draw.Over, nil)
		img = dst
	}
	var buf bytes.Buffer
	if mime == "image/jpeg" {
		err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 80})
	} else {
		err = png.Encode(&buf, img)
	}
	if err != nil {
		return "", err
	}
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

// viewImage: multimodal image viewing — return image_url content parts for the main model to read directly.
func viewImage(imagePath, root string) any {
	if !toolsMultimodal {
		return "Error: view_image requires a multimodal model."
	}
	path := resolvePath(imagePath, root)
	dataURL, err := ImageDataURL(path, 1536)
	if err != nil {
		return fmt.Sprintf("Error: cannot read image: %v", err)
	}
	return []any{
		map[string]any{"type": "text", "text": "Image file: " + path},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": dataURL}},
	}
}

// ---------- tool schema ----------

// ParamProp is one property of a tool's parameters schema.
type ParamProp struct {
	Type        string   `json:"type,omitempty"`
	Description string   `json:"description,omitempty"`
	Enum        []string `json:"enum,omitempty"`
}

// ParamSchema is a tool's JSON-schema parameters object.
type ParamSchema struct {
	Type       string               `json:"type"`
	Properties map[string]ParamProp `json:"properties"`
	Required   []string             `json:"required"`
}

// FunctionSpec describes one function tool.
type FunctionSpec struct {
	Name        string      `json:"name"`
	Description string      `json:"description"`
	Parameters  ParamSchema `json:"parameters"`
}

// ToolSpec is the OpenAI wire shape of one tool.
type ToolSpec struct {
	Type     string       `json:"type"`
	Function FunctionSpec `json:"function"`
}

func baseToolsSpec() []ToolSpec {
	return []ToolSpec{
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "bash",
				Description: "Run a bash command in the working directory. Output is truncated if large; pipe through head/tail/grep to keep it small. stdin is /dev/null — commands needing interactive input fail fast instead of hanging. A command that never returns on its own (a server, a watcher) blocks until the timeout and its process tree is killed: to leave one running, detach it and redirect its output (`setsid nohup <cmd> >log 2>&1 &`), then poll the log.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"command":   {Type: "string", Description: "The bash command to run."},
						"read_only": {Type: "boolean", Description: "Set true only when the command reads state and writes nothing (ls, cat, grep, git status/log/diff, test runs, etc.). Read-only calls may run in parallel."},
					},
					Required: []string{"command"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "read_file",
				Description: "Read a text file with line numbers. Use offset/limit to page through large files.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"path":        {Type: "string", Description: "File path, relative to working directory."},
						"offset":      {Type: "integer", Description: "1-based line number to start from. Default 1."},
						"limit":       {Type: "integer", Description: fmt.Sprintf("Max lines to return. Default %d.", READ_DEFAULT_LIMIT)},
						"char_offset": {Type: "integer", Description: "1-based character position to start from; use with char_limit for very long single lines. Overrides line mode."},
						"char_limit":  {Type: "integer", Description: "Max characters to return in character mode. Default 4000, max 20000."},
					},
					Required: []string{"path"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "write_file",
				Description: "Create or overwrite a file atomically with exact UTF-8 text. Existing file permissions are preserved; a symlink itself is replaced rather than followed.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"path":    {Type: "string", Description: "File path, relative to working directory."},
						"content": {Type: "string", Description: "Full file content."},
					},
					Required: []string{"path", "content"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "edit_file",
				Description: "Atomically replace an exact string in a UTF-8 text file. old_string must appear exactly once; include enough surrounding lines to make it unique. Untouched bytes and existing permissions are preserved.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"path":       {Type: "string", Description: "File path, relative to working directory."},
						"old_string": {Type: "string", Description: "Exact text to replace (must be unique in the file)."},
						"new_string": {Type: "string", Description: "Replacement text."},
					},
					Required: []string{"path", "old_string", "new_string"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "load_skill",
				Description: "Load the full instructions for one available skill by name. Use only a skill listed in the system prompt.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"name": {Type: "string", Description: "Name of a listed skill."},
					},
					Required: []string{"name"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "spawn_subagent",
				Description: "Delegate a sub-task to a fresh sub-agent. Returns the sub-agent's final result summary. Use for independent sub-tasks that don't need your full context.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"task":    {Type: "string", Description: "The sub-task to complete."},
						"context": {Type: "string", Description: "Optional context/background for the sub-task."},
					},
					Required: []string{"task"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionSpec{
				Name:        "recall",
				Description: "Search and read past session ledgers (global ~/.tiny-agent/sessions) to recall how something was built before. Modes: 'list' = overview of all sessions (name, date, work dir, first ask); 'search' = case-insensitive full-text across user/assistant messages (returns session#line [role] excerpt); 'read' = digest of one session (user asks, assistant replies, tool calls as one-liners; reasoning excluded unless reasoning=true). Read-only.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"mode":      {Type: "string", Enum: []string{"list", "search", "read"}, Description: "list = overview of all sessions; search = full-text query; read = digest of one session."},
						"query":     {Type: "string", Description: "search mode: substring to find (case-insensitive)."},
						"name":      {Type: "string", Description: "read mode: session file name (from list/search)."},
						"reasoning": {Type: "boolean", Description: "read mode: include the model's reasoning summaries (default false)."},
						"max_chars": {Type: "integer", Description: "read mode: per-message character cap (default 300)."},
					},
					Required: []string{"mode"},
				},
			},
		},
	}
}

// TOOLS_SPEC is the active tool surface (configured by ConfigureTools / customer mode).
var TOOLS_SPEC = baseToolsSpec()

// makeToolsSpec generates the tool schema according to main-model capabilities and switches.
func makeToolsSpec(multimodal, web bool) []ToolSpec {
	spec := baseToolsSpec()
	if web {
		spec = append(spec, ToolSpec{
			Type: "function",
			Function: FunctionSpec{
				Name:        "web_search",
				Description: "Search the web via Tavily. Returns a short answer plus top results with titles, URLs, snippets.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"query":        {Type: "string", Description: "Search query."},
						"search_depth": {Type: "string", Description: "basic (default) or advanced."},
					},
					Required: []string{"query"},
				},
			},
		})
		spec = append(spec, ToolSpec{
			Type: "function",
			Function: FunctionSpec{
				Name:        "web_fetch",
				Description: "Fetch a web page and return extracted readable text. Large pages are truncated with the full text saved to a local file (use read_file/grep for exact values like hashes and versions).",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"url": {Type: "string", Description: "http:// or https:// URL."},
					},
					Required: []string{"url"},
				},
			},
		})
	}
	if multimodal {
		spec = append(spec, ToolSpec{
			Type: "function",
			Function: FunctionSpec{
				Name:        "view_image",
				Description: "View an image file and return the image content for analysis.",
				Parameters: ParamSchema{
					Type: "object",
					Properties: map[string]ParamProp{
						"image_path": {Type: "string", Description: "Path to the image file."},
					},
					Required: []string{"image_path"},
				},
			},
		})
	}
	return spec
}

// EnableCustomerMode (D4): bash is removed from the tool surface (write-guard escape hatch, fail-closed);
// write tools stay but are confined to output/.
func EnableCustomerMode() {
	if toolsCustomerMode {
		return
	}
	toolsCustomerMode = true
	toolsCustomerSpecBackup = append([]ToolSpec(nil), TOOLS_SPEC...)
	filtered := make([]ToolSpec, 0, len(TOOLS_SPEC))
	for _, t := range TOOLS_SPEC {
		if t.Function.Name != "bash" {
			filtered = append(filtered, t)
		}
	}
	TOOLS_SPEC = filtered
}

// DisableCustomerMode restores the full tool surface (for tests and normal mode).
func DisableCustomerMode() {
	toolsCustomerMode = false
	if toolsCustomerSpecBackup != nil {
		TOOLS_SPEC = toolsCustomerSpecBackup
		toolsCustomerSpecBackup = nil
	}
}

// customerWriteAllowed: customer-mode write constraint — only under <root>/output/ and <root>/.tiny-agent/.
// Without root (legacy calls), process cwd acts as root.
func customerWriteAllowed(path, root string) bool {
	base := root
	if base == "" {
		base, _ = os.Getwd()
	}
	base, _ = filepath.Abs(base)
	full, err := filepath.Abs(path)
	if err != nil {
		full = path
	}
	for _, sub := range []string{"output", ".tiny-agent"} {
		allowed := filepath.Join(base, sub)
		if full == allowed || strings.HasPrefix(full, allowed+string(os.PathSeparator)) {
			return true
		}
	}
	return false
}

// SetCtxBudget scales the tool-output budgets with the context budget.
//
// A 1M-token model should not get the same 8K-char bash window as a 32K local model:
// bash output grows to ~16% of the budget in chars (8K .. 64K), the read_file default page
// grows too (300 .. 1000 lines). Keeps tool output proportional to what the model can hold.
func SetCtxBudget(ctxBudget int) {
	ctx := ctxBudget
	if ctx < 8192 {
		ctx = 8192
	}
	bash := ctx * 16 / 100
	if bash < 8000 {
		bash = 8000
	}
	if bash > 64000 {
		bash = 64000
	}
	BASH_MAX_CHARS = bash
	rd := ctx / 164
	if rd < 300 {
		rd = 300
	}
	if rd > 1000 {
		rd = 1000
	}
	READ_DEFAULT_LIMIT = rd
	for i := range TOOLS_SPEC {
		if TOOLS_SPEC[i].Function.Name == "read_file" {
			props := TOOLS_SPEC[i].Function.Parameters.Properties
			p := props["limit"]
			p.Description = fmt.Sprintf("Max lines to return. Default %d.", READ_DEFAULT_LIMIT)
			props["limit"] = p
		}
	}
}

// ConfigureTools sets multimodal and web tool configuration.
func ConfigureTools(multimodal, web bool, tavilyKey string) {
	toolsMultimodal = multimodal
	tavilyAPIKey = tavilyKey
	TOOLS_SPEC = makeToolsSpec(multimodal, web)
}

func budgetParts(maxChars int, notice, suffix string) (int, int) {
	fixed := runeLen(notice) + runeLen(suffix) + 4 // joining newlines
	keep := maxChars - fixed
	if keep < 0 {
		keep = 0
	}
	headLen := keep * 7 / 10
	return headLen, keep - headLen
}

func truncationNotice(totalDesc, path string) string {
	return fmt.Sprintf("... [output truncated: %s; full output saved to %s; page with read_file offset/limit or char_offset/char_limit] ...",
		totalDesc, path)
}

// capOutput head/tail truncation under a strict character budget: the result (including notice and path)
// never exceeds maxChars. Head and tail never overlap; full text is spilled to disk.
func capOutput(text string, maxChars int, kind, root string) string {
	if runeLen(text) <= maxChars {
		return text
	}
	path := writeOverflow(kind, text, root)
	notice := truncationNotice(fmt.Sprintf("%d chars total", runeLen(text)), path)
	headLen, tailLen := budgetParts(maxChars, notice, "")
	head := runeSlice(text, 0, headLen)
	tail := ""
	if tailLen > 0 {
		tail = runeSuffix(text, tailLen)
	}
	return head + "\n" + notice + "\n" + tail
}

// capSpilled: when output was spilled streaming, read back only the head/tail byte windows to assemble
// the in-budget result — never pull the full text back into memory.
func capSpilled(path string, totalBytes, maxChars int, suffix string) string {
	notice := truncationNotice(fmt.Sprintf("%d bytes total", totalBytes), path)
	headLen, tailLen := budgetParts(maxChars, notice, suffix)
	var head, tail string
	if f, err := os.Open(path); err == nil {
		defer f.Close()
		size := int64(0)
		if st, err := f.Stat(); err == nil {
			size = st.Size()
		}
		if headLen > 0 {
			buf := make([]byte, headLen*4+4)
			n, _ := f.Read(buf)
			head = runeTrunc(strings.ToValidUTF8(string(buf[:n]), "\uFFFD"), headLen)
		}
		if tailLen > 0 {
			off := size - int64(tailLen*4+4)
			if off < 0 {
				off = 0
			}
			_, _ = f.Seek(off, io.SeekStart)
			data, _ := io.ReadAll(f)
			tail = runeSuffix(strings.ToValidUTF8(string(data), "\uFFFD"), tailLen)
		}
	}
	return head + "\n" + notice + "\n" + tail + suffix
}

// streamKeeper: streaming bounded retention of bash output — below the threshold it all stays in memory;
// beyond it an overflow file is opened for streaming spill and the memory buffer is released.
type streamKeeper struct {
	kind       string
	spillBytes int
	root       string
	buf        bytes.Buffer
	total      int
	path       string
	file       *os.File
}

func (k *streamKeeper) feed(chunk []byte) {
	k.total += len(chunk)
	if k.file != nil {
		_, _ = k.file.Write(chunk)
		return
	}
	k.buf.Write(chunk)
	if k.buf.Len() > k.spillBytes {
		dir := overflowDir(k.root)
		_ = os.MkdirAll(dir, 0o755)
		seq := atomic.AddInt64(&overflowSeq, 1) - 1
		k.path = filepath.Join(dir, fmt.Sprintf("%s-%d-%06d.txt", k.kind, time.Now().UnixMilli(), seq))
		if f, err := os.Create(k.path); err == nil {
			k.file = f
			_, _ = f.Write(k.buf.Bytes())
			k.buf.Reset()
		}
	}
}

func (k *streamKeeper) finish() {
	if k.file != nil {
		_ = k.file.Close()
		k.file = nil
	}
}

func (k *streamKeeper) memoryText() string {
	return strings.ToValidUTF8(k.buf.String(), "\uFFFD")
}

// ---------- bash subprocess ----------

func secondsText(d time.Duration) string {
	return strconv.FormatFloat(d.Seconds(), 'f', -1, 64)
}

func exitCodeOf(cmd *exec.Cmd) int {
	ps := cmd.ProcessState
	if ps == nil {
		return -1
	}
	if ws, ok := ps.Sys().(syscall.WaitStatus); ok {
		if ws.Signaled() {
			return -int(ws.Signal())
		}
		return ws.ExitStatus()
	}
	return ps.ExitCode()
}

func waitBounded(ch <-chan struct{}, max time.Duration) {
	select {
	case <-ch:
	case <-time.After(max):
	}
}

// stopProcessTree: TERM first, then KILL, each step bounded; cleanup must not wait indefinitely for
// descendants to release pipes.
func stopProcessTree(cmd *exec.Cmd, waitCh <-chan error, readDone <-chan struct{}, grace time.Duration) {
	pid := cmd.Process.Pid
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL} {
		_ = syscall.Kill(-pid, sig) // start_new_session (Setpgid) makes pgid == pid
		select {
		case <-waitCh:
			waitBounded(readDone, 2*time.Second)
			return
		case <-time.After(grace):
		}
	}
	select {
	case <-waitCh:
	case <-time.After(2 * time.Second):
	}
	waitBounded(readDone, 2*time.Second)
}

// runShell: subprocess with merged stdout+stderr fed chunk by chunk; timeout or cancellation stops the
// whole process tree. Returns (returncode, status); status: "ok" | "timeout" | "cancelled".
func runShell(ctx context.Context, command string, timeout time.Duration, feed func([]byte), cwd string) (int, string) {
	cmd := exec.Command("bash", "-c", command)
	if cwd != "" {
		cmd.Dir = cwd
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	pr, pw, err := os.Pipe()
	if err != nil {
		feed([]byte("Error: " + err.Error() + "\n"))
		return 1, "ok"
	}
	cmd.Stdout = pw
	cmd.Stderr = pw
	// cmd.Stdin nil → /dev/null: commands needing interactive input fail fast instead of silently hanging
	if err := cmd.Start(); err != nil {
		_ = pw.Close()
		_ = pr.Close()
		feed([]byte("Error: " + err.Error() + "\n"))
		return 1, "ok"
	}
	_ = pw.Close()
	readDone := make(chan struct{})
	go func() {
		defer close(readDone)
		buf := make([]byte, 65536)
		for {
			n, rerr := pr.Read(buf)
			if n > 0 {
				feed(buf[:n])
			}
			if rerr != nil {
				break
			}
		}
		_ = pr.Close()
	}()
	waitCh := make(chan error, 1)
	go func() { waitCh <- cmd.Wait() }()

	status := "ok"
	var timer <-chan time.Time
	if timeout > 0 {
		t := time.NewTimer(timeout)
		defer t.Stop()
		timer = t.C
	}
	select {
	case <-waitCh:
		waitBounded(readDone, 2*time.Second)
	case <-timer:
		stopProcessTree(cmd, waitCh, readDone, 500*time.Millisecond)
		status = "timeout"
	case <-ctx.Done():
		stopProcessTree(cmd, waitCh, readDone, 500*time.Millisecond)
		status = "cancelled"
	}
	return exitCodeOf(cmd), status
}

// RunShellCollect collects full output (used by `!cmd`): returns (merged output, returncode, status).
func RunShellCollect(ctx context.Context, command string, timeout time.Duration, cwd string) (string, int, string) {
	var buf bytes.Buffer
	rc, status := runShell(ctx, command, timeout, func(chunk []byte) { buf.Write(chunk) }, cwd)
	return strings.ToValidUTF8(buf.String(), "\uFFFD"), rc, status
}

// RunBash runs bash, returns output within the hard budget; overflow streams to disk.
// cwd: working directory (project root); "" = process cwd.
func RunBash(ctx context.Context, command, cwd string) string {
	keeper := &streamKeeper{kind: "bash", spillBytes: BASH_MAX_CHARS, root: cwd}
	rc, status := runShell(ctx, command, BASH_TIMEOUT, keeper.feed, cwd)
	keeper.finish()
	suffix := ""
	if status == "timeout" {
		suffix = fmt.Sprintf("\nError: command timed out after %ss; process tree stopped", secondsText(BASH_TIMEOUT))
	} else if status == "ok" && rc != 0 {
		suffix = fmt.Sprintf("\n[exit code: %d]", rc)
	}
	if keeper.path != "" {
		return capSpilled(keeper.path, keeper.total, BASH_MAX_CHARS, suffix)
	}
	out := strings.TrimRightFunc(keeper.memoryText(), unicode.IsSpace)
	if out == "" {
		out = "(no output)"
	}
	return capOutput(out+suffix, BASH_MAX_CHARS, "bash", cwd)
}

// ---------- read / write / edit ----------

// splitLines mimics Python's str.splitlines for \n, \r\n and lone \r.
func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	lines := []string{}
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\n':
			lines = append(lines, s[start:i])
			start = i + 1
		case '\r':
			lines = append(lines, s[start:i])
			if i+1 < len(s) && s[i+1] == '\n' {
				i++
			}
			start = i + 1
		}
	}
	if start < len(s) {
		lines = append(lines, s[start:])
	}
	return lines
}

func readFile(path string, offset, limit int, charOffset, charLimit *int, root string) string {
	p := resolvePath(path, root)
	data, err := os.ReadFile(p)
	if err != nil {
		return "Error: " + err.Error()
	}
	content := string(data)
	if charOffset != nil || charLimit != nil {
		// character-range mode: long single lines (single-line JSON, machine output) can be sliced by character position
		co := 0
		if charOffset != nil {
			co = *charOffset - 1
		}
		if co < 0 {
			co = 0
		}
		cl := 4000
		if charLimit != nil {
			cl = *charLimit
		}
		if cl > 20000 {
			cl = 20000
		}
		if cl < 1 {
			cl = 1
		}
		total := runeLen(content)
		body := runeSlice(content, co, co+cl)
		shownEnd := co + runeLen(body)
		header := fmt.Sprintf("[chars %d–%d of %d]", co+1, shownEnd, total)
		hint := ""
		if shownEnd < total {
			hint = fmt.Sprintf("\n... [continue with char_offset=%d]", shownEnd+1)
		}
		if body == "" {
			body = "(empty)"
		}
		return header + "\n" + body + hint
	}
	lines := splitLines(content)
	total := len(lines)
	start := offset - 1
	if start < 0 {
		start = 0
	}
	if start > total {
		start = total
	}
	end := start + limit
	if end > total {
		end = total
	}
	if end < start {
		end = start
	}
	chunk := lines[start:end]
	numbered := make([]string, 0, len(chunk))
	for i, line := range chunk {
		if runeLen(line) > READ_MAX_LINE_CHARS {
			line = runeTrunc(line, READ_MAX_LINE_CHARS) + "…[truncated]"
		}
		numbered = append(numbered, fmt.Sprintf("%5d\t%s", start+i+1, line))
	}
	body := strings.Join(numbered, "\n")
	if body == "" {
		body = "(empty)"
	}
	if start+len(chunk) < total {
		body += fmt.Sprintf("\n... [file has %d lines; continue with offset=%d]", total, start+len(chunk)+1)
	}
	return body
}

// atomicWriteBytes: same-directory temp write + fsync + rename; failure leaves the original file intact.
func atomicWriteBytes(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	base := filepath.Base(path)
	tmpf, err := os.CreateTemp(dir, "."+base+".*")
	if err != nil {
		return err
	}
	tmp := tmpf.Name()
	done := false
	defer func() {
		if !done {
			_ = tmpf.Close()
			_ = os.Remove(tmp)
		}
	}()
	if _, err := tmpf.Write(data); err != nil {
		return err
	}
	if err := tmpf.Sync(); err != nil {
		return err
	}
	if err := tmpf.Close(); err != nil {
		return err
	}
	mode := os.FileMode(0o644)
	if st, lerr := os.Lstat(path); lerr == nil {
		if st.Mode().IsRegular() {
			mode = st.Mode().Perm()
		} else if st.Mode()&os.ModeSymlink == 0 {
			return fmt.Errorf("existing path is not a regular file or symlink: %s", path)
		}
	}
	if err := os.Chmod(tmp, mode); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	done = true
	return nil
}

func writeFile(path, content, root string) string {
	if path == "" {
		return "Error: path must be a non-empty string"
	}
	p := resolvePath(path, root)
	if toolsCustomerMode && !customerWriteAllowed(p, root) {
		return fmt.Sprintf("Error: customer mode: originals are read-only; write under output/ instead (got %s)", p)
	}
	if err := atomicWriteBytes(p, []byte(content)); err != nil {
		return "Error: " + err.Error()
	}
	return fmt.Sprintf("Wrote %d chars to %s", runeLen(content), p)
}

func editFile(path, oldString, newString, root string) string {
	if path == "" {
		return "Error: path must be a non-empty string"
	}
	if oldString == "" {
		return "Error: old_string must not be empty"
	}
	p := resolvePath(path, root)
	data, err := os.ReadFile(p)
	if err != nil {
		return "Error: " + err.Error()
	}
	if !utf8.Valid(data) {
		return "Error: 'utf-8' codec can't decode the file"
	}
	text := string(data)
	n := strings.Count(text, oldString)
	if n == 0 {
		return "Error: old_string not found in file. Read the file and retry with the exact text."
	}
	if n > 1 {
		return fmt.Sprintf("Error: old_string appears %d times; include more surrounding context to make it unique.", n)
	}
	if toolsCustomerMode && !customerWriteAllowed(p, root) {
		return fmt.Sprintf("Error: customer mode: originals are read-only; write under output/ instead (got %s)", p)
	}
	if err := atomicWriteBytes(p, []byte(strings.Replace(text, oldString, newString, 1))); err != nil {
		return "Error: " + err.Error()
	}
	return "Edited " + p
}

// ---------- web tools ----------

const (
	webUserAgent        = "Mozilla/5.0 (X11; Linux x86_64) tiny-agent/1.0"
	webSearchMaxResults = 5
	webSnippetChars     = 400
	webFetchMaxChars    = 6000
	webRawBytesCap      = 2_000_000 // read the full body before extracting text; truncated raw HTML can cut mid-tag
)

var webHTTPClient = &http.Client{Timeout: 30 * time.Second}

func webSearch(query, searchDepth string) string {
	if tavilyAPIKey == "" {
		return "Error: web_search enabled but TAVILY_API_KEY is not set."
	}
	if searchDepth != "basic" && searchDepth != "advanced" {
		searchDepth = "basic"
	}
	payload, _ := json.Marshal(map[string]any{
		"api_key":        tavilyAPIKey,
		"query":          query,
		"search_depth":   searchDepth,
		"max_results":    webSearchMaxResults,
		"include_answer": true,
	})
	req, err := http.NewRequest("POST", "https://api.tavily.com/search", bytes.NewReader(payload))
	if err != nil {
		return "Error: web_search failed: " + err.Error()
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", webUserAgent)
	resp, err := webHTTPClient.Do(req)
	if err != nil {
		return "Error: web_search failed: " + err.Error()
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		if resp.StatusCode == 429 || resp.StatusCode == 432 {
			// quota exhausted/rate-limited — tell the model plainly not to retry
			return fmt.Sprintf("Error: Tavily quota exhausted or rate limited (HTTP %d). Do NOT retry web_search. "+
				"Use web_fetch on https://www.bing.com/search?q=<url-encoded-query> or "+
				"https://duckduckgo.com/html/?q=<url-encoded-query> instead.", resp.StatusCode)
		}
		return fmt.Sprintf("Error: Tavily HTTP %d", resp.StatusCode)
	}
	var data map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&data); err != nil {
		return "Error: web_search failed: " + err.Error()
	}
	lines := []string{}
	if ans, ok := data["answer"].(string); ok && ans != "" {
		lines = append(lines, fmt.Sprintf("Answer: %s\n", ans))
	}
	results, _ := data["results"].([]any)
	for i, r := range results {
		rm, ok := r.(map[string]any)
		if !ok {
			continue
		}
		title, _ := rm["title"].(string)
		if title == "" {
			title = "Untitled"
		}
		u, _ := rm["url"].(string)
		snippet, _ := rm["content"].(string)
		snippet = runeTrunc(snippet, webSnippetChars)
		lines = append(lines, fmt.Sprintf("%d. %s\n   %s\n   %s", i+1, title, u, snippet))
	}
	if len(lines) == 0 {
		return "(no results)"
	}
	return strings.Join(lines, "\n")
}

var (
	htmlCommentRe = regexp.MustCompile(`(?s)<!--.*?-->`)
	htmlTitleRe   = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)
	htmlTagRe     = regexp.MustCompile(`<[^>]+>`)
	spaceRunRe    = regexp.MustCompile(`\s+`)
)

func extractReadableText(src string) (string, string) {
	s := src
	for _, tag := range []string{"script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form", "button"} {
		re := regexp.MustCompile(`(?is)<` + tag + `[^>]*>.*?</` + tag + `>`)
		s = re.ReplaceAllString(s, "")
	}
	s = htmlCommentRe.ReplaceAllString(s, "")
	title := ""
	if m := htmlTitleRe.FindStringSubmatch(s); m != nil {
		title = strings.TrimSpace(html.UnescapeString(m[1]))
	}
	text := htmlTagRe.ReplaceAllString(s, " ")
	text = html.UnescapeString(text)
	text = strings.TrimSpace(spaceRunRe.ReplaceAllString(text, " "))
	return title, text
}

// webFetch fetches a web page and returns readable text. Only the scheme is validated.
func webFetch(rawURL string) string {
	lower := strings.ToLower(rawURL)
	if !strings.HasPrefix(lower, "http://") && !strings.HasPrefix(lower, "https://") {
		return "Error: url must start with http:// or https://"
	}
	req, err := http.NewRequest("GET", rawURL, nil)
	if err != nil {
		return "Error: web_fetch failed: " + err.Error()
	}
	req.Header.Set("User-Agent", webUserAgent)
	resp, err := webHTTPClient.Do(req)
	if err != nil {
		return "Error: web_fetch failed: " + err.Error()
	}
	defer resp.Body.Close()
	status := resp.StatusCode
	ctype := resp.Header.Get("Content-Type")
	rawBytes, _ := io.ReadAll(io.LimitReader(resp.Body, webRawBytesCap+1))
	inputCapped := len(rawBytes) > webRawBytesCap
	if inputCapped {
		rawBytes = rawBytes[:webRawBytesCap]
	}
	raw := strings.ToValidUTF8(string(rawBytes), "\uFFFD")
	var title, text string
	if strings.Contains(strings.ToLower(ctype), "html") {
		title, text = extractReadableText(raw)
	} else {
		text = strings.TrimSpace(raw) // JSON/CSV/plain text: no stripping, returned as-is
	}
	if text == "" {
		return fmt.Sprintf("Title: %s\nURL: %s (HTTP %d)\n(no readable text extracted)", title, rawURL, status)
	}
	if runeLen(text) > webFetchMaxChars {
		path := writeOverflow("web", text, "")
		total := runeLen(text)
		text = runeTrunc(text, webFetchMaxChars) + fmt.Sprintf(
			"\n\n... [%d chars total; full text saved to %s, use read_file with offset/limit or bash grep for exact values] ...", total, path)
	}
	capNote := ""
	if inputCapped {
		capNote = "\n\n[note: input bytes capped at fetch limit; this is not the complete page]"
	}
	return fmt.Sprintf("Title: %s\nURL: %s (HTTP %d)\n\n%s%s", title, rawURL, status, text, capNote)
}

// ---------- recall (global session memory: search/revisit other sessions' ledgers) ----------

func sessionsHome() string {
	home := os.Getenv("TINY_AGENT_HOME")
	if home == "" {
		home = expandUser("~/.tiny-agent")
	}
	return filepath.Join(home, "sessions")
}

// msgText converts message content to plain text (str or parts list).
func msgText(content any) string {
	switch c := content.(type) {
	case string:
		return c
	case []any:
		parts := []string{}
		for _, p := range c {
			m, ok := p.(map[string]any)
			if !ok {
				continue
			}
			if m["type"] == "text" {
				if t, ok := m["text"].(string); ok {
					parts = append(parts, t)
				} else {
					parts = append(parts, "")
				}
			}
		}
		return strings.Join(parts, "\n")
	case []map[string]any:
		parts := []string{}
		for _, m := range c {
			if m["type"] == "text" {
				if t, ok := m["text"].(string); ok {
					parts = append(parts, t)
				} else {
					parts = append(parts, "")
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

func jsonlLines(path string) []string {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	return strings.Split(string(data), "\n")
}

func decodeEventLine(line string) (map[string]any, bool) {
	line = strings.TrimSpace(line)
	if line == "" {
		return nil, false
	}
	var ev map[string]any
	if err := json.Unmarshal([]byte(line), &ev); err != nil {
		return nil, false
	}
	return ev, true
}

func truthy(v any) bool {
	switch x := v.(type) {
	case bool:
		return x
	case string:
		return x != "" && x != "false" && x != "0"
	case float64:
		return x != 0
	case json.Number:
		return x != "0" && x != ""
	case nil:
		return false
	}
	return true
}

func intOf(v any, def int) int {
	switch x := v.(type) {
	case json.Number:
		if n, err := x.Int64(); err == nil {
			return int(n)
		}
		if f, err := x.Float64(); err == nil {
			return int(f)
		}
	case float64:
		return int(x)
	case int:
		return x
	case string:
		if n, err := strconv.Atoi(x); err == nil {
			return n
		}
	}
	return def
}

func strOf(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func recall(args map[string]any, root string) string {
	mode := strOf(args["mode"])
	if mode == "" {
		mode = "search"
	}
	sdir := sessionsHome()
	if st, err := os.Stat(sdir); err != nil || !st.IsDir() {
		return "No sessions directory yet: " + sdir
	}
	entries, _ := os.ReadDir(sdir)
	type sessFile struct {
		name string
		path string
		mt   time.Time
	}
	var files []sessFile
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl") {
			continue
		}
		p := filepath.Join(sdir, e.Name())
		info, err := e.Info()
		if err != nil {
			continue
		}
		files = append(files, sessFile{e.Name(), p, info.ModTime()})
	}
	// mtime desc (Python sorts by getmtime reverse=True)
	for i := 1; i < len(files); i++ {
		for j := i; j > 0 && files[j].mt.After(files[j-1].mt); j-- {
			files[j], files[j-1] = files[j-1], files[j]
		}
	}

	switch mode {
	case "list":
		out := []string{}
		for _, f := range files {
			mtime := f.mt.Format("01-02 15:04")
			rootTag, firstAsk := "", ""
			for _, line := range jsonlLines(f.path) {
				ev, ok := decodeEventLine(line)
				if !ok {
					continue
				}
				if ev["type"] == "meta" && rootTag == "" {
					rootTag = strOf(ev["root"])
				}
				if ev["type"] == "message" {
					if m, ok := ev["message"].(map[string]any); ok {
						if m["role"] == "user" && firstAsk == "" && !truthy(ev["injected"]) {
							ask := strings.Join(strings.Fields(msgText(m["content"])), " ")
							firstAsk = runeTrunc(ask, 80)
							break
						}
					}
				}
			}
			if rootTag == "" {
				rootTag = "?"
			}
			out = append(out, fmt.Sprintf("%s  %s  [%s]  %s", f.name, mtime, rootTag, firstAsk))
		}
		if len(out) == 0 {
			return "(no sessions)"
		}
		return strings.Join(out, "\n")

	case "search":
		query := strings.TrimSpace(strOf(args["query"]))
		if query == "" {
			return "Error: mode=search requires 'query'"
		}
		qRunes := []rune(strings.ToLower(query))
		hits := []string{}
		truncated := false
		for _, f := range files {
			lines := jsonlLines(f.path)
			for i, line := range lines {
				ev, ok := decodeEventLine(line)
				if !ok {
					continue
				}
				if ev["type"] != "message" || truthy(ev["injected"]) {
					continue
				}
				m, _ := ev["message"].(map[string]any)
				if m == nil {
					continue
				}
				role, _ := m["role"].(string)
				if role != "user" && role != "assistant" {
					continue
				}
				text := msgText(m["content"])
				textR := []rune(text)
				lowerR := []rune(strings.ToLower(text))
				pos := indexRunes(lowerR, qRunes)
				if pos < 0 {
					continue
				}
				start := pos - 60
				if start < 0 {
					start = 0
				}
				end := pos + len(qRunes) + 120
				if end > len(textR) {
					end = len(textR)
				}
				excerpt := strings.ReplaceAll(string(textR[start:end]), "\n", " ")
				hits = append(hits, fmt.Sprintf("%s#%d [%s] …%s…", f.name, i, role, excerpt))
				if len(hits) >= 20 {
					truncated = true
					break
				}
			}
			if truncated {
				break
			}
		}
		body := "(no hits)"
		if len(hits) > 0 {
			body = strings.Join(hits, "\n")
		}
		tail := ""
		if truncated {
			tail = "\n(more hits truncated — refine the query)"
		}
		return fmt.Sprintf("hits for '%s' (cap 20):\n%s%s", query, body, tail)

	case "read":
		name := strOf(args["name"])
		if !strings.HasSuffix(name, ".jsonl") || strings.ContainsAny(name, "/\\") || strings.HasPrefix(name, ".") {
			return "Error: invalid session name"
		}
		path := filepath.Join(sdir, name)
		if st, err := os.Stat(path); err != nil || st.IsDir() {
			return "Error: session not found: " + name
		}
		perMsg := intOf(args["max_chars"], 300)
		includeReasoning := truthy(args["reasoning"])
		shown := []string{}
		full := []string{}
		for i, line := range jsonlLines(path) {
			ev, ok := decodeEventLine(line)
			if !ok {
				continue
			}
			if ev["type"] != "message" || truthy(ev["injected"]) {
				continue
			}
			m, _ := ev["message"].(map[string]any)
			if m == nil {
				continue
			}
			role, _ := m["role"].(string)
			var seg string
			switch role {
			case "user":
				t := strings.TrimSpace(msgText(m["content"]))
				if t == "" {
					continue
				}
				seg = fmt.Sprintf("[%d] USER: %s", i, runeTrunc(t, perMsg))
			case "assistant":
				segs := []string{}
				if tcs, ok := m["tool_calls"].([]any); ok {
					for _, tc := range tcs {
						tcm, _ := tc.(map[string]any)
						fn, _ := tcm["function"].(map[string]any)
						fnName, _ := fn["name"].(string)
						if fnName == "" {
							fnName = "?"
						}
						argsStr, _ := fn["arguments"].(string)
						segs = append(segs, fmt.Sprintf("[%d]   → %s(%s)", i, fnName, runeTrunc(argsStr, 120)))
					}
				}
				t := strings.TrimSpace(msgText(m["content"]))
				if t != "" {
					segs = append(segs, fmt.Sprintf("[%d] ASSISTANT: %s", i, runeTrunc(t, perMsg)))
				}
				if includeReasoning {
					if rc, _ := m["reasoning_content"].(string); rc != "" {
						segs = append(segs, fmt.Sprintf("[%d]   (thought) %s", i, runeTrunc(rc, perMsg)))
					}
				}
				if len(segs) == 0 {
					continue
				}
				seg = strings.Join(segs, "\n")
			default:
				continue
			}
			shown = append(shown, seg)
			full = append(full, seg)
		}
		digest := "(empty session)"
		if len(shown) > 0 {
			digest = strings.Join(shown, "\n")
		}
		if runeLen(digest) > 8000 {
			pathO := writeOverflow("recall", strings.Join(full, "\n"), root)
			return runeTrunc(digest, 8000) + fmt.Sprintf("\n\n[digest truncated; full transcript written to %s]", pathO)
		}
		return digest
	}
	return fmt.Sprintf("Error: unknown mode '%s' (use list/search/read)", mode)
}

func indexRunes(haystack, needle []rune) int {
	if len(needle) == 0 {
		return 0
	}
	for i := 0; i+len(needle) <= len(haystack); i++ {
		ok := true
		for j := range needle {
			if haystack[i+j] != needle[j] {
				ok = false
				break
			}
		}
		if ok {
			return i
		}
	}
	return -1
}

// pyQuote formats a name the way Python's repr does for str (single quotes).
func pyQuote(s string) string { return "'" + s + "'" }

func pyTypeName(v any) string {
	switch x := v.(type) {
	case nil:
		return "NoneType"
	case string:
		return "str"
	case bool:
		return "bool"
	case json.Number:
		s := x.String()
		if strings.ContainsAny(s, ".eE") {
			return "float"
		}
		return "int"
	case float64:
		return "float"
	case int:
		return "int"
	case []any:
		return "list"
	case map[string]any:
		return "dict"
	}
	return "object"
}

// RunTool dispatches one tool call synchronously (agent-layer-specific tools live in agent.go).
func RunTool(ctx context.Context, name string, args map[string]any, root string) any {
	switch name {
	case "bash":
		if toolsCustomerMode {
			return "Error: customer mode: bash is disabled ( originals read-only guarantee )"
		}
		cmd, ok := args["command"].(string)
		if !ok {
			return "Error: missing required argument 'command'"
		}
		return RunBash(ctx, cmd, root)
	case "read_file":
		path, ok := args["path"].(string)
		if !ok {
			return "Error: missing required argument 'path'"
		}
		offset := intOf(args["offset"], 1)
		limit := intOf(args["limit"], READ_DEFAULT_LIMIT)
		var charOff, charLim *int
		if v, has := args["char_offset"]; has && v != nil {
			n := intOf(v, 1)
			charOff = &n
		}
		if v, has := args["char_limit"]; has && v != nil {
			n := intOf(v, 4000)
			charLim = &n
		}
		return readFile(path, offset, limit, charOff, charLim, root)
	case "write_file":
		pathVal, ok := args["path"]
		if !ok {
			return "Error: missing required argument 'path'"
		}
		path, ok := pathVal.(string)
		if !ok || path == "" {
			return "Error: path must be a non-empty string"
		}
		contentVal, ok := args["content"]
		if !ok {
			return "Error: missing required argument 'content'"
		}
		content, ok := contentVal.(string)
		if !ok {
			return fmt.Sprintf("Error: content must be a string, got %s", pyTypeName(contentVal))
		}
		return writeFile(path, content, root)
	case "edit_file":
		pathVal, ok := args["path"]
		if !ok {
			return "Error: missing required argument 'path'"
		}
		path, ok := pathVal.(string)
		if !ok || path == "" {
			return "Error: path must be a non-empty string"
		}
		oldVal, ok := args["old_string"]
		if !ok {
			return "Error: missing required argument 'old_string'"
		}
		oldStr, ok := oldVal.(string)
		if !ok {
			return fmt.Sprintf("Error: old_string must be a string, got %s", pyTypeName(oldVal))
		}
		newVal, ok := args["new_string"]
		if !ok {
			return "Error: missing required argument 'new_string'"
		}
		newStr, ok := newVal.(string)
		if !ok {
			return fmt.Sprintf("Error: new_string must be a string, got %s", pyTypeName(newVal))
		}
		return editFile(path, oldStr, newStr, root)
	case "recall":
		return recall(args, root)
	case "view_image":
		imagePath, ok := args["image_path"].(string)
		if !ok {
			return "Error: missing required argument 'image_path'"
		}
		return viewImage(imagePath, root)
	case "web_search":
		query, ok := args["query"].(string)
		if !ok {
			return "Error: missing required argument 'query'"
		}
		return webSearch(query, strOf(args["search_depth"]))
	case "web_fetch":
		u, ok := args["url"].(string)
		if !ok {
			return "Error: missing required argument 'url'"
		}
		return webFetch(u)
	}
	return fmt.Sprintf("Error: unknown tool %s", pyQuote(name))
}

// unused import guard (net/url is used for url parsing helpers in tests of this file)
var _ = url.Parse
