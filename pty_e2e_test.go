package main

// pty_e2e_test.go: port of tests/test_pty_e2e.py — the real CLI subprocess in a PTY
// against a fake OpenAI SSE upstream: first-round task from argv, two fake rounds,
// second-round request snapshot, and the conversation still works after Ctrl+C.

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/creack/pty"
)

type ptyReply struct {
	text  string
	delay time.Duration
}

type ptyUpstream struct {
	mu       sync.Mutex
	replies  []ptyReply
	requests [][]Message
}

func (u *ptyUpstream) reqCount() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.requests)
}

func (u *ptyUpstream) req(n int) []Message {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.requests[n]
}

// sseChoice emits one OpenAI streaming chunk line (content chunk or finish chunk).
func sseChoice(content, finish string) string {
	delta := map[string]any{}
	if content != "" {
		delta["content"] = content
	}
	var fr any
	if finish != "" {
		fr = finish
	}
	obj := map[string]any{"choices": []any{map[string]any{"delta": delta, "finish_reason": fr}}}
	b, _ := json.Marshal(obj)
	return string(b)
}

func TestPTYTwoRoundsAndCtrlC(t *testing.T) {
	if _, err := os.Stat("/dev/ptmx"); err != nil {
		t.Skip("needs PTY")
	}
	up := &ptyUpstream{replies: []ptyReply{
		{"REPLY-ONE", 0}, {"REPLY-TWO", 0}, {"REPLY-THREE", 5 * time.Second}, {"REPLY-FOUR", 0},
	}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Messages []Message `json:"messages"`
		}
		_ = json.Unmarshal(body, &req)
		up.mu.Lock()
		up.requests = append(up.requests, req.Messages)
		var item ptyReply
		if len(up.replies) > 0 {
			item = up.replies[0]
			up.replies = up.replies[1:]
		} else {
			item = ptyReply{text: "(empty)"}
		}
		up.mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		fmt.Fprintf(w, "data: %s\n\n", sseChoice(item.text, ""))
		if flusher != nil {
			flusher.Flush()
		}
		if item.delay > 0 {
			select {
			case <-time.After(item.delay):
			case <-r.Context().Done():
				return
			}
		}
		fmt.Fprintf(w, "data: %s\n\n", sseChoice("", "stop"))
		fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	repo, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	work := t.TempDir()
	bin := filepath.Join(t.TempDir(), "tiny-agent")
	build := exec.Command("go", "build", "-o", bin, ".")
	build.Dir = repo
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build failed: %v\n%s", err, out)
	}

	cmd := exec.Command(bin, "第一轮任务")
	cmd.Dir = work
	cmd.Env = append(os.Environ(),
		"TINY_AGENT_BASE_URL="+srv.URL+"/v1",
		"TINY_AGENT_MODEL=fake",
		"TERM=xterm",
	)
	ptmx, err := pty.StartWithSize(cmd, &pty.Winsize{Rows: 40, Cols: 120})
	if err != nil {
		t.Fatalf("pty start: %v", err)
	}
	defer func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		_ = ptmx.Close()
	}()

	var mu sync.Mutex
	var buf []byte
	pos := 0
	go func() {
		b := make([]byte, 4096)
		for {
			n, rerr := ptmx.Read(b)
			if n > 0 {
				mu.Lock()
				buf = append(buf, b[:n]...)
				mu.Unlock()
			}
			if rerr != nil {
				return
			}
		}
	}()
	waitFor := func(pattern string, timeout time.Duration) {
		t.Helper()
		deadline := time.Now().Add(timeout)
		for {
			mu.Lock()
			s := string(buf)
			if pos <= len(s) {
				if idx := strings.Index(s[pos:], pattern); idx >= 0 {
					pos += idx + len(pattern)
					mu.Unlock()
					return
				}
			}
			mu.Unlock()
			if time.Now().After(deadline) {
				mu.Lock()
				tail := string(buf)
				mu.Unlock()
				if len(tail) > 3000 {
					tail = tail[len(tail)-3000:]
				}
				t.Fatalf("timeout waiting for %q; output so far:\n%s", pattern, tail)
			}
			time.Sleep(50 * time.Millisecond)
		}
	}

	// argv first-round task: reply one arrives
	waitFor("REPLY-ONE", 20*time.Second)
	if up.reqCount() != 1 {
		t.Fatalf("requests after round 1: %d", up.reqCount())
	}
	firstSnapshot := up.req(0)
	foundTask := false
	for _, m := range firstSnapshot {
		if strings.Contains(jsonString(m), "第一轮任务") {
			foundTask = true
		}
	}
	if !foundTask {
		t.Fatalf("first request snapshot missing the argv task")
	}

	// second round: input from REPL, reply two; the request carries the first-round history
	waitFor("you>", 10*time.Second)
	_, _ = ptmx.Write([]byte("第二轮问题\n"))
	waitFor("REPLY-TWO", 15*time.Second)
	if up.reqCount() != 2 {
		t.Fatalf("requests after round 2: %d", up.reqCount())
	}
	second := up.req(1)
	userCount := 0
	hasReplyOne := false
	for _, m := range second {
		if m.Role == "user" {
			userCount++
		}
		if strings.Contains(jsonString(m), "REPLY-ONE") {
			hasReplyOne = true
		}
	}
	if userCount < 2 {
		t.Fatalf("second request should include both rounds' user messages: %d", userCount)
	}
	if !hasReplyOne {
		t.Fatalf("second request should include REPLY-ONE")
	}

	// Ctrl+C lands mid-round (third reply has a 5s delay): interrupts the current round,
	// the session survives, the fourth round still completes normally
	waitFor("you>", 10*time.Second)
	_, _ = ptmx.Write([]byte("第三轮\n"))
	time.Sleep(1 * time.Second)
	_, _ = ptmx.Write([]byte{0x03}) // Ctrl+C interrupts the current round
	time.Sleep(1 * time.Second)
	_, _ = ptmx.Write([]byte("第四轮\n"))
	waitFor("REPLY-FOUR", 15*time.Second)
	if up.reqCount() < 3 {
		t.Fatalf("fourth round did not issue a new request: %d", up.reqCount())
	}
}
