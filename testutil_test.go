package main

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestMain(m *testing.M) {
	// Never let any test touch the real ~/.tiny-agent.
	dir, err := os.MkdirTemp("", "tiny-agent-test-home-")
	if err == nil {
		_ = os.Setenv("TINY_AGENT_HOME", dir)
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// testConfig builds a fresh Config for a test (honours TINY_AGENT_HOME from the env / TestMain).
func testConfig() *Config {
	cfg, err := loadConfig()
	if err != nil {
		panic("testConfig: " + err.Error())
	}
	return cfg
}

// isolateHome gives the test a private TINY_AGENT_HOME (cfg.Home points at it).
func isolateHome(t *testing.T) *Config {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "agent-home")
	t.Setenv("TINY_AGENT_HOME", dir)
	cfg := testConfig()
	if cfg.Home != dir {
		t.Fatalf("isolateHome: cfg.Home = %q, want %q", cfg.Home, dir)
	}
	return cfg
}

// ---------- chunk builders ----------

func contentChunk(text string) *Chunk {
	return &Chunk{Choices: []ChunkChoice{{Delta: ChunkDelta{Content: text}}}}
}

func contentChunkFinish(text, finish string) *Chunk {
	return &Chunk{Choices: []ChunkChoice{{Delta: ChunkDelta{Content: text}, FinishReason: finish}}}
}

func finishChunk(reason string) *Chunk {
	return &Chunk{Choices: []ChunkChoice{{FinishReason: reason}}}
}

func reasoningChunk(text, field string) *Chunk {
	d := ChunkDelta{}
	if field == "reasoning_content" {
		d.ReasoningContent = text
	} else {
		d.Reasoning = text
	}
	return &Chunk{Choices: []ChunkChoice{{Delta: d}}}
}

func reasoningDetailsChunk(details []any) *Chunk {
	return &Chunk{Choices: []ChunkChoice{{Delta: ChunkDelta{ReasoningDetails: details}}}}
}

func tcChunk(index int, name, arguments, callID string) *Chunk {
	return &Chunk{Choices: []ChunkChoice{{Delta: ChunkDelta{
		ToolCalls: []ChunkToolCall{{Index: index, ID: callID, Name: name, Arguments: arguments}},
	}}}}
}

func usageChunk(prompt, completion int) *Chunk {
	return &Chunk{Usage: &Usage{Prompt: prompt, Completion: completion}}
}

// ---------- fake streaming client ----------

type scriptedStream struct {
	ctx    context.Context
	chunks []*Chunk
	i      int
	delay  time.Duration
	closed bool
}

func (s *scriptedStream) Next() (*Chunk, error) {
	if s.delay > 0 {
		select {
		case <-time.After(s.delay):
		case <-s.ctx.Done():
			return nil, s.ctx.Err()
		}
	}
	if s.ctx != nil && s.ctx.Err() != nil {
		return nil, s.ctx.Err()
	}
	if s.i >= len(s.chunks) {
		return nil, io.EOF
	}
	ch := s.chunks[s.i]
	s.i++
	return ch, nil
}

func (s *scriptedStream) Close() error {
	s.closed = true
	return nil
}

type fakeChatClient struct {
	mu        sync.Mutex
	responses [][]*Chunk
	calls     []ChatRequest
	delay     time.Duration
	hook      func(n int, req ChatRequest, ctx context.Context) (Stream, error)
	n         int
}

func newFakeClient(responses ...[]*Chunk) *fakeChatClient {
	return &fakeChatClient{responses: responses}
}

func (f *fakeChatClient) CreateStream(ctx context.Context, req ChatRequest) (Stream, error) {
	f.mu.Lock()
	cp := make([]Message, len(req.Messages))
	copy(cp, req.Messages)
	rec := req
	rec.Messages = cp
	f.calls = append(f.calls, rec)
	f.n++
	n := f.n
	hook := f.hook
	var resp []*Chunk
	if len(f.responses) > 0 {
		resp = f.responses[0]
		f.responses = f.responses[1:]
	}
	delay := f.delay
	f.mu.Unlock()
	if hook != nil {
		return hook(n, req, ctx)
	}
	return &scriptedStream{ctx: ctx, chunks: resp, delay: delay}, nil
}

func (f *fakeChatClient) Call(n int) ChatRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls[n]
}

func (f *fakeChatClient) NumCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

// ---------- fake IO ----------

type fakeIO struct {
	lines  []string
	steers [][]string
}

func newFakeIO() *fakeIO { return &fakeIO{} }

func newFakeIOWithSteers(steers ...[]string) *fakeIO { return &fakeIO{steers: steers} }

func (f *fakeIO) Write(text, style string) { f.lines = append(f.lines, text) }
func (f *fakeIO) Delta(text, kind string)  {}
func (f *fakeIO) DeltaEnd()                {}
func (f *fakeIO) SettleDelta(route string) {}
func (f *fakeIO) ShowsReasoning() bool     { return true }
func (f *fakeIO) TakeSteers() []string {
	if len(f.steers) == 0 {
		return nil
	}
	s := f.steers[0]
	f.steers = f.steers[1:]
	return s
}
func (f *fakeIO) PendingSteers() int { return len(f.steers) }
func (f *fakeIO) AddSteer(text string) {
	f.steers = append(f.steers, []string{text})
}
func (f *fakeIO) SetRunning(bool) {}
func (f *fakeIO) Shutdown()       {}

func (f *fakeIO) hasLine(substr string) bool {
	for _, l := range f.lines {
		if strings.Contains(l, substr) {
			return true
		}
	}
	return false
}

func (f *fakeIO) hasLineAll(substrs ...string) bool {
	for _, l := range f.lines {
		ok := true
		for _, s := range substrs {
			if !strings.Contains(l, s) {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

// newPrintIOBuffer builds a printIO writing to in-memory buffers.
func newPrintIOBuffer() (*printIO, *bytes.Buffer, *bytes.Buffer) {
	out := &bytes.Buffer{}
	errb := &bytes.Buffer{}
	return &printIO{out: out, err: errb}, out, errb
}

// ---------- misc test helpers ----------

// runGoTurn runs one plain turn ("go") against a fresh session rooted at the cwd.
func runGoTurn(t *testing.T, cfg *Config, client ChatClient) *Session {
	t.Helper()
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	return sess
}

func messageByRole(msgs []Message, role string) []Message {
	out := []Message{}
	for _, m := range msgs {
		if m.Role == role {
			out = append(out, m)
		}
	}
	return out
}

func rolesOf(msgs []Message) []string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = m.Role
	}
	return out
}

func contentOfAny(m Message) string {
	if len(m.Content.Parts) > 0 {
		return m.Content.PlainText()
	}
	return m.Content.Text
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
