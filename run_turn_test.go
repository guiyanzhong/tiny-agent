package main

// run_turn_test.go: port of tests/test_run_turn.py — run_turn integration tests with a fake streaming client.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// ---------- basic flows ----------

func TestParallelToolCallsThenFinalText(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "AAA")
	mustWrite(t, "b.txt", "BBB")
	client := newFakeClient(
		[]*Chunk{
			tcChunk(0, "read_file", `{"path": "a.txt"}`, "call_a"),
			tcChunk(1, "read_file", `{"path": "b.txt"}`, "call_b"),
			usageChunk(100, 10),
		},
		[]*Chunk{contentChunk("done."), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	msgs := sess.Messages
	if !equalStrings(rolesOf(msgs), []string{"system", "user", "assistant", "tool", "tool", "assistant"}) {
		t.Fatalf("roles: %v", rolesOf(msgs))
	}
	toolMsgs := messageByRole(msgs, "tool")
	if len(toolMsgs) != 2 || toolMsgs[0].ToolCallID != "call_a" || toolMsgs[1].ToolCallID != "call_b" {
		t.Fatalf("tool ids: %v", toolMsgs)
	}
	if !strings.Contains(contentOfAny(toolMsgs[0]), "AAA") || !strings.Contains(contentOfAny(toolMsgs[1]), "BBB") {
		t.Fatalf("tool contents: %q | %q", contentOfAny(toolMsgs[0]), contentOfAny(toolMsgs[1]))
	}
	if contentOfAny(msgs[len(msgs)-1]) != "done." {
		t.Fatalf("final: %q", contentOfAny(msgs[len(msgs)-1]))
	}
}

func TestBadJSONToolCallReturnsErrorMessage(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", "{broken json", "c1"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("ok"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	if !strings.Contains(contentOfAny(sess.Messages[3]), "not valid JSON") {
		t.Fatalf("bad json receipt: %q", contentOfAny(sess.Messages[3]))
	}
}

func TestReasoningIsEchoedInAssistantHistoryAfterToolCall(t *testing.T) {
	cases := []struct {
		baseURL   string
		field     string
		echoField string
	}{
		{"https://openrouter.ai/api/v1", "reasoning", "reasoning"},
		{"https://api.deepseek.com/v1", "reasoning_content", "reasoning_content"},
	}
	for _, c := range cases {
		t.Run(c.field, func(t *testing.T) {
			t.Chdir(t.TempDir())
			cfg := testConfig()
			cfg.BaseURL = c.baseURL
			cfg.Model = "test-model"
			mustWrite(t, "a.txt", "AAA")
			thought := "I should inspect the file first"
			client := newFakeClient(
				[]*Chunk{reasoningChunk(thought, c.field), tcChunk(0, "read_file", `{"path": "a.txt"}`, "call_reasoning"), usageChunk(100, 10)},
				[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
			)
			sess := runGoTurn(t, cfg, client)
			assistant := sess.Messages[2]
			sentAssistant := client.Call(1).Messages[2]
			switch c.echoField {
			case "reasoning":
				if assistant.Reasoning != thought || sentAssistant.Reasoning != thought {
					t.Fatalf("reasoning: %q / sent %q", assistant.Reasoning, sentAssistant.Reasoning)
				}
				if assistant.ReasoningContent != "" || sentAssistant.ReasoningContent != "" {
					t.Fatalf("reasoning_content should be absent")
				}
			case "reasoning_content":
				if assistant.ReasoningContent != thought || sentAssistant.ReasoningContent != thought {
					t.Fatalf("reasoning_content: %q / sent %q", assistant.ReasoningContent, sentAssistant.ReasoningContent)
				}
				if assistant.Reasoning != "" || sentAssistant.Reasoning != "" {
					t.Fatalf("reasoning should be absent")
				}
			}
		})
	}
}

func TestOpenRouterReasoningDetailsAreEchoedWithoutFlattening(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.BaseURL = "https://openrouter.ai/api/v1"
	cfg.Model = "test-model"
	mustWrite(t, "a.txt", "AAA")
	details := []any{
		map[string]any{"type": "reasoning.text", "text": "I should inspect the file first", "signature": "sig"},
		map[string]any{"type": "reasoning.encrypted", "data": "opaque"},
	}
	client := newFakeClient(
		[]*Chunk{reasoningDetailsChunk(details), tcChunk(0, "read_file", `{"path": "a.txt"}`, "call_details"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, cfg, client)
	assistant := sess.Messages[2]
	if jsonString(assistant.ReasoningDetails) != jsonString(details) {
		t.Fatalf("reasoning_details: %s", jsonString(assistant.ReasoningDetails))
	}
	if assistant.Reasoning != "" || assistant.ReasoningContent != "" {
		t.Fatalf("reasoning must not be flattened")
	}
	sent := client.Call(1).Messages[2]
	if jsonString(sent.ReasoningDetails) != jsonString(details) {
		t.Fatalf("sent reasoning_details: %s", jsonString(sent.ReasoningDetails))
	}
}

func TestViewImageMultimodalReturnsContentParts(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.ConfigureTools(true, false, "")
	img := filepath.Join(t.TempDir(), "red.png")
	makeTestPNG(t, img)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "view_image", toolArgs(map[string]any{"image_path": img}), "c_img"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("a red square"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, cfg, client)
	toolMsg := messageByRole(sess.Messages, "tool")[0]
	parts := toolMsg.Content.Parts
	kinds := map[string]bool{}
	for _, p := range parts {
		kinds[p.Type] = true
	}
	if !kinds["text"] || !kinds["image_url"] {
		t.Fatalf("kinds: %v", kinds)
	}
	for _, p := range parts {
		if p.Type == "image_url" {
			if url := p.ImageURL.URL; !strings.HasPrefix(url, "data:image/") {
				t.Fatalf("url: %q", url)
			}
		}
	}
}

func TestSpawnSubagentReturnsSummary(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "spawn_subagent", `{"task": "count files", "context": "ctx"}`, "c_sub"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("sub result: 2 files"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("final"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	toolMsg := messageByRole(sess.Messages, "tool")[0]
	if !strings.Contains(contentOfAny(toolMsg), "sub result: 2 files") {
		t.Fatalf("subagent summary: %q", contentOfAny(toolMsg))
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "final" {
		t.Fatalf("final: %q", contentOfAny(sess.Messages[len(sess.Messages)-1]))
	}
}

// ---------- compact ----------

func TestAutoCompactWritesNotesMd(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.CtxBudget = 100
	cfg.AutoCompact = true
	mustWrite(t, "f.txt", "x")
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path": "f.txt"}`, "c0"), usageChunk(60, 10)},
		[]*Chunk{contentChunk("SNAPSHOT: task=x, next=y\nSNAPSHOT_COMPLETE"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, cfg, client)
	if _, err := os.Stat("NOTES.md"); err != nil {
		t.Fatalf("NOTES.md missing: %v", err)
	}
	if got := mustRead(t, "NOTES.md"); !strings.Contains(got, "SNAPSHOT") {
		t.Fatalf("NOTES.md: %q", got)
	}
	found := false
	for _, m := range sess.Messages {
		if m.Role == "user" && strings.Contains(contentOfAny(m), "state snapshot") {
			found = true
		}
	}
	if !found {
		t.Fatalf("compact instruction not injected as a user message")
	}
}

func TestManualCompactOmitsTools(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient([]*Chunk{contentChunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if client.Call(0).Tools != nil {
		t.Fatalf("compact iteration must send no tools")
	}
	if got := mustRead(t, "NOTES.md"); !strings.Contains(got, "SNAPSHOT") {
		t.Fatalf("NOTES.md: %q", got)
	}
}

func TestCompactEmptyReplyRetries(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{contentChunk(""), usageChunk(100, 10)},
		[]*Chunk{contentChunk("SNAPSHOT-2\nSNAPSHOT_COMPLETE"), usageChunk(100, 10)},
	)
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if got := mustRead(t, "NOTES.md"); !strings.Contains(got, "SNAPSHOT-2") {
		t.Fatalf("NOTES.md: %q", got)
	}
	if client.NumCalls() != 2 {
		t.Fatalf("calls: %d", client.NumCalls())
	}
}

func TestCompactLengthTruncationPreservesPreviousNotes(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "NOTES.md", "GOOD-SNAPSHOT")
	io := newFakeIO()
	client := newFakeClient([]*Chunk{contentChunkFinish("PARTIAL", "length"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, io, true)
	if got := mustRead(t, "NOTES.md"); got != "GOOD-SNAPSHOT" {
		t.Fatalf("NOTES.md overwritten: %q", got)
	}
	if !io.hasLine("truncated") {
		t.Fatalf("expected truncated line")
	}
	if io.hasLine("compact done") {
		t.Fatalf("must not claim compact done")
	}
}

func TestCompactMissingFinishWithCompletionMarkerIsCompatible(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient([]*Chunk{contentChunk("SNAPSHOT-no-finish\nSNAPSHOT_COMPLETE"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if got := mustRead(t, "NOTES.md"); !strings.Contains(got, "SNAPSHOT-no-finish") {
		t.Fatalf("NOTES.md: %q", got)
	}
}

func TestCompactMissingFinishWithoutMarkerPreservesPreviousNotes(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.AutoCompactMaxIter = 1
	mustWrite(t, "NOTES.md", "GOOD-SNAPSHOT")
	client := newFakeClient([]*Chunk{contentChunk("PARTIAL-NO-MARKER"), usageChunk(100, 10)})
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if got := mustRead(t, "NOTES.md"); got != "GOOD-SNAPSHOT" {
		t.Fatalf("NOTES.md: %q", got)
	}
	if client.NumCalls() != 1 {
		t.Fatalf("calls: %d", client.NumCalls())
	}
}

func TestCompactEmptyReplyExhaustionPreservesPreviousNotes(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.AutoCompactMaxIter = 1
	mustWrite(t, "NOTES.md", "GOOD-SNAPSHOT")
	client := newFakeClient([]*Chunk{contentChunk(""), usageChunk(100, 10)})
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if got := mustRead(t, "NOTES.md"); got != "GOOD-SNAPSHOT" {
		t.Fatalf("NOTES.md: %q", got)
	}
}

func TestCompactWriteFailurePreservesPreviousNotes(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	mustWrite(t, "NOTES.md", "GOOD-SNAPSHOT")
	if err := os.Chmod(dir, 0o500); err != nil {
		t.Skipf("chmod: %v", err)
	}
	defer os.Chmod(dir, 0o755)
	io := newFakeIO()
	client := newFakeClient([]*Chunk{contentChunk("NEW-SNAPSHOT\nSNAPSHOT_COMPLETE"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), dir)
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, io, true)
	if got := mustRead(t, "NOTES.md"); got != "GOOD-SNAPSHOT" {
		t.Fatalf("NOTES.md: %q", got)
	}
	if !io.hasLine("failed to write NOTES.md") {
		t.Fatalf("expected write failure line; lines=%v", io.lines)
	}
}

func TestCompactStreamErrorPreservesPreviousNotes(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.AutoCompactMaxIter = 1
	mustWrite(t, "NOTES.md", "GOOD-SNAPSHOT")
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, ctx context.Context) (Stream, error) {
		return nil, &apiError{kind: "APIError", msg: "stream interrupted"}
	}
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if got := mustRead(t, "NOTES.md"); got != "GOOD-SNAPSHOT" {
		t.Fatalf("NOTES.md: %q", got)
	}
}

func TestTruncatedToolCallsAreNotExecuted(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient([]*Chunk{
		tcChunk(0, "write_file", `{"path":"b.txt","content":"x"}`, "c_write"),
		finishChunk("length"),
		usageChunk(100, 10),
	})
	sess := runGoTurn(t, testConfig(), client)
	if _, err := os.Stat("b.txt"); err == nil {
		t.Fatalf("truncated tool call must not execute")
	}
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 1 {
		t.Fatalf("tool receipts: %d", len(toolMsgs))
	}
	if !strings.Contains(contentOfAny(toolMsgs[0]), "not executed") {
		t.Fatalf("receipt: %q", contentOfAny(toolMsgs[0]))
	}
	if client.NumCalls() != 1 {
		t.Fatalf("calls: %d", client.NumCalls())
	}
}

func TestTrimNotesForResumePreservesHeadAndTail(t *testing.T) {
	notes := "HEAD\n" + strings.Repeat("middle\n", 1000) + "NEXT: close the ledger"
	out := trimNotesForResume(notes, 1000)
	if runeLen(out) > 1000 {
		t.Fatalf("too long: %d", runeLen(out))
	}
	if !strings.Contains(out, "HEAD") || !strings.Contains(out, "NEXT: close the ledger") {
		t.Fatalf("head/tail lost: %q", out)
	}
	if !strings.Contains(out, "middle omitted") {
		t.Fatalf("omission marker missing: %q", out)
	}
}

// ---------- REPL / status ----------

type fakeReplInput struct {
	inputs  []string
	prompts []string
	sigCh   chan os.Signal
}

func newFakeReplInput(inputs ...string) *fakeReplInput {
	return &fakeReplInput{inputs: inputs, sigCh: make(chan os.Signal, 1)}
}

func (f *fakeReplInput) Prompt(prompt string) (string, bool) {
	f.prompts = append(f.prompts, prompt)
	if len(f.inputs) == 0 {
		return "", false
	}
	line := f.inputs[0]
	f.inputs = f.inputs[1:]
	return line, true
}

func (f *fakeReplInput) Signals() <-chan os.Signal { return f.sigCh }

func TestNewReportsNotesRestoreOnlyWhenNotesExist(t *testing.T) {
	cfg := isolateHome(t)
	t.Chdir(t.TempDir())
	logger := &SessionLogger{Dir: cfg.Home, Enabled: false}
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Logger = logger
	io1 := newFakeIO()
	replLoop(nil, sess, io1, newFakeReplInput("/new", "/exit"), "sys")
	if !io1.hasLine("no recoverable NOTES.md found") {
		t.Fatalf("expected no-notes line: %v", io1.lines)
	}
	if io1.hasLine("restored from NOTES.md") {
		t.Fatalf("must not claim restore")
	}
	mustWrite(t, "NOTES.md", "NEXT: continue here\nSNAPSHOT_COMPLETE")
	io2 := newFakeIO()
	replLoop(nil, sess, io2, newFakeReplInput("/new", "/exit"), "sys")
	if !io2.hasLine("restored from NOTES.md") {
		t.Fatalf("expected restore line: %v", io2.lines)
	}
}

func TestLLMErrorPreservesStatus(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, ctx context.Context) (Stream, error) {
		return nil, &apiError{kind: "APIError", msg: "boom 500"}
	}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Status.PromptTokens = 4321
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	if sess.Status.PromptTokens != 4321 {
		t.Fatalf("status zeroed: %d", sess.Status.PromptTokens)
	}
	for _, m := range sess.Messages {
		if m.Role == "assistant" {
			t.Fatalf("pseudo error message entered the session")
		}
	}
}

// ---------- steering ----------

func TestSteerInjectedAtIterationBoundary(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "AAA")
	io := newFakeIOWithSteers([]string{}, []string{"顺便看下 b.txt"})
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path": "a.txt"}`, "call_a"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done."), usageChunk(100, 10)},
	)
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", io, false)
	msgs := sess.Messages
	if !equalStrings(rolesOf(msgs), []string{"system", "user", "assistant", "tool", "user", "assistant"}) {
		t.Fatalf("roles: %v", rolesOf(msgs))
	}
	if contentOfAny(msgs[4]) != "顺便看下 b.txt" {
		t.Fatalf("steer message: %q", contentOfAny(msgs[4]))
	}
}

type tailSteerClient struct {
	inner *fakeChatClient
	io    *fakeIO
	n     int
}

func (c *tailSteerClient) CreateStream(ctx context.Context, req ChatRequest) (Stream, error) {
	c.n++
	s, err := c.inner.CreateStream(ctx, req)
	if c.n == 1 {
		c.io.AddSteer("顺便看下 b.txt") // the user steers during the closing stream of the 1st call
	}
	return s, err
}

func TestTailSteerContinuesRun(t *testing.T) {
	t.Chdir(t.TempDir())
	io := newFakeIO()
	client := &tailSteerClient{
		inner: newFakeClient(
			[]*Chunk{contentChunk("done."), usageChunk(100, 10)},
			[]*Chunk{contentChunk("b.txt: AAA"), usageChunk(100, 10)},
		),
		io: io,
	}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", io, false)
	msgs := sess.Messages
	if !equalStrings(rolesOf(msgs), []string{"system", "user", "assistant", "user", "assistant"}) {
		t.Fatalf("roles: %v", rolesOf(msgs))
	}
	if contentOfAny(msgs[3]) != "顺便看下 b.txt" {
		t.Fatalf("tail steer message: %q", contentOfAny(msgs[3]))
	}
	if io.PendingSteers() != 0 {
		t.Fatalf("steer queue not drained: %d", io.PendingSteers())
	}
}

func TestSteerDrainedAtRunEnd(t *testing.T) {
	t.Chdir(t.TempDir())
	io := newFakeIO()
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, ctx context.Context) (Stream, error) {
		io.AddSteer("先别动了") // arrives during the call; then the run is cancelled
		return nil, &apiError{kind: "APIError", msg: "cancelled"}
	}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", io, false)
	last := sess.Messages[len(sess.Messages)-1]
	if contentOfAny(last) != "先别动了" {
		t.Fatalf("steer not committed at run end: %q", contentOfAny(last))
	}
	if io.PendingSteers() != 0 {
		t.Fatalf("steer queue not drained")
	}
}

func TestCancelBetweenToolCalls(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "aaa")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls := 0
	sess := NewSession(testConfig(), "")
	sess.dispatch = func(c context.Context, client ChatClient, name string, args map[string]any, out IO, session *Session) any {
		calls++
		if calls >= 2 {
			cancel() // cancellation lands while the second tool runs
		}
		return "r"
	}
	tcs := []ToolCall{
		tcOf("c0", "read_file", `{"path":"a.txt"}`),
		tcOf("c1", "write_file", `{"path":"b.txt","content":"x"}`),
	}
	var results []Message
	status := runToolCalls(ctx, nil, sess.Cfg, tcs, map[string]int{}, func(m Message) { results = append(results, m) }, newFakeIO(), sess)
	if status != "interrupted" {
		t.Fatalf("status = %s", status)
	}
	if len(results) != 2 || results[0].ToolCallID != "c0" || results[1].ToolCallID != "c1" {
		t.Fatalf("ids: %v", results)
	}
	if contentOfAny(results[0]) != "r" {
		t.Fatalf("first result: %q", contentOfAny(results[0]))
	}
	if !strings.Contains(contentOfAny(results[1]), "interrupted") {
		t.Fatalf("second result: %q", contentOfAny(results[1]))
	}
}

func TestDirectShellTimeoutShowsPartialOutput(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.ShellTimeout = 200 * time.Millisecond
	io := newFakeIO()
	command := "echo ready; bash -c 'sleep 0.8; echo late > direct-late.txt' & sleep 5"
	t0 := time.Now()
	shellDirect(context.Background(), cfg, command, io)
	if time.Since(t0) > 1500*time.Millisecond {
		t.Fatalf("too slow: %v", time.Since(t0))
	}
	if !io.hasLine("ready") {
		t.Fatalf("partial output missing: %v", io.lines)
	}
	if !io.hasLineAll("command timed out", "process tree stopped") {
		t.Fatalf("timeout notice missing: %v", io.lines)
	}
	time.Sleep(900 * time.Millisecond)
	if _, err := os.Stat("direct-late.txt"); err == nil {
		t.Fatalf("late write happened after timeout")
	}
}

type cancelOnSecondNextStream struct {
	cancel context.CancelFunc
	chunks []*Chunk
	n      int
}

func (s *cancelOnSecondNextStream) Next() (*Chunk, error) {
	s.n++
	if s.n == 2 {
		s.cancel()
		return nil, context.Canceled
	}
	if s.n > len(s.chunks) {
		return nil, io.EOF
	}
	return s.chunks[s.n-1], nil
}

func (s *cancelOnSecondNextStream) Close() error { return nil }

func TestCancelMidStreamInterrupts(t *testing.T) {
	t.Chdir(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, c context.Context) (Stream, error) {
		return &cancelOnSecondNextStream{cancel: cancel, chunks: []*Chunk{contentChunk("partial "), contentChunk("rest")}}, nil
	}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(ctx, client, sess, "go", newFakeIO(), false)
	if !equalStrings(rolesOf(sess.Messages), []string{"system", "user"}) {
		t.Fatalf("half-written assistant message must be discarded: %v", rolesOf(sess.Messages))
	}
}

// ---------- tool protocol: argument validation, receipts, duplicates ----------

func TestBashEmptyObjectArgsGetsErrorReceipt(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "bash", "{}", "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 1 || toolMsgs[0].ToolCallID != "c0" {
		t.Fatalf("receipts: %v", toolMsgs)
	}
	if !strings.Contains(contentOfAny(toolMsgs[0]), "command") {
		t.Fatalf("receipt: %q", contentOfAny(toolMsgs[0]))
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "done" {
		t.Fatalf("final: %q", contentOfAny(sess.Messages[len(sess.Messages)-1]))
	}
}

func TestArrayArgsGetErrorReceiptNotCrash(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", "[]", "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 1 || !strings.Contains(contentOfAny(toolMsgs[0]), "object") {
		t.Fatalf("receipt: %v", toolMsgs)
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "done" {
		t.Fatalf("final")
	}
}

func TestWriteThenInvalidBashBothGetReceipts(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{
			tcChunk(0, "write_file", `{"path":"w.txt","content":"x"}`, "c0"),
			tcChunk(1, "bash", "{}", "c1"),
			usageChunk(100, 10),
		},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	if got := mustRead(t, "w.txt"); got != "x" {
		t.Fatalf("content: %q", got)
	}
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 2 || toolMsgs[0].ToolCallID != "c0" || toolMsgs[1].ToolCallID != "c1" {
		t.Fatalf("receipts: %v", toolMsgs)
	}
	if !strings.HasPrefix(contentOfAny(toolMsgs[0]), "Wrote ") {
		t.Fatalf("first receipt: %q", contentOfAny(toolMsgs[0]))
	}
	if !strings.Contains(contentOfAny(toolMsgs[1]), "command") {
		t.Fatalf("second receipt: %q", contentOfAny(toolMsgs[1]))
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "done" {
		t.Fatalf("final")
	}
}

func TestMissingRequiredArgGetsErrorReceipt(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "load_skill", "{}", "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 1 || !strings.Contains(contentOfAny(toolMsgs[0]), "name") {
		t.Fatalf("receipt: %v", toolMsgs)
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "done" {
		t.Fatalf("final")
	}
}

func TestToolCrashStillProducesReceipt(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "bash", `{"command":"echo hi"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.dispatch = func(c context.Context, client ChatClient, name string, args map[string]any, out IO, session *Session) any {
		panic("executor exploded")
	}
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 1 || !strings.Contains(contentOfAny(toolMsgs[0]), "executor exploded") {
		t.Fatalf("receipt: %v", toolMsgs)
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "done" {
		t.Fatalf("final")
	}
}

func TestRepeatWriteBlockedBeforeLimitExecution(t *testing.T) {
	t.Chdir(t.TempDir())
	root, _ := os.Getwd()
	cfg := testConfig()
	cfg.RepeatLimit = 3
	args := `{"path": "w.txt", "content": "x"}`
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", args, "c0"), usageChunk(100, 10)},
		[]*Chunk{tcChunk(0, "write_file", args, "c1"), usageChunk(100, 10)},
		[]*Chunk{tcChunk(0, "write_file", args, "c2"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("unreachable"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	// side effects = REPEAT_LIMIT - 1: the third call is intercepted before execution
	rows := ListDeliverables(root)
	if len(rows) != 2 {
		t.Fatalf("writes executed: %d (want 2)", len(rows))
	}
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 3 {
		t.Fatalf("tool receipts: %d", len(toolMsgs))
	}
	if !strings.Contains(contentOfAny(toolMsgs[2]), "repeated") {
		t.Fatalf("third receipt: %q", contentOfAny(toolMsgs[2]))
	}
	if sess.Messages[len(sess.Messages)-1].Role != "tool" {
		t.Fatalf("runaway should hand back control with no final text")
	}
}

func TestRepeatReadStillExecutesBeforeLimit(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "AAA")
	cfg := testConfig()
	cfg.RepeatLimit = 3
	args := `{"path":"a.txt"}`
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", args, "c0"), usageChunk(100, 10)},
		[]*Chunk{tcChunk(0, "read_file", args, "c1"), usageChunk(100, 10)},
		[]*Chunk{tcChunk(0, "read_file", args, "c2"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	toolMsgs := messageByRole(sess.Messages, "tool")
	if len(toolMsgs) != 3 {
		t.Fatalf("receipts: %d", len(toolMsgs))
	}
	if !strings.Contains(contentOfAny(toolMsgs[0]), "AAA") || !strings.Contains(contentOfAny(toolMsgs[1]), "AAA") {
		t.Fatalf("first two reads should execute")
	}
	if strings.Contains(contentOfAny(toolMsgs[2]), "AAA") {
		t.Fatalf("third read should be blocked")
	}
}

// ---------- recovery: missing receipts ----------

func tcWithArgs(id string) ToolCall {
	return ToolCall{ID: id, Type: "function", Function: ToolCallFunction{Name: "write_file", Arguments: `{"path":"w.txt","content":"x"}`}}
}

func TestRepairMissingReceiptsInsertsUnknownMarker(t *testing.T) {
	msgs := []Message{
		{Role: "system", Content: TextContent("s")},
		{Role: "user", Content: TextContent("u")},
		{Role: "assistant", ToolCalls: []ToolCall{tcWithArgs("c0"), tcWithArgs("c1")}},
		{Role: "tool", ToolCallID: "c0", Content: TextContent("Wrote w.txt")},
		{Role: "user", Content: TextContent("next")},
	}
	out, n := repairMissingReceipts(msgs)
	if n != 1 {
		t.Fatalf("n = %d", n)
	}
	if !equalStrings(rolesOf(out), []string{"system", "user", "assistant", "tool", "tool", "user"}) {
		t.Fatalf("roles: %v", rolesOf(out))
	}
	inserted := out[4]
	if inserted.ToolCallID != "c1" {
		t.Fatalf("inserted id: %q", inserted.ToolCallID)
	}
	if !strings.Contains(contentOfAny(inserted), "unknown") ||
		!strings.Contains(strings.ToLower(contentOfAny(inserted)), "verify") {
		t.Fatalf("inserted content: %q", contentOfAny(inserted))
	}
}

func TestRepairMissingReceiptsCompleteBatchIsNoop(t *testing.T) {
	msgs := []Message{
		{Role: "assistant", ToolCalls: []ToolCall{tcWithArgs("c0")}},
		{Role: "tool", ToolCallID: "c0", Content: TextContent("ok")},
	}
	out, n := repairMissingReceipts(msgs)
	if n != 0 || len(out) != 2 {
		t.Fatalf("n=%d len=%d", n, len(out))
	}
}

func TestRepairMissingReceiptsHandlesCrashBeforeAnyReceipt(t *testing.T) {
	msgs := []Message{
		{Role: "assistant", ToolCalls: []ToolCall{tcWithArgs("c0"), tcWithArgs("c1")}},
	}
	out, n := repairMissingReceipts(msgs)
	if n != 2 {
		t.Fatalf("n = %d", n)
	}
	if len(out) != 3 || out[1].ToolCallID != "c0" || out[2].ToolCallID != "c1" {
		t.Fatalf("ids: %v", out)
	}
	for _, m := range out[1:] {
		if !strings.Contains(contentOfAny(m), "unknown") {
			t.Fatalf("marker: %q", contentOfAny(m))
		}
	}
}

func TestResumeMarksUnknownToolResults(t *testing.T) {
	t.Chdir(t.TempDir())
	isolateHome(t)
	sessDir := filepath.Join(t.TempDir(), "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(sessDir, "session-broken.jsonl")
	events := []map[string]any{
		{"type": "meta", "ts": 1, "model": "m"},
		{"type": "message", "message": map[string]any{"role": "system", "content": "s"}},
		{"type": "message", "message": map[string]any{"role": "user", "content": "do it"}},
		{"type": "message", "message": map[string]any{"role": "assistant", "content": nil,
			"tool_calls": []any{
				map[string]any{"id": "c0", "type": "function", "function": map[string]any{"name": "write_file", "arguments": "{}"}},
				map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "write_file", "arguments": "{}"}},
			}}},
		{"type": "message", "message": map[string]any{"role": "tool", "tool_call_id": "c0", "content": "Wrote w.txt"}},
	}
	var sb strings.Builder
	for _, ev := range events {
		b, _ := json.Marshal(ev)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	logger := &SessionLogger{Dir: t.TempDir(), Enabled: false}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Logger = logger
	io := newFakeIO()
	replLoop(nil, sess, io, newFakeReplInput("/resume "+path, "/exit"), "sys")
	if !io.hasLine("unknown") {
		t.Fatalf("resume warning missing: %v", io.lines)
	}
}

// ---------- send view repair ----------

func TestBrokenHistoryToolArgsFixedInSendViewOnly(t *testing.T) {
	t.Chdir(t.TempDir())
	broken := `{"path":"NOTES.md","content":"# 报告…`
	client := newFakeClient([]*Chunk{contentChunk("ok"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{
		{Role: "system", Content: TextContent("sys")},
		{Role: "assistant", ToolCalls: []ToolCall{{
			ID: "c1", Type: "function",
			Function: ToolCallFunction{Name: "write_file", Arguments: broken},
		}}},
		{Role: "tool", ToolCallID: "c1", Content: TextContent("err")},
	}
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	if sess.Messages[1].ToolCalls[0].Function.Arguments != broken {
		t.Fatalf("in-memory history must not be rewritten")
	}
	sent := client.Call(0).Messages
	if sent[1].ToolCalls[0].Function.Arguments != "{}" {
		t.Fatalf("send view not repaired: %q", sent[1].ToolCalls[0].Function.Arguments)
	}
	clean := []Message{{Role: "system", Content: TextContent("sys")}}
	view := fixedHistoryView(clean, newFakeIO())
	if &view[0] != &clean[0] {
		t.Fatalf("clean history should be returned zero-copy")
	}
}

// ---------- logger write failures visible ----------

func TestLoggerWriteFailureIsVisible(t *testing.T) {
	t.Chdir(t.TempDir())
	logger := &SessionLogger{Dir: t.TempDir(), Enabled: true}
	logger.Start(testConfig(), "sys", "")
	logger.Path = filepath.Join(t.TempDir(), "gone", "session-x.jsonl") // directory doesn't exist
	io := newFakeIO()
	client := newFakeClient([]*Chunk{contentChunk("hi"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Logger = logger
	RunTurn(context.Background(), client, sess, "go", io, false)
	if !io.hasLine("not persisted") {
		t.Fatalf("log failure not visible: %v", io.lines)
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "hi" {
		t.Fatalf("conversation must not be affected")
	}
}

// ---------- batch budget ----------

func TestBatchBudgetShrinksLargeParallelResults(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.ToolBatchMaxChars = 4000
	var aLines, bLines []string
	for i := 0; i < 100; i++ {
		aLines = append(aLines, fmt.Sprintf("aaaa%04d", i)+strings.Repeat("A", 90))
		bLines = append(bLines, fmt.Sprintf("bbbb%04d", i)+strings.Repeat("B", 90))
	}
	mustWrite(t, "a.txt", strings.Join(aLines, "\n"))
	mustWrite(t, "b.txt", strings.Join(bLines, "\n"))
	client := newFakeClient(
		[]*Chunk{
			tcChunk(0, "read_file", `{"path":"a.txt","limit":400}`, "ca"),
			tcChunk(1, "read_file", `{"path":"b.txt","limit":400}`, "cb"),
			usageChunk(100, 10),
		},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, cfg, client)
	toolMsgs := messageByRole(sess.Messages, "tool")
	total := 0
	for _, m := range toolMsgs {
		total += runeLen(contentOfAny(m))
	}
	if total > 4000 {
		t.Fatalf("batch budget exceeded: %d", total)
	}
	anySpill := false
	for _, m := range toolMsgs {
		if strings.Contains(contentOfAny(m), "full output saved to") {
			anySpill = true
		}
	}
	if !anySpill {
		t.Fatalf("expected spill notice")
	}
	entries, _ := os.ReadDir(OVERFLOW_DIR)
	var saved []string
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "tool-") {
			saved = append(saved, e.Name())
		}
	}
	if len(saved) == 0 {
		t.Fatalf("expected tool- overflow files")
	}
	found := false
	for _, f := range saved {
		if strings.Contains(mustRead(t, filepath.Join(OVERFLOW_DIR, f)), "aaaa0000") {
			found = true
		}
	}
	if !found {
		t.Fatalf("full text not retrievable from overflow")
	}
}

func TestBatchBudgetSmallResultsUntouched(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.ToolBatchMaxChars = 4000
	mustWrite(t, "small.txt", "tiny")
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path":"small.txt"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	toolMsg := messageByRole(sess.Messages, "tool")[0]
	if !strings.Contains(contentOfAny(toolMsg), "tiny") {
		t.Fatalf("content: %q", contentOfAny(toolMsg))
	}
	if strings.Contains(contentOfAny(toolMsg), "full output saved to") {
		t.Fatalf("small results must not be shortened")
	}
}

func TestZeroUsageFallsBackToEstimate(t *testing.T) {
	t.Chdir(t.TempDir())
	io := newFakeIO()
	client := newFakeClient([]*Chunk{contentChunk("hi")}) // no usage chunk
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", io, false)
	var ctxLines []string
	for _, l := range io.lines {
		if strings.Contains(l, "ctx:") {
			ctxLines = append(ctxLines, l)
		}
	}
	if len(ctxLines) == 0 {
		t.Fatalf("no ctx line: %v", io.lines)
	}
	if !strings.Contains(ctxLines[0], "est") {
		t.Fatalf("estimate marker missing: %q", ctxLines[0])
	}
	if strings.Contains(ctxLines[0], "in 0 ") {
		t.Fatalf("prompt showed 0: %q", ctxLines[0])
	}
}

func TestPressureUsesEstimateWhenUsageMissing(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.CtxBudget = 200
	cfg.AutoCompact = true
	var lines []string
	for i := 0; i < 200; i++ {
		lines = append(lines, fmt.Sprintf("line%d ", i)+strings.Repeat("x", 40))
	}
	mustWrite(t, "big.txt", strings.Join(lines, "\n"))
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path":"big.txt","limit":400}`, "c0")}, // no usage
		[]*Chunk{contentChunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), usageChunk(150, 10)},
	)
	io := newFakeIO()
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", io, false)
	if !io.hasLine("context pressure") && !io.hasLine("compact") {
		t.Fatalf("pressure path not triggered: %v", io.lines)
	}
	if _, err := os.Stat("NOTES.md"); err != nil {
		t.Fatalf("NOTES.md missing: %v", err)
	}
}

// ---------- more CLI/regression tests ----------

func TestSteerWithImageBuildsMultimodalMessage(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.Multimodal = true
	makeTestPNG(t, "steer-img.png")
	mustWrite(t, "a.txt", "AAA")
	io := newFakeIOWithSteers([]string{}, []string{"看下 steer-img.png 这张图"})
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path": "a.txt"}`, "call_a"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done."), usageChunk(100, 10)},
	)
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	RunTurn(context.Background(), client, sess, "go", io, false)
	var steerMsg *Message
	for i := range sess.Messages {
		m := &sess.Messages[i]
		if m.Role == "user" && i != 1 {
			steerMsg = m
		}
	}
	if steerMsg == nil {
		t.Fatalf("steer message not found")
	}
	parts := steerMsg.Content.Parts
	hasRef := false
	for _, p := range parts {
		if p.Type == "image_ref" {
			hasRef = true
		}
	}
	if !hasRef {
		t.Fatalf("image_ref missing: %v", parts)
	}
	lastReq := client.Call(client.NumCalls() - 1)
	foundURL := false
	for _, m := range lastReq.Messages {
		for _, p := range m.Content.Parts {
			if p.Type == "image_url" {
				if strings.HasPrefix(p.ImageURL.URL, "data:image/") {
					foundURL = true
				}
			}
		}
	}
	if !foundURL {
		t.Fatalf("send view should expand image_ref into a data URL")
	}
}

func TestFakeClientRecordsDeepcopyOfMessages(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "AAA")
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path":"a.txt"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	runGoTurn(t, testConfig(), client)
	firstCallMsgs := client.Call(0).Messages
	if len(firstCallMsgs) != 2 {
		t.Fatalf("first call snapshot length: %d", len(firstCallMsgs))
	}
	for _, m := range firstCallMsgs {
		if m.Role == "tool" {
			t.Fatalf("later-appended tool message leaked into the first request snapshot")
		}
	}
}

func TestNewRebuildsSystemPromptAtSessionBoundary(t *testing.T) {
	cfg := isolateHome(t)
	dir := cfg.Home
	t.Chdir(t.TempDir())
	logger := &SessionLogger{Dir: dir, Enabled: true}
	logger.Start(cfg, "PROMPT-V1", "")
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("PROMPT-V1")}}
	sess.Logger = logger
	cfg.Model = "MODEL-AFTER-DETECT"
	io := newFakeIO()
	replLoop(nil, sess, io, newFakeReplInput("/new", "/exit"), "PROMPT-V1")
	entries, err := os.ReadDir(filepath.Join(dir, "sessions"))
	if err != nil {
		t.Fatal(err)
	}
	var files []string
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".jsonl") {
			files = append(files, e.Name())
		}
	}
	if len(files) == 0 {
		t.Fatalf("no session files")
	}
	// filenames carry the timestamp; take the lexicographically last
	last := files[0]
	for _, f := range files {
		if f > last {
			last = f
		}
	}
	data, err := os.ReadFile(filepath.Join(dir, "sessions", last))
	if err != nil {
		t.Fatal(err)
	}
	var sysContents []string
	for _, line := range strings.Split(string(data), "\n") {
		ev, ok := decodeEventLine(line)
		if !ok || ev["type"] != "message" {
			continue
		}
		m, _ := ev["message"].(map[string]any)
		if m["role"] == "system" {
			sysContents = append(sysContents, strOf(m["content"]))
		}
	}
	if len(sysContents) == 0 || !strings.Contains(sysContents[0], "MODEL-AFTER-DETECT") {
		t.Fatalf("system prompt not rebuilt: %v", sysContents)
	}
}

// ---------- state ownership: Session/Run ----------

func TestSessionsAlternateProjectsNoContamination(t *testing.T) {
	t.Chdir(t.TempDir())
	tmp := t.TempDir()
	projA := filepath.Join(tmp, "proj-a")
	projB := filepath.Join(tmp, "proj-b")
	_ = os.MkdirAll(projA, 0o755)
	_ = os.MkdirAll(projB, 0o755)
	cfg := testConfig()
	sessA := NewSession(cfg, projA)
	sessB := NewSession(cfg, projB)
	call := `{"path": "out.txt", "content": "hello"}`
	clientA := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", call, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done-a"), usageChunk(100, 10)},
	)
	clientB := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", call, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done-b"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), clientA, sessA, "write it", newFakeIO(), false)
	RunTurn(context.Background(), clientB, sessB, "write it", newFakeIO(), false)
	clientA2 := newFakeClient([]*Chunk{contentChunk("again"), usageChunk(100, 10)})
	RunTurn(context.Background(), clientA2, sessA, "again", newFakeIO(), false)

	if got := mustRead(t, filepath.Join(projA, "out.txt")); got != "hello" {
		t.Fatalf("projA write: %q", got)
	}
	if got := mustRead(t, filepath.Join(projB, "out.txt")); got != "hello" {
		t.Fatalf("projB write: %q", got)
	}
	if _, err := os.Stat(filepath.Join(tmp, "out.txt")); err == nil {
		t.Fatalf("wrote into the process cwd")
	}
	for _, m := range sessA.Messages {
		if strings.Contains(jsonString(m), "done-b") {
			t.Fatalf("cross-pollution in sessA")
		}
	}
	for _, m := range sessB.Messages {
		if strings.Contains(jsonString(m), "done-a") {
			t.Fatalf("cross-pollution in sessB")
		}
	}
}

func TestBashToolRunsInSessionRoot(t *testing.T) {
	t.Chdir(t.TempDir())
	proj := filepath.Join(t.TempDir(), "proj")
	_ = os.MkdirAll(proj, 0o755)
	sess := NewSession(testConfig(), proj)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "bash", `{"command": "pwd"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	toolMsg := messageByRole(sess.Messages, "tool")[0]
	if !strings.Contains(contentOfAny(toolMsg), proj) {
		t.Fatalf("bash did not run in session root: %q", contentOfAny(toolMsg))
	}
}

func TestConcurrentRunSameRootRejected(t *testing.T) {
	t.Chdir(t.TempDir())
	proj := filepath.Join(t.TempDir(), "proj")
	_ = os.MkdirAll(proj, 0o755)
	sess := NewSession(testConfig(), proj)
	client := newFakeClient([]*Chunk{contentChunk("slow"), usageChunk(100, 10)})
	client.delay = 100 * time.Millisecond
	io1, io2 := newFakeIO(), newFakeIO()
	done := make(chan string, 1)
	go func() { done <- RunTurn(context.Background(), client, sess, "first", io1, false) }()
	time.Sleep(30 * time.Millisecond)
	nBefore := len(sess.Messages)
	status := RunTurn(context.Background(), client, sess, "second", io2, false)
	if status != "rejected" {
		t.Fatalf("status = %s", status)
	}
	if !io2.hasLine("a run is already active") {
		t.Fatalf("rejection message missing: %v", io2.lines)
	}
	if len(sess.Messages) != nBefore {
		t.Fatalf("rejected run mutated history")
	}
	<-done
}

func TestDifferentRootsRunConcurrently(t *testing.T) {
	t.Chdir(t.TempDir())
	tmp := t.TempDir()
	projA := filepath.Join(tmp, "pa")
	projB := filepath.Join(tmp, "pb")
	_ = os.MkdirAll(projA, 0o755)
	_ = os.MkdirAll(projB, 0o755)
	cfg := testConfig()
	sessA := NewSession(cfg, projA)
	sessB := NewSession(cfg, projB)
	clientA := newFakeClient([]*Chunk{contentChunk("a-done"), usageChunk(100, 10)})
	clientB := newFakeClient([]*Chunk{contentChunk("b-done"), usageChunk(100, 10)})
	var wg = make(chan struct{}, 2)
	go func() {
		defer func() { wg <- struct{}{} }()
		RunTurn(context.Background(), clientA, sessA, "go", newFakeIO(), false)
	}()
	go func() {
		defer func() { wg <- struct{}{} }()
		RunTurn(context.Background(), clientB, sessB, "go", newFakeIO(), false)
	}()
	<-wg
	<-wg
	if contentOfAny(sessA.Messages[len(sessA.Messages)-1]) != "a-done" {
		t.Fatalf("sessA final: %q", contentOfAny(sessA.Messages[len(sessA.Messages)-1]))
	}
	if contentOfAny(sessB.Messages[len(sessB.Messages)-1]) != "b-done" {
		t.Fatalf("sessB final: %q", contentOfAny(sessB.Messages[len(sessB.Messages)-1]))
	}
}

func TestAdhocRunTurnBackwardCompatible(t *testing.T) {
	t.Chdir(t.TempDir())
	call := `{"path": "legacy.txt", "content": "x"}`
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", call, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	sess := runGoTurn(t, testConfig(), client)
	if _, err := os.Stat("legacy.txt"); err != nil {
		t.Fatalf("write should land in process cwd: %v", err)
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "done" {
		t.Fatalf("final")
	}
}

func TestActiveRunsRegistryCleanedAfterTurn(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), t.TempDir())
	for i := 0; i < 2; i++ {
		client := newFakeClient([]*Chunk{contentChunk("ok"), usageChunk(100, 10)})
		RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	}
	if activeRunCount(sess.Root) != 0 {
		t.Fatalf("registry not cleaned: %d", activeRunCount(sess.Root))
	}
	if contentOfAny(sess.Messages[len(sess.Messages)-1]) != "ok" {
		t.Fatalf("final")
	}
}

func TestSessionModelAndBudgetPerProject(t *testing.T) {
	t.Chdir(t.TempDir())
	tmp := t.TempDir()
	_ = os.MkdirAll(filepath.Join(tmp, "a"), 0o755)
	_ = os.MkdirAll(filepath.Join(tmp, "b"), 0o755)
	cfg := testConfig()
	sessA := NewSession(cfg, filepath.Join(tmp, "a"))
	sessA.Model = "model-aaa"
	sessA.CtxBudget = 1000
	sessB := NewSession(cfg, filepath.Join(tmp, "b"))
	sessB.Model = "model-bbb"
	sessB.CtxBudget = 2000
	clientA := newFakeClient([]*Chunk{contentChunk("x"), usageChunk(100, 10)})
	clientB := newFakeClient([]*Chunk{contentChunk("x"), usageChunk(100, 10)})
	RunTurn(context.Background(), clientA, sessA, "go", newFakeIO(), false)
	RunTurn(context.Background(), clientB, sessB, "go", newFakeIO(), false)
	if clientA.Call(0).Model != "model-aaa" {
		t.Fatalf("model A: %q", clientA.Call(0).Model)
	}
	if clientB.Call(0).Model != "model-bbb" {
		t.Fatalf("model B: %q", clientB.Call(0).Model)
	}
}

func TestCompactNotesWrittenUnderSessionRoot(t *testing.T) {
	t.Chdir(t.TempDir())
	proj := filepath.Join(t.TempDir(), "proj")
	_ = os.MkdirAll(proj, 0o755)
	sess := NewSession(testConfig(), proj)
	client := newFakeClient([]*Chunk{contentChunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), usageChunk(100, 10)})
	RunTurn(context.Background(), client, sess, compactPrompt, newFakeIO(), true)
	if _, err := os.Stat(filepath.Join(proj, "NOTES.md")); err != nil {
		t.Fatalf("NOTES.md should land in the session root: %v", err)
	}
	if got := mustRead(t, filepath.Join(proj, "NOTES.md")); !strings.Contains(got, "SNAPSHOT") {
		t.Fatalf("content: %q", got)
	}
	if _, err := os.Stat("NOTES.md"); err == nil {
		t.Fatalf("NOTES.md strayed into the process cwd")
	}
}

func TestSubagentDepthPerSessionNotGlobal(t *testing.T) {
	cfg := testConfig()
	s1 := NewSession(cfg, filepath.Join(t.TempDir(), "x1"))
	s2 := NewSession(cfg, filepath.Join(t.TempDir(), "x2"))
	s1.SubagentDepth = 1
	if s2.SubagentDepth != 0 {
		t.Fatalf("depth should be per-session")
	}
}

// ---------- -p/--print mode ----------

func TestPrintIORoutesSettledMessages(t *testing.T) {
	pio, out, errb := newPrintIOBuffer()
	pio.Write("banner", "")
	pio.Write("tool line", "tool")
	pio.Write("ctx line", "dim")
	pio.Write("warn text", "warn")
	pio.Write("err text", "err")
	pio.Delta("think", "reasoning")
	pio.Delta("checking foo...", "content")
	pio.SettleDelta("stderr")
	pio.Delta("final answer", "content")
	pio.SettleDelta("stdout")
	pio.Delta("snapshot text", "content")
	pio.SettleDelta("drop")

	if out.String() != "final answer" {
		t.Fatalf("stdout: %q", out.String())
	}
	errStr := errb.String()
	for _, want := range []string{"checking foo...", "warn text", "err text"} {
		if !strings.Contains(errStr, want) {
			t.Fatalf("stderr missing %q: %q", want, errStr)
		}
	}
	for _, bad := range []string{"banner", "tool line", "ctx line"} {
		if strings.Contains(errStr, bad) {
			t.Fatalf("stderr should not contain %q: %q", bad, errStr)
		}
	}
	if strings.Contains(out.String(), "snapshot") || strings.Contains(errStr, "snapshot") {
		t.Fatalf("dropped text leaked")
	}
}

func TestPrintIOShutdownFlushesPendingToStderr(t *testing.T) {
	pio, out, errb := newPrintIOBuffer()
	pio.Delta("partial", "content")
	pio.Shutdown()
	if out.String() != "" || errb.String() != "partial" {
		t.Fatalf("out=%q err=%q", out.String(), errb.String())
	}
}

func TestPrintExitCodeMapping(t *testing.T) {
	if printExitCode("completed") != 0 {
		t.Fatalf("completed")
	}
	if printExitCode("interrupted") != 130 {
		t.Fatalf("interrupted")
	}
	for _, s := range []string{"error", "runaway", "max_iters", "rejected"} {
		if printExitCode(s) != 1 {
			t.Fatalf("%s should be 1", s)
		}
	}
}

func TestPrintModeIntermediateNarrationGoesToStderr(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "AAA")
	client := newFakeClient(
		[]*Chunk{contentChunk("let me look..."), tcChunk(0, "read_file", `{"path":"a.txt"}`, "c1"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("all done"), usageChunk(100, 10)},
	)
	pio, out, errb := newPrintIOBuffer()
	logger := &SessionLogger{Dir: t.TempDir(), Enabled: false}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Logger = logger
	status := RunTurn(context.Background(), client, sess, "go", pio, false)
	if status != "completed" {
		t.Fatalf("status = %s", status)
	}
	if out.String() != "all done\n" {
		t.Fatalf("stdout: %q", out.String())
	}
	if !strings.Contains(errb.String(), "let me look...") {
		t.Fatalf("narration missing on stderr: %q", errb.String())
	}
	if strings.Contains(out.String(), "AAA") || strings.Contains(errb.String(), "AAA") {
		t.Fatalf("tool output leaked into stdout/stderr")
	}
}

func TestPrintModeSubagentOutputNeverReachesStdout(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "spawn_subagent", `{"task": "dig"}`, "c1"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("SUBAGENT FINDING"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("FINAL ANSWER"), usageChunk(100, 10)},
	)
	pio, out, errb := newPrintIOBuffer()
	logger := &SessionLogger{Dir: t.TempDir(), Enabled: false}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Logger = logger
	status := RunTurn(context.Background(), client, sess, "go", pio, false)
	if status != "completed" {
		t.Fatalf("status = %s", status)
	}
	if out.String() != "FINAL ANSWER\n" {
		t.Fatalf("stdout: %q", out.String())
	}
	if !strings.Contains(errb.String(), "SUBAGENT FINDING") {
		t.Fatalf("subagent text should be on stderr: %q", errb.String())
	}
	if got := contentOfAny(sess.Messages[len(sess.Messages)-2]); got != "SUBAGENT FINDING" {
		t.Fatalf("tool result: %q", got)
	}
}

func TestPrintMainReturnsCompletedAndStreamsOnlyContent(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient([]*Chunk{reasoningChunk("secret reasoning", "reasoning_content"), contentChunk("answer"), usageChunk(100, 10)})
	pio, out, errb := newPrintIOBuffer()
	logger := &SessionLogger{Dir: t.TempDir(), Enabled: false}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	sess.Logger = logger
	status := RunTurn(context.Background(), client, sess, "go", pio, false)
	if status != "completed" {
		t.Fatalf("status = %s", status)
	}
	if out.String() != "answer\n" {
		t.Fatalf("stdout: %q", out.String())
	}
	if strings.Contains(out.String(), "secret reasoning") {
		t.Fatalf("reasoning leaked to stdout")
	}
	if errb.String() != "" {
		t.Fatalf("stderr should be empty: %q", errb.String())
	}
}

func TestRunTurnReturnsTerminalStatus(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient([]*Chunk{contentChunk("ok"), usageChunk(100, 10)})
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	status := RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	if status != "completed" {
		t.Fatalf("status = %s", status)
	}
}

func TestRunTurnReturnsRejectedWhenRunActive(t *testing.T) {
	sess := NewSession(testConfig(), t.TempDir())
	activeRunInc(sess.Root)
	defer activeRunDec(sess.Root)
	client := newFakeClient([]*Chunk{contentChunk("ok"), usageChunk(100, 10)})
	nBefore := len(sess.Messages)
	status := RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	if status != "rejected" {
		t.Fatalf("status = %s", status)
	}
	if len(sess.Messages) != nBefore {
		t.Fatalf("history mutated")
	}
}

func TestRunTurnReturnsErrorAndPrintIOKeepsStdoutClean(t *testing.T) {
	t.Chdir(t.TempDir())
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, ctx context.Context) (Stream, error) {
		return nil, &apiError{kind: "APIError", msg: "boom"}
	}
	pio, out, errb := newPrintIOBuffer()
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	status := RunTurn(context.Background(), client, sess, "go", pio, false)
	if status != "error" {
		t.Fatalf("status = %s", status)
	}
	if out.String() != "" {
		t.Fatalf("stdout: %q", out.String())
	}
	if !strings.Contains(errb.String(), "boom") {
		t.Fatalf("stderr: %q", errb.String())
	}
}

type cancelImmediatelyStream struct {
	cancel context.CancelFunc
}

func (s *cancelImmediatelyStream) Next() (*Chunk, error) {
	s.cancel()
	return nil, context.Canceled
}
func (s *cancelImmediatelyStream) Close() error { return nil }

func TestRunTurnReturnsInterruptedWhenStreamCancelled(t *testing.T) {
	t.Chdir(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, c context.Context) (Stream, error) {
		return &cancelImmediatelyStream{cancel: cancel}, nil
	}
	sess := NewSession(testConfig(), "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	status := RunTurn(ctx, client, sess, "go", newFakeIO(), false)
	if status != "interrupted" {
		t.Fatalf("status = %s", status)
	}
}

func TestRunTurnReturnsMaxIters(t *testing.T) {
	t.Chdir(t.TempDir())
	cfg := testConfig()
	cfg.MaxIters = 1
	client := newFakeClient([]*Chunk{tcChunk(0, "read_file", `{"path":"a.txt"}`, "c0"), usageChunk(100, 10)})
	sess := NewSession(cfg, "")
	sess.Messages = []Message{{Role: "system", Content: TextContent("sys")}}
	status := RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	if status != "max_iters" {
		t.Fatalf("status = %s", status)
	}
}

func TestParseCLIOptionsSeparatorAndErrors(t *testing.T) {
	cli, err := parseCLI([]string{"-p", "fix the bug"})
	if err != nil || !cli.printMode || !equalStrings(cli.args, []string{"fix the bug"}) {
		t.Fatalf("case 1: %+v %v", cli, err)
	}
	cli, err = parseCLI([]string{"--dir", "/tmp", "--print", "hi"})
	if err != nil || cli.dirArg != "/tmp" || !cli.printMode || !equalStrings(cli.args, []string{"hi"}) {
		t.Fatalf("case 2: %+v %v", cli, err)
	}
	cli, err = parseCLI([]string{"--resume", "s.jsonl", "task"})
	if err != nil || cli.resume != "s.jsonl" || !equalStrings(cli.args, []string{"task"}) {
		t.Fatalf("case 3: %+v %v", cli, err)
	}
	cli, err = parseCLI([]string{"--", "--web", "-p"})
	if err != nil || cli.printMode || !equalStrings(cli.args, []string{"--web", "-p"}) {
		t.Fatalf("case 4: %+v %v", cli, err)
	}
	if _, err := parseCLI([]string{"--web"}); err == nil {
		t.Fatalf("--web was removed and must be an unknown flag")
	}
	if _, err := parseCLI([]string{"--bogus"}); err == nil {
		t.Fatalf("unknown flag must error")
	}
	if _, err := parseCLI([]string{"--resume"}); err == nil {
		t.Fatalf("--resume without a value must error")
	}
}
