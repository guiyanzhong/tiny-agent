package main

// events_test.go: port of tests/test_events.py — structured events: run_id/seq envelope,
// covering text/tools/progress/terminal state, replay determinism.

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func collectEvents(sess *Session) *[]map[string]any {
	events := &[]map[string]any{}
	sess.Subscribers = append(sess.Subscribers, func(ev map[string]any) {
		*events = append(*events, ev)
	})
	return events
}

func eventTypes(events []map[string]any) []string {
	out := make([]string, len(events))
	for i, e := range events {
		s, _ := e["type"].(string)
		out[i] = s
	}
	return out
}

func containsStr(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

func countStr(list []string, s string) int {
	n := 0
	for _, x := range list {
		if x == s {
			n++
		}
	}
	return n
}

func TestEventEnvelopeAndSeq(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient([]*Chunk{contentChunk("hi"), usageChunk(100, 10)})
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	events := *evp
	if len(events) == 0 {
		t.Fatalf("should emit events")
	}
	for _, e := range events {
		if e["run_id"] == nil || e["run_id"] == "" {
			t.Fatalf("run_id missing: %v", e)
		}
		if _, ok := e["seq"]; !ok {
			t.Fatalf("seq missing: %v", e)
		}
		if _, ok := e["ts"]; !ok {
			t.Fatalf("ts missing: %v", e)
		}
		if _, ok := e["type"]; !ok {
			t.Fatalf("type missing: %v", e)
		}
	}
	// seq strictly increasing and unique
	prev := 0
	for _, e := range events {
		seq, _ := e["seq"].(int)
		if seq != prev+1 {
			t.Fatalf("seq not strictly increasing: %v", eventTypes(events))
		}
		prev = seq
	}
}

func TestEventsCoverTextToolProgressTerminal(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", `{"path": "x.txt", "content": "v"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("finished"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	events := *evp
	types := eventTypes(events)
	if types[0] != "run_start" {
		t.Fatalf("first event: %v", types)
	}
	for _, want := range []string{"text_delta", "tool_start", "tool_end", "progress"} {
		if !containsStr(types, want) {
			t.Fatalf("missing %s in %v", want, types)
		}
	}
	if types[len(types)-1] != "run_end" {
		t.Fatalf("terminal state must be last: %v", types)
	}
	if countStr(types, "run_end") != 1 {
		t.Fatalf("single terminal state expected: %v", types)
	}
	if events[len(events)-1]["status"] != "completed" {
		t.Fatalf("run_end status: %v", events[len(events)-1]["status"])
	}
	var starts, ends []map[string]any
	for _, e := range events {
		if e["type"] == "tool_start" {
			starts = append(starts, e)
		}
		if e["type"] == "tool_end" {
			ends = append(ends, e)
		}
	}
	if len(starts) != 1 || len(ends) != 1 {
		t.Fatalf("tool events: %d / %d", len(starts), len(ends))
	}
	if starts[0]["name"] != "write_file" || ends[0]["name"] != "write_file" {
		t.Fatalf("tool names: %v %v", starts[0]["name"], ends[0]["name"])
	}
}

func TestFileDeliveredOnWriteSuccess(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "write_file", `{"path": "delivered.txt", "content": "v"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	var delivered []map[string]any
	for _, e := range *evp {
		if e["type"] == "file_delivered" {
			delivered = append(delivered, e)
		}
	}
	if len(delivered) != 1 {
		t.Fatalf("delivered count: %d", len(delivered))
	}
	if p, _ := delivered[0]["path"].(string); !strings.HasSuffix(p, "delivered.txt") {
		t.Fatalf("path: %v", delivered[0]["path"])
	}
}

func normalizeEvents(events []map[string]any, root string) string {
	norm := []any{}
	for _, e := range events {
		raw, _ := json.Marshal(e)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		delete(m, "ts")
		delete(m, "run_id")
		if _, ok := m["dur"]; ok {
			m["dur"] = 0
		}
		if u, ok := m["usage"].(map[string]any); ok {
			if _, ok := u["dur"]; ok {
				u["dur"] = 0
			}
		}
		norm = append(norm, m)
	}
	b, _ := json.Marshal(norm)
	return strings.ReplaceAll(string(b), root, "<root>")
}

func TestReplayDeterminism(t *testing.T) {
	base := t.TempDir()
	build := func(n int) ([]map[string]any, string) {
		proj := t.TempDir()
		_ = n
		sess := NewSession(testConfig(), proj)
		evp := collectEvents(sess)
		client := newFakeClient(
			[]*Chunk{contentChunk("part1 "), tcChunk(0, "write_file", `{"path": "r.txt", "content": "v"}`, "c0"), usageChunk(100, 10)},
			[]*Chunk{contentChunk("part2 done"), usageChunk(100, 10)},
		)
		RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
		return *evp, proj
	}
	_ = base
	first, firstRoot := build(1)
	second, secondRoot := build(2)
	if normalizeEvents(first, firstRoot) != normalizeEvents(second, secondRoot) {
		t.Fatalf("replay event streams differ:\n%s\n---\n%s",
			normalizeEvents(first, firstRoot), normalizeEvents(second, secondRoot))
	}
}

func TestCancelTerminatesWithInterrupted(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient([]*Chunk{contentChunk("slow"), usageChunk(100, 10)})
	client.delay = 50 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan string, 1)
	go func() { done <- RunTurn(ctx, client, sess, "go", newFakeIO(), false) }()
	time.Sleep(20 * time.Millisecond)
	cancel()
	<-done
	events := *evp
	if len(events) == 0 {
		t.Fatalf("no events")
	}
	last := events[len(events)-1]
	if last["type"] != "run_end" || last["status"] != "interrupted" {
		t.Fatalf("last event: %v", last)
	}
}

func TestAPIErrorTerminatesWithError(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient()
	client.hook = func(n int, req ChatRequest, ctx context.Context) (Stream, error) {
		return nil, &apiError{kind: "APIError", msg: "boom 500"}
	}
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	var runEnds []map[string]any
	for _, e := range *evp {
		if e["type"] == "run_end" {
			runEnds = append(runEnds, e)
		}
	}
	if len(runEnds) != 1 || runEnds[0]["status"] != "error" {
		t.Fatalf("run_end: %v", runEnds)
	}
	events := *evp
	if events[len(events)-1]["type"] != "run_end" {
		t.Fatalf("last event: %v", events[len(events)-1])
	}
}

func TestToolCrashEndEventStillEmitted(t *testing.T) {
	t.Chdir(t.TempDir())
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "no_such_tool", `{"command": "echo hi"}`, "c0"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	events := *evp
	types := eventTypes(events)
	if !containsStr(types, "tool_end") {
		t.Fatalf("tool_end missing: %v", types)
	}
	if types[len(types)-1] != "run_end" {
		t.Fatalf("last: %v", types)
	}
	for _, e := range events {
		if e["type"] == "tool_end" {
			errVal := e["error"]
			preview, _ := e["result_preview"].(string)
			if errVal == nil && !strings.Contains(preview, "rror") {
				t.Fatalf("tool_end should mark the error: %v", e)
			}
		}
	}
}

func TestParallelToolsEachGetEvents(t *testing.T) {
	t.Chdir(t.TempDir())
	mustWrite(t, "a.txt", "A")
	mustWrite(t, "b.txt", "B")
	sess := NewSession(testConfig(), "")
	evp := collectEvents(sess)
	client := newFakeClient(
		[]*Chunk{tcChunk(0, "read_file", `{"path":"a.txt"}`, "c0"), tcChunk(1, "read_file", `{"path":"b.txt"}`, "c1"), usageChunk(100, 10)},
		[]*Chunk{contentChunk("done"), usageChunk(100, 10)},
	)
	RunTurn(context.Background(), client, sess, "go", newFakeIO(), false)
	var starts, ends []map[string]any
	for _, e := range *evp {
		if e["type"] == "tool_start" {
			starts = append(starts, e)
		}
		if e["type"] == "tool_end" {
			ends = append(ends, e)
		}
	}
	if len(starts) != 2 || len(ends) != 2 {
		t.Fatalf("starts/ends: %d/%d", len(starts), len(ends))
	}
	ids := map[string]bool{}
	for _, e := range starts {
		ids[e["tool_call_id"].(string)] = true
	}
	for _, e := range ends {
		ids[e["tool_call_id"].(string)] = true
	}
	if !ids["c0"] || !ids["c1"] || len(ids) != 2 {
		t.Fatalf("tool ids: %v", ids)
	}
}
