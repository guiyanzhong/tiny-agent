package main

// llm.go: the OpenAI-compatible wire types + a hand-rolled streaming client (stdlib only).

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// ToolCallFunction is the function payload of one tool call.
type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolCall is one tool call carried on an assistant message.
type ToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

// Message is one conversation message (wire format and session-ledger format).
type Message struct {
	Role             string     `json:"role"`
	Content          Content    `json:"content"` // text, content parts, or null when empty
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	Reasoning        string     `json:"reasoning,omitempty"`
	ReasoningDetails []any      `json:"reasoning_details,omitempty"`
}

// Usage is the token usage of one streaming step.
type Usage struct {
	Prompt     int
	Completion int
	Cached     int
	Reasoning  int
}

// ChunkToolCall is one streaming delta of a tool call.
type ChunkToolCall struct {
	Index     int
	ID        string
	Name      string
	Arguments string
}

// ChunkDelta is the delta object of a streaming chunk.
type ChunkDelta struct {
	Content          string
	ReasoningContent string
	Reasoning        string
	ReasoningDetails []any
	ToolCalls        []ChunkToolCall
}

// ChunkChoice is one choice of a streaming chunk.
type ChunkChoice struct {
	Delta        ChunkDelta
	FinishReason string
}

// Chunk is one decoded SSE chunk.
type Chunk struct {
	Usage   *Usage
	Choices []ChunkChoice
}

// Stream iterates the chunks of one streaming completion (io.EOF marks the end).
type Stream interface {
	Next() (*Chunk, error)
	Close() error
}

// ChatRequest is one chat.completions request.
type ChatRequest struct {
	Model    string
	Messages []Message
	Tools    []ToolSpec // nil = the request carries no tools field
}

// ChatClient is the LLM turn interface (tests provide fake clients).
type ChatClient interface {
	CreateStream(ctx context.Context, req ChatRequest) (Stream, error)
}

// apiError carries a kind (APIError / APIConnectionError) + message, mirroring the OpenAI SDK's error text.
type apiError struct {
	kind string
	msg  string
}

func (e *apiError) Error() string { return e.msg }

func apiErrorText(err error) string {
	var ae *apiError
	if errors.As(err, &ae) {
		return ae.kind + ": " + ae.msg
	}
	return "APIError: " + err.Error()
}

type httpChatClient struct {
	baseURL   string
	apiKey    string
	extraBody map[string]any
	http      *http.Client
}

func newChatClient(baseURL, apiKey string, extraBody map[string]any) *httpChatClient {
	return &httpChatClient{
		baseURL:   strings.TrimRight(baseURL, "/"),
		apiKey:    apiKey,
		extraBody: extraBody,
		http:      &http.Client{Timeout: 600 * time.Second},
	}
}

func (c *httpChatClient) CreateStream(ctx context.Context, req ChatRequest) (Stream, error) {
	body := map[string]any{
		"model":          req.Model,
		"messages":       req.Messages,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	if req.Tools != nil {
		body["tools"] = req.Tools
	}
	for k, v := range c.extraBody {
		body[k] = v
	}
	payload, err := marshalNoEscape(body)
	if err != nil {
		return nil, &apiError{kind: "APIError", msg: err.Error()}
	}
	httpReq, err := http.NewRequestWithContext(ctx, "POST", c.baseURL+"/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return nil, &apiError{kind: "APIError", msg: err.Error()}
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	resp, err := c.http.Do(httpReq)
	if err != nil {
		return nil, &apiError{kind: "APIConnectionError", msg: err.Error()}
	}
	if resp.StatusCode >= 400 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
		msg := strings.TrimSpace(string(data))
		if msg == "" {
			msg = resp.Status
		} else {
			msg = fmt.Sprintf("Error code: %d - %s", resp.StatusCode, msg)
		}
		return nil, &apiError{kind: "APIError", msg: msg}
	}
	return &sseStream{body: resp.Body, reader: bufio.NewReader(resp.Body)}, nil
}

// sseStream decodes an OpenAI-compatible text/event-stream response.
type sseStream struct {
	body   io.ReadCloser
	reader *bufio.Reader
	done   bool
	closed bool
}

func (s *sseStream) Next() (*Chunk, error) {
	for {
		if s.done {
			return nil, io.EOF
		}
		line, err := s.reader.ReadString('\n')
		if line != "" {
			trimmed := strings.TrimRight(line, "\r\n")
			if strings.HasPrefix(trimmed, "data:") {
				data := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
				if data == "[DONE]" {
					s.done = true
					return nil, io.EOF
				}
				if data != "" {
					if ch, ok := decodeAPIChunk(data); ok {
						return ch, nil
					}
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				s.done = true
				return nil, io.EOF
			}
			return nil, err
		}
	}
}

func (s *sseStream) Close() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.body.Close()
}

func decodeAPIChunk(data string) (*Chunk, bool) {
	var raw struct {
		Choices []struct {
			Delta struct {
				Content          *string           `json:"content"`
				ReasoningContent *string           `json:"reasoning_content"`
				Reasoning        *string           `json:"reasoning"`
				ReasoningDetails []json.RawMessage `json:"reasoning_details"`
				ToolCalls        []struct {
					Index    int    `json:"index"`
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			PromptTokensDetails *struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
			CompletionTokensDetails *struct {
				ReasoningTokens int `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
	}
	if err := json.Unmarshal([]byte(data), &raw); err != nil {
		return nil, false
	}
	ch := &Chunk{}
	if raw.Usage != nil {
		u := &Usage{Prompt: raw.Usage.PromptTokens, Completion: raw.Usage.CompletionTokens}
		if raw.Usage.PromptTokensDetails != nil {
			u.Cached = raw.Usage.PromptTokensDetails.CachedTokens
		}
		if raw.Usage.CompletionTokensDetails != nil {
			u.Reasoning = raw.Usage.CompletionTokensDetails.ReasoningTokens
		}
		ch.Usage = u
	}
	for _, c := range raw.Choices {
		cc := ChunkChoice{}
		if c.Delta.Content != nil {
			cc.Delta.Content = *c.Delta.Content
		}
		if c.Delta.ReasoningContent != nil {
			cc.Delta.ReasoningContent = *c.Delta.ReasoningContent
		}
		if c.Delta.Reasoning != nil {
			cc.Delta.Reasoning = *c.Delta.Reasoning
		}
		for _, rd := range c.Delta.ReasoningDetails {
			var v any
			if json.Unmarshal(rd, &v) == nil {
				cc.Delta.ReasoningDetails = append(cc.Delta.ReasoningDetails, v)
			}
		}
		for _, tc := range c.Delta.ToolCalls {
			cc.Delta.ToolCalls = append(cc.Delta.ToolCalls, ChunkToolCall{
				Index: tc.Index, ID: tc.ID, Name: tc.Function.Name, Arguments: tc.Function.Arguments,
			})
		}
		if c.FinishReason != nil {
			cc.FinishReason = *c.FinishReason
		}
		ch.Choices = append(ch.Choices, cc)
	}
	return ch, true
}
