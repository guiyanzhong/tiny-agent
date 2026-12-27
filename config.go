package main

// config priority: shell env > $TINY_AGENT_HOME/.env > code defaults.
// It never reads .env from the working directory (the project you cd into) or the repo root, avoiding pollution.

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

var configFile = map[string]string{}

// parseEnvFile parses a .env file into a key/value map (no variable expansion, no escape handling).
func parseEnvFile(path string) map[string]string {
	result := map[string]string{}
	data, err := os.ReadFile(path)
	if err != nil {
		return result
	}
	for _, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") {
			line = strings.TrimSpace(line[len("export "):])
		}
		idx := strings.Index(line, "=")
		if idx < 0 {
			continue
		}
		key := strings.TrimSpace(line[:idx])
		value := strings.TrimSpace(line[idx+1:])
		if len(value) >= 2 && ((strings.HasPrefix(value, "\"") && strings.HasSuffix(value, "\"")) ||
			(strings.HasPrefix(value, "'") && strings.HasSuffix(value, "'"))) {
			value = value[1 : len(value)-1]
		}
		if key != "" {
			result[key] = value
		}
	}
	return result
}

// loadAllEnvs loads the user-level .env without overriding shell environment variables.
// Read order: $TINY_AGENT_HOME/.env (default ~/.tiny-agent/.env), then legacy ~/.config/tiny-agent/.env.
func loadAllEnvs() {
	home := os.Getenv("TINY_AGENT_HOME")
	if home == "" {
		home = "~/.tiny-agent"
	}
	base := expandUser(home)
	legacy := filepath.Join(expandUser("~"), ".config", "tiny-agent", ".env")
	for _, p := range []string{filepath.Join(base, ".env"), legacy} {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			configFile = parseEnvFile(p)
			return
		}
	}
	configFile = map[string]string{}
}

// envGet reads config: shell env > configFile > default.
func envGet(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	if v := configFile[key]; v != "" {
		return v
	}
	return def
}

// envExplicit reports whether a key is explicitly set (non-empty) in shell or any .env.
func envExplicit(key string) bool {
	return os.Getenv(key) != "" || configFile[key] != ""
}

// envBool parses a truthy env flag.
func envBool(key, def string, allowOn bool) bool {
	switch strings.ToLower(envGet(key, def)) {
	case "1", "true", "yes":
		return true
	case "on":
		return allowOn
	}
	return false
}

func envInt(key, def string, fallback int) int {
	v := envGet(key, def)
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return fallback
	}
	return n
}

// ---------- runtime configuration (set here, overridable by tests) ----------

var (
	TINY_AGENT_HOME         = ""
	TINY_AGENT_DIR          = "" // globalized ledger: sessions/cleanup/resume listing all live in the global home
	SESSION_AUTOSAVE        = true
	SESSION_KEEP_DAYS       = 90 // retention days for sessions with real conversation; 0=no cleanup
	SESSION_KEEP_EMPTY_DAYS = 7  // empty sessions without real user messages
	OUTPUT_KEEP_DAYS        = 7  // retention days for .tiny-agent/outputs overflow files; 0=no cleanup

	BASE_URL   = "http://localhost:8080/v1"
	MODEL      = "local"
	CTX_BUDGET = 49152

	MULTIMODAL     = false
	WEB_ENABLED    = false
	MEMORY_ENABLED = true
	TAVILY_API_KEY = ""
	SHOW_REASONING = true

	MAX_ITERS            = 200 // hard iteration cap per user message (backstop), default 200
	REPEAT_LIMIT         = 3   // same tool name+arguments this many times is deemed out of control
	TOOL_BATCH_MAX_CHARS = 24000
	AUTO_COMPACT         = true
	SHELL_TIMEOUT        = 600 * time.Second
	RESUME_PRINT_N       = 20 // echo the last N messages after /resume; 0=no echo

	EXTRA_BODY     = map[string]any{}
	PRESSURE_RATIO = 0.8
)

var autoCompactMaxIter = 5 // after auto-compact triggers, the model may respond at most N more times

const (
	resumeMaxChars = 4000 // max chars of NOTES.md auto-loaded on /new
	memoryMaxChars = 4000 // cap for the global ~/.tiny-agent/MEMORY.md appended to every system prompt
)

func init() {
	loadAllEnvs()
	home := envGet("TINY_AGENT_HOME", "")
	if home == "" {
		home = "~/.tiny-agent"
	}
	TINY_AGENT_HOME = expandUser(home)
	TINY_AGENT_DIR = TINY_AGENT_HOME
	SESSION_AUTOSAVE = envBool("TINY_AGENT_SESSION_AUTOSAVE", "1", false)
	SESSION_KEEP_DAYS = envInt("TINY_AGENT_SESSION_KEEP_DAYS", "90", 90)
	SESSION_KEEP_EMPTY_DAYS = envInt("TINY_AGENT_SESSION_KEEP_EMPTY_DAYS", "7", 7)
	OUTPUT_KEEP_DAYS = envInt("TINY_AGENT_OUTPUT_KEEP_DAYS", "7", 7)

	BASE_URL = envGet("TINY_AGENT_BASE_URL", "http://localhost:8080/v1")
	MODEL = envGet("TINY_AGENT_MODEL", "local")
	CTX_BUDGET = envInt("TINY_AGENT_CTX", "49152", 49152)

	MULTIMODAL = envBool("TINY_AGENT_MULTIMODAL", "0", true)
	WEB_ENABLED = envBool("TINY_AGENT_WEB", "0", true)
	MEMORY_ENABLED = envBool("TINY_AGENT_MEMORY", "1", true)
	TAVILY_API_KEY = envGet("TAVILY_API_KEY", "")
	SHOW_REASONING = envBool("TINY_AGENT_SHOW_REASONING", "1", false)

	MAX_ITERS = envInt("TINY_AGENT_MAX_ITERS", "200", 200)
	REPEAT_LIMIT = envInt("TINY_AGENT_REPEAT_LIMIT", "3", 3)
	TOOL_BATCH_MAX_CHARS = envInt("TINY_AGENT_TOOL_BATCH_MAX_CHARS", "24000", 24000)
	AUTO_COMPACT = envBool("TINY_AGENT_AUTO_COMPACT", "1", false)
	RESUME_PRINT_N = envInt("TINY_AGENT_RESUME_PRINT", "20", 20)

	body, err := parseExtraBody(envGet("TINY_AGENT_EXTRA_BODY", "{}"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(2)
	}
	EXTRA_BODY = body
	PRESSURE_RATIO = adaptivePressureRatio(CTX_BUDGET)
}

// parseExtraBody validates TINY_AGENT_EXTRA_BODY (must be a JSON object).
func parseExtraBody(raw string) (map[string]any, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return map[string]any{}, nil
	}
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, fmt.Errorf("TINY_AGENT_EXTRA_BODY is not valid JSON: %v", err)
	}
	m, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("TINY_AGENT_EXTRA_BODY must be a JSON object")
	}
	return m, nil
}

// adaptivePressureRatio chooses the pressure threshold dynamically by context size.
//
// Large contexts reserve an ~8192-token buffer; small contexts reserve at least 35%;
// the threshold is clamped to [0.5, 0.80] — avoiding premature warnings at 50K and sudden blowups on small contexts.
func adaptivePressureRatio(ctx int) float64 {
	if ctx <= 0 {
		return 0.8
	}
	bufferRatio := 8192.0 / float64(ctx)
	if bufferRatio > 0.5 {
		bufferRatio = 0.5
	}
	ratio := 1 - bufferRatio
	if ratio < 0.5 {
		return 0.5
	}
	if ratio > 0.80 {
		return 0.80
	}
	return ratio
}

func httpGetJSON(u string, timeout time.Duration) (map[string]any, bool) {
	req, err := http.NewRequest("GET", u, nil)
	if err != nil {
		return nil, false
	}
	req.Header.Set("Accept", "application/json")
	client := &http.Client{Timeout: timeout}
	resp, err := client.Do(req)
	if err != nil {
		return nil, false
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return nil, false
	}
	var data map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&data); err != nil {
		return nil, false
	}
	return data, true
}

func intPtrFromAny(v any) *int {
	switch x := v.(type) {
	case float64:
		n := int(x)
		return &n
	case json.Number:
		if n, err := x.Int64(); err == nil {
			r := int(n)
			return &r
		}
	case int:
		r := x
		return &r
	}
	return nil
}

func strFromAny(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

// detectServerProps probes llama-server's n_ctx and model name.
//
// Try /props first for n_ctx and model path; on failure try /v1/models.
// For non-llama-server backends (e.g. cloud APIs) /props doesn't exist and fails fast, returning (nil, nil).
func detectServerProps(baseURL string, timeout time.Duration) (*int, *string) {
	var ctx *int
	var model *string
	base := strings.TrimRight(baseURL, "/")
	u, err := url.Parse(base)
	if err != nil || u.Host == "" {
		return nil, nil
	}
	propsURL := u.Scheme + "://" + u.Host + "/props"
	if data, ok := httpGetJSON(propsURL, timeout); ok {
		if dgs, ok := data["default_generation_settings"].(map[string]any); ok {
			if nctx := intPtrFromAny(dgs["n_ctx"]); nctx != nil {
				ctx = nctx
			}
			if m := strFromAny(dgs["model"]); m != "" && model == nil {
				mm := m
				model = &mm
			}
		}
		if ctx == nil {
			if nctx := intPtrFromAny(data["n_ctx"]); nctx != nil {
				ctx = nctx
			}
		}
		if m := strFromAny(data["model_alias"]); m != "" {
			mm := m
			model = &mm
		}
		if model == nil || *model == "" {
			if m := strFromAny(data["model_path"]); m != "" {
				mm := m
				model = &mm
			}
		}
		if model != nil && *model != "" {
			baseModel := filepath.Base(*model)
			stripped := strings.TrimSuffix(baseModel, ".gguf")
			if stripped != "" {
				*model = stripped
			}
		}
	}
	if model == nil || *model == "" {
		modelsURL := base + "/models"
		if data, ok := httpGetJSON(modelsURL, timeout); ok {
			if arr, ok := data["data"].([]any); ok && len(arr) > 0 {
				if first, ok := arr[0].(map[string]any); ok {
					if m := strFromAny(first["id"]); m != "" {
						mm := m
						model = &mm
					} else if m := strFromAny(first["model"]); m != "" {
						mm := m
						model = &mm
					}
				}
			}
		}
	}
	return ctx, model
}
