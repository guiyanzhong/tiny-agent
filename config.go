package main

// config.go: the resolved runtime configuration. Config priority: shell env > $TINY_AGENT_HOME/.env > code defaults.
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

// loadEnvFile loads the user-level .env without overriding shell environment variables.
// Read order: $TINY_AGENT_HOME/.env (default ~/.tiny-agent/.env), then legacy ~/.config/tiny-agent/.env.
func loadEnvFile() map[string]string {
	home := os.Getenv("TINY_AGENT_HOME")
	if home == "" {
		home = "~/.tiny-agent"
	}
	base := expandUser(home)
	legacy := filepath.Join(expandUser("~"), ".config", "tiny-agent", ".env")
	for _, p := range []string{filepath.Join(base, ".env"), legacy} {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return parseEnvFile(p)
		}
	}
	return map[string]string{}
}

// envGet reads config: shell env > file > default.
func envGet(file map[string]string, key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	if v := file[key]; v != "" {
		return v
	}
	return def
}

// envExplicit reports whether a key is explicitly set (non-empty) in shell or any .env.
func envExplicit(file map[string]string, key string) bool {
	return os.Getenv(key) != "" || file[key] != ""
}

// envBool parses a truthy env flag.
func envBool(file map[string]string, key, def string, allowOn bool) bool {
	switch strings.ToLower(envGet(file, key, def)) {
	case "1", "true", "yes":
		return true
	case "on":
		return allowOn
	}
	return false
}

func envInt(file map[string]string, key, def string, fallback int) int {
	v := envGet(file, key, def)
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return fallback
	}
	return n
}

// ---------- Config ----------

// Config is the resolved runtime configuration (shell env > ~/.tiny-agent/.env > defaults)
// plus the mutable tool-layer / skill-registry state. One instance is built at startup
// (loadConfig) and threaded through the session, the agent loop and the tool layer.
type Config struct {
	Home                 string
	SessionAutosave      bool
	SessionKeepDays      int
	SessionKeepEmptyDays int
	OutputKeepDays       int

	BaseURL   string
	Model     string
	CtxBudget int
	ExtraBody map[string]any

	Multimodal    bool
	WebEnabled    bool
	MemoryEnabled bool
	TavilyAPIKey  string
	ShowReasoning bool

	MaxIters           int
	RepeatLimit        int
	ToolBatchMaxChars  int
	AutoCompact        bool
	AutoCompactMaxIter int
	ShellTimeout       time.Duration
	ResumePrintN       int

	// tool layer
	BashMaxChars       int
	ReadDefaultLimit   int
	BashTimeout        time.Duration
	CustomerMode       bool
	ToolsSpec          []ToolSpec
	customerSpecBackup []ToolSpec

	// skill registry (populated by skillCatalog)
	skills     map[string]skillEntry
	skillOrder []string

	// parsed .env (shell env wins over it); kept for late EnvGet/EnvExplicit lookups
	envFile map[string]string
}

// newConfig returns the code defaults, before any env/.env override.
func newConfig() *Config {
	c := &Config{
		SessionAutosave:      true,
		SessionKeepDays:      90, // retention days for sessions with real conversation; 0=no cleanup
		SessionKeepEmptyDays: 7,  // empty sessions without real user messages
		OutputKeepDays:       7,  // retention days for .tiny-agent/outputs overflow files; 0=no cleanup

		BaseURL:   "http://localhost:8080/v1",
		Model:     "local",
		CtxBudget: 49152,
		ExtraBody: map[string]any{},

		Multimodal:    false,
		WebEnabled:    false,
		MemoryEnabled: true,
		TavilyAPIKey:  "",
		ShowReasoning: true,

		MaxIters:           200, // hard iteration cap per user message (backstop), default 200
		RepeatLimit:        3,   // same tool name+arguments this many times is deemed out of control
		ToolBatchMaxChars:  24000,
		AutoCompact:        true,
		AutoCompactMaxIter: 5, // after auto-compact triggers, the model may respond at most N more times
		ShellTimeout:       600 * time.Second,
		ResumePrintN:       20, // echo the last N messages after /resume; 0=no echo

		BashMaxChars:     8000, // hard budget for bash output (chars, ~2K tokens); notice and path count toward it
		ReadDefaultLimit: 300,  // default max lines returned by read_file
		BashTimeout:      600 * time.Second,

		Home:    expandUser("~/.tiny-agent"),
		envFile: map[string]string{},
	}
	c.ToolsSpec = baseToolsSpec(c.ReadDefaultLimit)
	return c
}

// loadConfig resolves the effective configuration: code defaults overridden by the
// user-level .env, then by shell env (same parsing rules per key as the env helpers).
func loadConfig() (*Config, error) {
	c := newConfig()
	file := loadEnvFile()
	c.envFile = file
	home := envGet(file, "TINY_AGENT_HOME", "")
	if home == "" {
		home = "~/.tiny-agent"
	}
	c.Home = expandUser(home)
	c.SessionAutosave = envBool(file, "TINY_AGENT_SESSION_AUTOSAVE", "1", false)
	c.SessionKeepDays = envInt(file, "TINY_AGENT_SESSION_KEEP_DAYS", "90", 90)
	c.SessionKeepEmptyDays = envInt(file, "TINY_AGENT_SESSION_KEEP_EMPTY_DAYS", "7", 7)
	c.OutputKeepDays = envInt(file, "TINY_AGENT_OUTPUT_KEEP_DAYS", "7", 7)

	c.BaseURL = envGet(file, "TINY_AGENT_BASE_URL", "http://localhost:8080/v1")
	c.Model = envGet(file, "TINY_AGENT_MODEL", "local")
	c.CtxBudget = envInt(file, "TINY_AGENT_CTX", "49152", 49152)

	c.Multimodal = envBool(file, "TINY_AGENT_MULTIMODAL", "0", true)
	c.WebEnabled = envBool(file, "TINY_AGENT_WEB", "0", true)
	c.MemoryEnabled = envBool(file, "TINY_AGENT_MEMORY", "1", true)
	c.TavilyAPIKey = envGet(file, "TAVILY_API_KEY", "")
	c.ShowReasoning = envBool(file, "TINY_AGENT_SHOW_REASONING", "1", false)

	c.MaxIters = envInt(file, "TINY_AGENT_MAX_ITERS", "200", 200)
	c.RepeatLimit = envInt(file, "TINY_AGENT_REPEAT_LIMIT", "3", 3)
	c.ToolBatchMaxChars = envInt(file, "TINY_AGENT_TOOL_BATCH_MAX_CHARS", "24000", 24000)
	c.AutoCompact = envBool(file, "TINY_AGENT_AUTO_COMPACT", "1", false)
	c.ResumePrintN = envInt(file, "TINY_AGENT_RESUME_PRINT", "20", 20)

	body, err := parseExtraBody(envGet(file, "TINY_AGENT_EXTRA_BODY", "{}"))
	if err != nil {
		return nil, err
	}
	c.ExtraBody = body
	return c, nil
}

// EnvGet reads a late config value: shell env > .env > default.
func (c *Config) EnvGet(key, def string) string { return envGet(c.envFile, key, def) }

// EnvExplicit reports whether a key is explicitly set (non-empty) in shell or any .env.
func (c *Config) EnvExplicit(key string) bool { return envExplicit(c.envFile, key) }

// PressureRatio is the context-pressure threshold, derived from the context budget.
func (c *Config) PressureRatio() float64 { return adaptivePressureRatio(c.CtxBudget) }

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

const (
	resumeMaxChars = 4000 // max chars of NOTES.md auto-loaded on /new
	memoryMaxChars = 4000 // cap for the global ~/.tiny-agent/MEMORY.md appended to every system prompt
)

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
