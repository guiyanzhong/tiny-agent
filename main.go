package main

// main.go: CLI entry — argument parsing, startup probing, and the line/print drivers.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"
)

// cliOptions is the parsed leading option block.
type cliOptions struct {
	resume    string
	hasResume bool
	migrate   bool
	dirArg    string
	hasDir    bool
	printMode bool
	args      []string
}

// parseCLI parses the leading option block of argv; `--` ends options, everything after it is
// prompt text; unknown flags are a usage error.
func parseCLI(argv []string) (cliOptions, error) {
	opt := cliOptions{}
	args := append([]string(nil), argv...)
	options := true
	for len(args) > 0 && options {
		a := args[0]
		if a == "--" {
			args = args[1:]
			options = false
			break
		}
		if a == "-p" || a == "--print" {
			opt.printMode = true
			args = args[1:]
			continue
		}
		if !strings.HasPrefix(a, "--") {
			break
		}
		args = args[1:]
		switch a {
		case "--resume":
			if len(args) == 0 {
				return opt, errors.New("usage: tiny-agent --resume <session.jsonl>")
			}
			opt.resume = args[0]
			opt.hasResume = true
			args = args[1:]
		case "--dir":
			if len(args) == 0 {
				return opt, errors.New("usage: tiny-agent --dir <project-dir>")
			}
			opt.dirArg = args[0]
			opt.hasDir = true
			args = args[1:]
		case "--migrate-sessions":
			opt.migrate = true
		default:
			return opt, fmt.Errorf("usage: tiny-agent [-p] [--dir <dir>] [--resume <file>] [--migrate-sessions] [prompt]; unknown flag: %s", a)
		}
	}
	opt.args = args
	return opt, nil
}

// printExitCode maps a terminal status to the process exit code of `-p`.
func printExitCode(status string) int {
	switch status {
	case "completed":
		return 0
	case "interrupted":
		return 130
	}
	return 1
}

func isTTY(f *os.File) bool {
	st, err := f.Stat()
	if err != nil {
		return false
	}
	return st.Mode()&os.ModeCharDevice != 0
}

// runPrintMode: one turn, then exit (mirrors the line driver's Ctrl+C handling).
func runPrintMode(client ChatClient, session *Session, out IO, prompt string) string {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan string, 1)
	go func() { done <- RunTurn(ctx, client, session, prompt, out, false) }()
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt)
	defer signal.Stop(sigCh)
	var status string
	select {
	case status = <-done:
	case <-sigCh:
		cancel()
		status = <-done
	}
	out.Shutdown()
	return status
}

// runLineMode: run the initial task from argv (if any), then enter the REPL.
func runLineMode(client ChatClient, session *Session, out IO, sysPrompt, initial string) {
	in := newTermReplInput()
	if initial != "" {
		status := runTurnInterruptible(client, session, initial, out, in, false)
		if status == "interrupted" {
			out.Write("  [current turn interrupted; session kept]", "warn")
		}
	}
	replLoop(client, session, out, in, sysPrompt)
	in.Close()
	out.Shutdown()
}

func main() {
	cli, err := parseCLI(os.Args[1:])
	if err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		os.Exit(2)
	}
	if cli.migrate {
		wd, _ := os.Getwd()
		migrateSessions(wd)
		return
	}

	projectRoot := ""
	if cli.hasDir {
		if abs, err := filepath.Abs(cli.dirArg); err == nil {
			projectRoot = abs
		} else {
			projectRoot = cli.dirArg
		}
		_ = os.Chdir(projectRoot) // --dir: move the whole process into the project
	} else {
		wd, _ := os.Getwd()
		projectRoot = wd
	}

	initial := strings.Join(cli.args, " ")
	printPrompt := ""
	if cli.printMode {
		printPrompt = strings.TrimSpace(initial)
		if printPrompt == "" && !isTTY(os.Stdin) {
			data, _ := io.ReadAll(os.Stdin)
			printPrompt = strings.TrimSpace(string(data))
		}
		if printPrompt == "" {
			fmt.Fprintln(os.Stderr, "usage: tiny-agent -p <prompt> (or pipe the prompt on stdin)")
			os.Exit(2)
		}
	}

	var out IO
	if cli.printMode {
		out = newPrintIO()
	} else {
		out = newStdIO()
	}

	// auto-probe llama-server, unless model and ctx were explicitly set via env or .env
	if !(envExplicit("TINY_AGENT_CTX") && envExplicit("TINY_AGENT_MODEL")) {
		out.Write("  [detecting server model & context...]", "dim")
		dctx, dmodel := detectServerProps(BASE_URL, 3*time.Second)
		if envExplicit("TINY_AGENT_CTX") {
			dctx = nil
		}
		if envExplicit("TINY_AGENT_MODEL") {
			dmodel = nil
		}
		if dctx != nil || (dmodel != nil && *dmodel != "") {
			if dctx != nil {
				CTX_BUDGET = *dctx
				PRESSURE_RATIO = adaptivePressureRatio(*dctx)
			}
			if dmodel != nil && *dmodel != "" {
				MODEL = *dmodel
			}
			out.Write(fmt.Sprintf("  [detected: model=%s ctx=%d pressure=%.0f%%]", MODEL, CTX_BUDGET, PRESSURE_RATIO*100), "")
		} else {
			out.Write(fmt.Sprintf("  [detection failed, using defaults: model=%s ctx=%d]", MODEL, CTX_BUDGET), "")
		}
	}

	logger := &SessionLogger{Dir: TINY_AGENT_DIR, Enabled: SESSION_AUTOSAVE}
	removed, freed := logger.Cleanup(TINY_AGENT_DIR, SESSION_KEEP_DAYS, SESSION_KEEP_EMPTY_DAYS, cli.resume)
	if removed > 0 {
		out.Write(fmt.Sprintf("  [cleanup: removed %d expired session(s) (empty>%dd/normal>%dd), freed %.0fK]",
			removed, SESSION_KEEP_EMPTY_DAYS, SESSION_KEEP_DAYS, float64(freed)/1024), "")
	}
	removedOut := CleanupOutputs(filepath.Join(projectRoot, ".tiny-agent", "outputs"), OUTPUT_KEEP_DAYS)
	if removedOut > 0 {
		out.Write(fmt.Sprintf("  [cleanup: removed %d output files older than %d days (.tiny-agent/outputs)]",
			removedOut, OUTPUT_KEEP_DAYS), "")
	}

	ConfigureTools(MULTIMODAL, WEB_ENABLED, TAVILY_API_KEY)
	SetCtxBudget(CTX_BUDGET)
	apiKey := envGet("TINY_AGENT_API_KEY", "none")

	var session *Session
	sysPrompt := ""
	if cli.hasResume {
		restored, err := restoreSession(cli.resume, logger, out)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cannot restore %s: %v\n", cli.resume, err)
			os.Exit(1)
		}
		session = NewSession(logger.ProjectRoot)
		session.Messages = restored
		session.Logger = logger
		session.Status = STATUS
		if len(restored) > 0 {
			sysPrompt = restored[0].Content.Text
		}
	} else {
		sysPrompt = systemPrompt(projectRoot)
		session = NewSession(projectRoot)
		session.Messages = []Message{{Role: "system", Content: TextContent(sysPrompt)}}
		session.Logger = logger
		session.Status = STATUS
		logger.Start(sysPrompt, projectRoot)
	}

	client := newChatClient(BASE_URL, apiKey)
	STATUS.Messages = len(session.Messages)
	out.Write(fmt.Sprintf("tiny-agent | %s | model=%s | ctx=%d | pressure=%.0f%%",
		BASE_URL, MODEL, CTX_BUDGET, PRESSURE_RATIO*100), "")
	if logger.Path != "" {
		if cli.printMode {
			// PrintIO drops dim lines; resumability stays discoverable on stderr
			fmt.Fprintf(os.Stderr, "session log: %s\n", logger.Path)
		} else {
			out.Write(fmt.Sprintf("session log: %s", logger.Path), "dim")
		}
	}
	out.Write("Commands: /new | /resume | /paste | /compact | /skill | /status | /detect | /help | /exit(/quit) | !cmd runs a shell command", "")

	if cli.printMode {
		os.Exit(printExitCode(runPrintMode(client, session, out, printPrompt)))
	}
	runLineMode(client, session, out, sysPrompt, initial)
}
