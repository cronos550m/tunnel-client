package mcpclient

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	"github.com/modelcontextprotocol/go-sdk/mcp"
	"go.uber.org/fx"

	"github.com/openai/tunnel-client/pkg/config"
	tclog "github.com/openai/tunnel-client/pkg/log"
)

const (
	stdioProcessStopTimeout     = 2 * time.Second
	stdioProcessKillWaitTimeout = 500 * time.Millisecond
)

type stdioCommandTransport struct {
	logger     *slog.Logger
	lifecycle  fx.Lifecycle
	shutdowner fx.Shutdowner

	mu             sync.Mutex
	commandArgs    []string
	commandLabel   string
	active         *stdioCommandProcess
	connecting     bool
	connectingDone chan struct{}
	hookRegistered bool
	signals        chan os.Signal
	stopping       bool
	newIOTransport func(io.ReadCloser, io.WriteCloser) mcp.Transport

	shutdownOnce sync.Once
}

type stdioCommandProcess struct {
	cmd      *exec.Cmd
	stdin    io.WriteCloser
	stdout   io.ReadCloser
	waitDone chan struct{}
	conn     mcp.Connection

	mu             sync.Mutex
	expectedClose  bool
	closeRequested bool
	waitErr        error
	waitComplete   bool
}

// StdioRuntimeInfo describes the active stdio MCP process details.
type StdioRuntimeInfo struct {
	PID     int    `json:"pid,omitempty"`
	Command string `json:"command,omitempty"`
}

// StdioRuntimeInfoProvider exposes runtime details for stdio transport.
type StdioRuntimeInfoProvider interface {
	StdioRuntimeInfo() StdioRuntimeInfo
}

func newStdioCommandTransport(logger *slog.Logger, lifecycle fx.Lifecycle, shutdowner fx.Shutdowner) *stdioCommandTransport {
	if logger != nil {
		logger = logger.With(
			slog.String(tclog.FieldComponent, tclog.ComponentMcpClient),
			slog.String("transport", "stdio"),
		)
	}
	return &stdioCommandTransport{
		logger:     logger,
		lifecycle:  lifecycle,
		shutdowner: shutdowner,
		newIOTransport: func(reader io.ReadCloser, writer io.WriteCloser) mcp.Transport {
			return &mcp.IOTransport{Reader: reader, Writer: writer}
		},
	}
}

func (t *stdioCommandTransport) Transport(cfg *config.MCPConfig) (mcp.Transport, error) {
	if cfg == nil {
		return nil, errors.New("mcpclient: mcp config is required for stdio transport")
	}
	if len(cfg.CommandArgs) == 0 {
		return nil, errors.New("mcpclient: mcp.command is required for stdio transport")
	}
	if t.lifecycle == nil {
		return nil, errors.New("mcpclient: lifecycle is required for stdio transport")
	}

	commandLabel := strings.TrimSpace(cfg.Command)
	if commandLabel == "" {
		commandLabel = strings.Join(cfg.CommandArgs, " ")
	}

	t.mu.Lock()
	defer t.mu.Unlock()

	if len(t.commandArgs) == 0 {
		t.commandArgs = append([]string(nil), cfg.CommandArgs...)
		t.commandLabel = commandLabel
	} else if !sameStrings(t.commandArgs, cfg.CommandArgs) {
		return nil, errors.New("mcpclient: stdio transport command cannot change after initialization")
	}
	if !t.hookRegistered {
		t.lifecycle.Append(fx.Hook{
			OnStart: t.start,
			OnStop:  t.stop,
		})
		t.hookRegistered = true
	}

	return t, nil
}

func (t *stdioCommandTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	t.mu.Lock()
	if len(t.commandArgs) == 0 {
		t.mu.Unlock()
		return nil, errors.New("mcpclient: stdio transport is not configured")
	}
	if t.stopping {
		t.mu.Unlock()
		return nil, errors.New("mcpclient: stdio transport is stopping")
	}
	if t.active != nil || t.connecting {
		t.mu.Unlock()
		return nil, errors.New("mcpclient: stdio transport connection already active")
	}
	commandArgs := append([]string(nil), t.commandArgs...)
	commandLabel := t.commandLabel
	t.connecting = true
	connectingDone := make(chan struct{})
	t.connectingDone = connectingDone
	t.mu.Unlock()

	proc, err := t.startProcess(ctx, commandArgs, commandLabel)
	if err != nil {
		t.finishConnecting(connectingDone)
		return nil, err
	}
	go t.waitForExit(proc)

	transport := t.buildIOTransport(
		&stdioEOFReader{
			reader: proc.stdout,
			onEOF: func() {
				t.requestShutdownForProcess(proc, "stdio MCP command stdout closed", io.EOF)
			},
		},
		&stdioErrWriter{
			writer: proc.stdin,
			onError: func(err error) {
				t.requestShutdownForProcess(proc, "stdio MCP command stdin write failed", err)
			},
		},
	)
	if transport == nil {
		cleanupErr := t.closeProcess(proc, true)
		t.finishConnecting(connectingDone)
		return nil, errors.Join(errors.New("mcpclient: stdio IO transport is unavailable"), cleanupErr)
	}
	conn, err := transport.Connect(ctx)
	if err != nil {
		cleanupErr := t.closeProcess(proc, true)
		t.finishConnecting(connectingDone)
		return nil, errors.Join(err, cleanupErr)
	}
	proc.conn = conn

	t.mu.Lock()
	if t.stopping {
		t.mu.Unlock()
		cleanupErr := t.closeProcess(proc, true)
		t.finishConnecting(connectingDone)
		return nil, errors.Join(errors.New("mcpclient: stdio transport is stopping"), cleanupErr)
	}
	if t.active != nil {
		t.mu.Unlock()
		cleanupErr := t.closeProcess(proc, true)
		t.finishConnecting(connectingDone)
		return nil, errors.Join(errors.New("mcpclient: stdio transport connection already active"), cleanupErr)
	}
	if proc.isWaitComplete() {
		t.mu.Unlock()
		cleanupErr := t.closeProcess(proc, true)
		t.finishConnecting(connectingDone)
		return nil, errors.Join(errors.New("mcpclient: stdio command exited during connect"), proc.waitError(), cleanupErr)
	}
	t.active = proc
	t.finishConnectingLocked(connectingDone)
	t.mu.Unlock()

	t.logInfo(ctx, "stdio MCP command started", slog.String("command", commandLabel), slog.Int("pid", proc.cmd.Process.Pid))
	t.startSignalForwarding()
	return &stdioCommandConnection{parent: t, proc: proc, base: conn}, nil
}

func (t *stdioCommandTransport) buildIOTransport(reader io.ReadCloser, writer io.WriteCloser) mcp.Transport {
	t.mu.Lock()
	builder := t.newIOTransport
	t.mu.Unlock()
	if builder == nil {
		return nil
	}
	return builder(reader, writer)
}

func (t *stdioCommandTransport) startProcess(ctx context.Context, commandArgs []string, commandLabel string) (*stdioCommandProcess, error) {
	cmd := exec.Command(commandArgs[0], commandArgs[1:]...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("mcpclient: stdio command stdin pipe: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, fmt.Errorf("mcpclient: stdio command stdout pipe: %w", err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = stdout.Close()
		return nil, fmt.Errorf("mcpclient: start stdio command: %w", err)
	}
	return &stdioCommandProcess{cmd: cmd, stdin: stdin, stdout: stdout, waitDone: make(chan struct{})}, nil
}

func (t *stdioCommandTransport) start(context.Context) error {
	t.startSignalForwarding()
	return nil
}

func (t *stdioCommandTransport) stop(ctx context.Context) (err error) {
	t.mu.Lock()
	if t.stopping {
		active := t.active
		connectingDone := t.connectingDone
		t.mu.Unlock()
		defer t.stopSignalForwarding()
		if connectingDone != nil {
			if err := waitForConnectDone(ctx, connectingDone); err != nil {
				return err
			}
			active = t.currentActive()
		}
		if active != nil {
			return t.closeProcessWithContext(ctx, active, true)
		}
		return nil
	}
	t.stopping = true
	active := t.active
	connectingDone := t.connectingDone
	t.mu.Unlock()
	defer t.stopSignalForwarding()

	if connectingDone != nil {
		if err := waitForConnectDone(ctx, connectingDone); err != nil {
			return err
		}
		active = t.currentActive()
	}

	if active != nil {
		return t.closeProcessWithContext(ctx, active, true)
	}

	return nil
}

func (t *stdioCommandTransport) finishConnecting(connectingDone chan struct{}) {
	t.mu.Lock()
	t.finishConnectingLocked(connectingDone)
	t.mu.Unlock()
}

func (t *stdioCommandTransport) finishConnectingLocked(connectingDone chan struct{}) {
	if t.connectingDone == connectingDone {
		t.connecting = false
		t.connectingDone = nil
		close(connectingDone)
	}
}

func waitForConnectDone(ctx context.Context, done <-chan struct{}) error {
	if done == nil {
		return nil
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-done:
		return nil
	}
}

func (t *stdioCommandTransport) currentActive() *stdioCommandProcess {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.active
}

func (t *stdioCommandTransport) waitForProcessStop(ctx context.Context, proc *stdioCommandProcess) error {
	if proc == nil || proc.waitDone == nil {
		return nil
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-proc.waitDone:
		return proc.waitError()
	}
}

func (t *stdioCommandTransport) waitForExit(proc *stdioCommandProcess) {
	if proc == nil || proc.cmd == nil || proc.waitDone == nil {
		return
	}

	err := proc.cmd.Wait()
	expected := proc.isExpectedClose()
	if err != nil && expected {
		t.logInfo(context.Background(), "stdio MCP command exited after expected close", slog.String("command", t.commandLabel), slog.String("error", err.Error()))
	} else if err != nil {
		t.logWarn(context.Background(), "stdio MCP command exited", slog.String("command", t.commandLabel), slog.String("error", err.Error()))
	} else {
		t.logInfo(context.Background(), "stdio MCP command exited", slog.String("command", t.commandLabel))
	}
	if !expected && t.isActiveProcess(proc) && !t.isStopping() {
		t.requestShutdown("stdio MCP command exited", err)
	}
	proc.markWaitComplete(err)
	t.clearActive(proc)
}

func (t *stdioCommandTransport) isStopping() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.stopping
}

func (t *stdioCommandTransport) isActiveProcess(proc *stdioCommandProcess) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.active == proc
}

func (t *stdioCommandTransport) requestShutdownForProcess(proc *stdioCommandProcess, reason string, cause error) {
	if proc == nil || proc.isExpectedClose() || !t.isActiveProcess(proc) || t.isStopping() {
		return
	}
	t.requestShutdown(reason, cause)
}

func (t *stdioCommandTransport) requestShutdown(reason string, cause error) {
	if t == nil || t.isStopping() {
		return
	}
	t.shutdownOnce.Do(func() {
		attrs := []any{slog.String("reason", reason), slog.String("command", t.commandLabel)}
		if cause != nil {
			attrs = append(attrs, slog.String("error", cause.Error()))
		}
		if t.shutdowner == nil {
			t.logWarn(context.Background(), "stdio MCP command failed; shutdowner unavailable", attrs...)
			return
		}
		t.logWarn(context.Background(), "stdio MCP command failed; requesting tunnel-client shutdown", attrs...)
		if err := t.shutdowner.Shutdown(); err != nil {
			t.logWarn(context.Background(), "stdio MCP shutdown request failed", slog.String("error", err.Error()))
		}
	})
}

func (t *stdioCommandTransport) startSignalForwarding() {
	t.mu.Lock()
	if t.signals != nil {
		t.mu.Unlock()
		return
	}
	signals := make(chan os.Signal, 2)
	t.signals = signals
	t.mu.Unlock()

	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	go func() {
		for sig := range signals {
			t.mu.Lock()
			proc := t.active
			var osProc *os.Process
			if proc != nil && proc.cmd != nil {
				osProc = proc.cmd.Process
			}
			t.mu.Unlock()
			if osProc == nil {
				continue
			}
			_ = osProc.Signal(sig)
		}
	}()
}

func (t *stdioCommandTransport) stopSignalForwarding() {
	t.mu.Lock()
	signals := t.signals
	t.signals = nil
	t.mu.Unlock()
	if signals == nil {
		return
	}
	signal.Stop(signals)
	close(signals)
}

func (t *stdioCommandTransport) StdioRuntimeInfo() StdioRuntimeInfo {
	t.mu.Lock()
	defer t.mu.Unlock()

	info := StdioRuntimeInfo{Command: t.commandLabel}
	if info.Command == "" && len(t.commandArgs) > 0 {
		info.Command = strings.Join(t.commandArgs, " ")
	}
	if t.active != nil && t.active.cmd != nil && t.active.cmd.Process != nil && !t.active.isWaitComplete() {
		info.PID = t.active.cmd.Process.Pid
	}
	return info
}

func (t *stdioCommandTransport) clearActive(proc *stdioCommandProcess) {
	t.mu.Lock()
	if t.active == proc {
		t.active = nil
	}
	t.mu.Unlock()
}

func (t *stdioCommandTransport) closeProcess(proc *stdioCommandProcess, expected bool) error {
	ctx, cancel := context.WithTimeout(context.Background(), stdioProcessStopTimeout)
	defer cancel()
	return t.closeProcessWithContext(ctx, proc, expected)
}

func (t *stdioCommandTransport) closeProcessWithContext(ctx context.Context, proc *stdioCommandProcess, expected bool) error {
	if proc == nil {
		return nil
	}
	t.requestProcessStop(proc, expected)
	defer t.clearActive(proc)

	waitErr := t.waitForProcessStop(ctx, proc)
	if waitErr == nil {
		return nil
	}
	if errors.Is(waitErr, context.Canceled) || errors.Is(waitErr, context.DeadlineExceeded) {
		if proc.cmd != nil && proc.cmd.Process != nil {
			_ = proc.cmd.Process.Kill()
		}
		killCtx, cancel := context.WithTimeout(context.Background(), stdioProcessKillWaitTimeout)
		defer cancel()
		return errors.Join(waitErr, t.waitForProcessStop(killCtx, proc))
	}
	if expected {
		return nil
	}
	return waitErr
}

func (t *stdioCommandTransport) requestProcessStop(proc *stdioCommandProcess, expected bool) {
	if proc == nil {
		return
	}
	if expected {
		proc.markExpectedClose()
	}
	if !proc.markCloseRequested() {
		return
	}
	if proc.conn != nil {
		_ = proc.conn.Close()
	} else if proc.stdin != nil {
		_ = proc.stdin.Close()
	}
	if proc.cmd != nil && proc.cmd.Process != nil {
		_ = proc.cmd.Process.Signal(syscall.SIGTERM)
	}
}

func (t *stdioCommandTransport) logInfo(ctx context.Context, msg string, attrs ...any) {
	if t.logger == nil {
		return
	}
	t.logger.InfoContext(ctx, msg, attrs...)
}

func (t *stdioCommandTransport) logWarn(ctx context.Context, msg string, attrs ...any) {
	if t.logger == nil {
		return
	}
	t.logger.WarnContext(ctx, msg, attrs...)
}

type stdioCommandConnection struct {
	parent *stdioCommandTransport
	proc   *stdioCommandProcess
	base   mcp.Connection

	closeOnce sync.Once
	closeErr  error
}

func (c *stdioCommandConnection) Read(ctx context.Context) (jsonrpc.Message, error) {
	if c == nil || c.base == nil {
		return nil, nil
	}
	return c.base.Read(ctx)
}

func (c *stdioCommandConnection) Write(ctx context.Context, msg jsonrpc.Message) error {
	if c == nil || c.base == nil {
		return nil
	}
	return c.base.Write(ctx, msg)
}

func (c *stdioCommandConnection) Close() error {
	if c == nil || c.parent == nil || c.proc == nil {
		return nil
	}
	c.closeOnce.Do(func() {
		c.closeErr = c.parent.closeProcess(c.proc, true)
	})
	return c.closeErr
}

func (c *stdioCommandConnection) SessionID() string {
	if c == nil || c.base == nil {
		return ""
	}
	return c.base.SessionID()
}

func (p *stdioCommandProcess) markExpectedClose() {
	p.mu.Lock()
	p.expectedClose = true
	p.mu.Unlock()
}

func (p *stdioCommandProcess) isExpectedClose() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.expectedClose
}

func (p *stdioCommandProcess) markCloseRequested() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closeRequested {
		return false
	}
	p.closeRequested = true
	return true
}

func (p *stdioCommandProcess) markWaitComplete(err error) {
	p.mu.Lock()
	if p.waitComplete {
		p.mu.Unlock()
		return
	}
	p.waitErr = err
	p.waitComplete = true
	close(p.waitDone)
	p.mu.Unlock()
}

func (p *stdioCommandProcess) isWaitComplete() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.waitComplete
}

func (p *stdioCommandProcess) waitError() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.waitErr
}

func sameStrings(a, b []string) bool {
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

type stdioEOFReader struct {
	reader io.Reader
	onEOF  func()
}

func (r *stdioEOFReader) Read(p []byte) (int, error) {
	if r.reader == nil {
		return 0, io.EOF
	}
	n, err := r.reader.Read(p)
	if err != nil && errors.Is(err, io.EOF) && r.onEOF != nil {
		r.onEOF()
	}
	return n, err
}

func (r *stdioEOFReader) Close() error {
	if r.reader == nil {
		return nil
	}
	if closer, ok := r.reader.(io.Closer); ok {
		return closer.Close()
	}
	return nil
}

type stdioErrWriter struct {
	writer  io.Writer
	onError func(error)
}

func (w *stdioErrWriter) Write(p []byte) (int, error) {
	if w.writer == nil {
		return 0, io.ErrClosedPipe
	}
	n, err := w.writer.Write(p)
	if err != nil && w.onError != nil {
		w.onError(err)
	}
	return n, err
}

func (w *stdioErrWriter) Close() error {
	if w.writer == nil {
		return nil
	}
	if closer, ok := w.writer.(io.Closer); ok {
		return closer.Close()
	}
	return nil
}
