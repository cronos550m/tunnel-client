package mcpclient

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/stretchr/testify/require"
	"go.uber.org/fx"

	"github.com/openai/tunnel-client/pkg/config"
)

type stubLifecycle struct {
	hooks []fx.Hook
}

func (s *stubLifecycle) Append(hook fx.Hook) {
	s.hooks = append(s.hooks, hook)
}

type stubShutdowner struct {
	ch chan struct{}
}

func (s *stubShutdowner) Shutdown(...fx.ShutdownOption) error {
	if s == nil || s.ch == nil {
		return nil
	}
	select {
	case s.ch <- struct{}{}:
	default:
	}
	return nil
}

func TestStdioCommandTransportRequiresCommand(t *testing.T) {
	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)

	_, err := transport.Transport(&config.MCPConfig{})
	if err == nil {
		t.Fatal("expected error for missing command args")
	}
}

func TestStdioCommandTransportStartStop(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)

	commandArgs := helperCommandArgs()
	cfg := &config.MCPConfig{
		Command:     strings.Join(commandArgs, " "),
		CommandArgs: commandArgs,
	}
	base, err := transport.Transport(cfg)
	require.NoError(t, err)
	require.Len(t, lifecycle.hooks, 1)

	hook := lifecycle.hooks[0]
	require.NotNil(t, hook.OnStart)
	require.NotNil(t, hook.OnStop)
	require.NoError(t, hook.OnStart(context.Background()))

	conn, err := base.Connect(context.Background())
	require.NoError(t, err)
	require.NotNil(t, conn)

	info := transport.StdioRuntimeInfo()
	require.Equal(t, cfg.Command, info.Command)
	require.Greater(t, info.PID, 0)

	stopCtx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	require.NoError(t, hook.OnStop(stopCtx))
}

func TestStdioCommandTransportFreshLifecycleAfterClose(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)

	first, err := base.Connect(context.Background())
	require.NoError(t, err)
	firstInfo := transport.StdioRuntimeInfo()
	require.Greater(t, firstInfo.PID, 0)
	require.NoError(t, first.Close())
	require.Equal(t, 0, transport.StdioRuntimeInfo().PID)
	assertNoShutdown(t, shutdowner.ch)

	second, err := base.Connect(context.Background())
	require.NoError(t, err)
	secondInfo := transport.StdioRuntimeInfo()
	require.Greater(t, secondInfo.PID, 0)
	require.NotEqual(t, firstInfo.PID, secondInfo.PID)
	require.NoError(t, second.Close())
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportExpectedCloseDoesNotRequestShutdown(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)

	conn, err := base.Connect(context.Background())
	require.NoError(t, err)
	require.NoError(t, conn.Close())
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportConnectFailureReapsStartedChild(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")
	pidFile := filepath.Join(t.TempDir(), "pid")
	t.Setenv("TEST_HELPER_PID_FILE", pidFile)

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	connectErr := errors.New("injected IOTransport connect failure")
	transport.newIOTransport = func(io.ReadCloser, io.WriteCloser) mcp.Transport {
		return failingAfterPIDFileMCPTransport{pidFile: pidFile, err: connectErr}
	}
	base := mustBuildStdioTransport(t, transport)

	started := time.Now()
	conn, err := base.Connect(context.Background())
	require.Nil(t, conn)
	require.ErrorIs(t, err, connectErr)
	require.Less(t, time.Since(started), time.Second, "connect failure cleanup should not wait on artificial reaping timeouts")

	pid := readHelperPID(t, pidFile)
	require.Eventually(t, func() bool { return !processExists(pid) }, 2*time.Second, 10*time.Millisecond)
	require.Equal(t, 0, transport.StdioRuntimeInfo().PID)
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportStopRacingInFlightConnectCleansUp(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")
	pidFile := filepath.Join(t.TempDir(), "pid")
	t.Setenv("TEST_HELPER_PID_FILE", pidFile)

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	blockingTransport := newBlockingMCPTransport()
	transport.newIOTransport = func(io.ReadCloser, io.WriteCloser) mcp.Transport {
		return blockingTransport
	}
	base := mustBuildStdioTransport(t, transport)
	require.Len(t, lifecycle.hooks, 1)
	hook := lifecycle.hooks[0]
	require.NoError(t, hook.OnStart(context.Background()))

	connectDone := make(chan error, 1)
	go func() {
		conn, err := base.Connect(context.Background())
		if conn != nil {
			_ = conn.Close()
		}
		connectDone <- err
	}()
	waitForClosed(t, blockingTransport.started, "blocked IOTransport Connect")

	stopCtx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	stopErr := hook.OnStop(stopCtx)
	cancel()
	require.ErrorIs(t, stopErr, context.DeadlineExceeded)
	require.True(t, stdioSignalsStopped(transport))

	close(blockingTransport.release)
	err := waitForErr(t, connectDone, "in-flight Connect cleanup")
	require.ErrorContains(t, err, "stdio transport is stopping")

	pid := readHelperPID(t, pidFile)
	require.Eventually(t, func() bool { return !processExists(pid) }, 2*time.Second, 10*time.Millisecond)
	require.Equal(t, 0, transport.StdioRuntimeInfo().PID)
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportConcurrentConnectDuringInFlightConnectDoesNotFanOut(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")
	pidFile := filepath.Join(t.TempDir(), "pid")
	t.Setenv("TEST_HELPER_PID_FILE", pidFile)

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	blockingTransport := newBlockingMCPTransport()
	transport.newIOTransport = func(io.ReadCloser, io.WriteCloser) mcp.Transport {
		return blockingTransport
	}
	base := mustBuildStdioTransport(t, transport)

	firstDone := make(chan struct {
		conn mcp.Connection
		err  error
	}, 1)
	go func() {
		conn, err := base.Connect(context.Background())
		firstDone <- struct {
			conn mcp.Connection
			err  error
		}{conn: conn, err: err}
	}()
	waitForClosed(t, blockingTransport.started, "blocked IOTransport Connect")

	second, err := base.Connect(context.Background())
	require.Nil(t, second)
	require.ErrorContains(t, err, "connection already active")
	require.Len(t, readHelperPIDs(t, pidFile), 1)

	close(blockingTransport.release)
	first := waitForConnectResult(t, firstDone)
	require.NoError(t, first.err)
	require.NotNil(t, first.conn)
	require.Len(t, readHelperPIDs(t, pidFile), 1)
	require.NoError(t, first.conn.Close())
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportRequestsShutdownAfterExit(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "exit")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)

	conn, err := base.Connect(context.Background())
	require.NoError(t, err)
	require.NotNil(t, conn)

	select {
	case <-shutdowner.ch:
	case <-time.After(5 * time.Second):
		t.Fatal("expected shutdown request after command exit")
	}
	require.Eventually(t, func() bool {
		return transport.StdioRuntimeInfo().PID == 0
	}, 5*time.Second, 10*time.Millisecond)

	_ = conn.Close()
}

func TestStdioCommandTransportReconnectsAndExchangesAfterLogicalClose(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "rpc")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)
	shared := NewSharedConnectionTransport(base)
	require.NotNil(t, shared)

	first, err := shared.Connect(context.Background())
	require.NoError(t, err)
	assertPingRoundTrip(t, first, "first")
	require.NoError(t, first.Close())
	assertNoShutdown(t, shutdowner.ch)

	second, err := shared.Connect(context.Background())
	require.NoError(t, err)
	assertPingRoundTrip(t, second, "second")
	require.NoError(t, second.Close())
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportSharedReconnectsAfterTTLStyleClose(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "rpc")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)
	shared := NewSharedConnectionTransport(base)
	require.NotNil(t, shared)

	first, err := shared.Connect(context.Background())
	require.NoError(t, err)
	assertPingRoundTrip(t, first, "ttl-before")

	// Equivalent in intent to dispatcher TTL recycle: close the shared logical
	// connection directly, then prove the next Connect gets fresh usable stdio.
	require.NoError(t, first.Close())
	assertNoShutdown(t, shutdowner.ch)

	second, err := shared.Connect(context.Background())
	require.NoError(t, err)
	assertPingRoundTrip(t, second, "ttl-after")
	require.NoError(t, second.Close())
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioCommandTransportRepeatedSharedRecycleCreatesFreshProcesses(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "rpc")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)
	shared := NewSharedConnectionTransport(base)
	require.NotNil(t, shared)

	seenPIDs := make(map[int]bool)
	for _, id := range []string{"recycle-a", "recycle-b", "recycle-c"} {
		conn, err := shared.Connect(context.Background())
		require.NoError(t, err)
		info := transport.StdioRuntimeInfo()
		require.Greater(t, info.PID, 0)
		require.False(t, seenPIDs[info.PID], "recycle %q reused pid %d", id, info.PID)
		seenPIDs[info.PID] = true
		assertPingRoundTrip(t, conn, id)
		require.NoError(t, conn.Close())
		require.Equal(t, 0, transport.StdioRuntimeInfo().PID)
		assertNoShutdown(t, shutdowner.ch)
	}
	require.Len(t, seenPIDs, 3)
}

func TestStdioCommandTransportProcessCompletionSupportsMultipleWaiters(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{ch: make(chan struct{}, 1)}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)

	conn, err := base.Connect(context.Background())
	require.NoError(t, err)
	require.NotNil(t, conn)
	proc := transport.currentActive()
	require.NotNil(t, proc)

	var wg sync.WaitGroup
	errs := make(chan error, 3)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			errs <- transport.waitForProcessStop(ctx, proc)
		}()
	}

	require.NoError(t, conn.Close())
	wg.Wait()
	close(errs)
	for err := range errs {
		require.False(t, errors.Is(err, context.DeadlineExceeded), "waiter timed out instead of observing process completion")
		require.False(t, errors.Is(err, context.Canceled), "waiter was canceled instead of observing process completion")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	err = transport.waitForProcessStop(ctx, proc)
	require.False(t, errors.Is(err, context.DeadlineExceeded), "late waiter timed out instead of observing closed completion")
	require.False(t, errors.Is(err, context.Canceled), "late waiter was canceled instead of observing closed completion")
	assertNoShutdown(t, shutdowner.ch)
}

func TestStdioEOFReaderCallsOnEOF(t *testing.T) {
	t.Parallel()

	called := false
	reader := &stdioEOFReader{
		reader: strings.NewReader(""),
		onEOF: func() {
			called = true
		},
	}

	_, err := reader.Read(make([]byte, 1))

	require.ErrorIs(t, err, io.EOF)
	require.True(t, called)
}

func TestStdioErrWriterCallsOnWriteError(t *testing.T) {
	t.Parallel()

	writeErr := errors.New("write failed")
	var gotErr error
	writer := &stdioErrWriter{
		writer: errWriter{err: writeErr},
		onError: func(err error) {
			gotErr = err
		},
	}

	_, err := writer.Write([]byte("request"))

	require.ErrorIs(t, err, writeErr)
	require.ErrorIs(t, gotErr, writeErr)
}

func TestStdioCommandTransportRuntimeInfo(t *testing.T) {
	t.Setenv("GO_WANT_HELPER_PROCESS", "1")
	t.Setenv("TEST_HELPER_MODE", "wait")

	lifecycle := &stubLifecycle{}
	shutdowner := &stubShutdowner{}
	transport := newStdioCommandTransport(slog.New(slog.NewTextHandler(io.Discard, nil)), lifecycle, shutdowner)
	base := mustBuildStdioTransport(t, transport)

	conn, err := base.Connect(context.Background())
	require.NoError(t, err)

	info := transport.StdioRuntimeInfo()
	require.Contains(t, info.Command, "TestHelperProcess")
	require.Greater(t, info.PID, 0)
	require.NoError(t, conn.Close())
	require.Equal(t, 0, transport.StdioRuntimeInfo().PID)
}

func mustBuildStdioTransport(t *testing.T, transport *stdioCommandTransport) mcp.Transport {
	t.Helper()
	commandArgs := helperCommandArgs()
	base, err := transport.Transport(&config.MCPConfig{
		Command:     strings.Join(commandArgs, " "),
		CommandArgs: commandArgs,
	})
	require.NoError(t, err)
	return base
}

func assertPingRoundTrip(t *testing.T, conn mcp.Connection, id string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	reqID, err := jsonrpc.MakeID(id)
	require.NoError(t, err)
	require.NoError(t, conn.Write(ctx, &jsonrpc.Request{ID: reqID, Method: "ping"}))
	msg, err := conn.Read(ctx)
	require.NoError(t, err)
	resp, ok := msg.(*jsonrpc.Response)
	require.True(t, ok)
	require.Equal(t, reqID, resp.ID)
	require.Nil(t, resp.Error)
}

func assertNoShutdown(t *testing.T, ch <-chan struct{}) {
	t.Helper()
	select {
	case <-ch:
		t.Fatal("unexpected shutdown request")
	case <-time.After(100 * time.Millisecond):
	}
}

func stdioSignalsStopped(transport *stdioCommandTransport) bool {
	transport.mu.Lock()
	defer transport.mu.Unlock()
	return transport.signals == nil
}

func waitForClosed(t *testing.T, ch <-chan struct{}, description string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for %s", description)
	}
}

func waitForErr(t *testing.T, ch <-chan error, description string) error {
	t.Helper()
	select {
	case err := <-ch:
		return err
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for %s", description)
		return nil
	}
}

func waitForConnectResult(t *testing.T, ch <-chan struct {
	conn mcp.Connection
	err  error
}) struct {
	conn mcp.Connection
	err  error
} {
	t.Helper()
	select {
	case result := <-ch:
		return result
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for Connect result")
		return struct {
			conn mcp.Connection
			err  error
		}{}
	}
}

func readHelperPID(t *testing.T, path string) int {
	t.Helper()
	pids := readHelperPIDs(t, path)
	require.NotEmpty(t, pids)
	return pids[0]
}

func readHelperPIDs(t *testing.T, path string) []int {
	t.Helper()
	var pids []int
	require.Eventually(t, func() bool {
		contents, err := os.ReadFile(path)
		if err != nil {
			return false
		}
		lines := strings.Fields(string(contents))
		pids = pids[:0]
		for _, line := range lines {
			pid, err := strconv.Atoi(line)
			if err != nil || pid <= 0 {
				return false
			}
			pids = append(pids, pid)
		}
		return len(pids) > 0
	}, 2*time.Second, 10*time.Millisecond)
	return append([]int(nil), pids...)
}

func processExists(pid int) bool {
	if pid <= 0 {
		return false
	}
	proc, err := os.FindProcess(pid)
	if err != nil {
		return false
	}
	return proc.Signal(syscall.Signal(0)) == nil
}

func helperCommandArgs() []string {
	return []string{os.Args[0], "-test.run=TestHelperProcess"}
}

func TestHelperProcess(t *testing.T) {
	if os.Getenv("GO_WANT_HELPER_PROCESS") != "1" {
		return
	}
	writeHelperPID()
	switch os.Getenv("TEST_HELPER_MODE") {
	case "exit":
		os.Exit(0)
	case "rpc":
		runJSONRPCHelper()
		os.Exit(0)
	default:
		_, _ = io.Copy(io.Discard, os.Stdin)
		os.Exit(0)
	}
}

func writeHelperPID() {
	path := os.Getenv("TEST_HELPER_PID_FILE")
	if path == "" {
		return
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		os.Exit(4)
	}
	defer f.Close()
	if _, err := fmt.Fprintf(f, "%d\n", os.Getpid()); err != nil {
		os.Exit(5)
	}
}

func runJSONRPCHelper() {
	scanner := bufio.NewScanner(os.Stdin)
	for scanner.Scan() {
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &req); err != nil || len(req.ID) == 0 {
			continue
		}
		result := json.RawMessage(`{}`)
		if req.Method == "initialize" {
			result = json.RawMessage(`{"protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"stdio-helper","version":"test"}}`)
		}
		resp := struct {
			JSONRPC string          `json:"jsonrpc"`
			ID      json.RawMessage `json:"id"`
			Result  json.RawMessage `json:"result"`
		}{JSONRPC: "2.0", ID: req.ID, Result: result}
		_ = json.NewEncoder(os.Stdout).Encode(resp)
	}
}

type errWriter struct {
	err error
}

func (w errWriter) Write([]byte) (int, error) {
	return 0, w.err
}

type failingAfterPIDFileMCPTransport struct {
	pidFile string
	err     error
}

func (t failingAfterPIDFileMCPTransport) Connect(context.Context) (mcp.Connection, error) {
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if contents, err := os.ReadFile(t.pidFile); err == nil && strings.TrimSpace(string(contents)) != "" {
			return nil, t.err
		}
		time.Sleep(10 * time.Millisecond)
	}
	return nil, t.err
}

type blockingMCPTransport struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func newBlockingMCPTransport() *blockingMCPTransport {
	return &blockingMCPTransport{
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
}

func (t *blockingMCPTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	t.once.Do(func() { close(t.started) })
	select {
	case <-t.release:
		return &noopMCPConnection{}, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

type noopMCPConnection struct{}

func (*noopMCPConnection) Read(ctx context.Context) (jsonrpc.Message, error) {
	<-ctx.Done()
	return nil, ctx.Err()
}

func (*noopMCPConnection) Write(context.Context, jsonrpc.Message) error { return nil }

func (*noopMCPConnection) Close() error { return nil }

func (*noopMCPConnection) SessionID() string { return "" }
