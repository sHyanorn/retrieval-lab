//go:build unix

package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

// distances scores four queries by distance: each query's relevant document
// at rank 1 with 0.1, an unjudged one at rank 2 with 0.2. Read by score, it
// ranks the relevant documents second, as does the candidate run below, so
// a gate that missed the distances would pass the candidate.
const distances = "q1 Q0 r1 1 0.1 t\nq1 Q0 u1 2 0.2 t\nq2 Q0 r2 1 0.1 t\nq2 Q0 u1 2 0.2 t\n" +
	"q3 Q0 r3 1 0.1 t\nq3 Q0 u1 2 0.2 t\nq4 Q0 r4 1 0.1 t\nq4 Q0 u1 2 0.2 t\n"

// gateOnPipe runs the command with the baseline read from the pipe at path
// and returns its exit status and stderr. Past 10 s, as when it opens the
// pipe a second time and waits for a writer, it calls release and fails the
// test.
func gateOnPipe(t *testing.T, path string, release func()) (int, string) {
	t.Helper()
	f := files(t, map[string]string{"qrels": qrels(4), "candidate": run(4, func(int) int { return 2 })})
	type result struct {
		code   int
		stderr string
	}
	done := make(chan result, 1)
	go func() {
		var stdout, stderr bytes.Buffer
		code := gate([]string{"-qrels", f["qrels"], "-baseline", path, "-candidate", f["candidate"]}, &stdout, &stderr)
		done <- result{code, stderr.String()}
	}()
	select {
	case r := <-done:
		return r.code, r.stderr
	case <-time.After(10 * time.Second):
		release()
		t.Fatalf("gate still running after 10 s on %s", path)
		return 0, ""
	}
}

// A run of distances read through a named pipe is the same error as from a
// file.
func TestDistancesThroughANamedPipe(t *testing.T) {
	fifo := filepath.Join(t.TempDir(), "baseline")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatal(err)
	}
	go func() { _ = os.WriteFile(fifo, []byte(distances), 0o600) }() //nolint:errcheck // a failed write shows as the gate's result
	// A writer that opens and closes the pipe lets a reader waiting for one
	// go on, to the end of the file.
	release := func() {
		if w, err := os.OpenFile(fifo, os.O_WRONLY|syscall.O_NONBLOCK, 0); err == nil {
			_ = w.Close() //nolint:errcheck // the open alone wakes the reader
		}
	}
	code, stderr := gateOnPipe(t, fifo, release)
	if code != 1 || !strings.Contains(stderr, "the score rises with the rank in 4 of its 4 queries") {
		t.Fatalf("exit %d, stderr %q", code, stderr)
	}
}

// A run of distances read as the shell's process substitution passes it,
// <(zcat run.gz), a path in /dev/fd of a pipe whose writer has written the
// file and closed it, is the same error as from a file.
func TestDistancesThroughProcessSubstitution(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close() //nolint:errcheck // read-only
	if _, err := w.WriteString(distances); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	code, stderr := gateOnPipe(t, fmt.Sprintf("/dev/fd/%d", r.Fd()), func() {})
	if code != 1 || !strings.Contains(stderr, "the score rises with the rank in 4 of its 4 queries") {
		t.Fatalf("exit %d, stderr %q", code, stderr)
	}
}

// A page that goes to a pipe, as with -judge /dev/stdout, is written, and the gate does
// not wait for what the pipe holds (D142).
func TestPageToAPipe(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close() //nolint:errcheck // read-only
	f := files(t, map[string]string{"queries": questions(1), "run": results(1, func(int) string { return "a" })})
	done := make(chan int, 1)
	go func() {
		done <- gate([]string{"-queries", f["queries"], "-baseline", f["run"], "-candidate", f["run"], "-judge", fmt.Sprintf("/dev/fd/%d", w.Fd())}, io.Discard, io.Discard)
	}()
	select {
	case code := <-done:
		if code != 3 {
			t.Errorf("exit %d", code)
		}
	case <-time.After(10 * time.Second):
		t.Error("gate still running after 10 s")
	}
	_ = w.Close() //nolint:errcheck // the pipe has what the gate wrote
}
