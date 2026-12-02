//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package ingestfs

import (
	"context"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/dotcommander/reliquary/pipeline/ingest"
)

func TestReadRejectsFIFOReplacementWithoutWaitingForWriter(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	path := writeTestFile(t, dir, "file", "data")
	reader := newTestReader(t, Config{Root: dir, Source: "disk"})
	if err := reader.takeSnapshot(context.Background()); err != nil {
		t.Fatal(err)
	}
	open := reader.open
	reader.open = func(path string) (sourceFile, error) {
		if err := os.Remove(path); err != nil {
			return nil, err
		}
		if err := syscall.Mkfifo(path, 0o600); err != nil {
			return nil, err
		}
		return open(path)
	}
	type outcome struct {
		batch ingest.Batch[[]byte]
		err   error
	}
	done := make(chan outcome, 1)
	go func() {
		batch, err := reader.Read(context.Background(), ingest.Cursor{})
		done <- outcome{batch: batch, err: err}
	}()

	select {
	case result := <-done:
		if result.err == nil || !strings.Contains(result.err.Error(), "file changed after snapshot") {
			t.Fatalf("Read() error = %v, want snapshot mutation error", result.err)
		}
		if len(result.batch.Records) != 0 {
			t.Fatalf("Read() returned partial records: %#v", result.batch.Records)
		}
	case <-time.After(5 * time.Second):
		// Supply a writer on failure so a blocking read-only open can finish
		// and the test can report the regression without leaving a goroutine.
		rescue, err := os.OpenFile(path, os.O_RDWR|syscall.O_NONBLOCK, 0)
		if err != nil {
			t.Fatalf("Read() waited for a FIFO writer; unblock: %v", err)
		}
		defer rescue.Close()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("Read() remained blocked after providing a FIFO writer")
		}
		t.Fatal("Read() waited for a FIFO writer")
	}
}
