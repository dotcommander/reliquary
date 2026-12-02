package memory

import (
	"sync"
	"testing"
)

func TestCleanupCloseBeforeStart(t *testing.T) {
	allowStart := make(chan struct{})
	started := make(chan struct{})
	halt := make(chan struct{})
	exited := make(chan struct{})
	stopCalled := make(chan struct{})
	closeHalt := sync.OnceFunc(func() { close(halt) })
	signalStop := sync.OnceFunc(func() { close(stopCalled) })
	closeWorker := startCleanup(func() {
		<-allowStart
		close(started)
		<-halt
		close(exited)
	}, func() {
		signalStop()
		select {
		case <-started:
			closeHalt()
		default:
			// Matches ttlcache.Stop when Start hasn't run yet.
		}
	})
	var callers sync.WaitGroup
	callers.Go(closeWorker)
	callers.Go(closeWorker)
	<-stopCalled
	close(allowStart)
	callers.Wait()
	select {
	case <-exited:
	default:
		t.Fatal("Close returned before cleanup exited")
	}
}
