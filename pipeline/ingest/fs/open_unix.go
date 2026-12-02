//go:build unix

package ingestfs

import (
	"os"
	"syscall"
)

func openSourceFile(path string) (sourceFile, error) {
	// A regular file can be replaced by a FIFO after the path check. Open
	// without waiting for a writer so readFile can validate the descriptor.
	return os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
}
