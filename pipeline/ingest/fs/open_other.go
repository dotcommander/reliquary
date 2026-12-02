//go:build !unix

package ingestfs

import "os"

func openSourceFile(path string) (sourceFile, error) {
	return os.Open(path)
}
