package chunking

import (
	"crypto/sha256"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestLocalVocabulariesMatchUpstreamDigests(t *testing.T) {
	t.Parallel()
	hashes := map[string]string{
		"r50k_base":   "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
		"p50k_base":   "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
		"cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
		"o200k_base":  "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
	}
	for name, want := range hashes {
		reader, err := openLocalVocabulary(name)
		if err != nil {
			t.Fatal(err)
		}
		hash := sha256.New()
		_, err = io.Copy(hash, reader)
		reader.Close()
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprintf("%x", hash.Sum(nil)); got != want {
			t.Fatalf("%s digest = %s, want %s", name, got, want)
		}
	}
}

func TestLocalEncodersWorkWithEmptyDiskCache(t *testing.T) {
	cache := filepath.Join(t.TempDir(), "unused-cache")
	t.Setenv("TIKTOKEN_CACHE_DIR", cache)
	t.Setenv("DATA_GYM_CACHE_DIR", cache)
	for _, name := range []string{"cl100k_base", "o200k_base", "p50k_base", "p50k_edit", "r50k_base"} {
		// Construct directly to exercise cold vocabulary loading independently of
		// encoderCache and other tests in this process.
		encoder, err := newLocalEncoder(name)
		if err != nil {
			t.Fatal(err)
		}
		text := "Hello, world! 中文🙂"
		tokens := encoder.Encode(text, nil, nil)
		if got := encoder.Decode(tokens); got != text {
			t.Fatalf("%s roundtrip = %q", name, got)
		}
	}
	if _, err := os.Stat(cache); !os.IsNotExist(err) {
		t.Fatalf("tokenizer touched disk cache: %v", err)
	}
}
