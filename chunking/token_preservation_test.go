package chunking

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestTokenChunkerPreservesSource(t *testing.T) {
	t.Parallel()
	chunker, err := NewTokenChunker("")
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{
		"one two three four five six seven eight nine ten",
		"Hello. The sentence continues with additional words.",
		"foo bar foo bar foo bar foo bar",
		" \n\t \n\t \n\t ",
		"中文🙂abc 日本語🌍 done",
	} {
		for _, size := range []int{1, 2, 5} {
			chunks := chunker.Chunk(text, size, 0)
			var combined strings.Builder
			end := 0
			for _, chunk := range chunks {
				if !utf8.ValidString(chunk.Text) {
					t.Fatalf("invalid UTF-8 chunk %q", chunk.Text)
				}
				if chunk.StartChar != end || text[chunk.StartChar:chunk.EndChar] != chunk.Text {
					t.Fatalf("noncontiguous source span for %q at size %d: %#v", text, size, chunk)
				}
				if chunk.TokenCount > size && utf8.RuneCountInString(chunk.Text) != 1 {
					t.Fatalf("multi-rune chunk exceeds budget %d: %#v", size, chunk)
				}
				combined.WriteString(chunk.Text)
				end = chunk.EndChar
			}
			if combined.String() != text {
				t.Fatalf("lost text at size %d: got %q, want %q", size, combined.String(), text)
			}
		}
	}
}

func TestTokenChunkerOverlapKeepsSourceSpans(t *testing.T) {
	t.Parallel()
	chunker, err := NewTokenChunker("")
	if err != nil {
		t.Fatal(err)
	}
	text := "你好🙂 one two three four 你好🙂 five six seven"
	chunks := chunker.Chunk(text, 4, 2)
	end := 0
	previousStart := -1
	for _, chunk := range chunks {
		if chunk.StartChar <= previousStart || chunk.StartChar > end || !utf8.ValidString(chunk.Text) {
			t.Fatalf("invalid overlapping source span: %#v", chunk)
		}
		if text[chunk.StartChar:chunk.EndChar] != chunk.Text {
			t.Fatalf("source span mismatch: %#v", chunk)
		}
		previousStart = chunk.StartChar
		end = chunk.EndChar
	}
	if end != len(text) {
		t.Fatalf("source coverage ends at %d, want %d", end, len(text))
	}
}
