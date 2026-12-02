package chunking

import (
	"fmt"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/pkoukk/tiktoken-go"
)

// Default token encoding for LLM chunking.
const defaultEncoding = "cl100k_base"

// Each supported vocabulary is initialized once, even on concurrent first use.
var encoderCache = func() map[string]func() (*tiktoken.Tiktoken, error) {
	cache := make(map[string]func() (*tiktoken.Tiktoken, error), len(localEncodings))
	for name := range localEncodings {
		cache[name] = sync.OnceValues(func() (*tiktoken.Tiktoken, error) { return newLocalEncoder(name) })
	}
	return cache
}()

// Tokenizer is the consumer-owned tokenization boundary used for chunk sizing
// and preflight estimates. Implementations must use the tokenizer associated
// with the target provider or local model.
type Tokenizer interface {
	Encode(text string) ([]int, error)
	Count(text string) (int, error)
}

// TiktokenTokenizer provides OpenAI-compatible preflight estimates. API
// responses remain authoritative for actual request usage.
type TiktokenTokenizer struct {
	encoding string
}

// NewTiktokenTokenizer creates an OpenAI preflight tokenizer for encoding.
// Empty encoding defaults to cl100k_base.
func NewTiktokenTokenizer(encoding string) (*TiktokenTokenizer, error) {
	if encoding == "" {
		encoding = defaultEncoding
	}
	if _, err := getEncoder(encoding); err != nil {
		return nil, fmt.Errorf("invalid token encoding %q: %w", encoding, err)
	}
	return &TiktokenTokenizer{encoding: encoding}, nil
}

// Encode returns token IDs for text.
func (t *TiktokenTokenizer) Encode(text string) ([]int, error) {
	if t == nil {
		return nil, fmt.Errorf("tiktoken tokenizer is nil")
	}
	enc, err := getEncoder(t.encoding)
	if err != nil {
		return nil, fmt.Errorf("get tiktoken encoding %q: %w", t.encoding, err)
	}
	return enc.Encode(text, nil, nil), nil
}

// Count returns the number of tokens in text.
func (t *TiktokenTokenizer) Count(text string) (int, error) {
	tokens, err := t.Encode(text)
	if err != nil {
		return 0, err
	}
	return len(tokens), nil
}

// decode is intentionally private: decoding is needed by the concrete token
// chunker, but is not part of the replaceable counting contract.
func (t *TiktokenTokenizer) decode(tokens []int) (string, error) {
	if t == nil {
		return "", fmt.Errorf("tiktoken tokenizer is nil")
	}
	enc, err := getEncoder(t.encoding)
	if err != nil {
		return "", fmt.Errorf("get tiktoken encoding %q: %w", t.encoding, err)
	}
	return enc.Decode(tokens), nil
}

func getEncoder(name string) (*tiktoken.Tiktoken, error) {
	load, ok := encoderCache[name]
	if !ok {
		return nil, fmt.Errorf("unknown encoding %q", name)
	}
	return load()
}

// tokenBasedChunker splits text at token boundaries using tiktoken.
type tokenBasedChunker struct {
	encoding string
}

func newTokenBasedChunker() *tokenBasedChunker {
	return &tokenBasedChunker{encoding: defaultEncoding}
}

func (t *tokenBasedChunker) Strategy() Strategy {
	return TokenBased
}

// Chunk splits text into chunks of at most `size` tokens with `overlap` token overlap.
// A rune that requires more than size tokens is emitted whole and can exceed
// that budget. Falls back to word-boundary splitting if the encoding is unavailable.
func (t *tokenBasedChunker) Chunk(text string, size int, overlap int) []Chunk {
	if size <= 0 || text == "" {
		return nil
	}
	effectiveOverlap := overlap
	if effectiveOverlap < 0 {
		effectiveOverlap = 0
	} else if effectiveOverlap >= size {
		effectiveOverlap = size - 1
	}

	encoder, err := getEncoder(t.encoding)
	if err != nil {
		return t.fallback(text, size*4, effectiveOverlap*4)
	}
	tokens := encoder.Encode(text, nil, nil)
	if len(tokens) == 0 {
		return nil
	}

	// BPE tokens can contain partial UTF-8 runes. Track their byte boundaries
	// against the original text, then choose complete-rune windows.
	offsets := make([]int, len(tokens)+1)
	for i, token := range tokens {
		piece := encoder.Decode([]int{token})
		if !strings.HasPrefix(text[offsets[i]:], piece) {
			return t.fallback(text, size*4, effectiveOverlap*4)
		}
		offsets[i+1] = offsets[i] + len(piece)
	}

	if offsets[len(tokens)] != len(text) {
		return t.fallback(text, size*4, effectiveOverlap*4)
	}

	var chunks []Chunk
	for start := 0; start < len(tokens); {
		end := start + min(size, len(tokens)-start)
		for end > start && offsets[end] < len(text) && !utf8.RuneStart(text[offsets[end]]) {
			end--
		}
		// A rune that needs more than size tokens is indivisible. Preserve it
		// in one chunk, even though that chunk exceeds the requested budget.
		if end == start {
			end++
			for end < len(tokens) && !utf8.RuneStart(text[offsets[end]]) {
				end++
			}
		}
		chunkText := text[offsets[start]:offsets[end]]
		chunk := buildChunkWithSpan(len(chunks), chunkText, offsets[start], offsets[end])
		chunk.TokenCount = len(encoder.Encode(chunkText, nil, nil))
		chunks = append(chunks, chunk)
		if end == len(tokens) {
			break
		}
		next := max(start+1, end-effectiveOverlap)
		for next < end && !utf8.RuneStart(text[offsets[next]]) {
			next++
		}
		start = next
	}
	return chunks
}

func (t *tokenBasedChunker) fallback(text string, size int, overlap int) []Chunk {
	chunker := newWordBoundaryChunker()
	return chunker.Chunk(text, size, overlap)
}

// CountTokens returns the token count for text using the named tiktoken encoding.
// The encoder is cached after first use for the given encoding name.
func CountTokens(text string, encoding string) (int, error) {
	tokenizer, err := NewTiktokenTokenizer(encoding)
	if err != nil {
		return 0, err
	}
	return tokenizer.Count(text)
}

// FillTokenCounts sets TokenCount on each chunk whose TokenCount is 0.
// Uses the named tiktoken encoding (e.g. "cl100k_base"). Chunks that
// already have a non-zero TokenCount are skipped.
func FillTokenCounts(chunks []Chunk, encoding string) error {
	tokenizer, err := NewTiktokenTokenizer(encoding)
	if err != nil {
		return err
	}
	return FillTokenCountsWithTokenizer(chunks, tokenizer)
}

// FillTokenCountsWithTokenizer fills missing counts using the caller-selected
// provider or model tokenizer.
func FillTokenCountsWithTokenizer(chunks []Chunk, tokenizer Tokenizer) error {
	if tokenizer == nil {
		return fmt.Errorf("tokenizer is nil")
	}
	for i := range chunks {
		if chunks[i].TokenCount == 0 && chunks[i].Text != "" {
			count, err := tokenizer.Count(chunks[i].Text)
			if err != nil {
				return fmt.Errorf("count chunk %d tokens: %w", chunks[i].ID, err)
			}
			chunks[i].TokenCount = count
		}
	}
	return nil
}

// TiktokenCounter implements TokenCounter using a cached tiktoken encoder.
// Create one with NewTiktokenCounter.
type TiktokenCounter struct {
	tokenizer *TiktokenTokenizer
	maxTokens int
}

// NewTiktokenCounter creates a TiktokenCounter for the given encoding and
// maximum token budget. Empty encoding defaults to "cl100k_base".
// maxTokens <= 0 disables token limiting (pass-through in EnforceTokenLimits).
// Returns an error if the encoding name is not recognized by tiktoken.
func NewTiktokenCounter(encoding string, maxTokens int) (*TiktokenCounter, error) {
	tokenizer, err := NewTiktokenTokenizer(encoding)
	if err != nil {
		return nil, err
	}
	return &TiktokenCounter{tokenizer: tokenizer, maxTokens: maxTokens}, nil
}

// CountTokens returns the number of tokens in text using the configured encoding.
// Returns 0 if the counter is nil or if the encoder fails (should be unreachable
// after constructor validation).
func (t *TiktokenCounter) CountTokens(text string) int {
	if t == nil || t.tokenizer == nil {
		return 0
	}
	count, err := t.tokenizer.Count(text)
	if err != nil {
		return 0
	}
	return count
}

// MaxTokens returns the maximum allowed tokens per chunk.
// Returns 0 if the counter is nil, which disables token limiting.
func (t *TiktokenCounter) MaxTokens() int {
	if t == nil {
		return 0
	}
	return t.maxTokens
}
