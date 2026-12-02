// Encoding definitions are adapted from pkoukk/tiktoken-go v0.1.8.
// License notices and vocabulary provenance are in tokenizerdata/.
package chunking

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"embed"
	"encoding/base64"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/pkoukk/tiktoken-go"
)

//go:embed tokenizerdata/*.tiktoken.gz
var localVocabulary embed.FS

var localEncodings = map[string]func() (*tiktoken.Encoding, error){
	"o200k_base":  localO200K,
	"cl100k_base": localCL100K,
	"p50k_base":   localP50K,
	"p50k_edit":   localP50KEdit,
	"r50k_base":   localR50K,
}

// newLocalEncoder builds the encoder directly from its embedded vocabulary.
func newLocalEncoder(name string) (*tiktoken.Tiktoken, error) {
	definition, ok := localEncodings[name]
	if !ok {
		return nil, fmt.Errorf("unknown encoding %q", name)
	}
	encoding, err := definition()
	if err != nil {
		return nil, err
	}
	bpe, err := tiktoken.NewCoreBPE(encoding.MergeableRanks, encoding.SpecialTokens, encoding.PatStr)
	if err != nil {
		return nil, err
	}
	special := make(map[string]any, len(encoding.SpecialTokens))
	for token := range encoding.SpecialTokens {
		special[token] = true
	}
	return tiktoken.NewTiktoken(bpe, encoding, special), nil
}

func openLocalVocabulary(name string) (*gzip.Reader, error) {
	files := []string{name + ".tiktoken.gz"}
	if name == "o200k_base" {
		files = []string{"o200k_base.0.tiktoken.gz", "o200k_base.1.tiktoken.gz"}
	}
	var parts []io.Reader
	for _, file := range files {
		data, err := localVocabulary.ReadFile("tokenizerdata/" + file)
		if err != nil {
			return nil, fmt.Errorf("read local vocabulary %q: %w", file, err)
		}
		parts = append(parts, bytes.NewReader(data))
	}
	// gzip reads consecutive members as one decompressed stream.
	return gzip.NewReader(io.MultiReader(parts...))
}

func loadLocalRanks(name string) (map[string]int, error) {
	reader, err := openLocalVocabulary(name)
	if err != nil {
		return nil, fmt.Errorf("open local vocabulary %q: %w", name, err)
	}
	defer reader.Close()
	ranks := make(map[string]int)
	scanner := bufio.NewScanner(reader)
	for scanner.Scan() {
		encoded, rankText, ok := strings.Cut(scanner.Text(), " ")
		if !ok {
			return nil, fmt.Errorf("malformed vocabulary %q entry", name)
		}
		token, err := base64.StdEncoding.DecodeString(encoded)
		if err != nil {
			return nil, fmt.Errorf("decode vocabulary %q token: %w", name, err)
		}
		rank, err := strconv.Atoi(rankText)
		if err != nil {
			return nil, fmt.Errorf("decode vocabulary %q rank: %w", name, err)
		}
		ranks[string(token)] = rank
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read vocabulary %q: %w", name, err)
	}
	return ranks, nil
}

func localO200K() (*tiktoken.Encoding, error) {
	ranks, err := loadLocalRanks("o200k_base")
	if err != nil {
		return nil, err
	}
	specialTokens := map[string]int{
		tiktoken.ENDOFTEXT:   199999,
		tiktoken.ENDOFPROMPT: 200018,
	}
	pats := []string{
		`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`,
		`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?`,
		`\p{N}{1,3}`,
		` ?[^\s\p{L}\p{N}]+[\r\n/]*`,
		`\s*[\r\n]+`,
		`\s+(?!\S)`,
		`\s+`,
	}
	return &tiktoken.Encoding{
		Name:           tiktoken.MODEL_O200K_BASE,
		PatStr:         strings.Join(pats, "|"),
		MergeableRanks: ranks,
		SpecialTokens:  specialTokens,
	}, nil
}

func localCL100K() (*tiktoken.Encoding, error) {
	ranks, err := loadLocalRanks("cl100k_base")
	if err != nil {
		return nil, err
	}
	specialTokens := map[string]int{
		tiktoken.ENDOFTEXT:   100257,
		tiktoken.FIM_PREFIX:  100258,
		tiktoken.FIM_MIDDLE:  100259,
		tiktoken.FIM_SUFFIX:  100260,
		tiktoken.ENDOFPROMPT: 100276,
	}
	return &tiktoken.Encoding{
		Name:           tiktoken.MODEL_CL100K_BASE,
		PatStr:         `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
		MergeableRanks: ranks,
		SpecialTokens:  specialTokens,
	}, nil
}

func localP50KEdit() (*tiktoken.Encoding, error) {
	ranks, err := loadLocalRanks("p50k_base")
	if err != nil {
		return nil, err
	}
	specialTokens := map[string]int{tiktoken.ENDOFTEXT: 50256, tiktoken.FIM_PREFIX: 50281, tiktoken.FIM_MIDDLE: 50282, tiktoken.FIM_SUFFIX: 50283}
	return &tiktoken.Encoding{
		Name:           tiktoken.MODEL_P50K_EDIT,
		PatStr:         `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`,
		MergeableRanks: ranks,
		SpecialTokens:  specialTokens,
	}, nil
}

func localP50K() (*tiktoken.Encoding, error) {
	ranks, err := loadLocalRanks("p50k_base")
	if err != nil {
		return nil, err
	}
	specialTokens := map[string]int{tiktoken.ENDOFTEXT: 50256}

	return &tiktoken.Encoding{
		Name:           tiktoken.MODEL_P50K_BASE,
		PatStr:         `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`,
		MergeableRanks: ranks,
		SpecialTokens:  specialTokens,
		ExplicitNVocab: 50281,
	}, nil
}

func localR50K() (*tiktoken.Encoding, error) {
	ranks, err := loadLocalRanks("r50k_base")
	if err != nil {
		return nil, err
	}
	specialTokens := map[string]int{tiktoken.ENDOFTEXT: 50256}
	return &tiktoken.Encoding{
		Name:           tiktoken.MODEL_R50K_BASE,
		MergeableRanks: ranks,
		PatStr:         `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`,
		SpecialTokens:  specialTokens,
		ExplicitNVocab: 50257,
	}, nil
}
