package indexutil

import (
	"fmt"
	"math"

	indexcontract "github.com/dotcommander/reliquary/index"
	"github.com/dotcommander/reliquary/retrieval"
)

// Space is the reset-only identity and embedding-dimension latch shared by
// Index implementations. IdentitySet distinguishes an unestablished identity
// from an established empty identity.
type Space struct {
	Identity    string
	IdentitySet bool
	Dimension   int
}

// ValidateReplacements validates explicit replacement identities and result
// spaces together. Callers hold their mutation lock or transaction until the
// returned space and replacement results are committed.
func (s Space) ValidateReplacements(identity *string, replacements []indexcontract.DocumentReplacement) (Space, error) {
	next := s
	for _, replacement := range replacements {
		var err error
		next, err = next.ValidateResults(replacement.Results)
		if err != nil {
			return s, err
		}
	}
	if identity != nil {
		if err := next.ValidateQuery(indexcontract.IndexQuery{Identity: *identity}); err != nil {
			return s, err
		}
	}
	return next, nil
}

// ReconcileLegacy fills unestablished state from the space inferred from
// legacy rows. Established state remains authoritative when it agrees with
// legacy rows. The receiver is unchanged when reconciliation fails.
func (s Space) ReconcileLegacy(legacy Space) (Space, error) {
	if s.IdentitySet && legacy.IdentitySet && s.Identity != legacy.Identity {
		return s, fmt.Errorf("%w: state has %q, stored rows have %q", indexcontract.ErrIdentityMismatch, s.Identity, legacy.Identity)
	}
	if s.Dimension > 0 && legacy.Dimension > 0 && s.Dimension != legacy.Dimension {
		return s, fmt.Errorf("%w: state has %d dimensions, stored rows have %d", indexcontract.ErrDimensionMismatch, s.Dimension, legacy.Dimension)
	}
	next := s
	if !next.IdentitySet {
		next.Identity, next.IdentitySet = legacy.Identity, legacy.IdentitySet
	}
	if next.Dimension == 0 {
		next.Dimension = legacy.Dimension
	}
	return next, nil
}

// ValidateResults returns the space produced by accepting items. The receiver
// is unchanged when validation fails. The first non-nil result establishes the
// identity, and the first result with an embedding establishes the dimension.
func (s Space) ValidateResults(items []*retrieval.Result) (Space, error) {
	next := s
	for _, item := range items {
		if item == nil {
			continue
		}
		if !next.IdentitySet {
			next.Identity = item.IndexIdentity
			next.IdentitySet = true
		} else if item.IndexIdentity != next.Identity {
			return s, fmt.Errorf("%w: index has %q, item %q has %q", indexcontract.ErrIdentityMismatch, next.Identity, item.ID, item.IndexIdentity)
		}
		if len(item.Embedding) == 0 {
			continue
		}
		if next.Dimension == 0 {
			next.Dimension = len(item.Embedding)
		} else if len(item.Embedding) != next.Dimension {
			return s, fmt.Errorf("%w: index has %d dimensions, item %q has %d", indexcontract.ErrDimensionMismatch, next.Dimension, item.ID, len(item.Embedding))
		}
		for _, value := range item.Embedding {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return s, fmt.Errorf("reliquary index: item %q embedding values must be finite", item.ID)
			}
		}
	}
	return next, nil
}

// ValidateQuery rejects reads against a different established index space.
func (s Space) ValidateQuery(query indexcontract.IndexQuery) error {
	if s.IdentitySet && query.Identity != s.Identity {
		return fmt.Errorf("%w: index has %q, query has %q", indexcontract.ErrIdentityMismatch, s.Identity, query.Identity)
	}
	if s.Dimension > 0 && len(query.Vector) > 0 && len(query.Vector) != s.Dimension {
		return fmt.Errorf("%w: index has %d dimensions, query has %d", indexcontract.ErrDimensionMismatch, s.Dimension, len(query.Vector))
	}
	for _, value := range query.Vector {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return fmt.Errorf("reliquary index: query vector values must be finite")
		}
	}
	if s.Dimension > 0 && len(query.RawVector) > 0 && len(query.RawVector) != s.Dimension {
		return fmt.Errorf("%w: index has %d dimensions, query raw vector has %d", indexcontract.ErrDimensionMismatch, s.Dimension, len(query.RawVector))
	}
	for _, value := range query.RawVector {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return fmt.Errorf("reliquary index: query raw vector values must be finite")
		}
	}
	return nil
}
