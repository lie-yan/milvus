package value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/internal/scalar"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/sorted_range_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Identifies the stored representation, independently of mathematical membership.
type Representation uint8

const (
	FiniteRepresentation Representation = iota + 1
	RangeRepresentation
)

// Represents an immutable region of one non-null scalar universe; construction is required.
// Membership uses mathematical set identity, not SQL equality.
type ValueSet struct {
	// Complete non-null element domain.
	typ *semantics.Type
	// Active storage representation.
	kind Representation
	// Immutable finite entries and their polarity.
	finite *equatable_value_set.Set
	// Immutable sorted intervals and NaN membership.
	ranges *sorted_range_set.Set
}

func (s *ValueSet) assertConstructed() {
	assertions.True(s != nil && s.typ != nil && ((s.kind == FiniteRepresentation && s.finite != nil && s.ranges == nil) || (s.kind == RangeRepresentation && s.ranges != nil && s.finite == nil)), "expected a constructed ValueSet")
}

// Returns the shared non-null element domain.
func (s *ValueSet) Type() *semantics.Type { s.assertConstructed(); return s.typ }

// Reports storage form without changing the represented region.
func (s *ValueSet) Representation() Representation { s.assertConstructed(); return s.kind }

// Checks mathematical membership, rejecting NULL payloads and incompatible scalar domains.
func (s *ValueSet) Contains(value *semantics.Value) (bool, error) {
	s.assertConstructed()
	normalized, err := scalar.Normalize(s.typ, value)
	if err != nil {
		return false, err
	}
	if s.kind == FiniteRepresentation {
		return s.finite.Contains(normalized), nil
	}
	return s.ranges.Contains(normalized)
}

// Complements the region within its full non-null universe.
func (s *ValueSet) Complement() (*ValueSet, error) {
	s.assertConstructed()
	if s.kind == FiniteRepresentation {
		return wrapFinite(s.finite.Complement()), nil
	}
	result, err := s.ranges.Complement()
	if err != nil {
		return nil, err
	}
	return wrapRanges(result), nil
}

// Reports whether the represented region has no members.
func (s *ValueSet) IsEmpty() (bool, error) {
	s.assertConstructed()
	if s.kind == FiniteRepresentation {
		return s.finite.IsEmpty(), nil
	}
	return s.ranges.IsEmpty(), nil
}

// Reports whether the region covers its complete non-null universe.
func (s *ValueSet) IsUniversal() (bool, error) {
	s.assertConstructed()
	if s.kind == FiniteRepresentation {
		return s.finite.IsUniversal(), nil
	}
	return s.ranges.IsUniversal(), nil
}

// Renders the stored region without its Type; diagnostic text is not set identity.
func (s *ValueSet) String() string {
	s.assertConstructed()
	if s.kind == FiniteRepresentation {
		return s.finite.String()
	}
	return s.ranges.String()
}
