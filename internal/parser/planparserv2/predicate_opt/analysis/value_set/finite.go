package value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Copies and normalizes non-null scalar inclusions, preserving the full scalar domain.
func NewEquatableValueSet(typ *semantics.Type, elements []*semantics.Value) (*ValueSet, error) {
	set, err := equatable_value_set.New(typ, elements, true)
	if err != nil {
		return nil, err
	}
	return wrapFinite(set), nil
}

// Constructs finite exclusions from the complete non-null scalar universe.
func NewExcludedEquatableValueSet(typ *semantics.Type, elements []*semantics.Value) (*ValueSet, error) {
	set, err := equatable_value_set.New(typ, elements, false)
	if err != nil {
		return nil, err
	}
	return wrapFinite(set), nil
}

// Wraps constructed immutable finite storage without repeating normalization.
func wrapFinite(set *equatable_value_set.Set) *ValueSet {
	return &ValueSet{typ: set.Type(), kind: FiniteRepresentation, finite: set}
}

// Returns an owned entry slice sharing immutable Values; exclusions are not an enumeration of members.
func (s *ValueSet) Values() []*semantics.Value { s.assertFinite(); return s.finite.Values() }

// Reports whether stored entries are members rather than exclusions.
func (s *ValueSet) IsInclusion() bool { s.assertFinite(); return s.finite.IsInclusion() }

func (s *ValueSet) assertFinite() {
	s.assertConstructed()
	assertions.True(s.kind == FiniteRepresentation, "expected finite storage")
}
