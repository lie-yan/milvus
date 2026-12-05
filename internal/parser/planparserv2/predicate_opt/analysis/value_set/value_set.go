package value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/finite"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/internal/scalar"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Identifies the stored representation, independently of mathematical membership.
type Representation uint8

const FiniteRepresentation Representation = iota + 1

// Represents an immutable region of one non-null scalar universe; construction is required.
// Membership uses mathematical set identity, not SQL equality.
type ValueSet struct {
	// Complete non-null element domain.
	typ *semantics.Type
	// Active storage representation.
	kind Representation
	// Immutable finite entries and their polarity.
	finite *finite.Set
}

func (s *ValueSet) assertConstructed() {
	assertions.True(s != nil && s.typ != nil && s.kind == FiniteRepresentation && s.finite != nil, "expected a constructed finite ValueSet")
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
	return s.finite.Contains(normalized), nil
}

// Flips polarity while sharing immutable entries.
func (s *ValueSet) Complement() (*ValueSet, error) {
	s.assertConstructed()
	return wrapFinite(s.finite.Complement()), nil
}

// Reports whether the represented region has no members.
func (s *ValueSet) IsEmpty() (bool, error) {
	s.assertConstructed()
	return s.finite.IsEmpty(), nil
}

// Reports whether the region covers its complete non-null universe.
func (s *ValueSet) IsUniversal() (bool, error) {
	s.assertConstructed()
	return s.finite.IsUniversal(), nil
}

// Renders the stored region without its Type; diagnostic text is not set identity.
func (s *ValueSet) String() string {
	s.assertConstructed()
	return s.finite.String()
}
