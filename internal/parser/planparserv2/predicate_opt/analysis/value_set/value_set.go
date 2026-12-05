package value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Represents an immutable region of a non-null scalar universe using mathematical set membership.
// Operations require compatible Types and return errors when an exact answer is unavailable.
type ValueSet interface {
	Type() *semantics.Type
	// Renders diagnostics without the Type; text is neither serialization nor identity.
	String() string
	Contains(*semantics.Value) (bool, error)
	Union(ValueSet) (ValueSet, error)
	Intersect(ValueSet) (ValueSet, error)
	Difference(ValueSet) (ValueSet, error)
	IsSubsetOf(ValueSet) (bool, error)
	IsDisjointFrom(ValueSet) (bool, error)
	// Compares regions independently of representation and entry order.
	EqualsTo(ValueSet) (bool, error)
	Complement() (ValueSet, error)
	IsEmpty() (bool, error)
	IsUniversal() (bool, error)
	isValueSet()
}

// Allows representation subpackages to implement the marker; it supplies no behavior or access restriction.
type ValueSetMarker struct{}

func (ValueSetMarker) isValueSet() {}
