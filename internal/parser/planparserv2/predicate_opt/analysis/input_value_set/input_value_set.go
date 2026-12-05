// Package input_value_set represents scalar input sets with explicit NULL membership.
// Sets carry no operand identity, scope or rewrite evidence.
package input_value_set

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Stores an immutable region of a full scalar universe, with explicit NULL-input membership.
// Binary operations require equal full Types and propagate non-null set failures.
type InputValueSet struct {
	// Full universe Type; may admit NULL even when this set excludes it.
	typ *semantics.Type
	// Region with the same Type except outer nullability is false.
	nonNullValues value_set.ValueSet
	// Membership of the NULL input, not a predicate result.
	includesNull bool
}

// Shares immutable inputs after checking the scalar universe, non-null region Type and NULL admission.
// Nil inputs are assertion preconditions; invalid associations return analysis errors.
func NewInputValueSet(typ *semantics.Type, nonNullValues value_set.ValueSet, includesNull bool) (*InputValueSet, error) {
	assertions.True(typ != nil, "expected a constructed Type")
	assertions.True(nonNullValues != nil, "expected a constructed value set")
	switch typ.Kind() {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
	default:
		return nil, analysis.NewError(analysis.Unsupported, "input value set: outcome universe must be scalar", nil)
	}
	if nonNullValues.Type().Nullable() || !typ.EqualIgnoringOuterNullability(nonNullValues.Type()) {
		return nil, analysis.NewError(analysis.IncompatibleTypes, "input value set: outcome values must match the non-null universe", nil)
	}
	if includesNull && !typ.Nullable() {
		return nil, analysis.NewError(analysis.InvalidInput, "input value set: non-nullable outcome universe cannot include NULL", nil)
	}
	return &InputValueSet{typ: typ, nonNullValues: nonNullValues, includesNull: includesNull}, nil
}

// Returns the shared full declared universe Type, including nullability.
// NonNullValues().Type() instead describes only the non-null component.
func (s *InputValueSet) Type() *semantics.Type { s.assertConstructed(); return s.typ }

// Returns the shared immutable non-null region.
func (s *InputValueSet) NonNullValues() value_set.ValueSet {
	s.assertConstructed()
	return s.nonNullValues
}

// Reports whether the NULL operand input belongs to this set.
func (s *InputValueSet) IncludesNull() bool { s.assertConstructed(); return s.includesNull }

// Returns inputs belonging to either set.
func (s *InputValueSet) Union(other *InputValueSet) (*InputValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	values, err := s.nonNullValues.Union(other.nonNullValues)
	if err != nil {
		return nil, err
	}
	return NewInputValueSet(s.typ, values, s.includesNull || other.includesNull)
}

// Returns inputs belonging to both sets.
func (s *InputValueSet) Intersect(other *InputValueSet) (*InputValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	values, err := s.nonNullValues.Intersect(other.nonNullValues)
	if err != nil {
		return nil, err
	}
	return NewInputValueSet(s.typ, values, s.includesNull && other.includesNull)
}

// Returns inputs in s but not other; this is complement relative to s.
func (s *InputValueSet) Difference(other *InputValueSet) (*InputValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	values, err := s.nonNullValues.Difference(other.nonNullValues)
	if err != nil {
		return nil, err
	}
	return NewInputValueSet(s.typ, values, s.includesNull && !other.includesNull)
}

// Returns inputs outside s in its declared universe.
// NULL membership flips only for nullable universes; use Difference for a restricted domain.
func (s *InputValueSet) Complement() (*InputValueSet, error) {
	s.assertConstructed()
	values, err := s.nonNullValues.Complement()
	if err != nil {
		return nil, err
	}
	return NewInputValueSet(s.typ, values, s.typ.Nullable() && !s.includesNull)
}

// Reports whether every input in s belongs to other, including NULL.
func (s *InputValueSet) IsSubsetOf(other *InputValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	subset, err := s.nonNullValues.IsSubsetOf(other.nonNullValues)
	if err != nil {
		return false, err
	}
	return subset && (!s.includesNull || other.includesNull), nil
}

// Reports whether the sets share no input, including NULL.
func (s *InputValueSet) IsDisjointFrom(other *InputValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	disjoint, err := s.nonNullValues.IsDisjointFrom(other.nonNullValues)
	if err != nil {
		return false, err
	}
	return disjoint && (!s.includesNull || !other.includesNull), nil
}

// Compares mathematical regions, independently of representation.
func (s *InputValueSet) EqualsTo(other *InputValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	equal, err := s.nonNullValues.EqualsTo(other.nonNullValues)
	if err != nil {
		return false, err
	}
	return equal && s.includesNull == other.includesNull, nil
}

// Reports whether s contains no inputs; a null-only set is nonempty.
func (s *InputValueSet) IsEmpty() (bool, error) {
	s.assertConstructed()
	empty, err := s.nonNullValues.IsEmpty()
	if err != nil {
		return false, err
	}
	return empty && !s.includesNull, nil
}

// Reports coverage of every input admitted by the declared Type.
func (s *InputValueSet) IsUniversal() (bool, error) {
	s.assertConstructed()
	universal, err := s.nonNullValues.IsUniversal()
	if err != nil {
		return false, err
	}
	return universal && (!s.typ.Nullable() || s.includesNull), nil
}

// Validates construction and the full universe before set operations.
func (s *InputValueSet) checkCompatible(other *InputValueSet) error {
	s.assertConstructed()
	other.assertConstructed()
	if !s.typ.Equal(other.typ) {
		return analysis.NewError(analysis.IncompatibleTypes, "input value set: outcome universes must have equal full Types", nil)
	}
	return nil
}

// Rejects nil/zero receivers; shared inputs remain trusted immutable values.
func (s *InputValueSet) assertConstructed() {
	assertions.True(s != nil && s.typ != nil && s.nonNullValues != nil, "expected a constructed input value set")
}
