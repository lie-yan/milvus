package input_value_set_test

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	inputs "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/input_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	finite "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Exhausts both Boolean universes using inclusion and exclusion storage against independent bitsets.
func TestBooleanAlgebra(t *testing.T) {
	for _, nullable := range []bool{false, true} {
		typ := semantics.BoolType.WithNullability(nullable)
		universe := 3
		if nullable {
			universe = 7
		}
		makeSet := func(mask int, excluded bool) *inputs.InputValueSet {
			var entries []*semantics.Value
			for bit := 0; bit < 2; bit++ {
				if (mask&(1<<bit) != 0) != excluded {
					entries = append(entries, semantics.NewBool(semantics.BoolType, bit == 1))
				}
			}
			var region value_set.ValueSet
			var err error
			if excluded {
				region, err = finite.NewExcludedEquatableValueSet(semantics.BoolType, entries)
			} else {
				region, err = finite.NewEquatableValueSet(semantics.BoolType, entries)
			}
			require.NoError(t, err)
			result, err := inputs.NewInputValueSet(typ, region, mask&4 != 0)
			require.NoError(t, err)
			require.Same(t, typ, result.Type())
			require.Same(t, region, result.NonNullValues())
			return result
		}
		check := func(s *inputs.InputValueSet, mask int) {
			require.True(t, s.Type().Equal(typ))
			for bit := 0; bit < 2; bit++ {
				got, err := s.NonNullValues().Contains(semantics.NewBool(semantics.BoolType, bit == 1))
				require.NoError(t, err)
				require.Equal(t, mask&(1<<bit) != 0, got)
			}
			require.Equal(t, mask&4 != 0, s.IncludesNull())
			empty, err := s.IsEmpty()
			require.NoError(t, err)
			require.Equal(t, mask == 0, empty)
			all, err := s.IsUniversal()
			require.NoError(t, err)
			require.Equal(t, mask == universe, all)
		}
		for left := 0; left <= universe; left++ {
			for _, excluded := range []bool{false, true} {
				s := makeSet(left, excluded)
				check(s, left)
				complement, err := s.Complement()
				require.NoError(t, err)
				check(complement, universe^left)
				for right := 0; right <= universe; right++ {
					other := makeSet(right, !excluded)
					union, err := s.Union(other)
					require.NoError(t, err)
					check(union, left|right)
					intersection, err := s.Intersect(other)
					require.NoError(t, err)
					check(intersection, left&right)
					difference, err := s.Difference(other)
					require.NoError(t, err)
					check(difference, left&^right)
					subset, err := s.IsSubsetOf(other)
					require.NoError(t, err)
					require.Equal(t, left&^right == 0, subset)
					disjoint, err := s.IsDisjointFrom(other)
					require.NoError(t, err)
					require.Equal(t, left&right == 0, disjoint)
					equal, err := s.EqualsTo(other)
					require.NoError(t, err)
					require.Equal(t, left == right, equal)
				}
			}
		}
	}
}

// Refuses mismatched full universes and invalid NULL associations without inspecting contents.
func TestTypeAssociations(t *testing.T) {
	empty, err := finite.NewEquatableValueSet(semantics.BoolType, nil)
	require.NoError(t, err)
	cases := []struct {
		typ      *semantics.Type
		region   value_set.ValueSet
		null     bool
		category analysis.ErrorCategory
	}{
		{semantics.BoolType, empty, true, analysis.InvalidInput},
		{semantics.Int8Type, empty, false, analysis.IncompatibleTypes},
		{semantics.NewArrayType(semantics.BoolType, false), empty, false, analysis.Unsupported},
		{semantics.BoolTypeNullable, typedSet{ValueSet: empty, typ: semantics.BoolTypeNullable}, false, analysis.IncompatibleTypes},
	}
	for _, c := range cases {
		got, err := inputs.NewInputValueSet(c.typ, c.region, c.null)
		require.Nil(t, got)
		var failure *analysis.Error
		require.ErrorAs(t, err, &failure)
		require.Equal(t, c.category, failure.Category())
	}
	a, err := inputs.NewInputValueSet(semantics.BoolType, empty, false)
	require.NoError(t, err)
	b, err := inputs.NewInputValueSet(semantics.BoolTypeNullable, empty, false)
	require.NoError(t, err)
	for _, op := range []func(*inputs.InputValueSet) (*inputs.InputValueSet, error){a.Union, a.Intersect, a.Difference} {
		got, err := op(b)
		require.Nil(t, got)
		require.Error(t, err)
	}
	for _, op := range []func(*inputs.InputValueSet) (bool, error){a.IsSubsetOf, a.IsDisjointFrom, a.EqualsTo} {
		_, err := op(b)
		var failure *analysis.Error
		require.ErrorAs(t, err, &failure)
		require.Equal(t, analysis.IncompatibleTypes, failure.Category())
	}
}

type typedSet struct {
	value_set.ValueSet
	typ *semantics.Type
}

func (s typedSet) Type() *semantics.Type { return s.typ }

// Underlying failures must survive even when NULL membership determines the Boolean answer.
func TestUnderlyingErrors(t *testing.T) {
	cause := analysis.NewError(analysis.Unsupported, "injected operation failure", nil)
	region := failingSet{cause: cause}
	a, err := inputs.NewInputValueSet(semantics.BoolTypeNullable, region, true)
	require.NoError(t, err)
	b, err := inputs.NewInputValueSet(semantics.BoolTypeNullable, region, false)
	require.NoError(t, err)
	for _, op := range []func(*inputs.InputValueSet) (*inputs.InputValueSet, error){a.Union, a.Intersect, a.Difference} {
		got, err := op(b)
		require.Nil(t, got)
		require.Same(t, cause, err)
	}
	got, err := a.Complement()
	require.Nil(t, got)
	require.Same(t, cause, err)
	for _, op := range []func(*inputs.InputValueSet) (bool, error){a.IsSubsetOf, a.IsDisjointFrom, a.EqualsTo} {
		_, err := op(b)
		require.Same(t, cause, err)
	}
	_, err = a.IsDisjointFrom(a)
	require.Same(t, cause, err)
	_, err = a.IsEmpty()
	require.Same(t, cause, err)
	_, err = b.IsUniversal()
	require.Same(t, cause, err)
}

type failingSet struct {
	value_set.ValueSetMarker
	cause error
}

func (s failingSet) Type() *semantics.Type                                     { return semantics.BoolType }
func (s failingSet) String() string                                            { return "failure" }
func (s failingSet) Contains(*semantics.Value) (bool, error)                   { return false, s.cause }
func (s failingSet) Union(value_set.ValueSet) (value_set.ValueSet, error)      { return nil, s.cause }
func (s failingSet) Intersect(value_set.ValueSet) (value_set.ValueSet, error)  { return nil, s.cause }
func (s failingSet) Difference(value_set.ValueSet) (value_set.ValueSet, error) { return nil, s.cause }
func (s failingSet) Complement() (value_set.ValueSet, error)                   { return nil, s.cause }
func (s failingSet) IsSubsetOf(value_set.ValueSet) (bool, error)               { return false, s.cause }
func (s failingSet) IsDisjointFrom(value_set.ValueSet) (bool, error)           { return false, s.cause }
func (s failingSet) EqualsTo(value_set.ValueSet) (bool, error)                 { return false, s.cause }
func (s failingSet) IsEmpty() (bool, error)                                    { return false, s.cause }
func (s failingSet) IsUniversal() (bool, error)                                { return false, s.cause }
