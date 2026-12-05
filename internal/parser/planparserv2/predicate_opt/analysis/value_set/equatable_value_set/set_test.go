package equatable_value_set_test

import (
	valueset "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	equatable "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Exhaust every Boolean subset in both representations against independent bit-mask membership.
func TestBooleanAlgebra(t *testing.T) {
	values := []*semantics.Value{semantics.NewBool(semantics.BoolType, false), semantics.NewBool(semantics.BoolType, true)}
	for a := 0; a < 8; a++ {
		left, leftMask := booleanSet(t, a, values)
		complement, err := left.Complement()
		require.NoError(t, err)
		checkMembers(t, complement, values, []bool{leftMask&1 == 0, leftMask&2 == 0})
		empty, err := left.IsEmpty()
		require.NoError(t, err)
		require.Equal(t, leftMask == 0, empty)
		all, err := left.IsUniversal()
		require.NoError(t, err)
		require.Equal(t, leftMask == 3, all)
		for b := 0; b < 8; b++ {
			right, rightMask := booleanSet(t, b, values)
			union, err := left.Union(right)
			require.NoError(t, err)
			intersection, err := left.Intersect(right)
			require.NoError(t, err)
			difference, err := left.Difference(right)
			require.NoError(t, err)
			for _, tc := range []struct {
				set  valueset.ValueSet
				mask int
			}{{union, leftMask | rightMask}, {intersection, leftMask & rightMask}, {difference, leftMask &^ rightMask}} {
				checkMembers(t, tc.set, values, []bool{tc.mask&1 != 0, tc.mask&2 != 0})
			}
			subset, err := left.IsSubsetOf(right)
			require.NoError(t, err)
			require.Equal(t, leftMask&^rightMask == 0, subset)
			disjoint, err := left.IsDisjointFrom(right)
			require.NoError(t, err)
			require.Equal(t, leftMask&rightMask == 0, disjoint)
			equal, err := left.EqualsTo(right)
			require.NoError(t, err)
			require.Equal(t, leftMask == rightMask, equal)
		}
	}
}

func booleanSet(t *testing.T, encoding int, values []*semantics.Value) (valueset.ValueSet, int) {
	t.Helper()
	entries := []*semantics.Value{}
	for i, v := range values {
		if encoding&(1<<i) != 0 {
			entries = append(entries, v)
		}
	}
	set, err := equatable.NewEquatableValueSet(semantics.BoolType, entries)
	require.NoError(t, err)
	mask := encoding & 3
	if encoding&4 != 0 {
		set, err = equatable.NewExcludedEquatableValueSet(semantics.BoolType, entries)
		require.NoError(t, err)
		mask ^= 3
	}
	return set, mask
}

func checkMembers(t *testing.T, set valueset.ValueSet, values []*semantics.Value, want []bool) {
	t.Helper()
	for i, v := range values {
		got, err := set.Contains(v)
		require.NoError(t, err)
		require.Equal(t, want[i], got)
	}
}

// Exercise sorted merges and opposite polarities against independently enumerated Int8 membership.
func TestOrderedAlgebra(t *testing.T) {
	for _, leftIncluded := range []bool{false, true} {
		for _, rightIncluded := range []bool{false, true} {
			makeSet := func(nums []int64, inclusion bool) valueset.ValueSet {
				vals := make([]*semantics.Value, len(nums))
				for i, n := range nums {
					vals[i] = semantics.NewInteger(semantics.Int8Type, n)
				}
				s, err := equatable.NewEquatableValueSet(semantics.Int8Type, vals)
				require.NoError(t, err)
				if !inclusion {
					s, err = equatable.NewExcludedEquatableValueSet(semantics.Int8Type, vals)
					require.NoError(t, err)
				}
				return s
			}
			left, right := makeSet([]int64{127, 0, -128, 0}, leftIncluded), makeSet([]int64{1, 0}, rightIncluded)
			union, err := left.Union(right)
			require.NoError(t, err)
			intersection, err := left.Intersect(right)
			require.NoError(t, err)
			difference, err := left.Difference(right)
			require.NoError(t, err)
			subset, disjoint, equal := true, true, true
			for n := int64(-128); n <= 127; n++ {
				a := (n == -128 || n == 0 || n == 127) == leftIncluded
				b := (n == 0 || n == 1) == rightIncluded
				v := semantics.NewInteger(semantics.Int8Type, n)
				checkMembers(t, union, []*semantics.Value{v}, []bool{a || b})
				checkMembers(t, intersection, []*semantics.Value{v}, []bool{a && b})
				checkMembers(t, difference, []*semantics.Value{v}, []bool{a && !b})
				subset = subset && (!a || b)
				disjoint = disjoint && !(a && b)
				equal = equal && (a == b)
			}
			got, err := left.IsSubsetOf(right)
			require.NoError(t, err)
			require.Equal(t, subset, got)
			got, err = left.IsDisjointFrom(right)
			require.NoError(t, err)
			require.Equal(t, disjoint, got)
			got, err = left.EqualsTo(right)
			require.NoError(t, err)
			require.Equal(t, equal, got)
		}
	}
}

// Verify set normalization differs from structural equality and never mutates source Values or slices.
func TestNormalizationAndOwnership(t *testing.T) {
	for _, typ := range []*semantics.Type{semantics.Float32TypeNullable, semantics.Float64TypeNullable} {
		negativeZero := semantics.NewFloat(typ, math.Copysign(0, -1))
		input := []*semantics.Value{semantics.NewFloat(typ, math.NaN()), negativeZero, semantics.NewFloat(typ, math.Inf(1)), semantics.NewFloat(typ, 0), semantics.NewFloat(typ, math.NaN()), semantics.NewFloat(typ, math.Inf(-1))}
		set, err := equatable.NewEquatableValueSet(typ, input)
		require.NoError(t, err)
		require.True(t, set.Type().Equal(typ.WithNullability(false)))
		require.Len(t, set.Values(), 4)
		require.Equal(t, "{-Inf, 0, +Inf, NaN}", set.String())
		require.True(t, math.Signbit(negativeZero.Float()))
		require.True(t, negativeZero.Type().Nullable())
		require.False(t, negativeZero.Equal(semantics.NewFloat(typ, 0)))
		checkMembers(t, set, []*semantics.Value{negativeZero, semantics.NewFloat(typ, math.NaN())}, []bool{true, true})
		input[0] = semantics.NewFloat(typ, 2)
		exposed := set.Values()
		exposed[0] = semantics.NewFloat(typ, 3)
		complement, err := set.Complement()
		require.NoError(t, err)
		complement.(*equatable.EquatableValueSet).Values()[0] = semantics.NewFloat(typ, 4)
		require.Equal(t, "{-Inf, 0, +Inf, NaN}", set.String())
	}
	yes, no := semantics.NewBool(semantics.BoolType, true), semantics.NewBool(semantics.BoolType, false)
	set, err := equatable.NewEquatableValueSet(semantics.BoolType, []*semantics.Value{yes, no, yes})
	require.NoError(t, err)
	require.Same(t, yes, set.Values()[0])
	require.Equal(t, "{false, true}", set.String())
	require.Same(t, yes, set.Values()[0])
	for _, typ := range []*semantics.Type{semantics.Int8Type, semantics.Int16Type, semantics.Int32Type, semantics.Int64Type} {
		set, err := equatable.NewEquatableValueSet(typ, []*semantics.Value{semantics.NewInteger(typ, 2), semantics.NewInteger(typ, -1), semantics.NewInteger(typ, 2)})
		require.NoError(t, err)
		require.Equal(t, "{-1, 2}", set.String())
	}
}

// Detect complete finite universes and byte-string bounds without allocating by the declared bound.
func TestUniverseCoverage(t *testing.T) {
	integers := make([]*semantics.Value, 256)
	for i := range integers {
		integers[i] = semantics.NewInteger(semantics.Int8Type, int64(i)-128)
	}
	zero, one, huge := uint64(0), uint64(1), uint64(math.MaxUint64)
	text := semantics.NewVarCharType(&one, false)
	bytes := []*semantics.Value{semantics.NewVarChar(text, "")}
	for i := 0; i < 256; i++ {
		bytes = append(bytes, semantics.NewVarChar(text, string([]byte{byte(i)})))
	}
	for _, tc := range []struct {
		typ     *semantics.Type
		entries []*semantics.Value
	}{
		{semantics.Int8Type, integers}, {text, bytes},
		{semantics.NewVarCharType(&zero, false), []*semantics.Value{semantics.NewVarChar(semantics.NewVarCharType(&zero, false), "")}},
	} {
		included, err := equatable.NewEquatableValueSet(tc.typ, tc.entries)
		require.NoError(t, err)
		all, err := included.IsUniversal()
		require.NoError(t, err)
		require.True(t, all)
		excluded, err := included.Complement()
		require.NoError(t, err)
		empty, err := excluded.IsEmpty()
		require.NoError(t, err)
		require.True(t, empty)
		universe, err := equatable.NewExcludedEquatableValueSet(tc.typ, nil)
		require.NoError(t, err)
		same, err := included.EqualsTo(universe)
		require.NoError(t, err)
		require.True(t, same)
	}
	for _, typ := range []*semantics.Type{semantics.NewVarCharType(&huge, false), semantics.NewVarCharType(nil, false)} {
		set, err := equatable.NewEquatableValueSet(typ, []*semantics.Value{semantics.NewVarChar(typ, "\xff"), semantics.NewVarChar(typ, "")})
		require.NoError(t, err)
		all, err := set.IsUniversal()
		require.NoError(t, err)
		require.False(t, all)
		require.Equal(t, `{"", "\xff"}`, set.String())
	}
}

// Preserve typed refusal for NULL, mismatched universes and unsupported scalar domains across all operations.
func TestInvalidDomains(t *testing.T) {
	checkError := func(err error, category analysis.ErrorCategory) {
		t.Helper()
		var failure *analysis.Error
		require.ErrorAs(t, err, &failure)
		require.Equal(t, category, failure.Category())
	}
	_, err := equatable.NewEquatableValueSet(semantics.Int64Type, []*semantics.Value{semantics.NewNull(semantics.Int64TypeNullable)})
	checkError(err, analysis.InvalidInput)
	_, err = equatable.NewEquatableValueSet(semantics.Int64Type, []*semantics.Value{semantics.NewInteger(semantics.Int32Type, 1)})
	checkError(err, analysis.IncompatibleTypes)
	for _, typ := range []*semantics.Type{semantics.NewArrayType(semantics.Int64Type, false), semantics.NewScalarType(schemapb.DataType_Timestamptz, false)} {
		_, err = equatable.NewEquatableValueSet(typ, nil)
		checkError(err, analysis.Unsupported)
	}
	bound := uint64(1)
	for _, pair := range [][2]*semantics.Type{{semantics.Int32Type, semantics.Int64Type}, {semantics.Float32Type, semantics.Float64Type}, {semantics.NewVarCharType(&bound, false), semantics.NewVarCharType(nil, false)}} {
		left, err := equatable.NewEquatableValueSet(pair[0], nil)
		require.NoError(t, err)
		right, err := equatable.NewEquatableValueSet(pair[1], nil)
		require.NoError(t, err)
		for _, operation := range []func(valueset.ValueSet) (valueset.ValueSet, error){left.Union, left.Intersect, left.Difference} {
			result, err := operation(right)
			require.Nil(t, result)
			checkError(err, analysis.IncompatibleTypes)
		}
		for _, query := range []func(valueset.ValueSet) (bool, error){left.IsSubsetOf, left.IsDisjointFrom, left.EqualsTo} {
			_, err := query(right)
			checkError(err, analysis.IncompatibleTypes)
		}
	}
	set, err := equatable.NewEquatableValueSet(semantics.Int64Type, nil)
	require.NoError(t, err)
	_, err = set.Contains(semantics.NewNull(semantics.Int64TypeNullable))
	checkError(err, analysis.InvalidInput)
	_, err = set.Contains(semantics.NewInteger(semantics.Int32Type, 1))
	checkError(err, analysis.IncompatibleTypes)
}
