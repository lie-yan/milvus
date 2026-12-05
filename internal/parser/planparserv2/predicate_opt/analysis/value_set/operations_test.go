package value_set_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	vs "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	equatable "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/equatable_value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/ranges"
	sorted "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/sorted_range_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

func cut(t *testing.T, v *semantics.Value, inclusive bool) ranges.RangeEndpoint {
	t.Helper()
	e, err := ranges.NewRangeEndpoint(v, inclusive)
	require.NoError(t, err)
	return e
}

func interval(t *testing.T, typ *semantics.Type, lower, upper ranges.RangeEndpoint) *ranges.Range {
	t.Helper()
	optional, err := ranges.NewRange(typ, lower, upper)
	require.NoError(t, err)
	r, ok := optional.Get()
	require.True(t, ok)
	return r
}

func rangeSet(t *testing.T, typ *semantics.Type, rs []*ranges.Range, nan bool) *sorted.SortedRangeSet {
	t.Helper()
	s, err := sorted.NewSortedRangeSet(typ, rs, nan)
	require.NoError(t, err)
	return s
}

func finiteSet(t *testing.T, typ *semantics.Type, values []*semantics.Value, include bool) *equatable.EquatableValueSet {
	t.Helper()
	s, err := equatable.NewEquatableValueSet(typ, values)
	require.NoError(t, err)
	if !include {
		s, err = equatable.NewExcludedEquatableValueSet(typ, values)
		require.NoError(t, err)
	}
	return s
}

type region struct {
	set      vs.ValueSet
	contains func(*semantics.Value) bool
}

// Check every pair against an independently enumerated complete universe, including both mixed operand orders.
func checkAlgebra(t *testing.T, universe []*semantics.Value, regions []region) {
	t.Helper()
	for i, a := range regions {
		before := a.set.String()
		complement, err := a.set.Complement()
		require.NoError(t, err)
		empty, all := true, true
		for _, v := range universe {
			expected := a.contains(v)
			empty = empty && !expected
			all = all && expected
			got, err := a.set.Contains(v)
			require.NoError(t, err)
			require.Equal(t, expected, got, "source %d", i)
			got, err = complement.Contains(v)
			require.NoError(t, err)
			require.Equal(t, !expected, got)
		}
		got, err := a.set.IsEmpty()
		require.NoError(t, err)
		require.Equal(t, empty, got)
		got, err = a.set.IsUniversal()
		require.NoError(t, err)
		require.Equal(t, all, got)
		for j, b := range regions {
			union, err := a.set.Union(b.set)
			require.NoError(t, err)
			intersection, err := a.set.Intersect(b.set)
			require.NoError(t, err)
			difference, err := a.set.Difference(b.set)
			require.NoError(t, err)
			subset, disjoint, equal := true, true, true
			for _, v := range universe {
				x, y := a.contains(v), b.contains(v)
				for _, tc := range []struct {
					s    vs.ValueSet
					want bool
				}{{union, x || y}, {intersection, x && y}, {difference, x && !y}} {
					got, err := tc.s.Contains(v)
					require.NoError(t, err)
					require.Equal(t, tc.want, got, "pair %d,%d value %s", i, j, v.String())
				}
				subset = subset && (!x || y)
				disjoint = disjoint && !(x && y)
				equal = equal && (x == y)
			}
			got, err := a.set.IsSubsetOf(b.set)
			require.NoError(t, err)
			require.Equal(t, subset, got)
			got, err = a.set.IsDisjointFrom(b.set)
			require.NoError(t, err)
			require.Equal(t, disjoint, got)
			got, err = a.set.EqualsTo(b.set)
			require.NoError(t, err)
			require.Equal(t, equal, got)
			require.True(t, a.set.Type().Equal(union.Type()))
		}
		require.Equal(t, before, a.set.String())
	}
}

// Cover overlapping, adjoining, disjoint, empty and universal intervals over every Int8 value.
func TestIntegerRangeAlgebra(t *testing.T) {
	typ := semantics.Int8Type
	value := func(n int64) *semantics.Value { return semantics.NewInteger(typ, n) }
	closed := func(a, b int64) *ranges.Range {
		return interval(t, typ, cut(t, value(a), true), cut(t, value(b), true))
	}
	universe := make([]*semantics.Value, 256)
	for i := range universe {
		universe[i] = value(int64(i) - 128)
	}
	whole := interval(t, typ, ranges.RangeEndpoint{}, ranges.RangeEndpoint{})
	// Complete finite universes must convert to one universal range region.
	fullFinite := finiteSet(t, typ, universe, true)
	fullRanges, err := fullFinite.ToSortedRangeSet()
	require.NoError(t, err)
	all, err := fullRanges.IsUniversal()
	require.NoError(t, err)
	require.True(t, all)
	excluded, err := fullFinite.Complement()
	require.NoError(t, err)
	emptyRanges, err := excluded.(*equatable.EquatableValueSet).ToSortedRangeSet()
	require.NoError(t, err)
	empty, err := emptyRanges.IsEmpty()
	require.NoError(t, err)
	require.True(t, empty)
	normalized := rangeSet(t, typ, []*ranges.Range{closed(3, 5), closed(-3, 0), closed(0, 2), closed(-3, 0)}, false)
	require.Len(t, normalized.Ranges(), 1)
	require.Equal(t, "[-3,5]", normalized.String())
	checkAlgebra(t, universe, []region{
		{normalized, func(v *semantics.Value) bool { return v.Integer() >= -3 && v.Integer() <= 5 }},
		{rangeSet(t, typ, []*ranges.Range{closed(-128, -2), closed(4, 127)}, false), func(v *semantics.Value) bool { return v.Integer() <= -2 || v.Integer() >= 4 }},
		{rangeSet(t, typ, nil, false), func(*semantics.Value) bool { return false }},
		{rangeSet(t, typ, []*ranges.Range{whole}, false), func(*semantics.Value) bool { return true }},
		{finiteSet(t, typ, []*semantics.Value{value(-128), value(0), value(5), value(127)}, true), func(v *semantics.Value) bool { n := v.Integer(); return n == -128 || n == 0 || n == 5 || n == 127 }},
		{finiteSet(t, typ, []*semantics.Value{value(-1), value(0), value(1)}, false), func(v *semantics.Value) bool { n := v.Integer(); return n < -1 || n > 1 }},
	})
}

// Enumerate the entire one-byte VARCHAR universe, including invalid UTF-8 and the empty string.
func TestByteRangeAlgebra(t *testing.T) {
	bound := uint64(1)
	typ := semantics.NewVarCharType(&bound, false)
	value := func(s string) *semantics.Value { return semantics.NewVarChar(typ, s) }
	universe := []*semantics.Value{value("")}
	for i := 0; i < 256; i++ {
		universe = append(universe, value(string([]byte{byte(i)})))
	}
	middle := interval(t, typ, cut(t, value("a"), false), cut(t, value("d"), false))
	points := []*semantics.Value{value("b"), value("c")}
	checkAlgebra(t, universe, []region{
		{rangeSet(t, typ, []*ranges.Range{middle}, false), func(v *semantics.Value) bool { return v.VarChar() > "a" && v.VarChar() < "d" }},
		{finiteSet(t, typ, points, true), func(v *semantics.Value) bool { return v.VarChar() == "b" || v.VarChar() == "c" }},
		{finiteSet(t, typ, points, false), func(v *semantics.Value) bool { return v.VarChar() != "b" && v.VarChar() != "c" }},
	})
	// Alternative cuts describe the same discrete region.
	explicit := rangeSet(t, typ, []*ranges.Range{interval(t, typ, cut(t, value("b"), true), cut(t, value("c"), true))}, false)
	same, err := explicit.EqualsTo(rangeSet(t, typ, []*ranges.Range{middle}, false))
	require.NoError(t, err)
	require.True(t, same)
}

// NaN membership is independent of ordered intervals; conversion and every mixed operation retain it.
func TestFloatRangeMembership(t *testing.T) {
	for _, typ := range []*semantics.Type{semantics.Float32Type, semantics.Float64Type} {
		value := func(n float64) *semantics.Value { return semantics.NewFloat(typ, n) }
		whole := interval(t, typ, ranges.RangeEndpoint{}, ranges.RangeEndpoint{})
		ordered := rangeSet(t, typ, []*ranges.Range{whole}, false)
		require.Equal(t, "(-∞,+∞)", ordered.String())
		all, err := ordered.IsUniversal()
		require.NoError(t, err)
		require.False(t, all)
		nanOnly, err := ordered.Complement()
		require.NoError(t, err)
		require.Equal(t, "{NaN}", nanOnly.String())
		require.True(t, nanOnly.(*sorted.SortedRangeSet).IncludesNaN())
		require.Empty(t, nanOnly.(*sorted.SortedRangeSet).Ranges())
		finite := finiteSet(t, typ, []*semantics.Value{value(math.NaN()), value(math.Copysign(0, -1)), value(math.Inf(1))}, true)
		converted, err := finite.ToSortedRangeSet()
		require.NoError(t, err)
		same, err := converted.EqualsTo(finite)
		require.NoError(t, err)
		require.True(t, same)
		samples := []float64{math.Inf(-1), -1, math.Copysign(0, -1), 0, 1, math.Inf(1), math.NaN()}
		for _, left := range []vs.ValueSet{ordered, nanOnly, finite, converted} {
			excluded, err := finite.Complement()
			require.NoError(t, err)
			for _, right := range []vs.ValueSet{ordered, nanOnly, finite, excluded} {
				union, err := left.Union(right)
				require.NoError(t, err)
				intersection, err := left.Intersect(right)
				require.NoError(t, err)
				difference, err := left.Difference(right)
				require.NoError(t, err)
				for _, n := range samples {
					v := value(n)
					oracle := func(s vs.ValueSet) bool {
						switch s {
						case ordered:
							return !math.IsNaN(n)
						case nanOnly:
							return math.IsNaN(n)
						case excluded:
							return !math.IsNaN(n) && n != 0 && !math.IsInf(n, 1)
						default:
							return math.IsNaN(n) || n == 0 || math.IsInf(n, 1)
						}
					}
					a, b := oracle(left), oracle(right)
					for _, tc := range []struct {
						s    vs.ValueSet
						want bool
					}{{union, a || b}, {intersection, a && b}, {difference, a && !b}} {
						got, err := tc.s.Contains(v)
						require.NoError(t, err)
						require.Equal(t, tc.want, got)
					}
				}
			}
		}
		// Adjacent representable singleton values merge even though their real-number gap is nonzero.
		next := math.Nextafter(1, 2)
		if typ == semantics.Float32Type {
			next = float64(math.Nextafter32(1, 2))
		}
		adjacent := rangeSet(t, typ, []*ranges.Range{interval(t, typ, cut(t, value(1), true), cut(t, value(1), true)), interval(t, typ, cut(t, value(next), true), cut(t, value(next), true))}, false)
		require.Len(t, adjacent.Ranges(), 1)
		// An open interval between the smallest signed subnormals contains only zero.
		epsilon := math.SmallestNonzeroFloat64
		if typ == semantics.Float32Type {
			epsilon = math.SmallestNonzeroFloat32
		}
		zeroRange := rangeSet(t, typ, []*ranges.Range{interval(t, typ, cut(t, value(-epsilon), false), cut(t, value(epsilon), false))}, false)
		zeroSet := finiteSet(t, typ, []*semantics.Value{value(0)}, true)
		equal, err := zeroRange.EqualsTo(zeroSet)
		require.NoError(t, err)
		require.True(t, equal)
	}
}

// Storage stays immutable and incompatible/unsupported domains fail even when operands are empty.
func TestRangeOwnershipAndErrors(t *testing.T) {
	typ := semantics.Int64Type
	whole := interval(t, typ, ranges.RangeEndpoint{}, ranges.RangeEndpoint{})
	source := []*ranges.Range{whole}
	set := rangeSet(t, typ, source, false)
	source[0] = nil
	set.Ranges()[0] = nil
	require.Same(t, whole, set.Ranges()[0])
	bad := rangeSet(t, semantics.Int32Type, nil, false)
	for _, op := range []func(vs.ValueSet) (vs.ValueSet, error){set.Union, set.Intersect, set.Difference} {
		result, err := op(bad)
		require.Nil(t, result)
		category(t, err, analysis.IncompatibleTypes)
	}
	for _, query := range []func(vs.ValueSet) (bool, error){set.IsSubsetOf, set.IsDisjointFrom, set.EqualsTo} {
		_, err := query(bad)
		category(t, err, analysis.IncompatibleTypes)
	}
	_, err := sorted.NewSortedRangeSet(typ, nil, true)
	category(t, err, analysis.InvalidInput)
	_, err = sorted.NewSortedRangeSet(semantics.BoolType, nil, false)
	category(t, err, analysis.Unsupported)
	_, err = sorted.NewSortedRangeSet(semantics.Int32Type, []*ranges.Range{whole}, false)
	category(t, err, analysis.IncompatibleTypes)
	_, err = set.Contains(semantics.NewNull(semantics.Int64TypeNullable))
	category(t, err, analysis.InvalidInput)
	_, err = set.Contains(semantics.NewInteger(semantics.Int32Type, 1))
	category(t, err, analysis.IncompatibleTypes)
	for _, include := range []bool{true, false} {
		boolean := finiteSet(t, semantics.BoolType, nil, include)
		_, err = boolean.ToSortedRangeSet()
		category(t, err, analysis.Unsupported)
	}
}

func category(t *testing.T, err error, want analysis.ErrorCategory) {
	t.Helper()
	var failure *analysis.Error
	require.ErrorAs(t, err, &failure)
	require.Equal(t, want, failure.Category())
}

// Embedding exposes only the declared domain; dispatch must reject this representation without calling its missing methods.
type unsupportedSet struct {
	vs.ValueSet
	typ *semantics.Type
}

func (s *unsupportedSet) Type() *semantics.Type { return s.typ }

type failingConversion struct {
	unsupportedSet
	cause error
}

func (s *failingConversion) ToSortedRangeSet() (*sorted.SortedRangeSet, error) { return nil, s.cause }

// Interface dispatch must distinguish an unsupported representation from a failed exact conversion.
func TestInterfaceDispatchFailures(t *testing.T) {
	typ := semantics.Int64Type
	finite := finiteSet(t, typ, nil, true)
	ordered := rangeSet(t, typ, nil, false)
	unknown := &unsupportedSet{typ: typ}
	for _, set := range []vs.ValueSet{finite, ordered} {
		for _, operation := range []func(vs.ValueSet) (vs.ValueSet, error){set.Union, set.Intersect, set.Difference} {
			result, err := operation(unknown)
			require.Nil(t, result)
			category(t, err, analysis.Unsupported)
		}
		for _, query := range []func(vs.ValueSet) (bool, error){set.IsSubsetOf, set.IsDisjointFrom, set.EqualsTo} {
			_, err := query(unknown)
			category(t, err, analysis.Unsupported)
		}
	}
	cause := analysis.NewError(analysis.InvalidInput, "conversion failure", nil)
	broken := &failingConversion{unsupportedSet: unsupportedSet{typ: typ}, cause: cause}
	for _, operation := range []func(vs.ValueSet) (vs.ValueSet, error){ordered.Union, ordered.Intersect, ordered.Difference} {
		result, err := operation(broken)
		require.Nil(t, result)
		require.ErrorIs(t, err, cause)
	}
}
