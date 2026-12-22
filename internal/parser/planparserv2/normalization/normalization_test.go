package normalization

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func integer(v int64) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: v}}
}

func TestNormalizeTraversal(t *testing.T) {
	for _, tc := range []struct {
		name string
		wrap func(*planpb.Expr) *planpb.Expr
		body func(*planpb.Expr) *planpb.Expr
	}{
		{"root", func(e *planpb.Expr) *planpb.Expr { return e }, func(e *planpb.Expr) *planpb.Expr { return e }},
		{"binary", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: planpb.BinaryExpr_LogicalAnd, Left: e, Right: &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetBinaryExpr().Left }},
		{"not", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: e}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetUnaryExpr().Child }},
		{"sampling", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_RandomSampleExpr{RandomSampleExpr: &planpb.RandomSampleExpr{Predicate: e}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetRandomSampleExpr().Predicate }},
		{"element body", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: e}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetElementFilterExpr().ElementExpr }},
		{"element predicate", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{Predicate: e}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetElementFilterExpr().Predicate }},
		{"match", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{Predicate: e}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetMatchExpr().Predicate }},
		{"call", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionParameters: []*planpb.Expr{e}}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetCallExpr().FunctionParameters[0] }},
		{"arithmetic", func(e *planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_BinaryArithExpr{BinaryArithExpr: &planpb.BinaryArithExpr{Left: e}}}
		}, func(e *planpb.Expr) *planpb.Expr { return e.GetBinaryArithExpr().Left }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			column := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_JSON, NestedPath: []string{"p"}, Nullable: true}
			source := tc.wrap(newTermExpr(column, []*planpb.GenericValue{integer(3), integer(1), integer(3), {Val: &planpb.GenericValue_StringVal{StringVal: "a"}}}))
			result := Normalize(source)
			split := tc.body(result).GetBinaryExpr()
			require.NotNil(t, split)
			require.Equal(t, planpb.BinaryExpr_LogicalOr, split.Op)
			term := split.Left.GetTermExpr()
			require.NotNil(t, term)
			expected := []*planpb.GenericValue{integer(1), integer(3)}
			require.True(t, proto.Equal(&planpb.TermExpr{ColumnInfo: column, Values: expected}, term))
			require.Equal(t, "a", split.Right.GetUnaryRangeExpr().Value.GetStringVal())
			require.Same(t, column, split.Right.GetUnaryRangeExpr().ColumnInfo)
			snapshot := proto.Clone(result)
			require.True(t, proto.Equal(snapshot, Normalize(result)))

			// Empty-array equalities created by membership lowering must reach the next pass.
			arrayColumn := &planpb.ColumnInfo{FieldId: 2, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64, Nullable: true}
			arrays := tc.wrap(newTermExpr(arrayColumn, []*planpb.GenericValue{{Val: &planpb.GenericValue_ArrayVal{ArrayVal: &planpb.Array{SameType: true}}}}))
			length := tc.body(Normalize(arrays)).GetBinaryArithOpEvalRangeExpr()
			require.NotNil(t, length)
			require.Equal(t, planpb.ArithOpType_ArrayLength, length.ArithOp)
			require.Equal(t, planpb.OpType_Equal, length.Op)
			require.Equal(t, int64(0), length.Value.GetInt64Val())
			require.Same(t, arrayColumn, length.ColumnInfo)
		})
	}
}

func TestNormalizeBoundaries(t *testing.T) {
	require.Nil(t, Normalize(nil))
	unbound := &planpb.Expr{IsTemplate: true, Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: &planpb.ColumnInfo{DataType: schemapb.DataType_JSON}, TemplateVariableName: "values"}}}
	opaque := &planpb.Expr{Expr: &planpb.Expr_JsonContainsExpr{JsonContainsExpr: &planpb.JSONContainsExpr{Elements: []*planpb.GenericValue{integer(3), integer(1), integer(3)}}}}
	for _, source := range []*planpb.Expr{unbound, opaque} {
		snapshot := proto.Clone(source)
		require.Same(t, source, Normalize(source))
		require.True(t, proto.Equal(snapshot, source))
	}
}

func TestNormalizeNegatedEqualities(t *testing.T) {
	notEqual := func(col *planpb.ColumnInfo, value *planpb.GenericValue) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{
			Op:    planpb.UnaryExpr_Not,
			Child: newUnaryRangeExpr(col, planpb.OpType_Equal, value),
		}}}
	}
	jsonColumn := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_JSON, NestedPath: []string{"arr"}, Nullable: true}
	jsonArray := &planpb.GenericValue{Val: &planpb.GenericValue_ArrayVal{ArrayVal: &planpb.Array{SameType: true, Array: []*planpb.GenericValue{integer(1), integer(2)}}}}

	t.Run("json array equality flips to not-equal", func(t *testing.T) {
		result := Normalize(notEqual(jsonColumn, jsonArray))
		unaryRange := result.GetUnaryRangeExpr()
		require.NotNil(t, unaryRange)
		require.Equal(t, planpb.OpType_NotEqual, unaryRange.GetOp())
		require.Same(t, jsonColumn, unaryRange.GetColumnInfo())
		require.True(t, proto.Equal(jsonArray, unaryRange.GetValue()))
		snapshot := proto.Clone(result)
		require.True(t, proto.Equal(snapshot, Normalize(result)))
	})

	t.Run("json scalar equality flips to not-equal", func(t *testing.T) {
		scalarColumn := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_JSON, NestedPath: []string{"age"}, Nullable: true}
		result := Normalize(notEqual(scalarColumn, integer(1)))
		unaryRange := result.GetUnaryRangeExpr()
		require.NotNil(t, unaryRange)
		require.Equal(t, planpb.OpType_NotEqual, unaryRange.GetOp())
	})

	t.Run("plain scalar equality flips to not-equal", func(t *testing.T) {
		intColumn := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_Int64, Nullable: true}
		result := Normalize(notEqual(intColumn, integer(5)))
		unaryRange := result.GetUnaryRangeExpr()
		require.NotNil(t, unaryRange)
		require.Equal(t, planpb.OpType_NotEqual, unaryRange.GetOp())
	})

	t.Run("indexed array element keeps negation", func(t *testing.T) {
		elementColumn := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64, NestedPath: []string{"0"}}
		result := Normalize(notEqual(elementColumn, integer(1)))
		unary := result.GetUnaryExpr()
		require.NotNil(t, unary)
		require.Equal(t, planpb.UnaryExpr_Not, unary.GetOp())
		require.NotNil(t, unary.GetChild().GetUnaryRangeExpr())
	})

	t.Run("nil value keeps negation", func(t *testing.T) {
		intColumn := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_Int64}
		result := Normalize(notEqual(intColumn, &planpb.GenericValue{}))
		unary := result.GetUnaryExpr()
		require.NotNil(t, unary)
		require.Equal(t, planpb.UnaryExpr_Not, unary.GetOp())
	})
}

func TestNormalizePreservesInFieldValues(t *testing.T) {
	term := newTermExpr(&planpb.ColumnInfo{DataType: schemapb.DataType_Array}, []*planpb.GenericValue{integer(3), integer(1), integer(3)})
	term.GetTermExpr().IsInField = true
	before := proto.Clone(term)
	require.True(t, proto.Equal(before, Normalize(term)))

	// Whole-array lowering also skips scalar values. Use a JSON path to isolate
	// the IsInField guard from that independent early return.
	column := &planpb.ColumnInfo{DataType: schemapb.DataType_JSON, NestedPath: []string{"items"}}
	ordinary := newTermExpr(column, []*planpb.GenericValue{integer(3), integer(1), integer(3)})
	inField := proto.Clone(ordinary).(*planpb.Expr)
	inField.GetTermExpr().IsInField = true
	snapshot := proto.Clone(inField)
	want := newTermExpr(column, []*planpb.GenericValue{integer(1), integer(3)})
	require.True(t, proto.Equal(want, Normalize(ordinary)), "ordinary membership must sort and deduplicate")
	require.True(t, proto.Equal(snapshot, Normalize(inField)), "IsInField must preserve order and duplicates")
}

func requireNormalized(t *testing.T, input, want *planpb.Expr) {
	t.Helper()
	got := Normalize(proto.CloneOf(input))
	require.True(t, proto.Equal(want, got), "input: %v\nwant: %v\ngot: %v", input, want, got)
}

func logical(op planpb.BinaryExpr_BinaryOp, left, right *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: left, Right: right}}}
}

func negate(child *planpb.Expr) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: child}}}
}

func predicateConstant(v bool) *planpb.Expr {
	truth := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	if !v {
		return negate(truth)
	}
	return truth
}

func boolLiteral(v bool) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: boolean(v)}}}
}

func TestNormalizeLogicalConstants(t *testing.T) {
	x := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64}
	gt := comparison(x, planpb.OpType_GreaterThan, integer(10))
	nullable := comparison(&planpb.ColumnInfo{FieldId: 102, DataType: schemapb.DataType_Int64, Nullable: true}, planpb.OpType_GreaterThan, integer(5))
	exists := &planpb.Expr{Expr: &planpb.Expr_ExistsExpr{ExistsExpr: &planpb.ExistsExpr{Info: &planpb.ColumnInfo{FieldId: 103, DataType: schemapb.DataType_JSON, NestedPath: []string{"k"}}}}}
	for _, v := range []bool{false, true} {
		c := predicateConstant(v)
		requireNormalized(t, boolLiteral(v), c)
		for _, op := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
			t.Run(fmt.Sprintf("%s/%t", op, v), func(t *testing.T) {
				requireNormalized(t, logical(op, gt, boolLiteral(v)), logical(op, gt, c))
				// Folding nullable or opaque operands belongs to optional optimization.
				for _, input := range []*planpb.Expr{logical(op, c, nullable), logical(op, nullable, c), logical(op, c, exists)} {
					requireNormalized(t, input, input)
				}
			})
		}
		atom := comparison(x, planpb.OpType_GreaterThan, integer(5))
		for _, left := range []*planpb.Expr{boolLiteral(v), c} {
			requireNormalized(t, logical(planpb.BinaryExpr_LogicalAnd, left, atom), logical(planpb.BinaryExpr_LogicalAnd, c, atom))
		}
	}
	requireNormalized(t, negate(boolLiteral(true)), predicateConstant(false))
	call := &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: "dummy_fn", FunctionParameters: []*planpb.Expr{boolLiteral(true)}}}}
	requireNormalized(t, call, call)
}

func TestNormalizeWrappedPredicates(t *testing.T) {
	col := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64}
	sample := func(e *planpb.Expr) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_RandomSampleExpr{RandomSampleExpr: &planpb.RandomSampleExpr{SampleFactor: 0.5, Predicate: e}}}
	}
	filter := func(e, p *planpb.Expr) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: e, Predicate: p}}}
	}
	match := func(e *planpb.Expr) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_MatchExpr{MatchExpr: &planpb.MatchExpr{StructName: "s", MatchType: planpb.MatchType_MatchAny, Predicate: e}}}
	}
	requireNormalized(t, sample(intTerm(col, 3, 1, 2, 2)), sample(intTerm(col, 1, 2, 3)))
	requireNormalized(t, filter(intTerm(col, 6, 4, 5), intTerm(col, 9, 7, 8)), filter(intTerm(col, 4, 5, 6), intTerm(col, 7, 8, 9)))
	element := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64, IsElementLevel: true}
	requireNormalized(t, match(logical(planpb.BinaryExpr_LogicalAnd, intTerm(element, 3, 1, 2), boolLiteral(true))),
		match(logical(planpb.BinaryExpr_LogicalAnd, intTerm(element, 1, 2, 3), predicateConstant(true))))
}
