package normalization

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func boolean(v bool) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_BoolVal{BoolVal: v}}
}

func floating(v float64) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_FloatVal{FloatVal: v}}
}

func text(v string) *planpb.GenericValue {
	return &planpb.GenericValue{Val: &planpb.GenericValue_StringVal{StringVal: v}}
}

// Build expected trees without using the production membership constructors.
func term(col *planpb.ColumnInfo, values ...*planpb.GenericValue) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: col, Values: values}}}
}

func intTerm(col *planpb.ColumnInfo, values ...int64) *planpb.Expr {
	vals := make([]*planpb.GenericValue, len(values))
	for i, v := range values {
		vals[i] = integer(v)
	}
	return term(col, vals...)
}

func comparison(col *planpb.ColumnInfo, op planpb.OpType, v *planpb.GenericValue) *planpb.Expr {
	return &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: col, Op: op, Value: v}}}
}

func TestNormalizeMembership(t *testing.T) {
	i := &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Int64}
	b := &planpb.ColumnInfo{FieldId: 105, DataType: schemapb.DataType_Bool}
	s := &planpb.ColumnInfo{FieldId: 102, DataType: schemapb.DataType_VarChar}
	for _, tc := range []struct {
		name        string
		input, want *planpb.Expr
	}{
		{"multiple", intTerm(i, 3, 1, 1), intTerm(i, 1, 3)},
		{"singleton", intTerm(i, 5), intTerm(i, 5)},
		{"not multiple", negate(intTerm(i, 3, 1, 1)), negate(intTerm(i, 1, 3))},
		{"not singleton", negate(intTerm(i, 5)), negate(intTerm(i, 5))},
		{"bool", term(b, boolean(true), boolean(false), boolean(true)), term(b, boolean(false), boolean(true))},
		{"string", term(s, text("c"), text("b"), text("a"), text("b"), text("a")), term(s, text("a"), text("b"), text("c"))},
		{"integer", intTerm(i, 10, 9, 4, 6, 6, 7, 1, 2, 3, 5, 8), intTerm(i, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)},
	} {
		t.Run(tc.name, func(t *testing.T) { requireNormalized(t, tc.input, tc.want) })
	}
}

func TestNormalizeReverseMembership(t *testing.T) {
	col := &planpb.ColumnInfo{FieldId: 301, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64}
	reverse := func(v int64) *planpb.Expr {
		e := intTerm(col, v)
		e.GetTermExpr().IsInField = true
		return e
	}
	for _, tc := range []struct {
		name  string
		input *planpb.Expr
	}{
		{"singleton", reverse(42)},
		{"not", negate(reverse(42))},
		{"and", logical(planpb.BinaryExpr_LogicalAnd, reverse(1), reverse(2))},
	} {
		t.Run(tc.name, func(t *testing.T) { requireNormalized(t, tc.input, tc.input) })
	}
}

func TestNormalizeNilDistinctFromZero(t *testing.T) {
	col := &planpb.ColumnInfo{FieldId: 302, DataType: schemapb.DataType_Int64}
	input := proto.CloneOf(intTerm(col, 0, 0, 0, 5))
	// Cloning a repeated message can turn nil into an empty message.
	input.GetTermExpr().Values[1] = nil
	got := Normalize(input)
	require.True(t, proto.Equal(term(col, integer(0), integer(5), nil), got), "got %v", got)
	require.Len(t, got.GetTermExpr().GetValues(), 3)
	require.Nil(t, got.GetTermExpr().Values[2])
}

func TestNormalizeNonMergeableMembership(t *testing.T) {
	col := &planpb.ColumnInfo{FieldId: 111, DataType: schemapb.DataType_Double}
	for _, reverse := range []bool{false, true} {
		second := math.NaN()
		if reverse {
			second = 2
		}
		in := term(col, floating(1), floating(second))
		in.GetTermExpr().IsInField = reverse
		for _, op := range []planpb.BinaryExpr_BinaryOp{planpb.BinaryExpr_LogicalAnd, planpb.BinaryExpr_LogicalOr} {
			input := logical(op, in, comparison(col, planpb.OpType_NotEqual, floating(1)))
			requireNormalized(t, input, input)
		}
	}
}

func TestNormalizeNaNComparisons(t *testing.T) {
	col := &planpb.ColumnInfo{FieldId: 104, DataType: schemapb.DataType_Float}
	eq := func(v float64) *planpb.Expr { return comparison(col, planpb.OpType_Equal, floating(v)) }
	ne := func(v float64) *planpb.Expr { return comparison(col, planpb.OpType_NotEqual, floating(v)) }
	or := planpb.BinaryExpr_LogicalOr
	for _, input := range []*planpb.Expr{
		logical(or, eq(1), eq(math.NaN())),
		logical(or, logical(or, eq(1), eq(2)), eq(math.NaN())),
		logical(planpb.BinaryExpr_LogicalAnd, ne(1), ne(math.NaN())),
	} {
		requireNormalized(t, input, input)
	}
}
