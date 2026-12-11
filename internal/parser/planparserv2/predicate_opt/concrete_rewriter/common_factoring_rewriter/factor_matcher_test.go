package common_factoring_rewriter

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/expression_fingerprint"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func boolRef(id int64) *expressions.ReferenceExpression {
	return expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: id, DataType: schemapb.DataType_Bool}, semantics.BoolType, "")
}

func logical(op expressions.LogicalOperator, children ...expressions.Expression) *expressions.LogicalExpression {
	return expressions.NewLogicalExpression(op, children)
}

// Exercises fingerprint grouping and exact equality together.
func matches(m *factorMatcher, left, right expressions.Expression) bool {
	return len(m.deduplicateFactors([]expressions.Expression{left, right})) == 1
}

func matcherModes(t *testing.T, run func(*testing.T, *factorMatcher)) {
	t.Helper()
	for _, forced := range []bool{false, true} {
		name := "normal"
		if forced {
			name = "all_hashes_collide"
		}
		t.Run(name, func(t *testing.T) {
			matcher := newFactorMatcher()
			if forced {
				matcher.hash = func(expressions.Expression) expression_fingerprint.Fingerprint {
					return expression_fingerprint.Fingerprint{}
				}
			}
			run(t, matcher)
		})
	}
}

func TestFactorMatcherLogicalSets(t *testing.T) {
	a, b, c := boolRef(1), boolRef(2), boolRef(3)
	for _, op := range []expressions.LogicalOperator{expressions.And, expressions.Or} {
		t.Run(op.String(), func(t *testing.T) {
			matcherModes(t, func(t *testing.T, m *factorMatcher) {
				left := logical(op, a, b, a, boolRef(2))
				right := logical(op, boolRef(2), boolRef(1))
				require.True(t, matches(m, left, right))
				require.True(t, matches(m, right, left))
				require.True(t, matches(m, logical(op, a, a), logical(op, boolRef(1), a, a)))
				require.False(t, matches(m, logical(op, a, a), logical(op, a, b)))
				require.False(t, matches(m, logical(op, a, b), logical(op, a, a)))
				require.False(t, matches(m, logical(op, a, b), logical(op, a, c)))
				require.False(t, matches(m, logical(op, a, b), logical(op, a, b, c)))
				require.False(t, matches(m, logical(op, a, logical(op, b, c)), logical(op, a, b, c)))
				require.False(t, matches(m, logical(op, a, a), a))
				require.True(t, matches(m, logical(expressions.Not, left), logical(expressions.Not, right)))
				require.False(t, matches(m, logical(expressions.And, a, b), logical(expressions.Or, a, b)))
				require.False(t, matches(m, logical(expressions.Not, a), logical(expressions.Not, b)))
				repeated := make([]expressions.Expression, 512)
				for i := range repeated {
					repeated[i] = boolRef(int64(i%2 + 1))
				}
				require.True(t, matches(m, logical(op, repeated...), right))
				repeated[len(repeated)-1] = c
				require.False(t, matches(m, logical(op, repeated...), right))
				require.False(t, left.Equal(right)) // Structural equality remains ordered.
				require.True(t, left.EquivalentConservatively(right))
				require.Same(t, a, left.ChildAt(0))
				require.Same(t, b, left.ChildAt(1))
				require.Equal(t, 4, left.ChildCount())
			})
		})
	}
}

func TestFactorMatcherDeduplicateFactorsOrder(t *testing.T) {
	matcherModes(t, func(t *testing.T, m *factorMatcher) {
		a, b, c := boolRef(1), boolRef(2), boolRef(3)
		input := []expressions.Expression{b, a, boolRef(2), c, a, boolRef(1)}
		require.Equal(t, []expressions.Expression{b, a, c}, m.deduplicateFactors(input))
		require.Len(t, input, 6)
		require.Same(t, b, input[0])
		// Equal opaque payloads intentionally hash together but are distinct occurrences.
		native := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
		x := expressions.NewOpaqueExpression(native, semantics.BoolType, "x")
		y := expressions.NewOpaqueExpression(native, semantics.BoolType, "y")
		require.Equal(t, []expressions.Expression{x, y}, m.deduplicateFactors([]expressions.Expression{x, y, x}))
	})
}

func TestFactorMatcherReferencesAndLiterals(t *testing.T) {
	plain := boolRef(1)
	column := &planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_Bool, IsPrimaryKey: true, IsAutoID: true}
	column.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	metadata := expressions.NewReferenceExpression(column, semantics.BoolType, "other label")
	column.NestedPath = []string{"nested"}
	path := expressions.NewReferenceExpression(column, semantics.BoolType, "")
	column.NestedPath = nil
	column.IsElementLevel = true
	element := expressions.NewReferenceExpression(column, semantics.BoolType, "")
	column.IsElementLevel = false
	column.Nullable = true
	nullable := expressions.NewReferenceExpression(column, semantics.BoolTypeNullable, "")
	value := semantics.NewInteger(semantics.Int64Type, 7)
	literal := expressions.NewLiteralExpression(value)
	floatLiteral := func(typ *semantics.Type, value float64) expressions.Expression {
		return expressions.NewLiteralExpression(semantics.NewFloat(typ, value))
	}
	cases := []struct {
		name        string
		left, right expressions.Expression
		want        bool
	}{
		{"column_identity", plain, boolRef(1), true},
		{"metadata_not_identity", plain, metadata, true},
		{"field", plain, boolRef(2), false},
		{"path", plain, path, false},
		{"element_scope", plain, element, false},
		{"complete_type", plain, nullable, false},
		{"literal", literal, expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 7)), true},
		{"payload", literal, expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 8)), false},
		{"template", literal, expressions.NewTemplateLiteralExpression(value, "x"), false},
		{"same_template", expressions.NewTemplateLiteralExpression(value, "x"), expressions.NewTemplateLiteralExpression(value, "x"), true},
		{"template_name", expressions.NewTemplateLiteralExpression(value, "x"), expressions.NewTemplateLiteralExpression(value, "y"), false},
		{"signed_zero", floatLiteral(semantics.Float64Type, 0), floatLiteral(semantics.Float64Type, math.Copysign(0, -1)), false},
		{"float_width", floatLiteral(semantics.Float32Type, 1), floatLiteral(semantics.Float64Type, 1), false},
		{"canonical_nan", floatLiteral(semantics.Float64Type, math.NaN()), floatLiteral(semantics.Float64Type, math.Float64frombits(0x7ff0000000000001)), true},
	}
	matcherModes(t, func(t *testing.T, m *factorMatcher) {
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				require.Equal(t, tc.want, matches(m, tc.left, tc.right))
				require.Equal(t, tc.want, matches(m, tc.right, tc.left))
			})
		}
	})
}

func TestFactorMatcherCallsAndSpecialForms(t *testing.T) {
	catalog := functioncontext.NewFunctionCatalog(runtime.ScalarComparisonDeclarations())
	ctx := functioncontext.NewFunctionContext(catalog, nil)
	otherCtx := functioncontext.NewFunctionContext(catalog, nil)
	foreign := functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(runtime.ScalarComparisonDeclarations()), nil)
	call := func(ctx *functioncontext.FunctionContext, op functionutils.OperatorType, left, right expressions.Expression) expressions.Expression {
		handle, err := ctx.ComparisonFunction(op, left.Type(), right.Type())
		require.NoError(t, err)
		expr, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{left, right})
		require.NoError(t, err)
		return expr
	}
	a, b := boolRef(1), boolRef(2)
	left := call(ctx, functionutils.Equal, a, b)
	in := func(children ...expressions.Expression) expressions.Expression {
		return expressions.NewSpecialFormExpression(expressions.In, children)
	}
	isNull := func(child expressions.Expression) expressions.Expression {
		return expressions.NewSpecialFormExpression(expressions.IsNull, []expressions.Expression{child})
	}
	matcherModes(t, func(t *testing.T, m *factorMatcher) {
		require.True(t, matches(m, left, call(ctx, functionutils.Equal, boolRef(1), boolRef(2))))
		require.False(t, matches(m, left, call(otherCtx, functionutils.Equal, a, b)))
		require.False(t, matches(m, left, call(foreign, functionutils.Equal, a, b)))
		require.False(t, matches(m, left, call(ctx, functionutils.NotEqual, a, b)))
		require.False(t, matches(m, left, call(ctx, functionutils.Equal, b, a)))
		require.True(t, matches(m, call(ctx, functionutils.Equal, logical(expressions.And, a, b), a),
			call(ctx, functionutils.Equal, logical(expressions.And, b, a, a), a)))
		require.True(t, matches(m, in(a, b, a), in(boolRef(1), boolRef(2), boolRef(1))))
		require.False(t, matches(m, in(a, b, a), in(a, a, b)))
		require.False(t, matches(m, in(a, b), in(a, b, b)))
		require.False(t, matches(m, in(a), isNull(a)))
		require.False(t, matches(m, isNull(a), isNull(b)))
		require.True(t, matches(m, isNull(logical(expressions.Or, a, b)), isNull(logical(expressions.Or, b, a))))
	})
}

func TestFactorMatcherElementFilters(t *testing.T) {
	native := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	opaque := expressions.NewOpaqueExpression(native, semantics.BoolType, "")
	other := expressions.NewOpaqueExpression(native, semantics.BoolType, "")
	a, b := boolRef(1), boolRef(2)
	filter := func(element *expressions.OpaqueExpression, predicate expressions.Expression, name string) expressions.Expression {
		return expressions.NewElementFilterExpression(element, predicate, name)
	}
	matcherModes(t, func(t *testing.T, m *factorMatcher) {
		require.True(t, matches(m, filter(opaque, nil, "items"), filter(opaque, nil, "items")))
		require.False(t, matches(m, filter(opaque, nil, "items"), filter(other, nil, "items")))
		require.False(t, matches(m, filter(opaque, nil, "items"), filter(opaque, nil, "other")))
		require.False(t, matches(m, filter(opaque, nil, "items"), filter(opaque, a, "items")))
		require.False(t, matches(m, filter(opaque, a, "items"), filter(opaque, b, "items")))
		require.True(t, matches(m, filter(opaque, logical(expressions.And, a, b), "items"),
			filter(opaque, logical(expressions.And, b, a, a), "items")))
	})
}
