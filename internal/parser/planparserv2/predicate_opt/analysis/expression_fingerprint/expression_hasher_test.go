package expression_fingerprint

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func integer(value int64) expressions.Expression {
	return expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, value))
}

func TestExpressionHasherMemoAndLogicalSets(t *testing.T) {
	a := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
	b := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, false))
	var h ExpressionHasher
	for _, op := range []expressions.LogicalOperator{expressions.And, expressions.Or} {
		left := expressions.NewLogicalExpression(op, []expressions.Expression{a, b, a})
		right := expressions.NewLogicalExpression(op, []expressions.Expression{b, a})
		fp := h.Hash(left)
		size := len(h.memo)
		require.Equal(t, fp, h.Hash(left))
		require.Len(t, h.memo, size)
		require.Equal(t, fp, h.Hash(right))
		require.Same(t, a, left.ChildAt(0))
		require.Same(t, b, left.ChildAt(1))
		require.Equal(t, 3, left.ChildCount())
		require.NotEqual(t, fp, h.Hash(expressions.NewLogicalExpression(op, []expressions.Expression{a, a})))
		require.NotEqual(t, h.Hash(a), h.Hash(expressions.NewLogicalExpression(op, []expressions.Expression{a, a})))
		nested := expressions.NewLogicalExpression(op, []expressions.Expression{a, right})
		require.NotEqual(t, fp, h.Hash(nested))
	}
	var independent ExpressionHasher
	require.Equal(t, h.Hash(integer(7)), independent.Hash(integer(7)))
	not := expressions.NewLogicalExpression(expressions.Not, []expressions.Expression{a})
	require.NotEqual(t, h.Hash(a), h.Hash(not))
}

func TestExpressionHasherLiteralPayloads(t *testing.T) {
	var h ExpressionHasher
	for _, typ := range []*semantics.Type{semantics.Float32Type, semantics.Float64Type} {
		positive := expressions.NewLiteralExpression(semantics.NewFloat(typ, 0))
		negative := expressions.NewLiteralExpression(semantics.NewFloat(typ, math.Copysign(0, -1)))
		require.NotEqual(t, h.Hash(positive), h.Hash(negative))
		a := expressions.NewLiteralExpression(semantics.NewFloat(typ, math.NaN()))
		b := expressions.NewLiteralExpression(semantics.NewFloat(typ, math.Float64frombits(0x7ff0000000000001)))
		require.Equal(t, h.Hash(a), h.Hash(b))
	}
	require.NotEqual(t, h.Hash(integer(-1)), h.Hash(integer(1)))
	value := semantics.NewInteger(semantics.Int64Type, 7)
	require.NotEqual(t, h.Hash(expressions.NewLiteralExpression(value)), h.Hash(expressions.NewTemplateLiteralExpression(value, "x")))
	zero := uint64(0)
	for _, typ := range []*semantics.Type{semantics.NewVarCharType(nil, false), semantics.NewVarCharType(&zero, false)} {
		a := expressions.NewLiteralExpression(semantics.NewVarChar(typ, ""))
		b := expressions.NewLiteralExpression(semantics.NewVarChar(typ, ""))
		require.Equal(t, h.Hash(a), h.Hash(b))
	}
	a := expressions.NewLiteralExpression(semantics.NewVarChar(semantics.NewVarCharType(nil, false), ""))
	b := expressions.NewLiteralExpression(semantics.NewVarChar(semantics.NewVarCharType(&zero, false), ""))
	require.NotEqual(t, h.Hash(a), h.Hash(b))
	array := semantics.NewArrayType(semantics.Int64Type, false)
	makeArray := func(values ...int64) expressions.Expression {
		children := make([]*semantics.Value, len(values))
		for i, value := range values {
			children[i] = semantics.NewInteger(semantics.Int64Type, value)
		}
		return expressions.NewLiteralExpression(semantics.NewArray(array, children))
	}
	require.Equal(t, h.Hash(makeArray(1, 2)), h.Hash(makeArray(1, 2)))
	require.NotEqual(t, h.Hash(makeArray(1, 2)), h.Hash(makeArray(2, 1)))
	require.NotEqual(t, h.Hash(makeArray(1)), h.Hash(makeArray(1, 1)))
}

func TestExpressionHasherExpressionVariants(t *testing.T) {
	var h ExpressionHasher
	column := &planpb.ColumnInfo{FieldId: 7, DataType: schemapb.DataType_Int64}
	a := expressions.NewReferenceExpression(column, semantics.Int64Type, "a")
	b := expressions.NewReferenceExpression(column, semantics.Int64Type, "different label")
	require.Equal(t, h.Hash(a), h.Hash(b))
	column.IsPrimaryKey = true
	c := expressions.NewReferenceExpression(column, semantics.Int64Type, "a")
	require.Equal(t, h.Hash(a), h.Hash(c)) // Derived metadata does not change column identity.
	column.FieldId++
	require.NotEqual(t, h.Hash(a), h.Hash(expressions.NewReferenceExpression(column, semantics.Int64Type, "a")))
	column.FieldId--
	column.NestedPath = []string{"key"}
	require.NotEqual(t, h.Hash(a), h.Hash(expressions.NewReferenceExpression(column, semantics.Int64Type, "a")))
	column.NestedPath = nil
	column.IsElementLevel = true
	require.NotEqual(t, h.Hash(a), h.Hash(expressions.NewReferenceExpression(column, semantics.Int64Type, "a")))
	in := func(values ...expressions.Expression) expressions.Expression {
		return expressions.NewSpecialFormExpression(expressions.In, append([]expressions.Expression{a}, values...))
	}
	require.NotEqual(t, h.Hash(in(integer(1), integer(2))), h.Hash(in(integer(2), integer(1))))
	require.NotEqual(t, h.Hash(in(integer(1))), h.Hash(in(integer(1), integer(1))))
	null := expressions.NewSpecialFormExpression(expressions.IsNull, []expressions.Expression{a})
	require.NotEqual(t, h.Hash(null), h.Hash(in()))
	ctx := runtime.SharedFunctionContext()
	handle, err := ctx.ComparisonFunction(functionutils.Equal, semantics.Int64Type, semantics.Int64Type)
	require.NoError(t, err)
	call, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{a, integer(1)})
	require.NoError(t, err)
	reverse, err := expressions.NewCallExpression(ctx, handle, []expressions.Expression{integer(1), a})
	require.NoError(t, err)
	require.NotEqual(t, h.Hash(call), h.Hash(reverse))
	native := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	opaque := expressions.NewOpaqueExpression(native, semantics.BoolType, "one")
	other := expressions.NewOpaqueExpression(native, semantics.BoolType, "two")
	// Intentionally coarse hashes do not establish occurrence equality.
	require.Equal(t, h.Hash(opaque), h.Hash(other))
	require.False(t, opaque.Equal(other))
	filter := expressions.NewElementFilterExpression(opaque, nil, "items")
	require.NotEqual(t, h.Hash(filter), h.Hash(expressions.NewElementFilterExpression(opaque, null, "items")))
	require.NotEqual(t, h.Hash(filter), h.Hash(expressions.NewElementFilterExpression(opaque, nil, "other")))
}

func TestExpressionHasherSharedDAG(t *testing.T) {
	for _, ordered := range []bool{false, true} {
		var node expressions.Expression = expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))
		const depth = 16
		for i := 0; i < depth; i++ {
			children := []expressions.Expression{node, node}
			if ordered {
				node = expressions.NewSpecialFormExpression(expressions.In, children)
			} else {
				node = expressions.NewLogicalExpression(expressions.And, children)
			}
		}
		var h ExpressionHasher
		first := h.Hash(node)
		require.Len(t, h.memo, depth+1)
		require.Equal(t, first, h.Hash(node))
		require.Len(t, h.memo, depth+1)
		var independent ExpressionHasher
		require.Equal(t, first, independent.Hash(node))
	}
}
