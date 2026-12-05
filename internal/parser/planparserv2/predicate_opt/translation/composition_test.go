package translation

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Combine transparent and opaque regions without losing grouping, effective Types or ownership.
func TestForwardComposition(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64, Nullable: true})
	entries := []declarations.FunctionDeclaration{
		arithmeticDeclaration("add", functionutils.Add, semantics.Int64Type, semantics.Int64Type, semantics.Int64Type),
		arithmeticDeclaration("gt", functionutils.GreaterThan, semantics.Int64Type, semantics.Int64Type, semantics.BoolType),
		arithmeticDeclaration("lt", functionutils.LessThan, semantics.Int64Type, semantics.Int64Type, semantics.BoolType),
	}
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(entries), nil)
	column := &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, Nullable: true}
	value := func(n int64) *planpb.GenericValue {
		return semantics.NewInteger(semantics.Int64Type, n).ToGenericValue()
	}
	binary := func(op planpb.BinaryExpr_BinaryOp, left, right *planpb.Expr) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: left, Right: right}}}
	}
	interval := &planpb.Expr{Expr: &planpb.Expr_BinaryRangeExpr{BinaryRangeExpr: &planpb.BinaryRangeExpr{ColumnInfo: column, LowerValue: value(10), UpperValue: value(30)}}}
	arithmetic := &planpb.Expr{Expr: &planpb.Expr_BinaryArithOpEvalRangeExpr{BinaryArithOpEvalRangeExpr: &planpb.BinaryArithOpEvalRangeExpr{ColumnInfo: column, ArithOp: planpb.ArithOpType_Add, RightOperand: value(1), Op: planpb.OpType_GreaterThan, Value: value(18)}}}
	membership := &planpb.Expr{Expr: &planpb.Expr_TermExpr{TermExpr: &planpb.TermExpr{ColumnInfo: column, Values: []*planpb.GenericValue{value(21), value(18), value(21)}}}}
	notNull := &planpb.Expr{Expr: &planpb.Expr_NullExpr{NullExpr: &planpb.NullExpr{ColumnInfo: column, Op: planpb.NullExpr_IsNotNull}}}
	// Equality is deliberately absent from the catalog, so this whole comparison stays opaque.
	opaque := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: column, Op: planpb.OpType_Equal, Value: value(25)}}}
	source := binary(planpb.BinaryExpr_LogicalAnd, interval,
		binary(planpb.BinaryExpr_LogicalOr, arithmetic,
			binary(planpb.BinaryExpr_LogicalAnd, membership, binary(planpb.BinaryExpr_LogicalOr, notNull, opaque))))
	snapshot := proto.Clone(source)
	result, err := translator.FromExpr(source, semantics.BoolTypeNullable)
	require.NoError(t, err)
	require.True(t, proto.Equal(snapshot, source))
	require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
	require.Equal(t, expressions.And, result.(*expressions.LogicalExpression).Operator())
	expanded := result.ChildAt(0).(*expressions.LogicalExpression)
	require.Equal(t, expressions.And, expanded.Operator())
	require.Same(t, expanded.ChildAt(0).ChildAt(0), expanded.ChildAt(1).ChildAt(0))
	disjunction := result.ChildAt(1).(*expressions.LogicalExpression)
	require.Equal(t, expressions.Or, disjunction.Operator())
	comparison := disjunction.ChildAt(0).(*expressions.CallExpression)
	add := comparison.ChildAt(0).(*expressions.CallExpression)
	require.True(t, add.Type().Equal(semantics.Int64TypeNullable))
	handle, err := translator.functions.ArithmeticFunction(functionutils.Add, []*semantics.Type{semantics.Int64TypeNullable, semantics.Int64Type})
	require.NoError(t, err)
	require.True(t, handle.Equal(add.Handle()))
	handle, err = translator.functions.ComparisonFunction(functionutils.GreaterThan, semantics.Int64TypeNullable, semantics.Int64Type)
	require.NoError(t, err)
	require.True(t, handle.Equal(comparison.Handle()))
	forms := disjunction.ChildAt(1)
	require.Equal(t, expressions.In, forms.ChildAt(0).(*expressions.SpecialFormExpression).Form())
	require.Equal(t, 4, forms.ChildAt(0).ChildCount())
	nullTest := forms.ChildAt(1).ChildAt(0).(*expressions.LogicalExpression)
	require.Equal(t, expressions.Not, nullTest.Operator())
	require.True(t, nullTest.Type().Equal(semantics.BoolType))
	require.Equal(t, expressions.IsNull, nullTest.ChildAt(0).(*expressions.SpecialFormExpression).Form())
	preserved := forms.ChildAt(1).ChildAt(1)
	require.Equal(t, expressions.OpaqueKind, preserved.Kind())
	require.True(t, preserved.Type().Equal(semantics.BoolTypeNullable))
	opaqueSnapshot := proto.Clone(opaque)
	if assertions.Enabled {
		require.Panics(t, func() { _, _ = translator.FromExpr(source, semantics.Int64Type) })
	}
	// A genuine lookup failure in a nested branch must not become an opaque root.
	entries = append(entries, arithmeticDeclaration("other_gt", functionutils.GreaterThan, semantics.Int64Type, semantics.Int64Type, semantics.BoolType))
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(entries), nil)
	failed, err := translator.FromExpr(source, nil)
	require.Nil(t, failed)
	var lookup *functioncontext.CatalogError
	require.ErrorAs(t, err, &lookup)
	require.Equal(t, functioncontext.AmbiguousLookup, lookup.Category())
	column.Reset()
	membership.GetTermExpr().Values[0].Reset()
	opaque.Reset()
	require.Equal(t, int64(100), add.ChildAt(0).(*expressions.ReferenceExpression).FieldID())
	require.Equal(t, int64(21), forms.ChildAt(0).ChildAt(1).(*expressions.LiteralExpression).Value().Integer())
	exported, err := preserved.ToExpr()
	require.NoError(t, err)
	require.True(t, proto.Equal(opaqueSnapshot, exported))
	exported.Reset()
	exported, err = preserved.ToExpr()
	require.NoError(t, err)
	require.True(t, proto.Equal(opaqueSnapshot, exported))
}

// Compose a generic arithmetic call around an opaque scalar and stop on unsupported descendants.
func TestForwardScalarComposition(t *testing.T) {
	translator := referenceTranslator(t)
	translator.functions = functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog([]declarations.FunctionDeclaration{
		arithmeticDeclaration("add", functionutils.Add, semantics.Int64Type, semantics.Int64Type, semantics.Int64Type),
	}), nil)
	literal := arithmeticLiteral(semantics.NewInteger(semantics.Int64Type, 2))
	opaque := arithmeticSource(planpb.ArithOpType_BitAnd, literal, literal)
	source := arithmeticSource(planpb.ArithOpType_Add, opaque, literal)
	result, err := translator.FromExpr(source, semantics.Int64Type)
	require.NoError(t, err)
	require.Equal(t, expressions.CallKind, result.Kind())
	require.True(t, result.Type().Equal(semantics.Int64Type))
	require.Equal(t, expressions.OpaqueKind, result.ChildAt(0).Kind())
	exported, err := result.ChildAt(0).ToExpr()
	require.NoError(t, err)
	require.True(t, proto.Equal(opaque, exported))
	// The absent right operand is never visited after the unsupported left descendant.
	source.GetBinaryArithExpr().Left = &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: "unknown"}}}
	source.GetBinaryArithExpr().Right = nil
	result, err = translator.FromExpr(source, semantics.Int64Type)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
}
