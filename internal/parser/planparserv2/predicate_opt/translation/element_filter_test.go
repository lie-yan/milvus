package translation

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Preserve the element-scoped test opaquely while translating the optional document predicate.
func TestElementFilterExpression(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64})
	translator.functions = comparisonContext(functionutils.GreaterThan, semantics.Int64Type)
	element := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
		ColumnInfo: &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64, IsElementLevel: true},
		Op:         planpb.OpType_GreaterThan, Value: semantics.NewInteger(semantics.Int64Type, 50).GetGenericValue(),
	}}}
	document := &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{
		ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64},
		Op:         planpb.OpType_GreaterThan, Value: semantics.NewInteger(semantics.Int64Type, 15).GetGenericValue(),
	}}}
	for _, test := range []struct {
		name   string
		source *planpb.Expr
	}{
		{"bare", &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: element, StructName: "items"}}}},
		{"with predicate", &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: element, StructName: "items", Predicate: document}}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := proto.Clone(test.source).(*planpb.Expr)
			for _, expected := range []*semantics.Type{nil, semantics.BoolType, semantics.BoolTypeNullable} {
				result, err := translator.FromExpr(source, expected)
				require.NoError(t, err)
				require.Equal(t, expressions.ElementFilterKind, result.Kind())
				require.True(t, result.Type().Equal(semantics.BoolTypeNullable))
				require.Equal(t, expressions.OpaqueKind, result.ChildAt(0).Kind())
				filter := result.(*expressions.ElementFilterExpression)
				require.Equal(t, "items", filter.StructName())
				require.Empty(t, filter.ElementExpr().Children())
				if test.name == "bare" {
					require.Equal(t, 1, result.ChildCount())
					require.Nil(t, filter.Predicate())
				} else {
					require.Equal(t, 2, result.ChildCount())
					require.Equal(t, expressions.CallKind, result.ChildAt(1).Kind())
					require.NotNil(t, filter.Predicate())
				}
				exported, err := result.ToExpr()
				require.NoError(t, err)
				require.True(t, proto.Equal(source, exported))
				require.Same(t, source.GetElementFilterExpr().ElementExpr, exported.GetElementFilterExpr().ElementExpr)
				again, err := result.ToExpr()
				require.NoError(t, err)
				require.True(t, proto.Equal(exported, again))
			}
		})
	}
}

// The reconstruction contract pins the opaque element expression and Boolean predicate.
func TestElementFilterExpressionWithChildren(t *testing.T) {
	translator := referenceTranslator(t, &schemapb.FieldSchema{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64})
	translator.functions = comparisonContext(functionutils.GreaterThan, semantics.Int64Type)
	element := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	source := &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{ElementExpr: element, StructName: "items"}}}
	result, err := translator.FromExpr(source, nil)
	require.NoError(t, err)
	filter := result.(*expressions.ElementFilterExpression)
	opaque := filter.ElementExpr()
	integer := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
	boolean := expressions.NewLiteralExpression(semantics.NewBool(semantics.BoolType, true))

	for _, children := range [][]expressions.Expression{
		nil,
		{integer},
		{opaque, integer},
	} {
		rebuilt, err := result.WithChildren(children)
		require.Nil(t, rebuilt)
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	}
	// Unchanged pointers reuse the receiver; adding a Boolean predicate rebuilds with the same name.
	same, err := result.WithChildren([]expressions.Expression{opaque})
	require.NoError(t, err)
	require.Same(t, result, same)
	rebuilt, err := result.WithChildren([]expressions.Expression{opaque, boolean})
	require.NoError(t, err)
	require.Equal(t, 2, rebuilt.ChildCount())
	require.Equal(t, "items", rebuilt.(*expressions.ElementFilterExpression).StructName())
	require.Equal(t, expressions.LiteralKind, rebuilt.ChildAt(1).Kind())
	if assertions.Enabled {
		require.Panics(t, func() { _, _ = translator.FromExpr(source, semantics.Int64Type) })
		require.Panics(t, func() { _, _ = translator.FromExpr(&planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{}}, nil) })
		require.Panics(t, func() {
			_, _ = translator.FromExpr(&planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{StructName: "items"}}}, nil)
		})
	}
}
