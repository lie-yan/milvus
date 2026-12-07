package translation_test

import (
	"context"
	"testing"

	"github.com/cockroachdb/errors"
	"github.com/lie-yan/predicate-optimization/expressions"
	"github.com/lie-yan/predicate-optimization/foundation"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	adapterruntime "github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func TestNativeNullScalarNullRoundTrip(t *testing.T) {
	runtime, err := adapterruntime.SharedRuntime()
	require.NoError(t, err)
	for _, typ := range []schemapb.DataType{schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar} {
		for _, nullable := range []bool{false, true} {
			for _, op := range []planpb.NullExpr_NullOp{planpb.NullExpr_IsNull, planpb.NullExpr_IsNotNull} {
				t.Run(typ.String()+"/"+op.String()+map[bool]string{false: "/required", true: "/nullable"}[nullable], func(t *testing.T) {
					translator, source, _ := opaqueFixture(t, typ, nullable)
					source.GetNullExpr().Op = op
					// Native export clears filled template metadata.
					source.IsTemplate = true
					imported := importSource(t, translator, source)
					leaf := imported.Root()
					if op == planpb.NullExpr_IsNotNull {
						logical := leaf.(*expressions.LogicalExpression)
						require.Equal(t, foundation.Not, logical.Operator())
						leaf = logical.ChildAt(0)
					}
					special := leaf.(*expressions.SpecialFormExpression)
					require.Equal(t, foundation.SpecialFormIsNull, special.Form())
					require.Equal(t, 1, special.ChildCount())
					require.Same(t, runtime.Types().BoolNonNull, leaf.Type())
					rebuilt, err := expressions.NewSpecialFormExpression(special.Form(), special.Type(), special.Children())
					require.NoError(t, err)
					var graph expressions.Expression = rebuilt
					if op == planpb.NullExpr_IsNotNull {
						graph = logicalGraph(t, foundation.Not, graph)
					}
					candidate, err := translator.Export(context.Background(), imported, graph)
					require.NoError(t, err)
					require.True(t, proto.Equal(expectedExport(source), candidate))
				})
			}
		}
	}
}

func TestNativeNullImportCoverageFailures(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*planpb.Expr) *planpb.Expr
		kind   translation.FailureKind
	}{
		{"nil root", func(*planpb.Expr) *planpb.Expr { return nil }, translation.UnsafeSource},
		{"missing arm", func(*planpb.Expr) *planpb.Expr { return &planpb.Expr{} }, translation.UnsafeSource},
		{"typed nil arm", func(e *planpb.Expr) *planpb.Expr { e.Expr = (*planpb.Expr_NullExpr)(nil); return e }, translation.UnsafeSource},
		{"missing message", func(e *planpb.Expr) *planpb.Expr { e.Expr = &planpb.Expr_NullExpr{}; return e }, translation.UnsafeSource},
		{"missing column", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().ColumnInfo = nil; return e }, translation.UnsafeSource},
		{"zero operator", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().Op = planpb.NullExpr_Invalid; return e }, translation.UnsafeSource},
		{"future operator", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().Op = 99; return e }, translation.UnsupportedExpression},
		{"missing schema field", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().ColumnInfo.FieldId = 999; return e }, translation.UnsafeSource},
		{"changed nullability", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().ColumnInfo.Nullable = false; return e }, translation.UnsafeSource},
		{"changed datatype", func(e *planpb.Expr) *planpb.Expr {
			e.GetNullExpr().ColumnInfo.DataType = schemapb.DataType_Int64
			return e
		}, translation.UnsafeSource},
		{"nested scope", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().ColumnInfo.NestedPath = []string{"x"}; return e }, translation.UnsupportedExpression},
		{"element scope", func(e *planpb.Expr) *planpb.Expr { e.GetNullExpr().ColumnInfo.IsElementLevel = true; return e }, translation.UnsupportedExpression},
		{"unknown call type", func(*planpb.Expr) *planpb.Expr {
			return &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: "unknown"}}}
		}, translation.UnsupportedExpression},
	} {
		t.Run(tc.name, func(t *testing.T) {
			translator, source, _ := opaqueFixture(t, schemapb.DataType_VarChar, true)
			imported, err := translator.Import(context.Background(), tc.change(source))
			require.Nil(t, imported)
			assertFailure(t, err, tc.kind, translation.StageImport)
			if tc.kind == translation.UnsafeSource {
				require.ErrorIs(t, err, merr.ErrServiceInternal)
			}
		})
	}
	for _, layer := range []string{"envelope", "message", "column"} {
		t.Run("unknown "+layer, func(t *testing.T) {
			translator, source, _ := opaqueFixture(t, schemapb.DataType_Bool, false)
			var message proto.Message = source
			if layer == "message" {
				message = source.GetNullExpr()
			}
			if layer == "column" {
				message = source.GetNullExpr().ColumnInfo
			}
			message.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
			imported, err := translator.Import(context.Background(), source)
			require.Nil(t, imported)
			assertFailure(t, err, translation.UnsupportedExpression, translation.StageImport)
		})
	}
	translator, source, _ := opaqueFixture(t, schemapb.DataType_JSON, true)
	imported, err := translator.Import(context.Background(), source)
	require.Nil(t, imported)
	assertFailure(t, err, translation.UnsupportedExpression, translation.StageImport)
}

func TestNativeNullGraphOwnership(t *testing.T) {
	translator, source, field := opaqueFixture(t, schemapb.DataType_VarChar, true)
	imported := importSource(t, translator, source)
	otherImport, err := translator.Import(context.Background(), source)
	require.NoError(t, err)
	root := imported.Root()
	output, err := translator.Export(context.Background(), imported, otherImport.Root())
	require.Nil(t, output)
	assertFailure(t, err, translation.TranslationDefect, translation.StageExport)
	// A valid IS_NULL expression with a non-field operand cannot be exported to NullExpr.
	nested, err := expressions.NewSpecialFormExpression(foundation.SpecialFormIsNull, root.Type(), []expressions.Expression{root})
	require.NoError(t, err)
	output, err = translator.Export(context.Background(), imported, nested)
	require.Nil(t, output)
	assertFailure(t, err, translation.UnsupportedExpression, translation.StageExport)

	before := proto.Clone(source)
	first, err := translator.Export(context.Background(), imported, root)
	require.NoError(t, err)
	second, err := translator.Export(context.Background(), imported, root)
	require.NoError(t, err)
	require.NotSame(t, source, first)
	require.NotSame(t, source.Expr, first.Expr)
	require.NotSame(t, first.GetNullExpr(), second.GetNullExpr())
	require.NotSame(t, first.GetNullExpr().ColumnInfo, second.GetNullExpr().ColumnInfo)
	first.GetNullExpr().ColumnInfo.NestedPath = []string{"changed"}
	require.True(t, proto.Equal(before, source))
	require.True(t, proto.Equal(before, second))
	// After the final use of borrowed import state, source/schema mutations cannot affect output.
	source.GetNullExpr().Op = planpb.NullExpr_IsNotNull
	field.Nullable = false
	require.True(t, proto.Equal(before, second))
}

func TestNativeNullStageIsolationAndCancellation(t *testing.T) {
	translator, source, _ := opaqueFixture(t, schemapb.DataType_Int64, false)
	imported := importSource(t, translator, source)
	candidate, err := translator.Export(context.Background(), imported, imported.Root())
	require.NoError(t, err)
	foreign, _, _ := opaqueFixture(t, schemapb.DataType_Int64, false)
	output, err := foreign.Export(context.Background(), imported, imported.Root())
	require.Nil(t, output)
	assertFailure(t, err, translation.TranslationDefect, translation.StageExport)
	for _, checks := range []int{1, 2} {
		ctx := func() context.Context { return &cancellationContext{Context: context.Background(), remaining: checks} }
		i, err := translator.Import(ctx(), source)
		require.Nil(t, i)
		require.ErrorIs(t, err, context.Canceled)
		out, err := translator.Export(ctx(), imported, imported.Root())
		require.Nil(t, out)
		require.ErrorIs(t, err, context.Canceled)
	}
	// A single NULL-test export checks context at entry, exporter, then final return.
	for _, checks := range []int{3} {
		out, err := translator.Export(&cancellationContext{Context: context.Background(), remaining: checks}, imported, imported.Root())
		require.Nil(t, out)
		require.ErrorIs(t, err, context.Canceled)
		var failure *translation.Failure
		require.False(t, errors.As(err, &failure))
	}
	require.True(t, proto.Equal(expectedExport(source), candidate))
}

func TestNativeNullMovementAndDuplication(t *testing.T) {
	translator, left, _ := opaqueFixture(t, schemapb.DataType_Int64, true)
	right := proto.Clone(left).(*planpb.Expr)
	right.GetNullExpr().Op = planpb.NullExpr_IsNotNull
	source := binarySource(planpb.BinaryExpr_LogicalOr, left, right)
	before := proto.Clone(source)
	imported := importSource(t, translator, source)
	graph := imported.Root()
	swapped := logicalGraph(t, foundation.Or, graph.ChildAt(1), graph.ChildAt(0))
	output, err := translator.Export(context.Background(), imported, swapped)
	require.NoError(t, err)
	require.True(t, proto.Equal(expectedExport(right), output.GetBinaryExpr().Left))
	require.True(t, proto.Equal(expectedExport(left), output.GetBinaryExpr().Right))
	duplicated := logicalGraph(t, foundation.Or, graph.ChildAt(1), graph.ChildAt(1))
	first, err := translator.Export(context.Background(), imported, duplicated)
	require.NoError(t, err)
	second, err := translator.Export(context.Background(), imported, duplicated)
	require.NoError(t, err)
	require.True(t, proto.Equal(expectedExport(right), first.GetBinaryExpr().Left))
	first.GetBinaryExpr().Left.GetUnaryExpr().Child.GetNullExpr().ColumnInfo.FieldId = 999
	require.True(t, proto.Equal(expectedExport(right), first.GetBinaryExpr().Right))
	require.True(t, proto.Equal(expectedExport(right), second.GetBinaryExpr().Left))
	require.True(t, proto.Equal(expectedExport(right), second.GetBinaryExpr().Right))
	require.True(t, proto.Equal(before, source))
}
