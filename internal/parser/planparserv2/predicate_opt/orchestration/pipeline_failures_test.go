package orchestration

import (
	"fmt"
	"math"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	fc "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Real import/export refusals must survive orchestration and cause Apply to
// retain the entire input, with no candidate reaching validation on early failure.
func TestPipelineCapabilityFailureFallback(t *testing.T) {
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "age", DataType: schemapb.DataType_Int64},
		{FieldID: 101, Name: "score", DataType: schemapb.DataType_Double},
	}})
	require.NoError(t, err)
	arithmetic := func(op planpb.ArithOpType) *planpb.Expr {
		return &planpb.Expr{Expr: &planpb.Expr_BinaryArithOpEvalRangeExpr{BinaryArithOpEvalRangeExpr: &planpb.BinaryArithOpEvalRangeExpr{
			ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64}, ArithOp: op, RightOperand: payloadInteger(0), Op: planpb.OpType_GreaterThan, Value: payloadInteger(1),
		}}}
	}
	for _, tc := range []struct {
		name, stage, detail string
		source              *planpb.Expr
	}{
		{"unsupported arm", "import", "unsupported", &planpb.Expr{}},
		{"typed scope", "import", "path or scope", &planpb.Expr{Expr: &planpb.Expr_NullExpr{NullExpr: &planpb.NullExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 100, DataType: schemapb.DataType_Int64, NestedPath: []string{"x"}}, Op: planpb.NullExpr_IsNull}}}},
		{"typed NaN", "import", "NaN", &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{UnaryRangeExpr: &planpb.UnaryRangeExpr{ColumnInfo: &planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_Double}, Op: planpb.OpType_Equal, Value: &planpb.GenericValue{Val: &planpb.GenericValue_FloatVal{FloatVal: math.Float64frombits(0x7ff8000000000042)}}}}}},
		{"division zero", "export", "division or modulus by zero", arithmetic(planpb.ArithOpType_Div)},
		{"modulus zero", "export", "division or modulus by zero", arithmetic(planpb.ArithOpType_Mod)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before, err := proto.Marshal(tc.source)
			require.NoError(t, err)
			validations := 0
			validate := func(*planpb.Expr) error { validations++; return nil }
			candidate, err := Optimize(tc.source, helper, validate)
			require.Nil(t, candidate)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
			require.Equal(t, merr.Code(merr.ErrServiceUnimplemented), merr.Code(err))
			require.ErrorContains(t, err, "predicate orchestration: "+tc.stage)
			require.ErrorContains(t, err, tc.detail)
			if tc.stage == "export" {
				var exportErr *expressions.ExpressionError
				require.ErrorAs(t, err, &exportErr)
				require.Equal(t, expressions.UnsupportedExpression, exportErr.Category())
			}
			require.Same(t, tc.source, Apply(tc.source, helper, validate))
			require.Zero(t, validations)
			after, err := proto.Marshal(tc.source)
			require.NoError(t, err)
			require.Equal(t, before, after)
		})
	}
}

// Inject at each pass boundary, not at Optimize: exercise real import, pass
// wrapping, orchestration wrapping, and the caller's whole-input fallback.
func TestPipelineRewriteAndExportFailureFallback(t *testing.T) {
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{})
	require.NoError(t, err)
	source := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	for fail := 1; fail <= 8; fail++ {
		t.Run(fmt.Sprintf("pass_%d", fail), func(t *testing.T) {
			injected := merr.WrapErrServiceInternalMsg("injected pass failure")
			var order []int
			rules := make([]rewriter.ExpressionRewriter[struct{}], 0, 8)
			for i := 1; i <= 8; i++ {
				rule := trackingRule{id: i, order: &order}
				if i == fail {
					rule.err = injected
				}
				rules = append(rules, rule)
			}
			patch := mockey.Mock(rewriteRules).Return(rules).Build()
			defer patch.UnPatch()
			validate := func(*planpb.Expr) error { t.Fatal("early failure reached validation"); return nil }
			candidate, err := Optimize(source, helper, validate)
			require.Nil(t, candidate)
			require.ErrorIs(t, err, injected)
			require.Equal(t, merr.Code(injected), merr.Code(err))
			require.ErrorContains(t, err, fmt.Sprintf("predicate orchestration: rewrite: predicate rewrite pass %d", fail))
			require.Equal(t, []int{1, 2, 3, 4, 5, 6, 7, 8}[:fail], order)
			order = nil
			require.Same(t, source, Apply(source, helper, validate))
			require.Equal(t, []int{1, 2, 3, 4, 5, 6, 7, 8}[:fail], order)
		})
	}
	t.Run("unsupported export shape", func(t *testing.T) {
		literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, 1))
		bad := expressions.NewSpecialFormExpression(expressions.In, []expressions.Expression{literal, literal})
		patch := mockey.Mock(rewrite).To(func(expressions.Expression, *fc.FunctionContext) (expressions.Expression, error) { return bad, nil }).Build()
		defer patch.UnPatch()
		validate := func(*planpb.Expr) error { t.Fatal("unexportable candidate reached validation"); return nil }
		candidate, err := Optimize(source, helper, validate)
		require.Nil(t, candidate)
		require.ErrorContains(t, err, "predicate orchestration: export")
		require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
		require.Same(t, source, Apply(source, helper, validate))
	})
}

// Both missing and ambiguous overloads carry ErrServiceUnimplemented. Only the
// missing category may become opaque; ambiguity must fail the whole attempt.
func TestPipelineMissingVersusAmbiguousOverload(t *testing.T) {
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{})
	require.NoError(t, err)
	name := fu.NewFunctionName("milvus", "audit_overload")
	parameter := declarations.NewParameterizedTypeSignature(semantics.Int64Type, nil, false)
	generic := declarations.NewFunctionDeclaration(name, declarations.NewDeclarationSignature([]*declarations.TypeSignature{parameter}, parameter), "", utils.Optional[fu.BuiltInFunctionName]{}, utils.Optional[fu.OperatorType]{}, []fu.NullPolicy{fu.PropagateNull})
	fixed := functions.DeclarationFromMetadata(name, functions.NewFunctionMetadata(functions.NewFunctionSignature([]*semantics.Type{semantics.Int64Type}, semantics.Int64Type), "", utils.Optional[fu.BuiltInFunctionName]{}, utils.Optional[fu.OperatorType]{}, []fu.NullPolicy{fu.PropagateNull}))
	source := &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: "audit_overload", FunctionParameters: []*planpb.Expr{{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: payloadInteger(7)}}}}}}}
	for _, ambiguous := range []bool{false, true} {
		t.Run(fmt.Sprintf("ambiguous_%t", ambiguous), func(t *testing.T) {
			var defs []declarations.FunctionDeclaration
			if ambiguous {
				defs = []declarations.FunctionDeclaration{generic, fixed}
			}
			ctx := fc.NewFunctionContext(fc.NewFunctionCatalog(defs), nil)
			patch := mockey.Mock(runtime.SharedFunctionContext).Return(ctx).Build()
			defer patch.UnPatch()
			validations := 0
			validate := func(*planpb.Expr) error { validations++; return nil }
			before := proto.Clone(source)
			candidate, err := Optimize(source, helper, validate)
			if ambiguous {
				require.Nil(t, candidate)
				require.ErrorContains(t, err, "predicate orchestration: import")
				require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
				var catalogErr *fc.CatalogError
				require.ErrorAs(t, err, &catalogErr)
				require.Equal(t, fc.AmbiguousLookup, catalogErr.Category())
				require.Same(t, source, Apply(source, helper, validate))
				require.Zero(t, validations)
			} else {
				require.NoError(t, err)
				require.Same(t, source, candidate)
				require.Equal(t, 1, validations)
			}
			require.True(t, proto.Equal(before, source))
		})
	}
}
