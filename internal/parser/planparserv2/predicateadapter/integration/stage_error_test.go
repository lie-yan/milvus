package integration

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/lie-yan/predicate-optimization/expressions"
	"github.com/lie-yan/predicate-optimization/rewriter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Fault injection after successful import, without modifying the borrowed source.
type errorReturningRewrite struct {
	rewriter.ExpressionTreeRewriter[struct{}]
	calls *int
	cause error
}

func (r errorReturningRewrite) Rewrite(root expressions.Expression, _ struct{}) (expressions.Expression, error) {
	*r.calls++
	return nil, r.cause
}

func TestPredicateOptimizationStageErrorPropagation(t *testing.T) {
	for _, stage := range []string{"rewrite", "export after candidate"} {
		t.Run(stage, func(t *testing.T) {
			helper, original := integrationFixture(t)
			before := proto.Clone(original)
			injections, validations := 0, 0
			cause := merr.WrapErrServiceInternalMsg("injected stage failure")
			var privateCandidate *planpb.Expr
			if stage == "rewrite" {
				patch := mockey.Mock(rewriter.NewExpressionTreeRewriter[struct{}]).To(func(rewriter.ExpressionRewriter[struct{}]) rewriter.ExpressionTreeRewriter[struct{}] {
					return errorReturningRewrite{calls: &injections, cause: cause}
				}).Build()
				defer patch.UnPatch()
			} else {
				var run func(*translation.Translator, context.Context, *translation.ImportResult, expressions.Expression) (*planpb.Expr, error)
				patch := mockey.Mock((*translation.Translator).Export).Origin(&run).To(func(tr *translation.Translator, ctx context.Context, imported *translation.ImportResult, root expressions.Expression) (*planpb.Expr, error) {
					candidate, err := run(tr, ctx, imported, root)
					require.NoError(t, err)
					require.NotNil(t, candidate.GetUnaryRangeExpr())
					require.NotSame(t, original, candidate)
					privateCandidate = candidate
					candidate.GetUnaryRangeExpr().Value.Val = &planpb.GenericValue_Int64Val{Int64Val: 999}
					injections++
					return candidate, cause
				}).Build()
				defer patch.UnPatch()
			}
			// Observe the real orchestration boundary before Apply consumes the failure.
			attempts := 0
			var optimize func(context.Context, orchestration.AttemptInput, func(*planpb.Expr) error) (orchestration.AttemptResult, error)
			observe := mockey.Mock(orchestration.Optimize).Origin(&optimize).To(func(ctx context.Context, input orchestration.AttemptInput, validate func(*planpb.Expr) error) (orchestration.AttemptResult, error) {
				attempts++
				result, err := optimize(ctx, input, validate)
				require.Nil(t, result.Candidate())
				require.ErrorIs(t, result.Report().Cause, cause)
				if stage == "rewrite" {
					require.NoError(t, err)
					require.Equal(t, orchestration.StageRewrite, result.Report().Stage)
					require.Equal(t, orchestration.OutcomeRetainedAfterFailure, result.Outcome())
				} else {
					require.ErrorIs(t, err, cause)
					require.Equal(t, orchestration.StageExport, result.Report().Stage)
					require.True(t, orchestration.IsAdapterAbort(err))
				}
				return result, err
			}).Build()
			defer observe.UnPatch()
			got, err := Apply(helper, original, func(*planpb.Expr) error { validations++; return nil })
			require.Equal(t, 1, attempts)
			assert.Equal(t, 1, injections)
			assert.Zero(t, validations)
			assert.True(t, proto.Equal(before, original), "fallback requires an unchanged original")
			if stage == "export after candidate" {
				require.NotNil(t, privateCandidate)
				assert.False(t, proto.Equal(before, privateCandidate))
				assert.NotSame(t, privateCandidate, got)
			}
			assert.NoError(t, err)
			assert.Same(t, original, got)
		})
	}
}
