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

	adapterruntime "github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/schema"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Injects a successful stage with no output; it does not mutate the input graph.
type missingOutputRewrite struct {
	rewriter.ExpressionTreeRewriter[struct{}]
	calls *int
}

func (r missingOutputRewrite) Rewrite(expressions.Expression, struct{}) (expressions.Expression, error) {
	*r.calls++
	return nil, nil
}

func TestPredicateOptimizationMissingStageOutputs(t *testing.T) {
	for _, stage := range []string{"runtime", "translator", "import result", "import root", "intermediate rewrite", "export"} {
		t.Run(stage, func(t *testing.T) {
			helper, original := integrationFixture(t)
			before := proto.Clone(original)
			injected, validations := 0, 0
			switch stage {
			case "runtime":
				p := mockey.Mock(adapterruntime.SharedRuntime).To(func() (*adapterruntime.Runtime, error) { injected++; return nil, nil }).Build()
				defer p.UnPatch()
			case "translator":
				p := mockey.Mock(translation.New).To(func(translation.Runtime, *schema.View, adapterruntime.PrimitiveTypes) (*translation.Translator, error) {
					injected++
					return nil, nil
				}).Build()
				defer p.UnPatch()
			case "import result", "import root":
				p := mockey.Mock((*translation.Translator).Import).To(func(*translation.Translator, context.Context, *planpb.Expr) (*translation.ImportResult, error) {
					injected++
					if stage == "import root" {
						return &translation.ImportResult{}, nil
					}
					return nil, nil
				}).Build()
				defer p.UnPatch()
			case "intermediate rewrite":
				p := mockey.Mock(rewriter.NewExpressionTreeRewriter[struct{}]).To(func(rewriter.ExpressionRewriter[struct{}]) rewriter.ExpressionTreeRewriter[struct{}] {
					return missingOutputRewrite{calls: &injected}
				}).Build()
				defer p.UnPatch()
			case "export":
				p := mockey.Mock((*translation.Translator).Export).To(func(*translation.Translator, context.Context, *translation.ImportResult, expressions.Expression) (*planpb.Expr, error) {
					injected++
					return nil, nil
				}).Build()
				defer p.UnPatch()
			}
			var got *planpb.Expr
			var err error
			completed := assert.NotPanics(t, func() { got, err = Apply(helper, original, func(*planpb.Expr) error { validations++; return nil }) })
			assert.Equal(t, 1, injected, "missing output must stop the pipeline")
			assert.Zero(t, validations, "missing candidate must be rejected before validation")
			assert.True(t, proto.Equal(before, original))
			if completed {
				assert.NoError(t, err)
				assert.Same(t, original, got)
			}
		})
	}
}

func TestPredicateOptimizationMissingOriginalPreconditions(t *testing.T) {
	helper, _ := integrationFixture(t)
	for _, original := range []*planpb.Expr{nil, {}} {
		validations := 0
		require.NotPanics(t, func() {
			got, err := Apply(helper, original, func(*planpb.Expr) error { validations++; return nil })
			require.Error(t, err)
			require.Nil(t, got)
		})
		require.Zero(t, validations)
	}
}
