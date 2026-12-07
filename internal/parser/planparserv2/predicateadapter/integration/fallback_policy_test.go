package integration

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/lie-yan/predicate-optimization/expressions"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/orchestration"
	adapterruntime "github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/runtime"
	adapterschema "github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/schema"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// These regressions specify the production fallback contract. The original is
// valid in every case; faults belong to the optional adapter attempt. They must
// not turn that original into a failed request or expose a private candidate.
// Tests patch process-global functions, so neither this test nor its subtests
// may run in parallel.
func TestPredicateOptimizationFallbackPolicy(t *testing.T) {
	for _, fault := range []string{
		"schema view setup",
		"translator setup",
		"unclassified import",
		"unsafe import classification",
		"unclassified export",
		"candidate with export error",
		"unknown outcome",
		"runtime cancellation cause",
		"validator cancellation cause",
		"validator deadline cause",
	} {
		t.Run(fault, func(t *testing.T) {
			helper, original := integrationFixture(t)
			before := proto.Clone(original)
			injections, validations := 0, 0
			var rejectedCandidate *planpb.Expr
			cause := merr.Wrap(merr.ErrServiceInternal, "injected optional predicate failure")

			switch fault {
			case "schema view setup":
				patch := mockey.Mock(adapterschema.NewView).To(func(*typeutil.SchemaHelper, []*schemapb.FieldSchema) (*adapterschema.View, error) {
					injections++
					return nil, cause
				}).Build()
				defer patch.UnPatch()
			case "translator setup":
				patch := mockey.Mock(translation.New).To(func(translation.Runtime, *adapterschema.View, adapterruntime.PrimitiveTypes) (*translation.Translator, error) {
					injections++
					return nil, cause
				}).Build()
				defer patch.UnPatch()
			case "unclassified import", "unsafe import classification":
				var run func(*translation.Translator, context.Context, *planpb.Expr) (*translation.ImportResult, error)
				patch := mockey.Mock((*translation.Translator).Import).Origin(&run).To(func(tr *translation.Translator, ctx context.Context, source *planpb.Expr) (*translation.ImportResult, error) {
					injections++
					require.Same(t, original, source)
					require.NoError(t, ctx.Err())
					if fault == "unsafe import classification" {
						// Obtain real private provenance without damaging the valid
						// original or adding an exported failure constructor.
						result, err := run(tr, ctx, nil)
						var failure *translation.Failure
						require.ErrorAs(t, err, &failure)
						require.Equal(t, translation.UnsafeSource, failure.Kind())
						return result, err
					}
					return nil, cause
				}).Build()
				defer patch.UnPatch()
			case "unclassified export", "candidate with export error":
				var run func(*translation.Translator, context.Context, *translation.ImportResult, expressions.Expression) (*planpb.Expr, error)
				patch := mockey.Mock((*translation.Translator).Export).Origin(&run).To(func(tr *translation.Translator, ctx context.Context, imported *translation.ImportResult, root expressions.Expression) (*planpb.Expr, error) {
					injections++
					require.NoError(t, ctx.Err())
					if fault == "candidate with export error" {
						candidate, err := run(tr, ctx, imported, root)
						require.NoError(t, err)
						require.NotNil(t, candidate)
						require.NotSame(t, original, candidate)
						require.NotNil(t, candidate.GetUnaryRangeExpr())
						candidate.GetUnaryRangeExpr().Value = &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: 999}}
						rejectedCandidate = candidate
						return candidate, cause
					}
					return nil, cause
				}).Build()
				defer patch.UnPatch()
			case "unknown outcome":
				patch := mockey.Mock(orchestration.Optimize).To(func(ctx context.Context, input orchestration.AttemptInput, _ func(*planpb.Expr) error) (orchestration.AttemptResult, error) {
					injections++
					require.NoError(t, ctx.Err())
					require.Same(t, original, input.Original)
					return orchestration.AttemptResult{}, nil
				}).Build()
				defer patch.UnPatch()
			case "runtime cancellation cause":
				patch := mockey.Mock(adapterruntime.SharedRuntime).To(func() (*adapterruntime.Runtime, error) {
					injections++
					return nil, merr.Wrap(context.Canceled, "optional runtime setup")
				}).Build()
				defer patch.UnPatch()
			}

			got, err := Apply(helper, original, func(candidate *planpb.Expr) error {
				validations++
				require.NotNil(t, candidate)
				require.NotSame(t, original, candidate)
				switch fault {
				case "validator cancellation cause":
					injections++
					return merr.Wrap(context.Canceled, "optional candidate validation")
				case "validator deadline cause":
					injections++
					return merr.Wrap(context.DeadlineExceeded, "optional candidate validation")
				default:
					t.Error("failed stage reached candidate validation")
					return nil
				}
			})
			// Nonfatal assertions keep source-ownership evidence visible even
			// when the current boundary returns an error instead of fallback.
			assert.Equal(t, 1, injections)
			assert.NoError(t, err)
			assert.Same(t, original, got, "retain the input, not nil or a private candidate")
			assert.True(t, proto.Equal(before, original), "failed attempt mutated original")
			if rejectedCandidate != nil {
				assert.NotSame(t, rejectedCandidate, got)
				assert.False(t, proto.Equal(rejectedCandidate, original))
			}
			if fault == "validator cancellation cause" || fault == "validator deadline cause" {
				assert.Equal(t, 1, validations)
			} else {
				assert.Zero(t, validations)
			}
		})
	}
}
