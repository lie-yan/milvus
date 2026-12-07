package translation

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Refuse deferred capabilities and assert trusted source/service preconditions in debug builds.
func TestFromExprFailureBoundary(t *testing.T) {
	schema := &typeutil.SchemaHelper{}
	functions := functioncontext.NewFunctionContext(functioncontext.NewFunctionCatalog(nil), nil)
	translator := NewTranslator(schema, functions)
	require.Same(t, schema, translator.schema)
	require.Same(t, functions, translator.functions)
	source := &planpb.Expr{Expr: &planpb.Expr_RandomSampleExpr{RandomSampleExpr: &planpb.RandomSampleExpr{SampleFactor: 0.5}}}
	result, err := translator.FromExpr(source, semantics.BoolType)
	require.Nil(t, result)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	if assertions.Enabled {
		for _, source := range []*planpb.Expr{nil, {}} {
			require.Panics(t, func() { _, _ = translator.FromExpr(source, nil) })
		}
		require.Panics(t, func() { NewTranslator(nil, functions) })
		require.Panics(t, func() { NewTranslator(schema, nil) })
	}
}
