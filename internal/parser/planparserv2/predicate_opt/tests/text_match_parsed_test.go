package tests

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Verifies the parsed TextMatch leaf survives the full schedule and round-trips bit-exact.
func TestParsedTextMatchRoundTrip(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	for _, setting := range []*paramtable.ParamItem{&params.ProxyCfg.EnablePredicateOptimization, &params.CommonCfg.EnabledOptimizeExpr} {
		old := setting.SwapTempValue("false")
		t.Cleanup(func() { setting.SwapTempValue(old) })
	}
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{
			FieldID: 100, Name: "doc", DataType: schemapb.DataType_VarChar, Nullable: true,
			TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: "32"}, {Key: "enable_match", Value: "True"}},
		},
	}})
	require.NoError(t, err)
	for _, query := range []string{
		`text_match(doc, "A C")`,
		`text_match(doc, "A C", minimum_should_match=1)`,
	} {
		t.Run(query, func(t *testing.T) {
			source, err := planparserv2.ParseExpr(helper, query, nil)
			require.NoError(t, err)
			before := proto.Clone(source)
			expression, err := translation.NewTranslator(helper, runtime.SharedFunctionContext()).FromExpr(source, nil)
			require.NoError(t, err)
			node := expression.(*expressions.TextMatchExpression)
			require.Equal(t, planpb.OpType_TextMatch, node.Op())
			require.Equal(t, "A C", node.Literal())
			require.Equal(t, int64(100), node.Reference().FieldID())
			candidate, err := orchestration.Optimize(source, helper, func(*planpb.Expr) error { return nil })
			require.NoError(t, err)
			require.NotNil(t, candidate)
			require.True(t, proto.Equal(source, candidate))
			require.True(t, proto.Equal(before, source))
		})
	}
}

// Phrase and fuzzy predicates remain opaque and round-trip through the schedule unchanged.
func TestParsedTextMatchOpaqueOperators(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	for _, setting := range []*paramtable.ParamItem{&params.ProxyCfg.EnablePredicateOptimization, &params.CommonCfg.EnabledOptimizeExpr} {
		old := setting.SwapTempValue("false")
		t.Cleanup(func() { setting.SwapTempValue(old) })
	}
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{
			FieldID: 100, Name: "doc", DataType: schemapb.DataType_VarChar, Nullable: true,
			TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: "32"}, {Key: "enable_match", Value: "True"}},
		},
	}})
	require.NoError(t, err)
	for _, query := range []string{
		`phrase_match(doc, "A C")`,
		`text_match_fuzzy(doc, "A C", max_edit_distance=1)`,
	} {
		t.Run(query, func(t *testing.T) {
			source, err := planparserv2.ParseExpr(helper, query, nil)
			require.NoError(t, err)
			before := proto.Clone(source)
			expression, err := translation.NewTranslator(helper, runtime.SharedFunctionContext()).FromExpr(source, nil)
			require.NoError(t, err)
			require.Equal(t, expressions.OpaqueKind, expression.Kind())
			candidate, err := orchestration.Optimize(source, helper, func(*planpb.Expr) error { return nil })
			require.NoError(t, err)
			require.NotNil(t, candidate)
			require.True(t, proto.Equal(source, candidate))
			require.True(t, proto.Equal(before, source))
		})
	}
}
