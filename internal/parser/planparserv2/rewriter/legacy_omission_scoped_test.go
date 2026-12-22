package rewriter_test

import (
	"fmt"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/normalization"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/translation"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestLegacyOmissionScopedParserBoundary(t *testing.T) {
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{{
		FieldID: 102, Name: "items", Fields: []*schemapb.FieldSchema{{FieldID: 101, Name: "items[value]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64}},
	}}})
	require.NoError(t, err)
	for _, scope := range []string{"MATCH_ANY", "ELEMENT_FILTER"} {
		for _, body := range []struct{ input, expected string }{
			{`$[value] == 1 OR $[value] == 3`, `$[value] IN [1,3]`},
			{`$[value] > 10 AND $[value] > 20`, `$[value] > 20`},
		} {
			for _, legacyEnabled := range []bool{false, true} {
				for _, stage := range []string{"disabled", "accepted", "refused", "failed"} {
					t.Run(fmt.Sprintf("%s/%s/legacy=%t/%s", scope, body.input, legacyEnabled, stage), func(t *testing.T) {
						configure := omissionConfig(t)
						configure(legacyEnabled, false)
						wrap := func(body string) string { return scope + "(items, " + body + ")" }
						expected, err := parser.ParseExpr(helper, wrap(body.expected), nil)
						require.NoError(t, err)
						wantSource := parseRaw(t, helper, wrap(body.input))
						prefixCalls := 0
						var prefix, snapshot *planpb.Expr
						var original func(*planpb.Expr) *planpb.Expr
						capture := mockey.Mock(normalization.Normalize).Origin(&original).To(func(source *planpb.Expr) *planpb.Expr {
							prefixCalls++
							prefix = original(source)
							snapshot = proto.CloneOf(prefix)
							return prefix
						}).Build()
						t.Cleanup(func() { capture.UnPatch() })
						if stage == "refused" || stage == "failed" {
							injected := error(merr.ErrServiceUnimplemented)
							if stage == "failed" {
								injected = assert.AnError
							}
							fault := mockey.Mock((*translation.Translator).FromExpr).Return(nil, injected).Build()
							t.Cleanup(func() { fault.UnPatch() })
						}
						observation := observeOmissionAttempt(t)
						configure(legacyEnabled, stage != "disabled")
						served, err := parser.ParseExpr(helper, wrap(body.input), nil)
						require.NoError(t, err)
						require.Equal(t, 1, prefixCalls)
						require.NotNil(t, prefix)
						require.True(t, proto.Equal(wantSource, prefix), "scoped body merged before optimization: %v", prefix)
						require.True(t, proto.Equal(snapshot, prefix))
						if stage == "disabled" {
							require.Zero(t, observation.attempts)
						} else {
							require.Equal(t, 1, observation.attempts)
							require.Same(t, prefix, observation.source)
						}
						if stage == "accepted" {
							require.NoError(t, observation.err)
							require.Equal(t, 1, observation.validations)
							require.Same(t, observation.candidate, served)
							require.NotSame(t, prefix, served)
							require.True(t, proto.Equal(expected, served), "expected %s; got %s", expected, served)
						} else {
							require.Nil(t, observation.candidate)
							require.Same(t, prefix, served)
							require.False(t, proto.Equal(expected, served), "fallback must retain unmerged source")
							require.Zero(t, observation.validations)
							if stage == "refused" {
								require.ErrorIs(t, observation.err, merr.ErrServiceUnimplemented)
							}
							if stage == "failed" {
								require.ErrorIs(t, observation.err, assert.AnError)
							}
						}
					})
				}
			}
		}
	}
}
