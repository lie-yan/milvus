package translation

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Malformed direct API inputs, not claimed to be reachable from normal parsing.
func TestMalformedImportPayloads(t *testing.T) {
	for _, tc := range []struct {
		name   string
		source *planpb.Expr
	}{
		{"missing original", nil},
		{"missing arm", &planpb.Expr{}},
		{"typed nil unary wrapper", &planpb.Expr{Expr: (*planpb.Expr_UnaryRangeExpr)(nil)}},
		{"nil unary payload", &planpb.Expr{Expr: &planpb.Expr_UnaryRangeExpr{}}},
		{"typed nil containment wrapper", &planpb.Expr{Expr: (*planpb.Expr_JsonContainsExpr)(nil)}},
		{"nil containment payload", &planpb.Expr{Expr: &planpb.Expr_JsonContainsExpr{}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tr, _, _ := operandFixture(t)
			var result *ImportResult
			var err error
			if assert.NotPanics(t, func() { result, err = tr.Import(context.Background(), tc.source) }) {
				require.Nil(t, result)
				requireOperandFailure(t, err, UnsafeSource, StageImport)
			}
		})
	}
}
