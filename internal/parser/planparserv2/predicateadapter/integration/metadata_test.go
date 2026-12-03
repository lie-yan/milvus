package integration

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func TestPredicateOptimizationUnaryMetadata(t *testing.T) {
	for _, metadata := range []string{"unknown fields", "extra values"} {
		for _, shape := range []string{"root", "and", "or", "not", "late unsupported"} {
			t.Run(metadata+"/"+shape, func(t *testing.T) {
				helper, leaf := integrationFixture(t)
				sibling := proto.Clone(leaf).(*planpb.Expr)
				sibling.GetUnaryRangeExpr().Value.Val = &planpb.GenericValue_Int64Val{Int64Val: 20}
				if metadata == "unknown fields" {
					leaf.GetUnaryRangeExpr().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
				} else {
					leaf.GetUnaryRangeExpr().ExtraValues = []*planpb.GenericValue{{Val: &planpb.GenericValue_Int64Val{Int64Val: 42}}}
				}
				binary := func(op planpb.BinaryExpr_BinaryOp, left, right *planpb.Expr) *planpb.Expr {
					return &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: op, Left: left, Right: right}}}
				}
				original := leaf
				switch shape {
				case "and":
					original = binary(planpb.BinaryExpr_LogicalAnd, sibling, leaf)
				case "or":
					original = binary(planpb.BinaryExpr_LogicalOr, sibling, leaf)
				case "not":
					original = &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: leaf}}}
				case "late unsupported":
					original = binary(planpb.BinaryExpr_LogicalAnd, leaf, &planpb.Expr{Expr: &planpb.Expr_CallExpr{CallExpr: &planpb.CallExpr{FunctionName: "unsupported"}}})
				}
				before := proto.Clone(original)
				validations := 0
				got, err := Apply(helper, original, func(*planpb.Expr) error { validations++; return nil })
				require.NoError(t, err)
				assert.True(t, proto.Equal(before, original), "borrowed input mutated")
				assert.Same(t, original, got, "unrepresented metadata requires whole-input fallback")
				assert.True(t, proto.Equal(before, got), "accepted output lost metadata")
				assert.Zero(t, validations, "unsupported metadata must not reach candidate validation")
			})
		}
	}
}
