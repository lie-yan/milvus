package normalization

import "github.com/milvus-io/milvus/pkg/v3/proto/planpb"

func newTermExpr(col *planpb.ColumnInfo, values []*planpb.GenericValue) *planpb.Expr {
	return &planpb.Expr{
		Expr: &planpb.Expr_TermExpr{
			TermExpr: &planpb.TermExpr{
				ColumnInfo: col,
				Values:     values,
			},
		},
	}
}

func newUnaryRangeExpr(col *planpb.ColumnInfo, op planpb.OpType, val *planpb.GenericValue) *planpb.Expr {
	return &planpb.Expr{
		Expr: &planpb.Expr_UnaryRangeExpr{
			UnaryRangeExpr: &planpb.UnaryRangeExpr{
				ColumnInfo: col,
				Op:         op,
				Value:      val,
			},
		},
	}
}

// Generated membership branches are only terms or equalities, never Boolean constants.
// Pairwise balancing preserves the previous lowering shape and operand order.
func joinMembership(parts []*planpb.Expr) *planpb.Expr {
	if len(parts) == 0 {
		return nil
	}
	for len(parts) > 1 {
		next := make([]*planpb.Expr, 0, (len(parts)+1)/2)
		for i := 0; i < len(parts); i += 2 {
			if i+1 == len(parts) {
				next = append(next, parts[i])
				continue
			}
			next = append(next, &planpb.Expr{Expr: &planpb.Expr_BinaryExpr{BinaryExpr: &planpb.BinaryExpr{Op: planpb.BinaryExpr_LogicalOr, Left: parts[i], Right: parts[i+1]}}, IsTemplate: parts[i].GetIsTemplate() || parts[i+1].GetIsTemplate()})
		}
		parts = next
	}
	return parts[0]
}
