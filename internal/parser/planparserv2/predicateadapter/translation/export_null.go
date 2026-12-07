package translation

import (
	"github.com/lie-yan/predicate-optimization/expressions"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Milvus NullExpr accepts a field target; arbitrary framework operands stay unsupported.
func (v *exporter) exportNull(graph *expressions.SpecialFormExpression) (*planpb.Expr, error) {
	target := graph.ChildAt(0)
	if _, ok := target.(*expressions.ReferenceExpression); !ok {
		return nil, unsupportedExport("null predicate requires a field target")
	}
	column, err := exportField(v.imported.fields, target)
	if err != nil {
		return nil, err
	}
	result := &planpb.Expr{Expr: &planpb.Expr_NullExpr{NullExpr: &planpb.NullExpr{ColumnInfo: column, Op: planpb.NullExpr_IsNull}}}
	reason, err := checkNullRegion(v.imported.owner.view, result, result.Expr.(*planpb.Expr_NullExpr))
	if err != nil {
		return nil, newFailure(TranslationDefect, StageExport, err)
	}
	if reason != noLimitation {
		return nil, unsupportedExport("null predicate field domain")
	}
	return result, nil
}
