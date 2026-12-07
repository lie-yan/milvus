package translation

import (
	"github.com/lie-yan/predicate-optimization/expressions"
	"github.com/lie-yan/predicate-optimization/foundation"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/schema"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Checks the known NULL-test payload and existing supported field domains.
func checkNullRegion(view *schema.View, source *planpb.Expr, node *planpb.Expr_NullExpr) (limitation, error) {
	if source == nil || node == nil || node.NullExpr == nil || node.NullExpr.ColumnInfo == nil {
		return noLimitation, merr.WrapErrServiceInternalMsg("predicate translation: missing null predicate payload")
	}
	n := node.NullExpr
	if len(source.ProtoReflect().GetUnknown()) != 0 || len(n.ProtoReflect().GetUnknown()) != 0 || len(n.ColumnInfo.ProtoReflect().GetUnknown()) != 0 {
		return excludedScopeOrVersion, nil
	}
	switch n.Op {
	case planpb.NullExpr_Invalid:
		return noLimitation, merr.WrapErrServiceInternalMsg("predicate translation: invalid null operator")
	case planpb.NullExpr_IsNull, planpb.NullExpr_IsNotNull:
	default:
		return unsupportedForm, nil
	}
	field, supported, err := view.CheckColumn(n.ColumnInfo)
	if err != nil {
		return noLimitation, err
	}
	if !supported {
		return excludedScopeOrVersion, nil
	}
	switch field.GetDataType() {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
		return noLimitation, nil
	default:
		return excludedDomain, nil
	}
}

// Imports IS NOT NULL as NOT(IS_NULL), sharing the native field binding path.
func (v *importer) importNull(source *planpb.Expr, node *planpb.Expr_NullExpr) (expressions.Expression, error) {
	reason, err := checkNullRegion(v.result.owner.view, source, node)
	if err != nil {
		return nil, newFailure(UnsafeSource, StageImport, err)
	}
	if reason != noLimitation {
		return nil, unsupportedSource(reason)
	}
	operand, reason, err := v.result.owner.readFieldOperand(node.NullExpr.ColumnInfo)
	if err != nil {
		return nil, err
	}
	if reason != noLimitation {
		return nil, unsupportedSource(reason)
	}
	if err := v.ensureFields(); err != nil {
		return nil, err
	}
	field, err := importField(v.result.fields, operand)
	if err != nil {
		return nil, err
	}
	var graph expressions.Expression
	graph, err = expressions.NewSpecialFormExpression(foundation.SpecialFormIsNull, v.result.owner.primitives.BoolNonNull, []expressions.Expression{field})
	if err == nil && node.NullExpr.Op == planpb.NullExpr_IsNotNull {
		graph, err = expressions.NewLogicalExpression(foundation.Not, []expressions.Expression{graph})
	}
	if err != nil {
		return nil, newFailure(TranslationDefect, StageImport, err)
	}
	return graph, nil
}
