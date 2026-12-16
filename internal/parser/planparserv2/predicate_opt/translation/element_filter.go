package translation

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Constructs an element_filter expression: an opaque element-scoped test plus an
// optional translated document-level predicate. The StructArray name is retained
// as plain metadata.
func (t *Translator) translateElementFilter(context *planpb.Expr, expectedType *semantics.Type) (expressions.Expression, error) {
	source := context.GetElementFilterExpr()
	assertions.True(source != nil, "expected an element-filter payload")
	assertions.True(source.ElementExpr != nil, "expected an element-scoped predicate payload")
	if assertions.Enabled {
		assertions.True(expectedType == nil || semantics.BoolType.EqualIgnoringOuterNullability(expectedType), "expected a Boolean element_filter result Type")
	}
	elementExpr := expressions.NewOpaqueExpression(source.ElementExpr, semantics.BoolTypeNullable, "element filter scope")
	if source.Predicate == nil {
		return expressions.NewElementFilterExpression(elementExpr, nil, source.StructName), nil
	}
	predicate, err := t.fromExpr(source.Predicate, semantics.BoolType, context)
	if err != nil {
		return nil, err
	}
	return expressions.NewElementFilterExpression(elementExpr, predicate, source.StructName), nil
}
