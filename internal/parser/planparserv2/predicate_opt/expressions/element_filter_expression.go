package expressions

import (
	"fmt"
	"strings"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Represents an immutable element_filter predicate: an opaque element-scoped test
// combined with an optional translated document-level predicate.
// Children are positionally ordered: index 0 is the opaque ElementExpr, index 1
// is the document Predicate when present. The StructArray name is plain metadata.
type ElementFilterExpression struct {
	// Opaque element-scoped predicate over struct-array sub-fields; never traversed.
	elementExpr *OpaqueExpression
	// Translated document-level predicate; nil when the native node carries none.
	predicate Expression
	// StructArray field name the element expression is evaluated against.
	structName string
	// Complete conservative Boolean result Type.
	typ *semantics.Type
}

var _ Expression = (*ElementFilterExpression)(nil)

// Constructs an element_filter with a required opaque element expression and an optional
// Boolean document predicate. The StructArray name must be non-empty.
func NewElementFilterExpression(elementExpr *OpaqueExpression, predicate Expression, structName string) *ElementFilterExpression {
	assertions.True(elementExpr != nil, "expected an opaque element-scoped expression")
	assertions.True(elementExpr.Type().Kind() == semantics.BoolType.Kind(), "element expression must be Boolean")
	assertions.True(structName != "", "expected a StructArray field name")
	assertions.True(predicate == nil || predicate.Type().Kind() == semantics.BoolType.Kind(), "document predicate must be Boolean")
	return &ElementFilterExpression{
		elementExpr: elementExpr,
		predicate:   predicate,
		structName:  structName,
		typ:         semantics.BoolTypeNullable,
	}
}

// Returns the opaque element-scoped expression.
func (e *ElementFilterExpression) ElementExpr() *OpaqueExpression { return e.elementExpr }

// Returns the translated document predicate, or nil when the native node carries none.
func (e *ElementFilterExpression) Predicate() Expression { return e.predicate }

// Returns the StructArray field name.
func (e *ElementFilterExpression) StructName() string { return e.structName }

// Returns the complete conservative Boolean result Type.
func (e *ElementFilterExpression) Type() *semantics.Type { return e.typ }

// Identifies element_filter semantics distinct from logical and opaque forms.
func (e *ElementFilterExpression) Kind() ExpressionKind { return ElementFilterKind }

// Returns ordered children: the opaque element expression and, when present, the document predicate.
func (e *ElementFilterExpression) Children() []Expression {
	if e.predicate == nil {
		return []Expression{e.elementExpr}
	}
	return []Expression{e.elementExpr, e.predicate}
}

// Returns one or two depending on whether a document predicate is present.
func (e *ElementFilterExpression) ChildCount() int {
	if e.predicate == nil {
		return 1
	}
	return 2
}

// Returns index 0 (element expression) or index 1 (document predicate, only when present).
func (e *ElementFilterExpression) ChildAt(index int) Expression {
	switch index {
	case 0:
		return e.elementExpr
	case 1:
		assertions.True(e.predicate != nil, "document predicate index requires a present predicate")
		return e.predicate
	default:
		assertions.True(false, "element_filter has at most two children")
		return nil
	}
}

// Rebuilds with the same StructArray name, requiring the element expression to remain an
// opaque Boolean occurrence and the optional document predicate to remain Boolean.
func (e *ElementFilterExpression) WithChildren(children []Expression) (Expression, error) {
	if len(children) != 1 && len(children) != 2 {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: element_filter operand count must be one or two")}
	}
	if assertions.Enabled {
		for _, child := range children {
			assertions.True(child != nil, "expected a constructed element_filter operand")
		}
	}
	elementExpr, ok := children[0].(*OpaqueExpression)
	if !ok || !elementExpr.Type().Equal(e.elementExpr.Type()) {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: element expression must remain an opaque Boolean occurrence")}
	}
	var predicate Expression
	if len(children) == 2 {
		if children[1].Type().Kind() != semantics.BoolType.Kind() {
			return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: document predicate must be Boolean")}
		}
		predicate = children[1]
	}
	if (e.predicate == nil) == (predicate == nil) && elementExpr == e.elementExpr && (predicate == nil || predicate == e.predicate) {
		return e, nil
	}
	return NewElementFilterExpression(elementExpr, predicate, e.structName), nil
}

// Compares the StructArray name, the opaque occurrence identity and the optional document predicate.
func (e *ElementFilterExpression) Equal(other Expression) bool {
	filter, ok := other.(*ElementFilterExpression)
	if !ok || e.structName != filter.structName || !e.typ.Equal(filter.typ) || !e.elementExpr.Equal(filter.elementExpr) {
		return false
	}
	if e.predicate == nil || filter.predicate == nil {
		return e.predicate == filter.predicate
	}
	return e.predicate.Equal(filter.predicate)
}

// Returns typed diagnostic text without evaluating the retained subtrees.
func (e *ElementFilterExpression) String() string {
	parts := []string{e.elementExpr.String()}
	if e.predicate != nil {
		parts = append(parts, e.predicate.String())
	}
	return fmt.Sprintf("element_filter(%s)[%s]: %s", e.structName, strings.Join(parts, ", "), e.typ)
}

// Re-encodes the native element_filter carrier, reusing the retained element expression
// and re-exporting the document predicate when present.
func (e *ElementFilterExpression) ToExpr() (*planpb.Expr, error) {
	elementExpr, err := e.elementExpr.ToExpr()
	if err != nil {
		return nil, err
	}
	var predicate *planpb.Expr
	if e.predicate != nil {
		predicate, err = e.predicate.ToExpr()
		if err != nil {
			return nil, err
		}
	}
	return &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{
		ElementExpr: elementExpr,
		StructName:  e.structName,
		Predicate:   predicate,
	}}}, nil
}

// Marks a package-owned expression variant.
func (*ElementFilterExpression) isExpression() {}
