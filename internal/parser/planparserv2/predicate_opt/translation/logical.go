package translation

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Interprets native Boolean negation without folding its child.
func (t *Translator) translateUnary(source *planpb.UnaryExpr, expectedType *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil, "expected a unary payload")
	if assertions.Enabled {
		assertions.True(len(source.ProtoReflect().GetUnknown()) == 0, "expected known unary metadata")
	}
	if source.Op != planpb.UnaryExpr_Not {
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported unary operator %s", source.Op)
	}
	return t.translateLogical(expressions.Not, []*planpb.Expr{source.Child}, expectedType)
}

// Maps binary Boolean operations while retaining their original grouping and operand order.
func (t *Translator) translateBinary(source *planpb.BinaryExpr, expectedType *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil, "expected a binary payload")
	if assertions.Enabled {
		assertions.True(len(source.ProtoReflect().GetUnknown()) == 0, "expected known binary metadata")
	}
	var operator expressions.LogicalOperator
	switch source.Op {
	case planpb.BinaryExpr_LogicalAnd:
		operator = expressions.And
	case planpb.BinaryExpr_LogicalOr:
		operator = expressions.Or
	default:
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported binary operator %s", source.Op)
	}
	return t.translateLogical(operator, []*planpb.Expr{source.Left, source.Right}, expectedType)
}

// Translates children in order and relies on logical construction for Boolean operand validity.
func (t *Translator) translateLogical(operator expressions.LogicalOperator, sources []*planpb.Expr, expectedType *semantics.Type) (expressions.Expression, error) {
	children := make([]expressions.Expression, len(sources))
	for i, source := range sources {
		child, err := t.FromExpr(source, nil)
		if err != nil {
			return nil, err
		}
		children[i] = child
	}
	if assertions.Enabled && expectedType != nil {
		nullable := false
		for _, child := range children {
			nullable = nullable || child.Type().Nullable()
		}
		assertions.True(expectedType.Equal(semantics.BoolType.WithNullability(nullable)), "expected logical result Type consistent with operands")
	}
	logical, err := expressions.NewLogicalExpression(operator, children)
	if err != nil {
		return nil, err
	}
	return logical, nil
}
