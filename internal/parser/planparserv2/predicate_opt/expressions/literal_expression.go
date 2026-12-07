package expressions

import (
	"unicode/utf8"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Holds an immutable typed constant backed by a native literal.
// Construction is required; the zero value is invalid.
type LiteralExpression struct {
	// Owned native representation with complete typing.
	native *nativeBinding
	// Shared immutable semantic value.
	value *semantics.Value
}

var _ Expression = (*LiteralExpression)(nil)

// Shares a constructed Value and creates an owned native literal, refusing unsupported encodings.
// NULL, structs, composites containing either, and invalid UTF-8 strings have no supported encoding here.
func NewLiteralExpression(value *semantics.Value) (*LiteralExpression, error) {
	assertions.True(value != nil, "expected a constructed Value")
	if !literalEncodable(value) {
		return nil, &ExpressionError{category: UnsupportedExpression, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: Value has no supported native literal encoding")}
	}
	carrier := &planpb.Expr{Expr: &planpb.Expr_ValueExpr{ValueExpr: &planpb.ValueExpr{Value: value.ToGenericValue()}}}
	return &LiteralExpression{native: &nativeBinding{typ: value.Type(), carrier: carrier}, value: value}, nil
}

// Checks encoding capability before calling the assertion-based native Value exporter.
func literalEncodable(value *semantics.Value) bool {
	if value.IsNull() {
		return false
	}
	switch value.Type().Kind() {
	case schemapb.DataType_Struct:
		return false
	case schemapb.DataType_VarChar:
		return utf8.ValidString(value.VarChar())
	case schemapb.DataType_Array:
		for i := 0; i < value.ElementCount(); i++ {
			if !literalEncodable(value.ElementAt(i)) {
				return false
			}
		}
	}
	return true
}

// Returns the shared immutable constant.
func (e *LiteralExpression) Value() *semantics.Value { return e.value }

// Returns the exact Value Type, including nullability and nested metadata.
func (e *LiteralExpression) Type() *semantics.Type { return e.native.typ }

// Identifies a typed constant.
func (e *LiteralExpression) Kind() ExpressionKind { return LiteralKind }

// Returns no operands, including for composite constants.
func (e *LiteralExpression) Children() []Expression { return nil }

// Returns zero because value elements are not expression operands.
func (e *LiteralExpression) ChildCount() int { return 0 }

// Rejects every index in debug builds; leaves have no valid operand index.
func (e *LiteralExpression) ChildAt(index int) Expression {
	assertions.True(false, "literal has no expression children")
	return nil
}

// Reuses the receiver for an empty operand list and refuses nonempty replacements.
func (e *LiteralExpression) WithChildren(children []Expression) (Expression, error) {
	if len(children) != 0 {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: literal accepts no expression children")}
	}
	return e, nil
}

// Compares complete typed values independently of native representation.
func (e *LiteralExpression) Equal(other Expression) bool {
	literal, ok := other.(*LiteralExpression)
	return ok && e.value.Equal(literal.value)
}

// Returns typed diagnostic content, not serialization.
func (e *LiteralExpression) String() string { return e.value.String() }

// Encodes Boolean constants as predicates and copies other native literals.
func (e *LiteralExpression) ToExpr() (*planpb.Expr, error) {
	if e.value.Type().Kind() != schemapb.DataType_Bool {
		return e.native.toExpr(), nil
	}
	result := &planpb.Expr{Expr: &planpb.Expr_AlwaysTrueExpr{AlwaysTrueExpr: &planpb.AlwaysTrueExpr{}}}
	if !e.value.Bool() {
		result = &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: result}}}
	}
	return result, nil
}

// Marks a package-owned expression variant.
func (*LiteralExpression) isExpression() {}
