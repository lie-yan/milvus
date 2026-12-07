package expressions

import (
	"fmt"
	"slices"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Holds an already-resolved column or supported path with complete typing.
// Construction is required; the zero value is invalid.
type ReferenceExpression struct {
	// Owned frozen column representation and complete result Type.
	native *nativeBinding
	// Diagnostic label, excluded from structural identity.
	displayName string
}

var _ Expression = (*ReferenceExpression)(nil)

// Copies a trusted resolved column descriptor and shares its immutable Type.
// Callers establish path/missing semantics and consistent Types for each field/path within an optimization context; this does not resolve schemas.
func NewReferenceExpression(column *planpb.ColumnInfo, typ *semantics.Type, displayName string) *ReferenceExpression {
	assertions.True(column != nil && typ != nil, "expected a resolved column and constructed Type")
	if assertions.Enabled && len(column.NestedPath) == 0 && !column.IsElementLevel {
		assertions.True(column.DataType == typ.Kind() && column.Nullable == typ.Nullable(), "column and result Type must agree")
		if element, ok := typ.Element(); ok {
			assertions.True(column.ElementType == element.Kind(), "column element Type must agree")
		}
	}
	carrier := &planpb.Expr{Expr: &planpb.Expr_ColumnExpr{ColumnExpr: &planpb.ColumnExpr{Info: proto.Clone(column).(*planpb.ColumnInfo)}}}
	return &ReferenceExpression{native: &nativeBinding{typ: typ, carrier: carrier}, displayName: displayName}
}

// Returns the native field identifier, interpreted with its path in the current optimization context.
func (e *ReferenceExpression) FieldID() int64 { return e.native.carrier.GetColumnExpr().Info.FieldId }

// Returns an independent copy of the native path components.
func (e *ReferenceExpression) NestedPath() []string {
	return append([]string(nil), e.native.carrier.GetColumnExpr().Info.NestedPath...)
}

// Returns an owned descriptor, including native flags and unknown fields.
func (e *ReferenceExpression) ColumnInfo() *planpb.ColumnInfo {
	return proto.Clone(e.native.carrier.GetColumnExpr().Info).(*planpb.ColumnInfo)
}

// Returns the diagnostic label, which may be empty.
func (e *ReferenceExpression) DisplayName() string { return e.displayName }

// Returns the complete bound result Type rather than inferring it from native storage.
func (e *ReferenceExpression) Type() *semantics.Type { return e.native.typ }

// Identifies a resolved value source.
func (e *ReferenceExpression) Kind() ExpressionKind { return ReferenceKind }

// Returns no operands; path components are not expressions.
func (e *ReferenceExpression) Children() []Expression { return nil }

// Returns zero because a reference is a leaf.
func (e *ReferenceExpression) ChildCount() int { return 0 }

// Rejects every index in debug builds; leaves have no valid operand index.
func (e *ReferenceExpression) ChildAt(index int) Expression {
	assertions.True(false, "reference has no expression children")
	return nil
}

// Reuses the receiver for an empty operand list and refuses nonempty replacements.
func (e *ReferenceExpression) WithChildren(children []Expression) (Expression, error) {
	if len(children) != 0 {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: reference accepts no expression children")}
	}
	return e, nil
}

// Compares complete Type, field, path and element-level identity; other native metadata and labels are ignored.
func (e *ReferenceExpression) Equal(other Expression) bool {
	reference, ok := other.(*ReferenceExpression)
	if !ok || !e.Type().Equal(reference.Type()) {
		return false
	}
	left, right := e.native.carrier.GetColumnExpr().Info, reference.native.carrier.GetColumnExpr().Info
	return left.FieldId == right.FieldId && left.IsElementLevel == right.IsElementLevel && slices.Equal(left.NestedPath, right.NestedPath)
}

// Returns diagnostic text, not serialization or an identity key.
func (e *ReferenceExpression) String() string {
	return fmt.Sprintf("reference(field=%d, path=%q, type=%s, name=%q)", e.FieldID(), e.NestedPath(), e.Type(), e.displayName)
}

// Returns an independently owned native column expression.
func (e *ReferenceExpression) ToExpr() (*planpb.Expr, error) { return e.native.toExpr(), nil }

// Marks a package-owned expression variant.
func (*ReferenceExpression) isExpression() {}
