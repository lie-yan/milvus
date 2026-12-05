package expressions

import (
	"strings"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Represents an immutable bound scalar call; construction does not require an evaluator or native encoding.
// The effective result Type is retained independently of the handle's resolved signature.
type CallExpression struct {
	// Optional frozen native carrier, populated only by an audited native interpreter.
	expr *planpb.Expr
	// Complete effective result Type.
	typ *semantics.Type
	// Function identity and evaluation services for this occurrence.
	context *context.FunctionContext
	// Resolved implementation identity, retained across rebuilding.
	handle *context.FunctionHandle
	// Privately owned ordered slice of immutable operands.
	arguments []Expression
}

var _ Expression = (*CallExpression)(nil)

// Binds a resolved handle to constructed operands and copies their slice, without creating a native carrier.
// Catalog ownership and binding failures retain their original typed causes.
func NewCallExpression(ctx *context.FunctionContext, handle *context.FunctionHandle, arguments []Expression) (*CallExpression, error) {
	assertions.True(ctx != nil && handle != nil, "expected a function context and handle")
	metadata, err := ctx.Metadata(handle)
	if err != nil {
		return nil, err
	}
	types := make([]*semantics.Type, len(arguments))
	for i, argument := range arguments {
		assertions.True(argument != nil, "expected an expression argument")
		types[i] = argument.Type()
	}
	signature, err := metadata.BindFunctionSignature(types)
	if err != nil {
		return nil, err
	}
	return &CallExpression{typ: signature.ResultType(), context: ctx, handle: handle, arguments: append([]Expression(nil), arguments...)}, nil
}

// Returns the concrete services used to bind and evaluate this occurrence.
func (e *CallExpression) Context() *context.FunctionContext { return e.context }

// Returns the resolved function identity, not an effective signature.
func (e *CallExpression) Handle() *context.FunctionHandle { return e.handle }

// Returns the complete effective result Type after argument nullability adaptation.
func (e *CallExpression) Type() *semantics.Type { return e.typ }

// Identifies an ordinary scalar function call.
func (e *CallExpression) Kind() ExpressionKind { return CallKind }

// Returns a caller-owned slice of the ordered immutable arguments.
func (e *CallExpression) Children() []Expression { return append([]Expression(nil), e.arguments...) }

// Returns the argument count without copying them.
func (e *CallExpression) ChildCount() int { return len(e.arguments) }

// Returns an existing argument; the index must be in range.
func (e *CallExpression) ChildAt(index int) Expression {
	assertions.True(index >= 0 && index < len(e.arguments), "call argument index out of bounds")
	return e.arguments[index]
}

// Rebinds the existing handle and preserves the complete result Type, reusing unchanged arguments.
// Changed native-backed calls require an audited carrier-specific reconstruction mapping.
func (e *CallExpression) WithChildren(children []Expression) (Expression, error) {
	if len(children) != len(e.arguments) {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: call argument count must remain unchanged")}
	}
	unchanged := true
	for i, child := range children {
		assertions.True(child != nil, "expected an expression argument")
		unchanged = unchanged && child == e.arguments[i]
	}
	if unchanged {
		return e, nil
	}
	replacement, err := NewCallExpression(e.context, e.handle, children)
	if err != nil {
		return nil, err
	}
	if !replacement.typ.Equal(e.typ) {
		return nil, &ExpressionError{category: IncompatibleChildren, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: replacement changes call result Type")}
	}
	if e.expr != nil {
		return nil, &ExpressionError{category: UnsupportedExpression, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: native call reconstruction is not implemented")}
	}
	return replacement, nil
}

// Compares context, handle, effective typing and ordered operands independently of native representation.
func (e *CallExpression) Equal(other Expression) bool {
	call, ok := other.(*CallExpression)
	if !ok || e.context != call.context || !e.handle.Equal(call.handle) || !e.typ.Equal(call.typ) || len(e.arguments) != len(call.arguments) {
		return false
	}
	for i, argument := range e.arguments {
		if !argument.Equal(call.arguments[i]) {
			return false
		}
	}
	return true
}

// Returns typed diagnostic content, not serialization or a function identity key.
func (e *CallExpression) String() string {
	arguments := make([]string, len(e.arguments))
	for i, argument := range e.arguments {
		arguments[i] = argument.String()
	}
	return e.handle.Namespace() + "." + e.handle.Name() + "(" + strings.Join(arguments, ", ") + "): " + e.typ.String()
}

// Copies a retained native carrier; calls without one are refused until audited lowering is available.
func (e *CallExpression) ToExpr() (*planpb.Expr, error) {
	if e.expr == nil {
		return nil, &ExpressionError{category: UnsupportedExpression, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: native call lowering is not implemented")}
	}
	return proto.Clone(e.expr).(*planpb.Expr), nil
}

// Marks a package-owned expression variant.
func (*CallExpression) isExpression() {}
