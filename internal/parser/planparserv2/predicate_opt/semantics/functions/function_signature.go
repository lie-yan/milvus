package functions

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Describes complete argument and result Types for an implementation or call.
// Instances are immutable; the zero value is invalid.
type FunctionSignature struct {
	// Ordered descriptors in a privately owned slice.
	argumentTypes []*semantics.Type
	// Shared immutable result descriptor, including nullability.
	resultType *semantics.Type
}

// Copies the argument slice and shares valid immutable Types; nil Types assert.
// Nil and empty argument slices both describe a zero-argument function.
func NewFunctionSignature(arguments []*semantics.Type, result *semantics.Type) *FunctionSignature {
	assertions.True(result != nil, "expected a result Type")
	if assertions.Enabled {
		for _, argument := range arguments {
			assertions.True(argument != nil, "expected an argument Type")
		}
	}
	return &FunctionSignature{
		argumentTypes: append([]*semantics.Type(nil), arguments...),
		resultType:    result,
	}
}

// Returns an independent slice sharing immutable descriptors.
func (s *FunctionSignature) ArgumentTypes() []*semantics.Type {
	assertions.True(s != nil && s.resultType != nil, "expected a constructed FunctionSignature")
	return append([]*semantics.Type(nil), s.argumentTypes...)
}

// Returns the fixed argument count.
func (s *FunctionSignature) ArgumentCount() int {
	assertions.True(s != nil && s.resultType != nil, "expected a constructed FunctionSignature")
	return len(s.argumentTypes)
}

// Reads an argument descriptor without allocating; the index must be in range.
func (s *FunctionSignature) ArgumentTypeAt(index int) *semantics.Type {
	assertions.True(s != nil && s.resultType != nil, "expected a constructed FunctionSignature")
	return s.argumentTypes[index]
}

// Returns the complete immutable result descriptor.
func (s *FunctionSignature) ResultType() *semantics.Type {
	assertions.True(s != nil && s.resultType != nil, "expected a constructed FunctionSignature")
	return s.resultType
}

// Wraps a concrete signature in fixed declaration types without changing their constraints.
func DeclarationFromSignature(signature *FunctionSignature) *declarations.DeclarationSignature {
	arguments := make([]*declarations.TypeSignature, signature.ArgumentCount())
	for i := range arguments {
		arguments[i] = declarations.NewConcreteTypeSignature(signature.ArgumentTypeAt(i))
	}
	return declarations.NewDeclarationSignature(arguments, declarations.NewConcreteTypeSignature(signature.ResultType()))
}

// Distinguishes an unsupported declaration lookup from a binding contract failure.
type DeclarationBindingError struct {
	// Whether the actual arguments could not match the declaration.
	unsupported bool
	// Original typed failure, preserved for diagnostics and error inspection.
	cause error
}

// Reports whether lookup was unsupported rather than a contract failure.
func (e *DeclarationBindingError) Unsupported() bool { return e.unsupported }

// Returns the contextual failure message.
func (e *DeclarationBindingError) Error() string { return e.cause.Error() }

// Preserves the original failure and its Milvus error code.
func (e *DeclarationBindingError) Unwrap() error { return e.cause }

// Resolves argument-inferred parameters into an implementation signature; NULL-policy binding is separate.
func BindDeclarationSignature(declaration *declarations.DeclarationSignature, arguments []*semantics.Type) (*FunctionSignature, error) {
	bindings, matched := declarations.BindTypeSignatures(declaration.Arguments(), arguments)
	if !matched {
		return nil, &DeclarationBindingError{unsupported: true, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: declaration argument domains or arity do not match")}
	}
	parameters := make([]*semantics.Type, declaration.ArgumentCount())
	for i := range parameters {
		typ, err := bindings.Resolve(declaration.ArgumentAt(i))
		if err != nil {
			return nil, &DeclarationBindingError{cause: merr.Wrapf(err, "predicate_opt: declaration argument %d", i)}
		}
		parameters[i] = typ
	}
	result, err := bindings.Resolve(declaration.Result())
	if err != nil {
		return nil, &DeclarationBindingError{cause: merr.Wrap(err, "predicate_opt: declaration result")}
	}
	return NewFunctionSignature(parameters, result), nil
}
