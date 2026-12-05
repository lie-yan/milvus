package functions

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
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
