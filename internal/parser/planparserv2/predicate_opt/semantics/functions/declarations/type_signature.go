// Package declarations defines immutable type syntax for function declarations.
package declarations

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Identifies a fixed domain or a parameterized constructor; zero is invalid.
type SignatureKind uint8

const (
	ConcreteSignatureKind SignatureKind = iota + 1
	ParameterizedSignatureKind
)

// Describes an immutable fixed domain or a type constructor with ordered parameters.
// Instances require construction; the zero value is invalid.
type TypeSignature struct {
	// Selects the active representation.
	kind SignatureKind
	// Shared descriptor for a fixed domain.
	typ *semantics.Type
	// Shared immutable base Type for the parameterized representation.
	base *semantics.Type
	// Ordered parameters in privately owned storage.
	parameters []TypeSignatureParameter
	// Declared outer nullability of a parameterized domain.
	nullable bool
}

// Shares a valid immutable Type without changing its constraints.
func NewConcreteTypeSignature(typ *semantics.Type) *TypeSignature {
	return &TypeSignature{kind: ConcreteSignatureKind, typ: typ}
}

// Stores declaration syntax without type-specific validation or normalization.
// The base and parameters must be constructed; resolution determines whether their combination is supported.
func NewParameterizedTypeSignature(base *semantics.Type, parameters []TypeSignatureParameter, nullable bool) *TypeSignature {
	return &TypeSignature{
		kind: ParameterizedSignatureKind, base: base,
		parameters: append([]TypeSignatureParameter(nil), parameters...), nullable: nullable,
	}
}

// Returns the active signature representation.
func (s *TypeSignature) Kind() SignatureKind {
	return s.kind
}

// Returns the shared fixed domain; requires a concrete signature.
func (s *TypeSignature) Type() *semantics.Type {
	assertions.True(s.kind == ConcreteSignatureKind, "expected a concrete type signature")
	return s.typ
}

// Returns the shared base Type; requires a parameterized signature.
func (s *TypeSignature) Base() *semantics.Type {
	assertions.True(s.kind == ParameterizedSignatureKind, "expected a parameterized type signature")
	return s.base
}

// Returns an independent parameter slice; requires a parameterized signature.
func (s *TypeSignature) Parameters() []TypeSignatureParameter {
	assertions.True(s.kind == ParameterizedSignatureKind, "expected a parameterized type signature")
	return append([]TypeSignatureParameter(nil), s.parameters...)
}

// Returns declared outer nullability for either representation.
func (s *TypeSignature) Nullability() bool {
	if s.Kind() == ConcreteSignatureKind {
		return s.typ.Nullable()
	}
	return s.nullable
}

// Visits variables through nested and named signatures, trusting constructed parameter invariants.
func (signature *TypeSignature) visitVariables(visit func(string)) {
	for _, parameter := range signature.parameters {
		switch parameter.kind {
		case VariableParameterKind:
			visit(parameter.variable)
		case TypeParameterKind, NamedTypeParameterKind:
			parameter.typ.visitVariables(visit)
		}
	}
}
