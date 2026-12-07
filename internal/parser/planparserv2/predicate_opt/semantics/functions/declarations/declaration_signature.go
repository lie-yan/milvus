package declarations

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Describes immutable argument and result signatures in one literal-variable scope.
// Instances require construction; the zero value is invalid.
type DeclarationSignature struct {
	// Ordered signatures in privately owned storage.
	arguments []*TypeSignature
	// Shared result signature whose variables occur in the arguments.
	result *TypeSignature
}

// Copies arguments and asserts that every result variable can be inferred from them.
func NewDeclarationSignature(arguments []*TypeSignature, result *TypeSignature) *DeclarationSignature {
	assertions.True(result != nil, "expected a result type signature")
	if assertions.Enabled {
		parameters := make(map[string]bool)
		for _, argument := range arguments {
			assertions.True(argument != nil, "expected an argument type signature")
			argument.visitVariables(func(name string) { parameters[name] = true })
		}
		result.visitVariables(func(name string) {
			assertions.True(parameters[name], "result variable must occur in declaration arguments")
		})
	}
	return &DeclarationSignature{arguments: append([]*TypeSignature(nil), arguments...), result: result}
}

// Matches arguments against privately owned signatures without copying their slice.
func (s *DeclarationSignature) BindArguments(actual []*semantics.Type) (*SignatureBindings, bool) {
	return BindTypeSignatures(s.arguments, actual)
}

// Returns an independent slice sharing immutable signatures.
func (s *DeclarationSignature) Arguments() []*TypeSignature {
	return append([]*TypeSignature(nil), s.arguments...)
}

// Returns the fixed argument count.
func (s *DeclarationSignature) ArgumentCount() int {
	return len(s.arguments)
}

// Reads an argument signature without allocating; the index must be in range.
func (s *DeclarationSignature) ArgumentAt(index int) *TypeSignature {
	return s.arguments[index]
}

// Returns the shared result signature.
func (s *DeclarationSignature) Result() *TypeSignature {
	return s.result
}

// Compares signatures modulo one bijective variable renaming across arguments and result.
func (s *DeclarationSignature) Equal(other *DeclarationSignature) bool {
	if len(s.arguments) != len(other.arguments) {
		return false
	}
	forward := make(map[string]string)
	for i, argument := range s.arguments {
		if !equalSignature(argument, other.arguments[i], forward) {
			return false
		}
	}
	return equalSignature(s.result, other.result, forward)
}

// Compares syntax recursively; base kinds identify constructors while parameters supply their constraints.
func equalSignature(left, right *TypeSignature, forward map[string]string) bool {
	if left.kind != right.kind {
		return false
	}
	if left.kind == ConcreteSignatureKind {
		return left.typ.Equal(right.typ)
	}
	if left.base.Kind() != right.base.Kind() || left.nullable != right.nullable || len(left.parameters) != len(right.parameters) {
		return false
	}
	for i, p := range left.parameters {
		q := right.parameters[i]
		if p.kind != q.kind {
			return false
		}
		switch p.kind {
		case LiteralParameterKind:
			if p.number != q.number {
				return false
			}
		case VariableParameterKind:
			if name, exists := forward[p.variable]; exists {
				if name != q.variable {
					return false
				}
				continue
			}
			for _, name := range forward {
				if name == q.variable {
					return false
				}
			}
			forward[p.variable] = q.variable
		case NamedTypeParameterKind, TypeParameterKind:
			if p.name != q.name || !equalSignature(p.typ, q.typ, forward) {
				return false
			}
		}
	}
	return true
}
