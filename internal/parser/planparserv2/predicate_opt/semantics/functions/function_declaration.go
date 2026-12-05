package functions

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Supplies declaration syntax and implementation semantics for catalog registration.
// Construct with NewFunctionDeclaration; the zero value is invalid.
type FunctionDeclaration struct {
	// Qualified declaration identity.
	Name functionutils.FunctionName
	// Immutable argument/result syntax in one variable scope.
	Signature *declarations.DeclarationSignature
	// Diagnostic label, excluded from identity.
	DisplayName string
	// Optional built-in semantic classification.
	BuiltInName utils.Optional[functionutils.BuiltInFunctionName]
	// Optional scalar operator classification.
	Operator utils.Optional[functionutils.OperatorType]
	// NULL handling in implementation-parameter order.
	NullPolicies []functionutils.NullPolicy
}

// Copies policies and asserts declaration contracts without instantiating literal variables.
func NewFunctionDeclaration(
	name functionutils.FunctionName,
	signature *declarations.DeclarationSignature,
	displayName string,
	builtInName utils.Optional[functionutils.BuiltInFunctionName],
	operator utils.Optional[functionutils.OperatorType],
	nullPolicies []functionutils.NullPolicy,
) FunctionDeclaration {
	d := FunctionDeclaration{
		Name: name, Signature: signature, DisplayName: displayName,
		BuiltInName: builtInName, Operator: operator,
		NullPolicies: append([]functionutils.NullPolicy(nil), nullPolicies...),
	}
	if assertions.Enabled {
		assertions.True(d.Name.Namespace != "" && d.Name.Name != "", "expected a qualified function name")
		assertions.True(d.Signature != nil, "expected a declaration signature")
		assertions.True(len(d.NullPolicies) == d.Signature.ArgumentCount(), "policy count must match declaration arity")
		for i, argument := range d.Signature.Arguments() {
			assertions.True(d.NullPolicies[i] != functionutils.PassNull || argument.Nullability(), "PassNull requires a nullable parameter")
		}
		name, hasName := d.BuiltInName.Get()
		assertions.True(!hasName || name != "", "expected a nonempty built-in identity")
		if op, ok := d.Operator.Get(); ok {
			assertions.True(op.IsArithmeticOperator() || op.IsComparisonOperator(), "expected a scalar operator")
			arity := 2
			if op == functionutils.Negate {
				arity = 1
			}
			assertions.True(d.Signature.ArgumentCount() == arity, "operator arity mismatch")
		}
	}
	return d
}

// Wraps constructed implementation metadata as a fixed declaration with independently owned policies.
func DeclarationFromMetadata(name functionutils.FunctionName, metadata *FunctionMetadata) FunctionDeclaration {
	return NewFunctionDeclaration(name, DeclarationFromSignature(metadata.Signature()), metadata.DisplayName(), metadata.BuiltInName(), metadata.Operator(), metadata.NullPolicies())
}
