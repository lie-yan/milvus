package functions

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Describes immutable implementation semantics independently of execution and call-site binding.
// Instances require construction; the zero value is invalid.
type FunctionMetadata struct {
	// Shared complete implementation signature.
	signature *FunctionSignature
	// Diagnostic label, excluded from function identity.
	displayName string
	// Optional standard built-in classification.
	builtInName utils.Optional[functionutils.BuiltInFunctionName]
	// Optional arithmetic or comparison classification.
	operator utils.Optional[functionutils.OperatorType]
	// Privately owned NULL policies in implementation-parameter order.
	nullPolicies []functionutils.NullPolicy
}

// Shares the signature and copies policies; debug assertions check classification and NULL-policy consistency.
// Inputs must use constructed signatures and defined policy constants.
func NewFunctionMetadata(
	signature *FunctionSignature,
	displayName string,
	builtInName utils.Optional[functionutils.BuiltInFunctionName],
	operator utils.Optional[functionutils.OperatorType],
	nullPolicies []functionutils.NullPolicy,
) *FunctionMetadata {
	if assertions.Enabled {
		assertions.True(signature != nil && signature.resultType != nil, "expected a constructed FunctionSignature")
		name, hasName := builtInName.Get()
		assertions.True(!hasName || name != "", "expected a nonempty built-in function name")
		op, hasOperator := operator.Get()
		assertions.True(!hasOperator || op.IsArithmeticOperator() || op.IsComparisonOperator(), "expected an arithmetic or comparison operator")
		assertions.True(len(nullPolicies) == signature.ArgumentCount(), "null policy count must match signature arity")
		for i, policy := range nullPolicies {
			assertions.True(policy != functionutils.PassNull || signature.ArgumentTypeAt(i).Nullable(), "PassNull requires a nullable parameter")
		}
	}
	return &FunctionMetadata{
		signature: signature, displayName: displayName,
		builtInName: builtInName, operator: operator,
		nullPolicies: append([]functionutils.NullPolicy(nil), nullPolicies...),
	}
}

// Returns the shared immutable implementation signature.
func (m *FunctionMetadata) Signature() *FunctionSignature { return m.signature }

// Returns diagnostic text, which may be empty.
func (m *FunctionMetadata) DisplayName() string { return m.displayName }

// Returns the established built-in classification, if any.
func (m *FunctionMetadata) BuiltInName() utils.Optional[functionutils.BuiltInFunctionName] {
	return m.builtInName
}

// Returns the established scalar operator classification, if any.
func (m *FunctionMetadata) Operator() utils.Optional[functionutils.OperatorType] { return m.operator }

// Returns an independent policy slice in parameter order.
func (m *FunctionMetadata) NullPolicies() []functionutils.NullPolicy {
	return append([]functionutils.NullPolicy(nil), m.nullPolicies...)
}

// Reads one policy without allocating; the index must be in range.
func (m *FunctionMetadata) NullPolicyAt(index int) functionutils.NullPolicy {
	return m.nullPolicies[index]
}
