package functions

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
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
		assertions.True(signature != nil, "expected a FunctionSignature")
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

// Distinguishes unsupported calls from inconsistent implementation semantics.
type FunctionBindingError struct {
	// Whether the actual argument Types were rejected.
	unsupported bool
	// Underlying typed diagnostic.
	cause error
}

// Reports whether this is ordinary call refusal.
func (e *FunctionBindingError) Unsupported() bool { return e.unsupported }

// Returns the underlying diagnostic.
func (e *FunctionBindingError) Error() string { return e.cause.Error() }

// Preserves the original failure for error inspection.
func (e *FunctionBindingError) Unwrap() error { return e.cause }

// Derives effective call Types using exact domains and per-argument NULL policies.
func (m *FunctionMetadata) BindFunctionSignature(arguments []*semantics.Type) (*FunctionSignature, error) {
	implementation := m.Signature()
	if len(m.nullPolicies) != implementation.ArgumentCount() {
		return nil, &FunctionBindingError{cause: merr.WrapErrServiceInternalMsg("predicate_opt: policy count differs from implementation arity")}
	}
	if len(arguments) != implementation.ArgumentCount() {
		return nil, &FunctionBindingError{unsupported: true, cause: merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: call arity does not match")}
	}
	result := implementation.ResultType()
	for i, actual := range arguments {
		assertions.True(actual != nil, "expected an actual Type")
		parameter := implementation.ArgumentTypeAt(i)
		policy := m.NullPolicyAt(i)
		if policy == functionutils.PassNull && !parameter.Nullable() {
			return nil, &FunctionBindingError{cause: merr.WrapErrServiceInternalMsg("predicate_opt: PassNull requires a nullable parameter")}
		}
		if !parameter.EqualIgnoringOuterNullability(actual) || (actual.Nullable() && policy == functionutils.NullPolicyUnspecified) {
			return nil, &FunctionBindingError{unsupported: true, cause: merr.Wrapf(merr.ErrServiceUnimplemented, "predicate_opt: call argument %d is unsupported", i)}
		}
		if actual.Nullable() && policy == functionutils.PropagateNull {
			result = result.WithNullability(true)
		}
	}
	return NewFunctionSignature(arguments, result), nil
}

// Wraps constructed implementation metadata as a fixed declaration with independently owned policies.
func DeclarationFromMetadata(name functionutils.FunctionName, metadata *FunctionMetadata) declarations.FunctionDeclaration {
	return declarations.NewFunctionDeclaration(name, DeclarationFromSignature(metadata.Signature()), metadata.DisplayName(), metadata.BuiltInName(), metadata.Operator(), metadata.NullPolicies())
}
