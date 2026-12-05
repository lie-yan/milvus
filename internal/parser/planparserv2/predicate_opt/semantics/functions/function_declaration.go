package functions

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Supplies declaration syntax and implementation semantics for catalog registration.
// Registration owns validation and copying of mutable input storage.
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

// Wraps constructed implementation metadata as a fixed declaration with independently owned policies.
func DeclarationFromMetadata(name functionutils.FunctionName, metadata *FunctionMetadata) FunctionDeclaration {
	return FunctionDeclaration{
		Name:         name,
		Signature:    DeclarationFromSignature(metadata.Signature()),
		DisplayName:  metadata.DisplayName(),
		BuiltInName:  metadata.BuiltInName(),
		Operator:     metadata.Operator(),
		NullPolicies: metadata.NullPolicies(),
	}
}
