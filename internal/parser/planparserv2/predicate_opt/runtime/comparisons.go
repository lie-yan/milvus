// Package runtime assembles native-compatible optimizer declarations and services.
package runtime

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// ScalarComparisonDeclarations returns independent native comparison registrations with null propagation and no evaluators.
func ScalarComparisonDeclarations() []declarations.FunctionDeclaration {
	operators := []struct {
		name string
		op   functionutils.OperatorType
	}{
		{"eq", functionutils.Equal},
		{"ne", functionutils.NotEqual},
		{"lt", functionutils.LessThan},
		{"le", functionutils.LessThanOrEqual},
		{"gt", functionutils.GreaterThan},
		{"ge", functionutils.GreaterThanOrEqual},
	}
	text := declarations.NewParameterizedTypeSignature(
		semantics.NewVarCharType(nil, false),
		[]declarations.TypeSignatureParameter{declarations.VariableParameter("max_bytes")}, false,
	)
	domains := []struct {
		name    string
		typ     *declarations.TypeSignature
		ordered bool
	}{
		{"bool", declarations.NewConcreteTypeSignature(semantics.BoolType), false},
		{"i8", declarations.NewConcreteTypeSignature(semantics.Int8Type), true},
		{"i16", declarations.NewConcreteTypeSignature(semantics.Int16Type), true},
		{"i32", declarations.NewConcreteTypeSignature(semantics.Int32Type), true},
		{"i64", declarations.NewConcreteTypeSignature(semantics.Int64Type), true},
		{"timestamptz", declarations.NewConcreteTypeSignature(semantics.TimestamptzType), true},
		{"f32", declarations.NewConcreteTypeSignature(semantics.Float32Type), true},
		{"f64", declarations.NewConcreteTypeSignature(semantics.Float64Type), true},
		{"varchar", text, true},
	}
	result := make([]declarations.FunctionDeclaration, 0, 40)
	for _, domain := range domains {
		signature := declarations.NewDeclarationSignature(
			[]*declarations.TypeSignature{domain.typ, domain.typ},
			declarations.NewConcreteTypeSignature(semantics.BoolType),
		)
		for i, operator := range operators {
			if i >= 2 && !domain.ordered {
				break
			}
			name := domain.name + "." + operator.name
			result = append(result, declarations.NewFunctionDeclaration(
				functionutils.NewFunctionName("milvus.scalar.v1", name), signature, name,
				utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(operator.op),
				[]functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull},
			))
		}
	}
	// Keep concrete literal domains; the union operand does not coerce payloads.
	numeric := declarations.NewConcreteTypeSignature(semantics.JSONNumericDomain)
	for _, literal := range []*semantics.Type{semantics.Int64Type, semantics.Float64Type} {
		for _, reversed := range []bool{false, true} {
			args := []*declarations.TypeSignature{numeric, declarations.NewConcreteTypeSignature(literal)}
			suffix := "_bound"
			if reversed {
				args[0], args[1] = args[1], args[0]
				suffix = "_source"
			}
			signature := declarations.NewDeclarationSignature(args, declarations.NewConcreteTypeSignature(semantics.BoolType))
			for _, operator := range operators {
				name := "json_numeric." + literal.Kind().String() + suffix + "." + operator.name
				result = append(result, declarations.NewFunctionDeclaration(functionutils.NewFunctionName("milvus.scalar.v1", name), signature, name,
					utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(operator.op), []functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull}))
			}
		}
	}
	return result
}
