package runtime

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/declarations"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// ScalarArithmeticDeclarations returns independent native arithmetic registrations over every numeric
// domain pair with integer/float promotion and null propagation, matching translation's promoted
// result Type. Modulus is integer-only; no evaluators are attached.
func ScalarArithmeticDeclarations() []declarations.FunctionDeclaration {
	operators := []struct {
		name string
		op   functionutils.OperatorType
	}{
		{"add", functionutils.Add},
		{"sub", functionutils.Subtract},
		{"mul", functionutils.Multiply},
		{"div", functionutils.Divide},
		{"mod", functionutils.Modulus},
	}
	domains := []struct {
		name    string
		typ     *declarations.TypeSignature
		integer bool
	}{
		{"i8", declarations.NewConcreteTypeSignature(semantics.Int8Type), true},
		{"i16", declarations.NewConcreteTypeSignature(semantics.Int16Type), true},
		{"i32", declarations.NewConcreteTypeSignature(semantics.Int32Type), true},
		{"i64", declarations.NewConcreteTypeSignature(semantics.Int64Type), true},
		{"f32", declarations.NewConcreteTypeSignature(semantics.Float32Type), false},
		{"f64", declarations.NewConcreteTypeSignature(semantics.Float64Type), false},
	}
	integerResult := declarations.NewConcreteTypeSignature(semantics.Int64Type)
	realResult := declarations.NewConcreteTypeSignature(semantics.Float64Type)
	result := make([]declarations.FunctionDeclaration, 0, 4*len(domains)*len(domains)+4*4)
	for _, operator := range operators {
		for _, left := range domains {
			for _, right := range domains {
				if operator.op == functionutils.Modulus && (!left.integer || !right.integer) {
					continue
				}
				typ := integerResult
				if !left.integer || !right.integer {
					typ = realResult
				}
				name := left.name + "." + operator.name + "." + right.name
				signature := declarations.NewDeclarationSignature(
					[]*declarations.TypeSignature{left.typ, right.typ}, typ,
				)
				result = append(result, declarations.NewFunctionDeclaration(
					functionutils.NewFunctionName("milvus.scalar.v1", name), signature, name,
					utils.Optional[functionutils.BuiltInFunctionName]{}, utils.Some(operator.op),
					[]functionutils.NullPolicy{functionutils.PropagateNull, functionutils.PropagateNull},
				))
			}
		}
	}
	return result
}
