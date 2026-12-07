package declarations

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Holds immutable literal substitutions for one successful argument match.
type SignatureBindings struct {
	// Private bounds scoped to the matched declaration.
	literals map[string]literalBinding
}

// Distinguishes every finite bound from explicit unboundedness.
type literalBinding struct {
	// Finite bound, zero when unbounded.
	number uint64
	// Whether the actual VarChar has no byte limit.
	unbounded bool
}

// Matches exact argument domains except their outer nullability; partial bindings never escape.
func BindTypeSignatures(signatures []*TypeSignature, actual []*semantics.Type) (*SignatureBindings, bool) {
	if len(signatures) != len(actual) {
		return nil, false
	}
	bindings := &SignatureBindings{}
	for i, signature := range signatures {
		if !bindings.bindSignature(signature, actual[i], true) {
			return nil, false
		}
	}
	return bindings, true
}

// Records literal substitutions while matching a signature; failure may leave partial bindings.
// Nested domains require exact nullability.
func (b *SignatureBindings) bindSignature(signature *TypeSignature, actual *semantics.Type, outer bool) bool {
	if !outer && signature.Nullability() != actual.Nullable() {
		return false
	}
	if signature.kind == ConcreteSignatureKind {
		return signature.typ.EqualIgnoringOuterNullability(actual)
	}
	if signature.base.Kind() != actual.Kind() {
		return false
	}
	switch actual.Kind() {
	case schemapb.DataType_VarChar:
		number, bounded := actual.MaxBytes()
		value := literalBinding{number: number, unbounded: !bounded}
		parameter := signature.parameters[0]
		switch parameter.kind {
		case LiteralParameterKind:
			return bounded && parameter.number == number
		case UnboundedParameterKind:
			return !bounded
		case VariableParameterKind:
			if previous, exists := b.literals[parameter.variable]; exists {
				return previous == value
			}
			if b.literals == nil {
				b.literals = make(map[string]literalBinding)
			}
			b.literals[parameter.variable] = value
			return true
		}
	case schemapb.DataType_Array:
		element, _ := actual.Element()
		return b.bindSignature(signature.parameters[0].typ, element, false)
	case schemapb.DataType_Struct:
		fields := actual.Fields()
		if len(fields) != len(signature.parameters) {
			return false
		}
		for i, parameter := range signature.parameters {
			if parameter.name != fields[i].Name || !b.bindSignature(parameter.typ, fields[i].Type, false) {
				return false
			}
		}
	}
	return true
}

// Substitutes variables and reconstructs a Type using declaration-owned nullability.
// Missing substitutions return errors without publishing partial results.
func (b *SignatureBindings) Resolve(signature *TypeSignature) (*semantics.Type, error) {
	if signature.kind == ConcreteSignatureKind {
		return signature.typ, nil
	}
	switch signature.base.Kind() {
	case schemapb.DataType_VarChar:
		parameter := signature.parameters[0]
		value := literalBinding{number: parameter.number, unbounded: parameter.kind == UnboundedParameterKind}
		if parameter.kind == VariableParameterKind {
			var exists bool
			value, exists = b.literals[parameter.variable]
			if !exists {
				return nil, merr.WrapErrServiceInternalMsg("predicate_opt: unbound literal parameter %q", parameter.variable)
			}
		}
		if value.unbounded {
			return semantics.NewVarCharType(nil, signature.nullable), nil
		}
		return semantics.NewVarCharType(&value.number, signature.nullable), nil
	case schemapb.DataType_Array:
		element, err := b.Resolve(signature.parameters[0].typ)
		if err != nil {
			return nil, merr.Wrap(err, "predicate_opt: array element")
		}
		return semantics.NewArrayType(element, signature.nullable), nil
	case schemapb.DataType_Struct:
		fields := make([]semantics.StructField, len(signature.parameters))
		for i, parameter := range signature.parameters {
			typ, err := b.Resolve(parameter.typ)
			if err != nil {
				return nil, merr.Wrapf(err, "predicate_opt: struct field %q", parameter.name)
			}
			fields[i] = semantics.StructField{Name: parameter.name, Type: typ}
		}
		return semantics.NewStructType(fields, signature.nullable), nil
	default:
		return signature.base.WithNullability(signature.nullable), nil
	}
}
