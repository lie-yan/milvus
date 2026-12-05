package declarations

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Recognizes the parameter grammar shared by matching and concrete reconstruction.
func supportedParameters(signature *TypeSignature) bool {
	parameters := signature.parameters
	switch signature.base.Kind() {
	case schemapb.DataType_VarChar:
		if len(parameters) != 1 {
			return false
		}
		switch parameters[0].kind {
		case LiteralParameterKind, VariableParameterKind, UnboundedParameterKind:
			return true
		}
	case schemapb.DataType_Array:
		return len(parameters) == 1 && parameters[0].kind == TypeParameterKind
	case schemapb.DataType_Struct:
		names := make(map[string]bool)
		for _, parameter := range parameters {
			if parameter.kind != NamedTypeParameterKind || names[parameter.name] {
				return false
			}
			names[parameter.name] = true
		}
		return true
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16,
		schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float,
		schemapb.DataType_Double, schemapb.DataType_JSON, schemapb.DataType_Timestamptz:
		return len(parameters) == 0
	}
	return false
}

// Substitutes variables and reconstructs a Type using declaration-owned nullability.
// Unsupported grammars and missing substitutions return errors without publishing partial results.
func (b *SignatureBindings) Resolve(signature *TypeSignature) (*semantics.Type, error) {
	assertions.True(b != nil && b.literals != nil, "expected constructed SignatureBindings")
	assertions.True(signature != nil && signature.kind != 0, "expected a constructed TypeSignature")
	if signature.kind == ConcreteSignatureKind {
		return signature.typ, nil
	}
	if !supportedParameters(signature) {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate_opt: unsupported type signature parameters")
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
