// Package semantics defines immutable types for predicate values and expressions.
package semantics

import (
	"strconv"
	"strings"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Successful constructors and imports return complete, valid, immutable descriptors.
// Methods require these descriptors; nil and zero values are invalid, and equality is structural.
type Type struct {
	// Immutable array chain ending at a scalar or Struct leaf.
	schema *schemapb.TypeSchema
	// Ordered terminal Struct layout; nil for other leaves.
	fields []StructField
}

// An ordered, named member of a structural Type.
type StructField struct {
	// Nonempty, case-sensitive local name, unique within the struct.
	Name string
	// Complete immutable field type, including its own nullability.
	Type *Type
}

// Predefined numeric Types are nonnullable unless suffixed Nullable; Float32/Float64 map to Float/Double.
// Treat these shared descriptors and their variable bindings as read-only.
var (
	Int8Type    = mustScalarType(schemapb.DataType_Int8)
	Int16Type   = mustScalarType(schemapb.DataType_Int16)
	Int32Type   = mustScalarType(schemapb.DataType_Int32)
	Int64Type   = mustScalarType(schemapb.DataType_Int64)
	Float32Type = mustScalarType(schemapb.DataType_Float)
	Float64Type = mustScalarType(schemapb.DataType_Double)

	Int8TypeNullable    = Int8Type.WithNullability(true)
	Int16TypeNullable   = Int16Type.WithNullability(true)
	Int32TypeNullable   = Int32Type.WithNullability(true)
	Int64TypeNullable   = Int64Type.WithNullability(true)
	Float32TypeNullable = Float32Type.WithNullability(true)
	Float64TypeNullable = Float64Type.WithNullability(true)
)

// Initializes a nonnullable scalar constant from a known supported tag.
func mustScalarType(kind schemapb.DataType) *Type {
	t, err := NewScalarType(kind, false)
	assertions.True(err == nil, "predefined scalar type must be supported")
	return t
}

// Creates an owned leaf schema; callers validate the kind and supply any required layout.
func leafType(kind schemapb.DataType, nullable bool) *Type {
	return &Type{schema: &schemapb.TypeSchema{
		Kind: &schemapb.TypeSchema_LeafType{LeafType: kind}, Nullable: nullable,
	}}
}

// Reports missing schema binding context needed to construct a complete Type.
// Use errors.As to distinguish it from unsupported domains.
type UnresolvedTypeError struct {
	reason string
}

// Describes the missing binding context.
func (e *UnresolvedTypeError) Error() string { return "unresolved predicate Type: " + e.reason }

// Classifies unresolved types as merr.ErrServiceUnimplemented at Milvus boundaries.
func (e *UnresolvedTypeError) Unwrap() error { return merr.ErrServiceUnimplemented }

// Reports an internal descriptor violation; the parser boundary owns user-input classification.
func invalidType(reason string) error {
	return merr.WrapErrServiceInternalMsg("invalid predicate Type: %s", reason)
}

// Reports a domain or schema feature outside the supported Type contract.
func unsupportedType(reason string) error {
	return merr.Wrap(merr.ErrServiceUnimplemented, "predicate Type: "+reason)
}

// Constructs a supported parameterless leaf domain.
// VarChar, Array and Struct require their dedicated constructors.
func NewScalarType(kind schemapb.DataType, nullable bool) (*Type, error) {
	switch kind {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16,
		schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float,
		schemapb.DataType_Double, schemapb.DataType_JSON, schemapb.DataType_Timestamptz:
		return leafType(kind, nullable), nil
	case schemapb.DataType_None, schemapb.DataType_VarChar, schemapb.DataType_Array,
		schemapb.DataType_Struct, schemapb.DataType_ArrayOfStruct:
		return nil, invalidType("missing or non-scalar domain: " + kind.String())
	default:
		return nil, unsupportedType("domain " + kind.String())
	}
}

// Snapshots an optional byte bound; nil means unbounded and zero permits only empty non-null strings.
func NewVarCharType(maxBytes *uint64, nullable bool) (*Type, error) {
	t := leafType(schemapb.DataType_VarChar, nullable)
	if maxBytes != nil {
		t.schema.TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: strconv.FormatUint(*maxBytes, 10)}}
	}
	return t, nil
}

// Checks constructor inputs for nil or zero values; constructed children need no recursive validation.
func validType(t *Type) bool { return t != nil && t.schema != nil }

// Shares a valid immutable element Type and sets only the array's outer nullability.
func NewArrayType(element *Type, nullable bool) (*Type, error) {
	if !validType(element) {
		return nil, invalidType("missing array element")
	}
	return &Type{schema: &schemapb.TypeSchema{
		Kind: &schemapb.TypeSchema_ArrayElement{ArrayElement: element.schema}, Nullable: nullable,
	}, fields: element.fields}, nil
}

// Copies an ordered layout with unique nonempty names and valid child Types.
// Nil fields constructs an explicit empty Struct.
func NewStructType(fields []StructField, nullable bool) (*Type, error) {
	seen := make(map[string]bool, len(fields))
	for _, f := range fields {
		if f.Name == "" || seen[f.Name] || !validType(f.Type) {
			return nil, invalidType("empty/duplicate field name or invalid field Type")
		}
		seen[f.Name] = true
	}
	t := leafType(schemapb.DataType_Struct, nullable)
	t.fields = make([]StructField, len(fields))
	copy(t.fields, fields)
	return t, nil
}

// Returns Array for an array schema node, or the native leaf tag.
func (t *Type) Kind() schemapb.DataType {
	if _, ok := t.schema.Kind.(*schemapb.TypeSchema_ArrayElement); ok {
		return schemapb.DataType_Array
	}
	return t.schema.GetLeafType()
}

// Reports outer nullability only.
func (t *Type) Nullable() bool { return t.schema.Nullable }

// Returns the signed-integer width in bits, or (0, false) for other domains.
func (t *Type) IntegerWidth() (int, bool) {
	switch t.Kind() {
	case schemapb.DataType_Int8:
		return 8, true
	case schemapb.DataType_Int16:
		return 16, true
	case schemapb.DataType_Int32:
		return 32, true
	case schemapb.DataType_Int64:
		return 64, true
	default:
		return 0, false
	}
}

// Returns 32 for Float, 64 for Double, or (0, false).
func (t *Type) FloatWidth() (int, bool) {
	switch t.Kind() {
	case schemapb.DataType_Float:
		return 32, true
	case schemapb.DataType_Double:
		return 64, true
	default:
		return 0, false
	}
}

// Returns an immutable view over one array element level, or (nil, false) for non-arrays.
func (t *Type) Element() (*Type, bool) {
	if t.Kind() != schemapb.DataType_Array {
		return nil, false
	}
	return &Type{schema: t.schema.GetArrayElement(), fields: t.fields}, true
}

// Returns a copy of a Struct's layout, including a non-nil slice for an empty Struct.
// Requires a Struct receiver; debug builds assert this precondition.
func (t *Type) Fields() []StructField {
	assertions.True(t.Kind() == schemapb.DataType_Struct, "Fields requires a Struct Type")
	fields := make([]StructField, len(t.fields))
	copy(fields, t.fields)
	return fields
}

// Looks up a case-sensitive local name and returns false if absent.
// Requires a Struct receiver; debug builds assert this precondition.
func (t *Type) Field(name string) (StructField, bool) {
	assertions.True(t.Kind() == schemapb.DataType_Struct, "Field requires a Struct Type")
	for _, f := range t.fields {
		if f.Name == name {
			return f, true
		}
	}
	return StructField{}, false
}

// Returns the VarChar bound, or (0, false) if absent/inapplicable.
func (t *Type) MaxBytes() (uint64, bool) {
	if t.Kind() != schemapb.DataType_VarChar || len(t.schema.TypeParams) == 0 {
		return 0, false
	}
	n, _ := strconv.ParseUint(t.schema.TypeParams[0].Value, 10, 64)
	return n, true
}

// Changes only the root declaration, sharing immutable children.
func (t *Type) WithNullability(nullable bool) *Type {
	if t.Nullable() == nullable {
		return t
	}
	return &Type{schema: &schemapb.TypeSchema{
		Kind: t.schema.Kind, TypeParams: t.schema.TypeParams, Nullable: nullable,
	}, fields: t.fields}
}

// Compares shape, parameters, ordered field names and all nullability.
func (t *Type) Equal(other *Type) bool {
	return t.Nullable() == other.Nullable() && t.EqualIgnoringOuterNullability(other)
}

// Compares shape, parameters and ordered fields, ignoring only root nullability.
func (t *Type) EqualIgnoringOuterNullability(other *Type) bool {
	if t.Kind() != other.Kind() {
		return false
	}
	if a, ok := t.Element(); ok {
		b, _ := other.Element()
		return a.Equal(b)
	}
	a, aBounded := t.MaxBytes()
	b, bBounded := other.MaxBytes()
	if a != b || aBounded != bBounded || len(t.fields) != len(other.fields) {
		return false
	}
	for i, f := range t.fields {
		g := other.fields[i]
		if f.Name != g.Name || !f.Type.Equal(g.Type) {
			return false
		}
	}
	return true
}

// Returns an independent, lossless snapshot.
// Structs, including those under arrays, return merr.ErrServiceUnimplemented because TypeSchema cannot encode fields.
func (t *Type) ToTypeSchema() (*schemapb.TypeSchema, error) {
	if t.fields != nil {
		return nil, unsupportedType("TypeSchema cannot encode struct fields")
	}
	return proto.Clone(t.schema).(*schemapb.TypeSchema), nil
}

// Validates, normalizes and snapshots scalar/array descriptors without retaining source pointers.
// Errors distinguish missing struct context (UnresolvedTypeError), unsupported features (merr.ErrServiceUnimplemented) and malformed descriptors (merr.ErrServiceInternal).
func TypeFromTypeSchema(source *schemapb.TypeSchema) (*Type, error) {
	return importTypeSchema(source, make(map[*schemapb.TypeSchema]bool))
}

// Imports one schema chain, using visiting to reject cycles before publishing a Type.
func importTypeSchema(s *schemapb.TypeSchema, visiting map[*schemapb.TypeSchema]bool) (*Type, error) {
	if s == nil || visiting[s] {
		return nil, invalidType("missing or cyclic schema")
	}
	visiting[s] = true
	defer delete(visiting, s)
	if len(s.ProtoReflect().GetUnknown()) != 0 {
		return nil, unsupportedType("unknown schema fields")
	}
	var kind schemapb.DataType
	var arrayElement *schemapb.TypeSchema
	switch k := s.Kind.(type) {
	case *schemapb.TypeSchema_LeafType:
		if k == nil {
			return nil, invalidType("missing leaf kind")
		}
		kind = k.LeafType
	case *schemapb.TypeSchema_ArrayElement:
		if k == nil || k.ArrayElement == nil {
			return nil, invalidType("missing array element")
		}
		arrayElement = k.ArrayElement
	default:
		return nil, invalidType("missing schema kind")
	}
	seen := make(map[string]bool, len(s.TypeParams))
	var bound *uint64
	for _, p := range s.TypeParams {
		if p == nil || seen[p.Key] {
			return nil, invalidType("nil or duplicate type parameter")
		}
		seen[p.Key] = true
		if len(p.ProtoReflect().GetUnknown()) != 0 {
			return nil, unsupportedType("unknown parameter fields")
		}
		if p.Key != "max_length" {
			return nil, unsupportedType("parameter " + p.Key)
		}
		if kind != schemapb.DataType_VarChar {
			return nil, invalidType("max_length requires VarChar")
		}
		if p.Value == "" || strings.IndexFunc(p.Value, func(r rune) bool { return r < '0' || r > '9' }) >= 0 {
			return nil, invalidType("max_length must be an unsigned decimal")
		}
		n, err := strconv.ParseUint(p.Value, 10, 64)
		if err != nil {
			return nil, invalidType("max_length exceeds uint64")
		}
		bound = &n
	}
	if arrayElement != nil {
		element, err := importTypeSchema(arrayElement, visiting)
		if err != nil {
			return nil, err
		}
		return NewArrayType(element, s.Nullable)
	}
	switch kind {
	case schemapb.DataType_VarChar:
		return NewVarCharType(bound, s.Nullable)
	case schemapb.DataType_Struct, schemapb.DataType_ArrayOfStruct:
		return nil, &UnresolvedTypeError{reason: "Struct layout requires schema context"}
	default:
		return NewScalarType(kind, s.Nullable)
	}
}

// Returns diagnostic text, not serialization or a stable cache key.
func (t *Type) String() string {
	name := t.Kind().String()
	if element, ok := t.Element(); ok {
		name = "Array<" + element.String() + ">"
	} else if t.Kind() == schemapb.DataType_Struct {
		fields := make([]string, len(t.fields))
		for i, f := range t.fields {
			fields[i] = strconv.Quote(f.Name) + ": " + f.Type.String()
		}
		name = "Struct{" + strings.Join(fields, ", ") + "}"
	} else if t.Kind() == schemapb.DataType_VarChar {
		if n, ok := t.MaxBytes(); ok {
			name += "(max_bytes=" + strconv.FormatUint(n, 10) + ")"
		} else {
			name += "(unbounded)"
		}
	}
	if t.Nullable() {
		return name + "?"
	}
	return name + "!"
}
