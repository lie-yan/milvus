package scalar

import (
	"cmp"
	"math"
	"strconv"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Checks the non-null domain before normalizing outer nullability and signed zero.
func Normalize(typ *semantics.Type, element *semantics.Value) (*semantics.Value, error) {
	assertions.True(element != nil, "expected a constructed Value")
	if element.IsNull() {
		return nil, analysis.NewError(analysis.InvalidInput, "value set: NULL is not a non-null member", nil)
	}
	if !typ.EqualIgnoringOuterNullability(element.Type()) {
		return nil, analysis.NewError(analysis.IncompatibleTypes, "value set: incompatible element domain", nil)
	}
	normalized := element.WithNullability(false)
	if _, floating := typ.FloatWidth(); floating && normalized.Float() == 0 && math.Signbit(normalized.Float()) {
		normalized = semantics.NewFloat(typ, 0)
	}
	return normalized, nil
}

// Check validates a non-null scalar element against typ, mirroring Normalize's
// validation without allocating a normalized Value. Payload accessors then read
// the raw value directly.
func Check(typ *semantics.Type, element *semantics.Value) error {
	assertions.True(element != nil, "expected a constructed Value")
	if element.IsNull() {
		return analysis.NewError(analysis.InvalidInput, "value set: NULL is not a non-null member", nil)
	}
	if !typ.EqualIgnoringOuterNullability(element.Type()) {
		return analysis.NewError(analysis.IncompatibleTypes, "value set: incompatible element domain", nil)
	}
	return nil
}

// Orders compatible non-null entries with NaN last and both zeros equal; this is not SQL comparison.
func Compare(a, b *semantics.Value) int {
	switch a.Type().Kind() {
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64:
		return cmp.Compare(a.Integer(), b.Integer())
	case schemapb.DataType_VarChar:
		return cmp.Compare(a.VarChar(), b.VarChar())
	case schemapb.DataType_Float, schemapb.DataType_Double:
		return CompareFloat(a.Float(), b.Float())
	default:
		assertions.True(false, "expected an ordered scalar domain")
		return 0
	}
}

// CompareFloat orders raw float64 payloads with NaN last and both zeros equal,
// matching the float branch of Compare for typed storage.
func CompareFloat(a, b float64) int {
	if math.IsNaN(a) {
		if math.IsNaN(b) {
			return 0
		}
		return 1
	}
	if math.IsNaN(b) {
		return -1
	}
	return cmp.Compare(a, b)
}

// Formats a normalized scalar payload at its declared width, preserving arbitrary string bytes.
func Format(value *semantics.Value) string {
	switch value.Type().Kind() {
	case schemapb.DataType_Bool:
		return strconv.FormatBool(value.Bool())
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64:
		return strconv.FormatInt(value.Integer(), 10)
	case schemapb.DataType_Float, schemapb.DataType_Double:
		width, _ := value.Type().FloatWidth()
		return strconv.FormatFloat(value.Float(), 'g', -1, width)
	case schemapb.DataType_VarChar:
		return strconv.Quote(value.VarChar())
	default:
		assertions.True(false, "expected a supported set element")
		return ""
	}
}
