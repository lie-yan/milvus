package scalar

import (
	"cmp"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"math"
	"strconv"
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

// Orders compatible non-null entries with NaN last and both zeros equal; this is not SQL comparison.
func Compare(a, b *semantics.Value) int {
	switch a.Type().Kind() {
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64:
		return cmp.Compare(a.Integer(), b.Integer())
	case schemapb.DataType_VarChar:
		return cmp.Compare(a.VarChar(), b.VarChar())
	case schemapb.DataType_Float, schemapb.DataType_Double:
		x, y := a.Float(), b.Float()
		if math.IsNaN(x) {
			if math.IsNaN(y) {
				return 0
			}
			return 1
		}
		if math.IsNaN(y) {
			return -1
		}
		return cmp.Compare(x, y)
	default:
		assertions.True(false, "expected an ordered scalar domain")
		return 0
	}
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
