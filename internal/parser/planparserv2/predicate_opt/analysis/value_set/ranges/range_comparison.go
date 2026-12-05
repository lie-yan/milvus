package ranges

import (
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/internal/scalar"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Orders compatible lower cuts with unbounded first and inclusive before exclusive at equal values.
func CompareLowerEndpoints(left, right RangeEndpoint) (int, error) {
	return compareEndpoints(left, right, true)
}

// Orders compatible upper cuts with unbounded last and exclusive before inclusive at equal values.
func CompareUpperEndpoints(left, right RangeEndpoint) (int, error) {
	return compareEndpoints(left, right, false)
}

func compareEndpoints(left, right RangeEndpoint, lower bool) (int, error) {
	a, hasA := left.Value().Get()
	b, hasB := right.Value().Get()
	if !hasA && !hasB {
		return 0, nil
	}
	if !hasA {
		if lower {
			return -1, nil
		}
		return 1, nil
	}
	if !hasB {
		if lower {
			return 1, nil
		}
		return -1, nil
	}
	order, err := compareRangeValues(a, b)
	if err != nil || order != 0 {
		return order, err
	}
	if left.inclusive == right.inclusive {
		return 0, nil
	}
	if left.inclusive == lower {
		return -1, nil
	}
	return 1, nil
}

// Checks bounded ordered domains before using storage comparison, which otherwise admits NaN.
func compareRangeValues(left, right *semantics.Value) (int, error) {
	if !left.Type().Equal(right.Type()) {
		return 0, analysis.NewError(analysis.IncompatibleTypes, "range: incompatible endpoint domains", nil)
	}
	switch left.Type().Kind() {
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_VarChar:
	case schemapb.DataType_Float, schemapb.DataType_Double:
		if math.IsNaN(left.Float()) || math.IsNaN(right.Float()) {
			return 0, analysis.NewError(analysis.InvalidInput, "range: NaN is not ordered", nil)
		}
	default:
		return 0, analysis.NewError(analysis.Unsupported, "range: unsupported endpoint comparison", nil)
	}
	return scalar.Compare(left, right), nil
}
