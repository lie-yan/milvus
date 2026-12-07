package equatable_value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/internal/scalar"
	"slices"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Stores immutable unique entries, sorted for ordered domains and first-occurrence ordered for Boolean.
type valueArray struct {
	// Immutable normalized entries.
	values []*semantics.Value
	// Whether binary search and ordered merges apply.
	ordered bool
}

func newValueArray(typ *semantics.Type, input []*semantics.Value) (valueArray, error) {
	result := valueArray{ordered: typ.Kind() != schemapb.DataType_Bool}
	if result.ordered {
		result.values = make([]*semantics.Value, 0, len(input))
	} else {
		result.values = make([]*semantics.Value, 0, 2)
	}
	for i, v := range input {
		normalized, err := scalar.Normalize(typ, v)
		if err != nil {
			return valueArray{}, merr.Wrapf(err, "value set: element %d", i)
		}
		if result.ordered || !result.contains(normalized) {
			result.values = append(result.values, normalized)
		}
	}
	if result.ordered {
		slices.SortFunc(result.values, scalar.Compare)
		result.values = slices.CompactFunc(result.values, func(a, b *semantics.Value) bool { return scalar.Compare(a, b) == 0 })
		if len(result.values) < len(input) {
			// Retain only distinct entries, not a backing array sized for duplicates.
			result.values = slices.Clone(result.values)
		}
	}
	return result, nil
}

func (a valueArray) contains(v *semantics.Value) bool {
	if a.ordered {
		_, found := slices.BinarySearchFunc(a.values, v, scalar.Compare)
		return found
	}
	for _, existing := range a.values {
		if existing.Equal(v) {
			return true
		}
	}
	return false
}

func (a valueArray) union(b valueArray) valueArray {
	if len(a.values) == 0 {
		return b
	}
	if len(b.values) == 0 {
		return a
	}
	result := valueArray{ordered: a.ordered, values: make([]*semantics.Value, 0, len(a.values)+len(b.values))}
	if !a.ordered {
		result.values = append(result.values, a.values...)
		for _, v := range b.values {
			if !a.contains(v) {
				result.values = append(result.values, v)
			}
		}
		return result
	}
	i, j := 0, 0
	for i < len(a.values) && j < len(b.values) {
		switch c := scalar.Compare(a.values[i], b.values[j]); {
		case c < 0:
			result.values = append(result.values, a.values[i])
			i++
		case c > 0:
			result.values = append(result.values, b.values[j])
			j++
		default:
			result.values = append(result.values, a.values[i])
			i++
			j++
		}
	}
	result.values = append(result.values, a.values[i:]...)
	result.values = append(result.values, b.values[j:]...)
	return result
}

// Counts shared normalized entries without constructing a temporary set.
func (a valueArray) intersectionSize(b valueArray) int {
	shared := 0
	if !a.ordered {
		for _, v := range a.values {
			if b.contains(v) {
				shared++
			}
		}
		return shared
	}
	i, j := 0, 0
	for i < len(a.values) && j < len(b.values) {
		switch c := scalar.Compare(a.values[i], b.values[j]); {
		case c < 0:
			i++
		case c > 0:
			j++
		default:
			shared++
			i++
			j++
		}
	}
	return shared
}

func (a valueArray) intersect(b valueArray) valueArray {
	result := valueArray{ordered: a.ordered, values: make([]*semantics.Value, 0, min(len(a.values), len(b.values)))}
	if !a.ordered {
		for _, v := range a.values {
			if b.contains(v) {
				result.values = append(result.values, v)
			}
		}
		return result
	}
	i, j := 0, 0
	for i < len(a.values) && j < len(b.values) {
		switch c := scalar.Compare(a.values[i], b.values[j]); {
		case c < 0:
			i++
		case c > 0:
			j++
		default:
			result.values = append(result.values, a.values[i])
			i++
			j++
		}
	}
	return result
}

func (a valueArray) difference(b valueArray) valueArray {
	if len(b.values) == 0 {
		return a
	}
	result := valueArray{ordered: a.ordered, values: make([]*semantics.Value, 0, len(a.values))}
	if !a.ordered {
		for _, v := range a.values {
			if !b.contains(v) {
				result.values = append(result.values, v)
			}
		}
		return result
	}
	i, j := 0, 0
	for i < len(a.values) && j < len(b.values) {
		switch c := scalar.Compare(a.values[i], b.values[j]); {
		case c < 0:
			result.values = append(result.values, a.values[i])
			i++
		case c > 0:
			j++
		default:
			i++
			j++
		}
	}
	result.values = append(result.values, a.values[i:]...)
	return result
}
