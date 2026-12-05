package sorted_range_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
)

// Describes exact ordered conversion without importing the equatable implementation.
type rangeConvertible interface {
	ToSortedRangeSet() (*SortedRangeSet, error)
}

func asSortedRangeSet(other value_set.ValueSet) (*SortedRangeSet, error) {
	if set, ok := other.(*SortedRangeSet); ok {
		return set, nil
	}
	if convertible, ok := other.(rangeConvertible); ok {
		result, err := convertible.ToSortedRangeSet()
		if err != nil {
			return nil, err
		}
		if result == nil || !result.Type().Equal(other.Type()) {
			return nil, analysis.NewError(analysis.IncompatibleTypes, "value set: converted domain differs", nil)
		}
		return result, nil
	}
	return nil, analysis.NewError(analysis.Unsupported, "value set: unsupported range conversion", nil)
}
