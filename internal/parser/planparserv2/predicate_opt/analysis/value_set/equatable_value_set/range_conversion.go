package equatable_value_set

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/ranges"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/sorted_range_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"math"
)

// Converts finite entries exactly, with separate NaN membership and universe-relative exclusions.
func (s *EquatableValueSet) ToSortedRangeSet() (*sorted_range_set.SortedRangeSet, error) {
	s.assertConstructed()
	if s.typ.Kind() == schemapb.DataType_Bool {
		return nil, analysis.NewError(analysis.Unsupported, "value set: Boolean range conversion", nil)
	}
	entries := s.Values()
	intervals := make([]*ranges.Range, 0, len(entries))
	includesNaN := false
	for _, value := range entries {
		if _, floating := s.typ.FloatWidth(); floating && math.IsNaN(value.Float()) {
			includesNaN = true
			continue
		}
		point, err := ranges.NewRangeEndpoint(value, true)
		if err != nil {
			return nil, err
		}
		interval, err := ranges.NewRange(s.typ, point, point)
		if err != nil {
			return nil, err
		}
		singleton, present := interval.Get()
		assertions.True(present, "non-NaN member must form a singleton")
		intervals = append(intervals, singleton)
	}
	result, err := sorted_range_set.NewSortedRangeSet(s.typ, intervals, includesNaN)
	if err != nil {
		return nil, err
	}
	if s.IsInclusion() {
		return result, nil
	}
	complement := result.Complement()
	return complement.(*sorted_range_set.SortedRangeSet), nil
}

// Filters finite entries against a range region, retaining a finite inclusion result.
func (s *EquatableValueSet) filterByRange(region *sorted_range_set.SortedRangeSet, keepMembers bool) value_set.ValueSet {
	retained := make([]*semantics.Value, 0)
	for _, value := range s.elements.values {
		member := region.Contains(value)
		if member == keepMembers {
			retained = append(retained, value)
		}
	}
	// Filtering preserves normalization, uniqueness and order in independently owned storage.
	return newSet(s.typ, valueArray{values: retained, ordered: s.elements.ordered}, true)
}
