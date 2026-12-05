package value_set

import (
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/ranges"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/sorted_range_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Converts finite ordered entries exactly, retaining NaN as set membership; Boolean conversion is unsupported.
// Existing range storage is returned unchanged.
func (s *ValueSet) ToSortedRangeSet() (*ValueSet, error) {
	s.assertConstructed()
	if s.kind == RangeRepresentation {
		return s, nil
	}
	converted, err := s.asRanges()
	if err != nil {
		return nil, err
	}
	return wrapRanges(converted), nil
}

func (s *ValueSet) asRanges() (*sorted_range_set.Set, error) {
	if s.kind == RangeRepresentation {
		return s.ranges, nil
	}
	if s.typ.Kind() == schemapb.DataType_Bool {
		return nil, analysis.NewError(analysis.Unsupported, "value set: Boolean range conversion", nil)
	}
	entries := s.finite.Values()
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
	result, err := sorted_range_set.New(s.typ, intervals, includesNaN)
	if err != nil {
		return nil, err
	}
	if s.finite.IsInclusion() {
		return result, nil
	}
	return result.Complement()
}

// Filters finite entries against a range region, retaining a finite inclusion result.
func filterFinite(points, region *ValueSet, keepMembers bool) (*ValueSet, error) {
	retained := make([]*semantics.Value, 0)
	for _, value := range points.finite.Values() {
		member, err := region.ranges.Contains(value)
		if err != nil {
			return nil, err
		}
		if member == keepMembers {
			retained = append(retained, value)
		}
	}
	return NewEquatableValueSet(points.typ, retained)
}
