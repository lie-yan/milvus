package sorted_range_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/ranges"
)

// Builds universe-relative gaps without enumerating values, flipping float NaN membership separately.
func (s *SortedRangeSet) Complement() (value_set.ValueSet, error) {
	s.assertConstructed()
	result := &SortedRangeSet{typ: s.typ, ranges: make([]*ranges.Range, 0)}
	if _, floating := s.typ.FloatWidth(); floating {
		result.includesNaN = !s.includesNaN
	}
	lower := ranges.RangeEndpoint{}
	for _, r := range s.ranges {
		if !r.Lower().IsUnbounded() {
			upper, err := flipBoundedEndpoint(r.Lower())
			if err != nil {
				return nil, err
			}
			gap, err := ranges.NewRange(s.typ, lower, upper)
			if err != nil {
				return nil, err
			}
			if interval, present := gap.Get(); present {
				result.ranges = append(result.ranges, interval)
			}
		}
		if r.Upper().IsUnbounded() {
			return result, nil
		}
		var err error
		lower, err = flipBoundedEndpoint(r.Upper())
		if err != nil {
			return nil, err
		}
	}
	tail, err := ranges.NewRange(s.typ, lower, ranges.RangeEndpoint{})
	if err != nil {
		return nil, err
	}
	if interval, present := tail.Get(); present {
		result.ranges = append(result.ranges, interval)
	}
	return result, nil
}
