package value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/ranges"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/sorted_range_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
)

// Copies and normalizes intervals in an ordered scalar domain, with independent float NaN membership.
func NewSortedRangeSet(typ *semantics.Type, input []*ranges.Range, includesNaN bool) (*ValueSet, error) {
	set, err := sorted_range_set.New(typ, input, includesNaN)
	if err != nil {
		return nil, err
	}
	return wrapRanges(set), nil
}

func wrapRanges(set *sorted_range_set.Set) *ValueSet {
	return &ValueSet{typ: set.Type(), kind: RangeRepresentation, ranges: set}
}

// Returns an owned slice sharing immutable intervals; requires range storage.
func (s *ValueSet) Ranges() []*ranges.Range { s.assertRanges(); return s.ranges.Ranges() }

// Reports independent NaN membership; requires range storage.
func (s *ValueSet) IncludesNaN() bool { s.assertRanges(); return s.ranges.IncludesNaN() }

func (s *ValueSet) assertRanges() {
	s.assertConstructed()
	assertions.True(s.kind == RangeRepresentation, "expected range storage")
}
