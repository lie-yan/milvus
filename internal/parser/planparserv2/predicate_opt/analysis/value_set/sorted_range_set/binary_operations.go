package sorted_range_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
)

func (s *SortedRangeSet) checkCompatible(other value_set.ValueSet) error {
	s.assertConstructed()
	assertions.True(other != nil, "expected a constructed ValueSet")
	if !s.typ.Equal(other.Type()) {
		return analysis.NewError(analysis.IncompatibleTypes, "value set: incompatible universes", nil)
	}
	return nil
}

// Combines regions without changing operand storage.
func (s *SortedRangeSet) Union(other value_set.ValueSet) (value_set.ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	if finite, ok := other.(value_set.FiniteValueSet); ok {
		return finite.Union(s)
	}
	right, err := asSortedRangeSet(other)
	if err != nil {
		return nil, err
	}
	return s.union(right)
}

// Retains common members across supported representations.
func (s *SortedRangeSet) Intersect(other value_set.ValueSet) (value_set.ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	if finite, ok := other.(value_set.FiniteValueSet); ok {
		return finite.Intersect(s)
	}
	right, err := asSortedRangeSet(other)
	if err != nil {
		return nil, err
	}
	return s.intersect(right)
}

// Removes the other region while preserving full-universe semantics.
func (s *SortedRangeSet) Difference(other value_set.ValueSet) (value_set.ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	if finite, ok := other.(value_set.FiniteValueSet); ok && !finite.IsInclusion() {
		inclusion, err := finite.Complement()
		if err != nil {
			return nil, err
		}
		return inclusion.Intersect(s)
	}
	right, err := asSortedRangeSet(other)
	if err != nil {
		return nil, err
	}
	complement, err := right.Complement()
	if err != nil {
		return nil, err
	}
	return s.intersect(complement.(*SortedRangeSet))
}

// Tests containment using exact region difference.
func (s *SortedRangeSet) IsSubsetOf(other value_set.ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	result, err := s.Difference(other)
	if err != nil {
		return false, err
	}
	return result.IsEmpty()
}

// Tests whether the exact intersection is empty.
func (s *SortedRangeSet) IsDisjointFrom(other value_set.ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	result, err := s.Intersect(other)
	if err != nil {
		return false, err
	}
	return result.IsEmpty()
}

// Compares mathematical membership independently of storage form.
func (s *SortedRangeSet) EqualsTo(other value_set.ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	result, err := s.Difference(other)
	if err != nil {
		return false, err
	}
	empty, err := result.IsEmpty()
	if err != nil || !empty {
		return false, err
	}
	reverse, err := other.Difference(s)
	if err != nil {
		return false, err
	}
	return reverse.IsEmpty()
}
