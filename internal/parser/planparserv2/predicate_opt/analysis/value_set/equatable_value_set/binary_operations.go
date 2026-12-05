package equatable_value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/value_set/sorted_range_set"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
)

func (s *EquatableValueSet) checkCompatible(other value_set.ValueSet) error {
	s.assertConstructed()
	assertions.True(other != nil, "expected a constructed ValueSet")
	if !s.typ.Equal(other.Type()) {
		return analysis.NewError(analysis.IncompatibleTypes, "value set: incompatible universes", nil)
	}
	return nil
}

// Combines regions without changing operand storage.
func (s *EquatableValueSet) Union(other value_set.ValueSet) (value_set.ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	switch right := other.(type) {
	case *EquatableValueSet:
		return s.union(right), nil
	case *sorted_range_set.SortedRangeSet:
		converted, err := s.ToSortedRangeSet()
		if err != nil {
			return nil, err
		}
		return converted.Union(right)
	default:
		return nil, analysis.NewError(analysis.Unsupported, "value set: unsupported representation", nil)
	}
}

// Retains common members across supported representations.
func (s *EquatableValueSet) Intersect(other value_set.ValueSet) (value_set.ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	switch right := other.(type) {
	case *EquatableValueSet:
		return s.intersect(right), nil
	case *sorted_range_set.SortedRangeSet:
		if s.inclusion {
			return s.filterByRange(right, true)
		}
		converted, err := s.ToSortedRangeSet()
		if err != nil {
			return nil, err
		}
		return converted.Intersect(right)
	default:
		return nil, analysis.NewError(analysis.Unsupported, "value set: unsupported representation", nil)
	}
}

// Removes the other region while preserving full-universe semantics.
func (s *EquatableValueSet) Difference(other value_set.ValueSet) (value_set.ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	switch right := other.(type) {
	case *EquatableValueSet:
		return s.difference(right), nil
	case *sorted_range_set.SortedRangeSet:
		if s.inclusion {
			return s.filterByRange(right, false)
		}
		converted, err := s.ToSortedRangeSet()
		if err != nil {
			return nil, err
		}
		return converted.Difference(right)
	default:
		return nil, analysis.NewError(analysis.Unsupported, "value set: unsupported representation", nil)
	}
}

// Tests containment using exact region difference.
func (s *EquatableValueSet) IsSubsetOf(other value_set.ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	if right, ok := other.(*EquatableValueSet); ok {
		return s.isSubsetOf(right), nil
	}
	result, err := s.Difference(other)
	if err != nil {
		return false, err
	}
	return result.IsEmpty()
}

// Tests whether the exact intersection is empty.
func (s *EquatableValueSet) IsDisjointFrom(other value_set.ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	if right, ok := other.(*EquatableValueSet); ok {
		return s.isDisjointFrom(right), nil
	}
	result, err := s.Intersect(other)
	if err != nil {
		return false, err
	}
	return result.IsEmpty()
}

// Compares mathematical membership independently of storage form.
func (s *EquatableValueSet) EqualsTo(other value_set.ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	if right, ok := other.(*EquatableValueSet); ok {
		return s.equalsTo(right), nil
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
