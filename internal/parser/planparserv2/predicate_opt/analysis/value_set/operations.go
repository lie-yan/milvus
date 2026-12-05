package value_set

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis"
)

func (s *ValueSet) checkCompatible(other *ValueSet) error {
	s.assertConstructed()
	other.assertConstructed()
	if !s.typ.Equal(other.typ) {
		return analysis.NewError(analysis.IncompatibleTypes, "value set: incompatible universes", nil)
	}
	return nil
}

// Combines regions while retaining normalized immutable storage.
func (s *ValueSet) Union(other *ValueSet) (*ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	if s.kind == FiniteRepresentation && other.kind == FiniteRepresentation {
		return wrapFinite(s.finite.Union(other.finite)), nil
	}
	left, err := s.asRanges()
	if err != nil {
		return nil, err
	}
	right, err := other.asRanges()
	if err != nil {
		return nil, err
	}
	result, err := left.Union(right)
	if err != nil {
		return nil, err
	}
	return wrapRanges(result), nil
}

// Retains members common to both regions.
func (s *ValueSet) Intersect(other *ValueSet) (*ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	if s.kind == FiniteRepresentation && other.kind == FiniteRepresentation {
		return wrapFinite(s.finite.Intersect(other.finite)), nil
	}
	if s.kind == FiniteRepresentation && s.finite.IsInclusion() {
		return filterFinite(s, other, true)
	}
	if other.kind == FiniteRepresentation && other.finite.IsInclusion() {
		return filterFinite(other, s, true)
	}
	left, err := s.asRanges()
	if err != nil {
		return nil, err
	}
	right, err := other.asRanges()
	if err != nil {
		return nil, err
	}
	result, err := left.Intersect(right)
	if err != nil {
		return nil, err
	}
	return wrapRanges(result), nil
}

// Removes the other region's members from this region.
func (s *ValueSet) Difference(other *ValueSet) (*ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	if s.kind == FiniteRepresentation && other.kind == FiniteRepresentation {
		return wrapFinite(s.finite.Difference(other.finite)), nil
	}
	if s.kind == FiniteRepresentation && s.finite.IsInclusion() {
		return filterFinite(s, other, false)
	}
	if other.kind == FiniteRepresentation && !other.finite.IsInclusion() {
		return filterFinite(other, s, true)
	}
	left, err := s.asRanges()
	if err != nil {
		return nil, err
	}
	right, err := other.asRanges()
	if err != nil {
		return nil, err
	}
	result, err := left.Difference(right)
	if err != nil {
		return nil, err
	}
	return wrapRanges(result), nil
}

// Tests containment, accounting for finite-universe coverage across opposite polarities.
func (s *ValueSet) IsSubsetOf(other *ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	if s.kind == FiniteRepresentation && other.kind == FiniteRepresentation {
		return s.finite.IsSubsetOf(other.finite), nil
	}
	result, err := s.Difference(other)
	if err != nil {
		return false, err
	}
	return result.IsEmpty()
}

// Reports whether the regions share no members, including opposite storage polarities.
func (s *ValueSet) IsDisjointFrom(other *ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	if s.kind == FiniteRepresentation && other.kind == FiniteRepresentation {
		return s.finite.IsDisjointFrom(other.finite), nil
	}
	result, err := s.Intersect(other)
	if err != nil {
		return false, err
	}
	return result.IsEmpty()
}

// Compares mathematical membership independently of entry order and inclusion polarity.
func (s *ValueSet) EqualsTo(other *ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	if s.kind == FiniteRepresentation && other.kind == FiniteRepresentation {
		return s.finite.EqualsTo(other.finite), nil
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
