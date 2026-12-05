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
	return wrapFinite(s.finite.Union(other.finite)), nil
}

// Retains members common to both regions.
func (s *ValueSet) Intersect(other *ValueSet) (*ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	return wrapFinite(s.finite.Intersect(other.finite)), nil
}

// Removes the other region's members from this region.
func (s *ValueSet) Difference(other *ValueSet) (*ValueSet, error) {
	if err := s.checkCompatible(other); err != nil {
		return nil, err
	}
	return wrapFinite(s.finite.Difference(other.finite)), nil
}

// Tests containment, accounting for finite-universe coverage across opposite polarities.
func (s *ValueSet) IsSubsetOf(other *ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	return s.finite.IsSubsetOf(other.finite), nil
}

// Reports whether the regions share no members, including opposite storage polarities.
func (s *ValueSet) IsDisjointFrom(other *ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	return s.finite.IsDisjointFrom(other.finite), nil
}

// Compares mathematical membership independently of entry order and inclusion polarity.
func (s *ValueSet) EqualsTo(other *ValueSet) (bool, error) {
	if err := s.checkCompatible(other); err != nil {
		return false, err
	}
	return s.finite.EqualsTo(other.finite), nil
}
