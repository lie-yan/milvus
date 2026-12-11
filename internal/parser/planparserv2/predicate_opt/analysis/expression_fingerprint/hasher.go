package expression_fingerprint

import (
	"slices"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
)

// Memoizes fingerprints of immutable expressions. The zero value is ready to use.
// Retains expressions until discarded; not safe for concurrent use.
type Hasher struct {
	// Completed fingerprints keyed by expression occurrence.
	memo map[expressions.Expression]Fingerprint
}

// Computes a fingerprint of a constructed, immutable, acyclic expression.
// Matching fingerprints only select candidates; callers must verify matches.
func (h *Hasher) Hash(expr expressions.Expression) Fingerprint {
	if fp, ok := h.memo[expr]; ok {
		return fp
	}
	if h.memo == nil {
		h.memo = make(map[expressions.Expression]Fingerprint)
	}
	builder := newFingerprintBuilder(uint64(expr.Kind()))
	builder.typ(expr.Type())
	unordered := false
	switch e := expr.(type) {
	case *expressions.LiteralExpression:
		builder.string(e.TemplateVariableName())
		builder.value(e.Value())
	case *expressions.ReferenceExpression:
		// Column identity includes the nested path and element scope.
		carrier, _ := e.ToExpr()
		column := carrier.GetColumnExpr().Info
		builder.uint64(uint64(column.FieldId))
		builder.uint64(uint64(len(column.NestedPath)))
		for _, part := range column.NestedPath {
			builder.string(part)
		}
		builder.boolean(column.IsElementLevel)
	case *expressions.CallExpression:
		handle := e.Handle()
		builder.string(handle.Namespace())
		builder.string(handle.Name())
		signature := handle.Signature()
		builder.typ(signature.ResultType())
		builder.uint64(uint64(signature.ArgumentCount()))
		for i := 0; i < signature.ArgumentCount(); i++ {
			builder.typ(signature.ArgumentTypeAt(i))
		}
	case *expressions.LogicalExpression:
		builder.uint64(uint64(e.Operator()))
		unordered = e.Operator() == expressions.And || e.Operator() == expressions.Or
	case *expressions.SpecialFormExpression:
		builder.uint64(uint64(e.Form()))
	case *expressions.ElementFilterExpression:
		builder.string(e.StructName())
	case *expressions.OpaqueExpression:
		// Intentionally coarse: exact matching must check occurrence identity.
	}
	children := make([]uint64, expr.ChildCount())
	for i := range children {
		children[i] = h.Hash(expr.ChildAt(i)).digest
	}
	if unordered {
		slices.Sort(children)
		children = slices.Compact(children)
	}
	builder.uint64(uint64(len(children)))
	for _, child := range children {
		builder.uint64(child)
	}
	fp := builder.result()
	h.memo[expr] = fp
	return fp
}
