package expression_fingerprint

import (
	"slices"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
)

// Memoizes fingerprints of immutable expressions. The zero value is ready to use.
// Retains expressions until discarded; not safe for concurrent use.
type ExpressionHasher struct {
	// Completed fingerprints keyed by expression occurrence.
	memo map[expressions.Expression]Fingerprint
}

// Computes a fingerprint of a constructed, immutable, acyclic expression.
// Matching fingerprints only select candidates; callers must verify matches.
func (h *ExpressionHasher) Hash(expr expressions.Expression) Fingerprint {
	if fp, ok := h.memo[expr]; ok {
		return fp
	}
	if h.memo == nil {
		h.memo = make(map[expressions.Expression]Fingerprint)
	}
	var encoder basicHasher
	encoder.init(uint64(expr.Kind()))
	encoder.typ(expr.Type())
	unordered := false
	switch e := expr.(type) {
	case *expressions.LiteralExpression:
		// Match bound values independently of their template names.
		encoder.value(e.Value())
	case *expressions.ReferenceExpression:
		// Column identity includes the nested path and element scope.
		carrier := e.GetExpr()
		column := carrier.GetColumnExpr().Info
		encoder.uint64(uint64(column.FieldId))
		encoder.uint64(uint64(e.PathLength()))
		for i := 0; i < e.PathLength(); i++ {
			part := e.PathComponentAt(i)
			encoder.uint64(uint64(part.Kind()))
			if part.Kind() == expressions.IndexComponent {
				encoder.uint64(uint64(part.Index()))
			} else {
				encoder.string(part.Text())
			}
		}
		encoder.boolean(column.IsElementLevel)
	case *expressions.CallExpression:
		handle := e.Handle()
		encoder.string(handle.Namespace())
		encoder.string(handle.Name())
		signature := handle.Signature()
		encoder.typ(signature.ResultType())
		encoder.uint64(uint64(signature.ArgumentCount()))
		for i := 0; i < signature.ArgumentCount(); i++ {
			encoder.typ(signature.ArgumentTypeAt(i))
		}
	case *expressions.LogicalExpression:
		encoder.uint64(uint64(e.Operator()))
		unordered = e.Operator() == expressions.And || e.Operator() == expressions.Or
	case *expressions.SpecialFormExpression:
		encoder.uint64(uint64(e.Form()))
	case *expressions.ElementFilterExpression:
		encoder.string(e.StructName())
	case *expressions.OpaqueExpression:
		// Intentionally coarse: exact matching must check occurrence identity.
	}
	if unordered {
		children := make([]uint64, expr.ChildCount())
		for i := range children {
			children[i] = h.Hash(expr.ChildAt(i)).digest
		}
		slices.Sort(children)
		children = slices.Compact(children)
		encoder.uint64(uint64(len(children)))
		for _, child := range children {
			encoder.uint64(child)
		}
	} else {
		// Ordered children can be encoded directly without a temporary slice.
		encoder.uint64(uint64(expr.ChildCount()))
		for i := 0; i < expr.ChildCount(); i++ {
			encoder.uint64(h.Hash(expr.ChildAt(i)).digest)
		}
	}
	fp := encoder.result()
	h.memo[expr] = fp
	return fp
}
