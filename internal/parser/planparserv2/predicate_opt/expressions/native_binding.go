package expressions

import (
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Retains frozen native storage and complete typing for a literal or reference.
// Initially supports whole nodes; inline projections belong to the native interpretation rollout.
type nativeBinding struct {
	// Complete effective result Type.
	typ *semantics.Type
	// Privately owned frozen native carrier.
	carrier *planpb.Expr
}

// Returns an independent copy without exposing frozen storage.
func (b *nativeBinding) toExpr() *planpb.Expr {
	return proto.Clone(b.carrier).(*planpb.Expr)
}
