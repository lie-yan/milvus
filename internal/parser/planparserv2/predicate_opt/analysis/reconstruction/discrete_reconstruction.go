package reconstruction

import (
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/facts"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/analysis/internal/function_admission"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
)

// Preserves stored entry order and shares immutable Values. Callers supply a nonempty list and have already checked null/result-Type policy.
func (r *ScalarReconstructor) reconstructDiscrete(summary *facts.PredicateSummary, entries []*semantics.Value, isInclusion bool) utils.Optional[expressions.Expression] {
	absent := utils.Optional[expressions.Expression]{}
	for _, entry := range entries {
		if _, floating := entry.Type().FloatWidth(); floating && math.IsNaN(entry.Float()) {
			return absent
		}
	}
	if len(entries) == 1 {
		literal := reconstructLiteral(entries[0])
		operator := fu.Equal
		boolean := summary.Operand().Type().Kind() == schemapb.DataType_Bool
		if !isInclusion && !boolean {
			operator = fu.NotEqual
		}
		call := function_admission.ResolveComparison(r.context, operator, summary.Operand(), literal)
		if !isInclusion && boolean {
			not := expressions.NewLogicalExpression(expressions.Not, []expressions.Expression{call})
			return utils.Some[expressions.Expression](not)
		}
		return utils.Some[expressions.Expression](call)
	}

	// Admit the target context's equality before constructing a nonempty IN list.
	// IN stores no context; its consumer must use the same admitted equality semantics.
	function_admission.ResolveComparisonHandle(r.context, fu.Equal, summary.Operand().Type(), entries[0].Type())
	arguments := make([]expressions.Expression, len(entries)+1)
	arguments[0] = summary.Operand()
	for i, entry := range entries {
		literal := reconstructLiteral(entry)
		arguments[i+1] = literal
	}
	in := expressions.NewSpecialFormExpression(expressions.In, arguments)
	if isInclusion {
		return utils.Some[expressions.Expression](in)
	}
	not := expressions.NewLogicalExpression(expressions.Not, []expressions.Expression{in})
	return utils.Some[expressions.Expression](not)
}
