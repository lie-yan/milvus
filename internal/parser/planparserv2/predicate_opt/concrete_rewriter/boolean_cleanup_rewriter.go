package concrete_rewriter

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/utils"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Applies Boolean identities while preserving complete Types and computations outside the omission subset.
// Omission assumes pure, stable, total admitted functions and stable, successful reference bindings.
type BooleanCleanupRewriter struct {
	rewriter.BaseExpressionRewriter[struct{}]
	// Equality lookup service for IN eligibility; calls retain their own contexts.
	functionContext *functioncontext.FunctionContext
}

var _ rewriter.ExpressionRewriter[struct{}] = (*BooleanCleanupRewriter)(nil)

// Retains the equality context without evaluating expressions.
func NewBooleanCleanupRewriter(context *functioncontext.FunctionContext) *BooleanCleanupRewriter {
	assertions.True(context != nil, "expected a function context")
	return &BooleanCleanupRewriter{functionContext: context}
}

// Cleans the rebuilt logical node once, retaining accepted child changes on a local miss.
func (r *BooleanCleanupRewriter) RewriteLogical(node *expressions.LogicalExpression, context struct{}, tree *rewriter.ExpressionTreeRewriter[struct{}]) (utils.Optional[expressions.Expression], error) {
	rebuilt, err := tree.DefaultRewrite(node, context)
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	result, err := r.cleanupLogical(rebuilt.(*expressions.LogicalExpression))
	if err != nil {
		return utils.Optional[expressions.Expression]{}, err
	}
	return utils.Some(result), nil
}

// Removes neutral literals and folds literal or safely absorbable groups without narrowing their Type.
func (r *BooleanCleanupRewriter) cleanupLogical(node *expressions.LogicalExpression) (expressions.Expression, error) {
	constant := func(value bool) (expressions.Expression, error) {
		return expressions.NewLiteralExpression(semantics.NewBool(node.Type(), value))
	}
	left, leftLiteral := booleanLiteral(node.ChildAt(0))
	if node.Operator() == expressions.Not {
		if leftLiteral {
			return constant(!left)
		}
		return node, nil
	}
	neutral := node.Operator() == expressions.And
	retained := make([]expressions.Expression, 0, node.ChildCount())
	allLiteral, decisive := true, false
	for _, child := range node.Children() {
		truth, literal := booleanLiteral(child)
		allLiteral = allLiteral && literal
		decisive = decisive || (literal && truth != neutral)
		if !literal || truth != neutral {
			retained = append(retained, child)
		}
	}
	if allLiteral {
		return constant(neutral != decisive)
	}
	if decisive {
		eligible, err := r.canOmitChildren(node)
		if err != nil {
			return nil, err
		}
		if eligible {
			return constant(!neutral)
		}
	}
	if len(retained) == node.ChildCount() {
		return node, nil
	}
	var candidate expressions.Expression
	if len(retained) == 1 {
		candidate = retained[0]
	} else {
		var err error
		candidate, err = expressions.NewLogicalExpression(node.Operator(), retained)
		if err != nil {
			return nil, err
		}
	}
	if candidate.Type().Equal(node.Type()) {
		return candidate, nil
	}
	return node, nil
}

// Reads a Boolean literal; native-backed literals cannot contain SQL NULL.
func booleanLiteral(node expressions.Expression) (bool, bool) {
	literal, ok := node.(*expressions.LiteralExpression)
	if !ok {
		return false, false
	}
	return literal.Value().Bool(), true
}

// Recognizes the conservative omission subset without executing any expression.
func (r *BooleanCleanupRewriter) canOmit(node expressions.Expression) (bool, error) {
	switch node := node.(type) {
	case *expressions.LiteralExpression, *expressions.ReferenceExpression:
		return true, nil
	case *expressions.LogicalExpression:
		return r.canOmitChildren(node)
	case *expressions.CallExpression:
		metadata, err := node.Context().Metadata(node.Handle())
		if err != nil {
			return false, err
		}
		if !cleanupCallSupported(metadata, node) {
			return false, nil
		}
		return r.canOmitChildren(node)
	case *expressions.SpecialFormExpression:
		return r.canOmitMembership(node)
	default:
		return false, nil
	}
}

// Checks every occurrence so an ineligible sibling does not conceal a later metadata failure.
func (r *BooleanCleanupRewriter) canOmitChildren(node expressions.Expression) (bool, error) {
	admitted := true
	for i := 0; i < node.ChildCount(); i++ {
		eligible, err := r.canOmit(node.ChildAt(i))
		if err != nil {
			return false, merr.Wrapf(err, "Boolean cleanup: child %d eligibility", i)
		}
		admitted = admitted && eligible
	}
	return admitted, nil
}

// Recognizes comparisons and the restricted Int64 array membership family on already bound calls.
func cleanupCallSupported(metadata *functions.FunctionMetadata, call *expressions.CallExpression) bool {
	if call.ChildCount() != 2 {
		return false
	}
	name, _ := metadata.BuiltInName().Get()
	if name != functionutils.BuiltInArrayContains && name != functionutils.BuiltInArrayContainsAny {
		return cleanupComparisonSupported(metadata, call.ChildAt(0).Type(), call.ChildAt(1).Type())
	}
	// Membership classification takes precedence and excludes operator metadata.
	if _, present := metadata.Operator().Get(); present {
		return false
	}
	signature := metadata.Signature()
	first, second := signature.ArgumentTypeAt(0), signature.ArgumentTypeAt(1)
	element, array := first.Element()
	if !signature.ResultType().Equal(semantics.BoolType) || first.Nullable() || second.Nullable() ||
		!array || !element.Equal(semantics.Int64Type) ||
		metadata.NullPolicyAt(0) != functionutils.PropagateNull || metadata.NullPolicyAt(1) != functionutils.NullPolicyUnspecified ||
		call.ChildAt(1).Type().Nullable() {
		return false
	}
	if name == functionutils.BuiltInArrayContains {
		return second.Equal(semantics.Int64Type)
	}
	_, literal := call.ChildAt(1).(*expressions.LiteralExpression)
	return second.Equal(first) && literal
}

// Requires matching scalar domains and the standard NULL-propagating comparison contract.
func cleanupComparisonSupported(metadata *functions.FunctionMetadata, left, right *semantics.Type) bool {
	operator, present := metadata.Operator().Get()
	if !present || !operator.IsComparisonOperator() || !left.EqualIgnoringOuterNullability(right) {
		return false
	}
	switch left.Kind() {
	case schemapb.DataType_Bool:
		if operator != functionutils.Equal && operator != functionutils.NotEqual {
			return false
		}
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64,
		schemapb.DataType_Float, schemapb.DataType_Double, schemapb.DataType_VarChar:
	default:
		return false
	}
	return metadata.Signature().ResultType().Equal(semantics.BoolType) &&
		metadata.NullPolicyAt(0) == functionutils.PropagateNull && metadata.NullPolicyAt(1) == functionutils.PropagateNull
}

// Admits the original literal candidate list before inspecting the target and resolving each equality.
func (r *BooleanCleanupRewriter) canOmitMembership(node *expressions.SpecialFormExpression) (bool, error) {
	if node.Form() != expressions.In || node.ChildCount() < 2 {
		return false, nil
	}
	for i := 1; i < node.ChildCount(); i++ {
		if _, literal := node.ChildAt(i).(*expressions.LiteralExpression); !literal || node.ChildAt(i).Type().Nullable() {
			return false, nil
		}
	}
	admitted, err := r.canOmit(node.ChildAt(0))
	if err != nil {
		return false, err
	}
	left := node.ChildAt(0).Type()
	for i := 1; i < node.ChildCount(); i++ {
		right := node.ChildAt(i).Type()
		handle, err := r.functionContext.ComparisonFunction(functionutils.Equal, left, right)
		if err != nil {
			return false, merr.Wrapf(err, "Boolean cleanup: IN candidate %d equality", i-1)
		}
		metadata, err := r.functionContext.Metadata(handle)
		if err != nil {
			return false, err
		}
		// The concrete catalog owns operator identity and binding validation.
		admitted = cleanupComparisonSupported(metadata, left, right) && admitted
	}
	return admitted, nil
}
