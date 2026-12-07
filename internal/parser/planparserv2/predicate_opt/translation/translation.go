// Package translation interprets native plans as typed optimizer expressions.
package translation

import (
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	functioncontext "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/context"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Shares trusted schema and function services for recursive interpretation.
type Translator struct {
	// Authoritative field metadata, kept stable by the caller.
	schema *typeutil.SchemaHelper
	// Native-compatible function declarations and handle identities.
	functions *functioncontext.FunctionContext
}

// Borrows non-nil services; callers keep the schema stable during translation.
func NewTranslator(schema *typeutil.SchemaHelper, functions *functioncontext.FunctionContext) *Translator {
	assertions.True(schema != nil, "expected a schema helper")
	assertions.True(functions != nil, "expected a function context")
	return &Translator{schema: schema, functions: functions}
}

// Interprets a well-formed, stable, acyclic source using optional contextual typing during construction.
// Success returns a valid expression; failures encountered during translation return no root.
func (t *Translator) FromExpr(source *planpb.Expr, expectedType *semantics.Type) (expressions.Expression, error) {
	assertions.True(source != nil && source.Expr != nil, "expected a populated source expression")
	if source.IsTemplate || len(source.ProtoReflect().GetUnknown()) != 0 {
		return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported expression metadata")
	}
	switch node := source.Expr.(type) {
	case *planpb.Expr_UnaryExpr:
		assertions.True(node != nil, "expected a unary variant")
		return t.translateUnary(node.UnaryExpr, expectedType)
	case *planpb.Expr_BinaryExpr:
		assertions.True(node != nil, "expected a binary variant")
		return t.translateBinary(node.BinaryExpr, expectedType)
	case *planpb.Expr_TermExpr:
		assertions.True(node != nil, "expected a term variant")
		return t.translateTerm(node.TermExpr, expectedType)
	case *planpb.Expr_NullExpr:
		assertions.True(node != nil, "expected a null-test variant")
		return t.translateNull(node.NullExpr, expectedType)
	case *planpb.Expr_ExistsExpr:
		assertions.True(node != nil && node.ExistsExpr != nil && node.ExistsExpr.Info != nil, "expected an existence predicate payload")
		return preserveOpaquePredicate(source, expectedType, "exists"), nil
	case *planpb.Expr_JsonContainsExpr:
		assertions.True(node != nil && node.JsonContainsExpr != nil && node.JsonContainsExpr.ColumnInfo != nil, "expected a containment predicate payload")
		assertions.True(node.JsonContainsExpr.TemplateVariableName == "", "expected bound containment values")
		return preserveOpaquePredicate(source, expectedType, "contains"), nil
	case *planpb.Expr_GisfunctionFilterExpr:
		assertions.True(node != nil && node.GisfunctionFilterExpr != nil && node.GisfunctionFilterExpr.ColumnInfo != nil, "expected a spatial predicate payload")
		return preserveOpaquePredicate(source, expectedType, "spatial predicate"), nil
	case *planpb.Expr_TimestamptzArithCompareExpr:
		assertions.True(node != nil && node.TimestamptzArithCompareExpr != nil, "expected a timestamp arithmetic predicate payload")
		return preserveOpaquePredicate(source, expectedType, "timestamp arithmetic comparison"), nil
	case *planpb.Expr_BloomFilterExpr:
		assertions.True(node != nil && node.BloomFilterExpr != nil && node.BloomFilterExpr.ColumnInfo != nil, "expected a materialized Bloom filter payload")
		return preserveOpaquePredicate(source, expectedType, "Bloom filter"), nil
	case *planpb.Expr_RoaringFilterExpr:
		assertions.True(node != nil && node.RoaringFilterExpr != nil && node.RoaringFilterExpr.ColumnInfo != nil, "expected a materialized Roaring filter payload")
		return preserveOpaquePredicate(source, expectedType, "Roaring filter"), nil
	case *planpb.Expr_MatchExpr:
		assertions.True(node != nil && node.MatchExpr != nil && node.MatchExpr.Predicate != nil, "expected a quantified predicate payload")
		return preserveOpaquePredicate(source, expectedType, "match"), nil
	case *planpb.Expr_CallExpr:
		assertions.True(node != nil && node.CallExpr != nil, "expected a function call payload")
		return t.translateCall(source, expectedType)
	case *planpb.Expr_ColumnExpr:
		assertions.True(node != nil && node.ColumnExpr != nil, "expected a column payload")
		if len(node.ColumnExpr.ProtoReflect().GetUnknown()) != 0 {
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported column metadata")
		}
		return t.translateReference(node.ColumnExpr.Info, expectedType)
	case *planpb.Expr_UnaryRangeExpr:
		assertions.True(node != nil, "expected a unary range variant")
		return t.translateUnaryRange(node.UnaryRangeExpr, expectedType)
	case *planpb.Expr_BinaryArithOpEvalRangeExpr:
		assertions.True(node != nil, "expected an arithmetic comparison variant")
		return t.translateArithmeticComparison(source, expectedType)
	case *planpb.Expr_BinaryArithExpr:
		assertions.True(node != nil, "expected a binary arithmetic variant")
		return t.translateArithmetic(source, expectedType)
	case *planpb.Expr_BinaryRangeExpr:
		assertions.True(node != nil, "expected a binary range variant")
		return t.translateBinaryRange(source, expectedType)
	case *planpb.Expr_CompareExpr:
		assertions.True(node != nil, "expected a column comparison variant")
		return t.translateCompare(node.CompareExpr, expectedType)
	case *planpb.Expr_ValueExpr:
		assertions.True(node != nil && node.ValueExpr != nil, "expected a literal payload")
		if node.ValueExpr.TemplateVariableName != "" || len(node.ValueExpr.ProtoReflect().GetUnknown()) != 0 {
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported literal metadata")
		}
		if expectedType == nil {
			var err error
			expectedType, err = numericLiteralType(node.ValueExpr.Value)
			if err != nil {
				return nil, err
			}
		}
		return translateLiteral(node.ValueExpr.Value, expectedType)
	case *planpb.Expr_AlwaysTrueExpr:
		assertions.True(node != nil && node.AlwaysTrueExpr != nil, "expected a true predicate payload")
		if len(node.AlwaysTrueExpr.ProtoReflect().GetUnknown()) != 0 {
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported true predicate metadata")
		}
		if expectedType != nil && !semantics.BoolType.EqualIgnoringOuterNullability(expectedType) {
			return nil, merr.WrapErrServiceInternalMsg("predicate translation: true predicate requires Bool")
		}
		return translateLiteral(&planpb.GenericValue{Val: &planpb.GenericValue_BoolVal{BoolVal: true}}, semantics.BoolType)
	default:
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported native variant %T", source.Expr)
	}
}
