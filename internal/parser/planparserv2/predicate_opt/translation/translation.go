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
	switch node := source.Expr.(type) {
	case *planpb.Expr_ColumnExpr:
		assertions.True(node != nil && node.ColumnExpr != nil, "expected a column payload")
		if source.IsTemplate || len(source.ProtoReflect().GetUnknown()) != 0 || len(node.ColumnExpr.ProtoReflect().GetUnknown()) != 0 {
			return nil, merr.Wrap(merr.ErrServiceUnimplemented, "predicate translation: unsupported column metadata")
		}
		return t.translateReference(node.ColumnExpr.Info, expectedType)
	default:
		return nil, merr.Wrapf(merr.ErrServiceUnimplemented, "predicate translation: unsupported native variant %T", source.Expr)
	}
}
