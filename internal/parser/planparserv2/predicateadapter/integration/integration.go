// Package integration assembles adapter inputs and consumes complete attempt outcomes.
package integration

import (
	"context"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/orchestration"
	adapterschema "github.com/milvus-io/milvus/internal/parser/planparserv2/predicateadapter/schema"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Failure provenance for invalid integration inputs.
type failure struct{ cause error }

// Adds boundary context without replacing the original error classification.
func (e *failure) Error() string {
	return "predicate optimization: " + e.cause.Error()
}

// Preserves the original code and cause.
func (e *failure) Unwrap() error { return e.cause }

// Recognizes failures from the integration boundary through outer wrapping.
func IsFailure(err error) bool {
	var marked *failure
	return errors.As(err, &marked)
}

// Assembles borrowed inputs and runs the optional rewrite pipeline synchronously.
// The original must be a parser-validated expression. The validator must inspect
// candidates synchronously without mutation or retention. An unsuccessful attempt
// retains the exact original; standalone orchestration still reports its failures.
func Apply(helper *typeutil.SchemaHelper, original *planpb.Expr, validateExpr func(*planpb.Expr) error) (*planpb.Expr, error) {
	if original == nil || original.Expr == nil {
		return nil, &failure{cause: merr.WrapErrServiceInternalMsg("missing predicate expression")}
	}
	if helper == nil || validateExpr == nil {
		return original, nil
	}
	view, err := adapterschema.NewView(helper, helper.TopLevelFields())
	if err != nil {
		return original, nil
	}
	result, err := orchestration.Optimize(context.Background(), orchestration.AttemptInput{
		Original: original, SchemaView: view,
	}, validateExpr)
	if err != nil {
		return original, nil
	}
	if result.Outcome() == orchestration.OutcomeTranslated && result.Candidate() != nil {
		return result.Candidate(), nil
	}
	return original, nil
}
