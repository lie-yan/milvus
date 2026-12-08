package orchestration

import (
	"errors"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	"golang.org/x/time/rate"

	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestApplyRetainsAndReportsFailures(t *testing.T) {
	originalLogger, originalLevel, originalLimiter := mlog.L(), mlog.GetLevel(), failureLogLimiter
	core, logs := observer.New(zapcore.WarnLevel)
	mlog.ReplaceGlobals(zap.New(core), nil)
	mlog.SetLevel(mlog.WarnLevel)
	failureLogLimiter = rate.NewLimiter(1, 1)
	t.Cleanup(func() {
		mlog.ReplaceGlobals(originalLogger, nil)
		mlog.SetLevel(originalLevel)
		failureLogLimiter = originalLimiter
	})
	source := &planpb.Expr{}
	partial := &planpb.Expr{}
	var result *planpb.Expr
	var failure error
	patch := mockey.Mock(Optimize).To(func(*planpb.Expr, *typeutil.SchemaHelper, func(*planpb.Expr) error) (*planpb.Expr, error) {
		return result, failure
	}).Build()
	defer patch.UnPatch()

	result, failure = partial, errors.New("sensitive predicate")
	require.Same(t, source, Apply(source, nil, nil))
	result, failure = nil, nil
	require.Same(t, source, Apply(source, nil, nil))
	require.Len(t, logs.All(), 1)
	require.Equal(t, "built-in predicate optimization failed; retaining original", logs.All()[0].Message)
	require.Empty(t, logs.All()[0].Context)

	result = partial
	require.Same(t, partial, Apply(source, nil, nil))
	require.Len(t, logs.All(), 1)
}
