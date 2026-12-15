package tests

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Reuse the narrowing corpus to verify whole-attempt refusal and exact fallback.
// This does not assert native IN/NaN semantics, which remain a separate issue.
func TestPipelineFloat32NarrowingRefusal(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	for _, item := range []*paramtable.ParamItem{&params.ProxyCfg.EnablePredicateOptimization, &params.CommonCfg.EnabledOptimizeExpr} {
		old := item.SwapTempValue("false")
		t.Cleanup(func() { item.SwapTempValue(old) })
	}
	helper, err := typeutil.CreateSchemaHelper(&schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, Name: "f", DataType: schemapb.DataType_Float, Nullable: true},
	}})
	require.NoError(t, err)
	for _, query := range []string{
		`f == 0.1`,
		`f != 0.1`,
		`f < 0.1`,
		`f <= 0.1`,
		`f > 0.1`,
		`f >= 0.1`,
		`f in [0.1, 1.00000001, 1.00000002]`,
		`f == 1.00000001 and f == 1.00000002`,
		`f == 1.00000001 or f == 1.00000002`,
		`f == 1.00000001 and f != 1.00000002`,
		`f in [1.0, 1.00000001] and f != 1.0`,
		`f in [1.00000001, 2.00000001] or f != 1.0`,
		`f == 1e-50`,
		`f == 1e40`,
		`(f == 0.1 and pk > 0) or (f == 0.1 and pk < 8)`,
	} {
		t.Run(query, func(t *testing.T) {
			source, err := parser.ParseExpr(helper, query, nil)
			require.NoError(t, err)
			before := proto.Clone(source)
			validations := 0
			validate := func(*planpb.Expr) error { validations++; return nil }
			candidate, err := orchestration.Optimize(source, helper, validate)
			require.Nil(t, candidate)
			require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
			require.ErrorContains(t, err, "predicate orchestration: import")
			require.ErrorContains(t, err, "floating literal exceeds contextual width")
			require.Same(t, source, orchestration.Apply(source, helper, validate))
			require.Zero(t, validations)
			require.True(t, proto.Equal(before, source))
		})
	}
}
