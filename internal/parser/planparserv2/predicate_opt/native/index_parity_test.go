package native

import (
	"context"
	"math"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	builtin "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/orchestration"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/indexcgowrapper"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/internal/util/segcore"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/objectstorage"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexcgopb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/segcorepb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestPredicateNativeScalarIndexParity(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	root := nativeStorageRoot
	settings := []*paramtable.ParamItem{
		&params.CommonCfg.StorageType, &params.LocalStorageCfg.Path,
		&params.ProxyCfg.EnablePredicateOptimization,
		&params.CommonCfg.EnabledOptimizeExpr,
	}
	values := []string{"local", root, "false", "false"}
	for i, setting := range settings {
		old := setting.SwapTempValue(values[i])
		t.Cleanup(func() { setting.SwapTempValue(old) })
	}
	initcore.InitExecExpressionFunctionFactory()
	require.NoError(t, initcore.InitLocalChunkManager(filepath.Join(root, typeutil.QueryNodeRole)))
	require.NoError(t, initcore.InitRemoteChunkManager(params))
	require.NoError(t, initcore.InitLocalArrowFileSystem(root))
	require.NoError(t, initcore.InitMmapManager(params, 1))
	require.NoError(t, initcore.InitTieredStorage(params))

	t.Run("int64", func(t *testing.T) {
		field := &storage.Int64FieldData{Data: []int64{math.MinInt64, 0, 1, 2, 9007199254740992, 9007199254740993, math.MaxInt64, 0}, Nullable: true, ValidData: []bool{true, true, true, true, true, true, true, false}}
		checkIndexedPredicates(t, 802, schemapb.DataType_Int64, field, []indexPredicate{
			{"negated equality", "not (x == 1)", []int64{0, 1, 3, 4, 5, 6}, []int64{2}},
			{"in_predicate", "x in [1] and x in [1, 2]", []int64{2}, []int64{0, 1, 3, 4, 5, 6}},
			{"nullable guard", "x is null or x > 1", []int64{3, 4, 5, 6, 7}, []int64{0, 1, 2}},
			{"large integers", "x > 9007199254740992 and x != 9223372036854775807", []int64{5}, []int64{0, 1, 2, 3, 4, 6}},
		})
	})
	t.Run("varchar", func(t *testing.T) {
		field := &storage.StringFieldData{
			Data: []string{"b", "a", "c", "", "b", "c", "a", ""}, DataType: schemapb.DataType_VarChar,
			Nullable: true, ValidData: []bool{true, true, true, true, true, true, true, false},
		}
		checkIndexedPredicates(t, 830, schemapb.DataType_VarChar, field, []indexPredicate{
			{"repeated strings", `x in ["b", "a", "b"]`, []int64{0, 1, 4, 6}, []int64{2, 3, 5}},
		})
	})
	t.Run("bool", func(t *testing.T) {
		field := &storage.BoolFieldData{
			Data:     []bool{true, false, false, true, true, false, true, false},
			Nullable: true, ValidData: []bool{true, true, true, true, true, true, true, false},
		}
		checkIndexedPredicates(t, 840, schemapb.DataType_Bool, field, []indexPredicate{
			{"repeated booleans", "x in [true, false, true]", []int64{0, 1, 2, 3, 4, 5, 6}, nil},
		})
	})
	t.Run("json", func(t *testing.T) {
		field := &storage.JSONFieldData{
			Data:     [][]byte{[]byte(`{"a":"v"}`), []byte(`{"a":"other"}`), []byte(`{}`), []byte(`{"a":null}`), []byte(`{"a":1}`), []byte(`{"a":[]}`), []byte(`{"a":false}`), nil},
			Nullable: true, ValidData: []bool{true, true, true, true, true, true, true, false},
		}
		checkIndexedPredicates(t, 820, schemapb.DataType_JSON, field, []indexPredicate{
			{"repeated strings", `x["a"] in ["v", "a", "v"]`, []int64{0}, []int64{1}},
			{"singleton term", `x["a"] in ["v"]`, []int64{0}, []int64{1}},
			{"equality", `x["a"] == "v"`, []int64{0}, []int64{1}},
		})
	})
}

type indexPredicate struct {
	name, text          string
	trueRows, falseRows []int64
}

func checkIndexedPredicates(t *testing.T, id int64, kind schemapb.DataType, fieldData storage.FieldData, tests []indexPredicate) {
	t.Helper()
	schema := &schemapb.CollectionSchema{Name: "predicate_index", Fields: []*schemapb.FieldSchema{
		{FieldID: 0, Name: "RowID", DataType: schemapb.DataType_Int64},
		{FieldID: 1, Name: "Timestamp", DataType: schemapb.DataType_Int64},
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, Name: "x", DataType: kind, Nullable: true},
	}}
	if kind == schemapb.DataType_VarChar {
		schema.Fields[3].TypeParams = []*commonpb.KeyValuePair{{Key: common.MaxLengthKey, Value: "64"}}
	}
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)
	ctx := context.Background()
	root := nativeStorageRoot
	manager := storage.NewLocalChunkManager(objectstorage.RootPath(root))
	data := &storage.InsertData{Data: map[int64]storage.FieldData{
		0:   &storage.Int64FieldData{Data: []int64{0, 1, 2, 3, 4, 5, 6, 7}},
		1:   &storage.Int64FieldData{Data: []int64{1, 1, 1, 1, 1, 1, 1, 1}},
		100: &storage.Int64FieldData{Data: []int64{0, 1, 2, 3, 4, 5, 6, 7}},
		101: fieldData,
	}}
	binlogs, _, err := mock_segcore.SaveBinLogWithData(ctx, id, 1, id, data, schema, manager)
	require.NoError(t, err)
	var fieldPath string
	// Omitting the scalar binlog makes the fallback column all NULL, so non-NULL matches require the index.
	var loadedBinlogs []*datapb.FieldBinlog
	for _, field := range binlogs {
		if field.GetFieldID() == 101 {
			require.Len(t, field.GetBinlogs(), 1)
			fieldPath = field.GetBinlogs()[0].GetLogPath()
		} else {
			loadedBinlogs = append(loadedBinlogs, field)
		}
	}
	require.NotEmpty(t, fieldPath)
	indexParams := []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: "INVERTED"}, {Key: common.LoadPriorityKey, Value: "HIGH"}}
	if kind == schemapb.DataType_JSON {
		indexParams = append(indexParams, &commonpb.KeyValuePair{Key: common.JSONPathKey, Value: "/a"}, &commonpb.KeyValuePair{Key: common.JSONCastTypeKey, Value: "VARCHAR"})
	}
	engine := segcore.GetIndexEngineInfo()
	index, err := indexcgowrapper.CreateIndex(ctx, &indexcgopb.BuildIndexInfo{
		BuildID: id, CollectionID: id, PartitionID: 1, SegmentID: id, NumRows: 8,
		CurrentIndexVersion: engine.CurrentIndexVersion, CurrentScalarIndexVersion: common.CurrentScalarIndexEngineVersion,
		FieldSchema: schema.Fields[3], InsertFiles: []string{fieldPath}, IndexParams: indexParams,
		StorageConfig: &indexcgopb.StorageConfig{StorageType: "local", RootPath: root},
	})
	require.NoError(t, err)
	defer index.Delete()
	stats, err := index.UpLoad()
	require.NoError(t, err)
	var indexPaths []string
	var indexSize int64
	for _, file := range stats.GetSerializedIndexInfos() {
		indexPaths = append(indexPaths, file.GetFileName())
		indexSize += file.GetFileSize()
	}
	require.NotEmpty(t, indexPaths)
	collection, err := segcore.CreateCCollection(&segcore.CreateCCollectionRequest{
		CollectionID: id, Schema: schema,
		IndexMeta: &segcorepb.CollectionIndexMeta{IndexMetas: []*segcorepb.FieldIndexMeta{{CollectionID: id, FieldID: 101, IndexParams: indexParams}}},
	})
	require.NoError(t, err)
	defer collection.Release()
	loadInfo := &querypb.SegmentLoadInfo{
		CollectionID: id, PartitionID: 1, SegmentID: id, NumOfRows: 8, BinlogPaths: loadedBinlogs,
		IndexInfos: []*querypb.FieldIndexInfo{{
			FieldID: 101, BuildID: id, IndexParams: indexParams,
			IndexFilePaths: indexPaths, IndexSize: indexSize, NumRows: 8,
			CurrentIndexVersion: engine.CurrentIndexVersion, CurrentScalarIndexVersion: common.CurrentScalarIndexEngineVersion,
		}},
	}
	segment, err := segcore.CreateCSegment(&segcore.CreateCSegmentRequest{
		Collection: collection, SegmentID: id, SegmentType: segcore.SegmentTypeSealed, LoadInfo: loadInfo,
	})
	require.NoError(t, err)
	defer segment.Release()
	require.NoError(t, segment.Load(ctx))

	// Run the same predicates on the original rows without an index, as well
	// as on the index-only segment and the all-NULL control below.
	rawInfo := proto.CloneOf(loadInfo)
	rawInfo.SegmentID = id + 2
	rawInfo.IndexInfos = nil
	rawInfo.BinlogPaths = binlogs
	raw, err := segcore.CreateCSegment(&segcore.CreateCSegmentRequest{
		Collection: collection, SegmentID: rawInfo.SegmentID, SegmentType: segcore.SegmentTypeSealed, LoadInfo: rawInfo,
	})
	require.NoError(t, err)
	defer raw.Release()
	require.NoError(t, raw.Load(ctx))

	validate := func(predicate *planpb.Expr) error {
		plan, err := newNativePlan(collection, predicate)
		if err == nil {
			plan.Delete()
		}
		return err
	}
	controlInfo := proto.Clone(loadInfo).(*querypb.SegmentLoadInfo)
	controlInfo.SegmentID = id + 1
	controlInfo.IndexInfos = nil
	control, err := segcore.CreateCSegment(&segcore.CreateCSegmentRequest{
		Collection: collection, SegmentID: id + 1, SegmentType: segcore.SegmentTypeSealed, LoadInfo: controlInfo,
	})
	require.NoError(t, err)
	defer control.Release()
	require.NoError(t, control.Load(ctx))
	isNull, err := planparserv2.ParseExpr(helper, "x is null", nil)
	require.NoError(t, err)
	require.Equal(t, []int64{0, 1, 2, 3, 4, 5, 6, 7}, retrieveNative(t, collection, control, isNull))
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			source, err := planparserv2.ParseExpr(helper, test.text, nil)
			require.NoError(t, err)
			candidate, err := builtin.Optimize(source, helper, validate)
			require.NoError(t, err)
			for name, plan := range map[string]*planpb.Expr{"original": source, "built-in": candidate} {
				require.NotNil(t, plan, name)
				require.Equal(t, test.trueRows, retrieveNative(t, collection, raw, plan), "%s raw true", name)
				require.Equal(t, test.trueRows, retrieveNative(t, collection, segment, plan), "%s true", name)
				negated := &planpb.Expr{Expr: &planpb.Expr_UnaryExpr{UnaryExpr: &planpb.UnaryExpr{Op: planpb.UnaryExpr_Not, Child: plan}}}
				require.Equal(t, test.falseRows, retrieveNative(t, collection, raw, negated), "%s raw false", name)
				require.Equal(t, test.falseRows, retrieveNative(t, collection, segment, negated), "%s false", name)
			}
		})
	}
}
