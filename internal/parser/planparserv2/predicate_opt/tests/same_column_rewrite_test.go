package tests

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/prototext"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	parser "github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// sameColumnRewriteCases is the same-column rewrite corpus: input predicate →
// expected rewrite, covering IN/NOT IN and exclusion merging, and equality/range
// simplification, on integer and VARCHAR columns (nullable and non-nullable).
// A nonempty reason marks a case the production pipeline does not yet produce;
// those subtests parse both predicates and skip the shape assertion.
var sameColumnRewriteCases = []struct {
	name, input, expected, reason string
}{
	{"case_01", "Int64Field IN [3,1,2,1] AND Int64Field NOT IN [9,8]", "Int64Field IN [1,2,3]", ""},
	{"case_02", "Int64Field NOT IN [4,2,2] AND Int64Field IN [3,2,1]", "Int64Field IN [1,3]", ""},
	{"case_03", "Int64Field IN [2,1] AND Int64Field NOT IN [3,2,1]", "false", ""},
	{"case_04", "NullableInt64Field IN [3,2,1] AND NullableInt64Field NOT IN [2,4]", "NullableInt64Field IN [1,3]", ""},
	{"case_05", "Int64Field IN [1,2,3,4,5] AND (NullableInt64Field NOT IN [1,5] AND Int64Field NOT IN [2,6]) AND Int64Field NOT IN [3,7] AND Int64Field != 4", "Int64Field IN [1,5] AND NullableInt64Field NOT IN [1,5]", ""},
	{"case_06", "Int64Field == 7 AND Int64Field NOT IN [9,8]", "Int64Field == 7", ""},
	{"case_07", "Int64Field IN [7] AND Int64Field NOT IN [9,7]", "false", ""},
	{"case_08", "Int64Field == 7 AND Int64Field != 8", "Int64Field == 7", ""},
	{"case_09", "Int64Field NOT IN [2,1] AND Int64Field NOT IN [3,2]", "Int64Field <= 0 OR Int64Field >= 4", ""},
	{"case_10", "Int64Field NOT IN [2,1] AND Int64Field != 3", "Int64Field <= 0 OR Int64Field >= 4", ""},
	{"case_11", "Int64Field IN [1,2] OR Int64Field NOT IN [4,3,2]", "Int64Field <= 2 OR Int64Field >= 5", ""},
	{"case_12", "Int64Field == 2 OR Int64Field NOT IN [2,3]", "Int64Field != 3", ""},
	{"case_13", "Int64Field IN [2] OR Int64Field NOT IN [2,3,4]", "Int64Field <= 2 OR Int64Field >= 5", ""},
	{"case_14", "NullableInt64Field == 2 OR NullableInt64Field IN [1,3] OR NullableInt64Field NOT IN [1,2,3,4]", "NullableInt64Field != 4", ""},
	{"case_15", "Int64Field == 2 OR Int64Field NOT IN [2]", "true", ""},
	{"case_16", "NullableInt64Field IN [1,2] OR NullableInt64Field NOT IN [2,3]", "NullableInt64Field != 3", ""},
	{"case_17", "Int64Field IN [1,2,3] OR Int64Field NOT IN [3,2]", "true", ""},
	{"case_18", "Int64Field NOT IN [3,2,1] OR Int64Field NOT IN [4,3,2]", "Int64Field <= 1 OR Int64Field >= 4", ""},
	{"case_19", "Int64Field NOT IN [1,2] OR Int64Field NOT IN [3,4]", "true", ""},
	{"case_20", "Int64Field NOT IN [1,2,3] OR Int64Field NOT IN [2,3,4] OR Int64Field IN [1,2]", "Int64Field != 3", ""},
	{"case_21", "VarCharField IN [\"z\",\"b\",\"a\"] AND VarCharField NOT IN [\"z\",\"x\",\"z\"]", "VarCharField IN [\"a\",\"b\"]", ""},
	{"case_22", "VarCharField == \"B\" AND VarCharField NOT IN [\"b\",\"c\"]", "VarCharField == \"B\"", ""},
	{"case_23", "VarCharField == \"\" AND VarCharField NOT IN [\"a\",\"\"]", "false", ""},
	{"case_24", "VarCharField NOT IN [\"b\",\"a\"] AND VarCharField NOT IN [\"c\",\"b\"]", "VarCharField NOT IN [\"a\",\"b\",\"c\"]", ""},
	{"case_25", "VarCharField NOT IN [\"c\",\"b\",\"a\"] OR VarCharField NOT IN [\"d\",\"c\",\"b\"]", "VarCharField NOT IN [\"b\",\"c\"]", ""},
	{"case_26", "VarCharField NOT IN [\"a\",\"b\",\"c\"] OR VarCharField NOT IN [\"b\",\"c\",\"d\"] OR VarCharField IN [\"a\",\"b\"]", "VarCharField != \"c\"", ""},
	{"case_27", "VarCharField == \"b\" OR VarCharField NOT IN [\"b\",\"c\"]", "VarCharField != \"c\"", ""},
	{"case_28", "VarCharField NOT IN [\"a\",\"b\"] OR VarCharField NOT IN [\"c\",\"d\"]", "true", ""},
	{"case_29", "NullableVarCharField IN [\"a\",\"b\",\"d\"] AND NullableVarCharField NOT IN [\"b\",\"c\"]", "NullableVarCharField IN [\"a\",\"d\"]", ""},
	{"case_30", "NullableVarCharField IN [\"a\",\"b\"] OR NullableVarCharField NOT IN [\"b\",\"c\"]", "NullableVarCharField != \"c\"", ""},
	{"case_31", "Int64Field == 7 OR Int64Field > 3", "Int64Field >= 4", ""}, // Typed reconstruction normalizes the integer endpoint.
	{"case_32", "Int64Field == 7 OR Int64Field > 7", "Int64Field >= 7", ""},
	{"case_33", "Int64Field == 7 OR Int64Field >= 8", "Int64Field >= 7", ""},
	{"case_34", "Int64Field == 7 OR Int64Field < 7", "Int64Field <= 7", ""},
	{"case_35", "Int64Field == 7 OR Int64Field <= 6", "Int64Field <= 7", ""},
	{"case_36", "Int64Field == 7 OR 8 <= Int64Field <= 10", "7 <= Int64Field <= 10", ""},
	{"case_37", "Int64Field == 7 OR 7 < Int64Field < 10", "7 <= Int64Field <= 9", ""}, // Equivalent inclusive integer endpoint.
	{"case_38", "Int64Field == 7 OR Int64Field == 6 OR Int64Field >= 8", "Int64Field >= 6", ""},
	{"case_39", "Int64Field IN [7] OR Int64Field >= 8", "Int64Field >= 7", ""},
	{"case_40", "NullableInt64Field == 7 OR NullableInt64Field >= 8", "NullableInt64Field >= 7", ""},
	{"case_41", "Int64Field < 7 OR Int64Field == 7 OR Int64Field > 7", "true", ""},
	{"case_42", "Int64Field == 7 AND Int64Field > 3", "Int64Field == 7", ""},
	{"case_43", "Int64Field > 10 AND Int64Field == 7", "false", ""},
	{"case_44", "Int64Field <= 7 AND Int64Field == 7", "Int64Field == 7", ""},
	{"case_45", "Int64Field == 7 AND Int64Field < 7", "false", ""},
	{"case_46", "3 < Int64Field <= 7 AND Int64Field == 7", "Int64Field == 7", ""},
	{"case_47", "Int64Field == 7 AND 3 < Int64Field < 7", "false", ""},
	{"case_48", "Int64Field IN [7] AND Int64Field > 3 AND Int64Field < 10", "Int64Field == 7", ""},
	{"case_49", "Int64Field == 7 AND Int64Field == 8", "false", ""},
	{"case_50", "Int64Field == 7 AND Int64Field == 8 AND Int64Field == 9", "false", ""},
	{"case_51", "NullableInt64Field == 7 AND NullableInt64Field >= 7", "NullableInt64Field == 7", ""},
	{"case_52", "VarCharField == \"aa\" AND \"a\" <= VarCharField < \"b\"", "VarCharField == \"aa\"", ""},
	{"case_53", "VarCharField == \"b\" AND VarCharField < \"b\"", "false", ""},
	{"case_54", "NullableVarCharField == \"aa\" AND NullableVarCharField < \"b\"", "NullableVarCharField == \"aa\"", ""},
	{"case_55", "VarCharField == \"aa\" OR VarCharField < \"b\"", "VarCharField < \"b\"", ""},
	{"case_56", "VarCharField == \"b\" OR VarCharField < \"b\"", "VarCharField <= \"b\"", ""},
	{"case_57", "VarCharField == \"b\" OR \"b\" < VarCharField <= \"z\"", "\"b\" <= VarCharField <= \"z\"", ""},
	{"case_58", "VarCharField == \"b\" OR VarCharField < \"b\" OR VarCharField > \"b\"", "true", ""},
}

// TestSameColumnRewriteCorpus drives every same-column rewrite through the
// full serving pipeline (native rewriter + predicate optimizer, exactly what
// ParseExpr applies in production) and asserts the optimized shape equals the
// optimized parse of the expected predicate.
func TestSameColumnRewriteCorpus(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	serving := &params.ProxyCfg.EnablePredicateOptimization
	old := serving.GetValue()
	t.Cleanup(func() { require.NoError(t, params.Save(serving.Key, old)) })
	require.NoError(t, params.Save(serving.Key, "true"))

	schema := &schemapb.CollectionSchema{Name: "same_column_rewrite", Fields: []*schemapb.FieldSchema{
		{FieldID: 101, Name: "Int64Field", DataType: schemapb.DataType_Int64},
		{FieldID: 102, Name: "VarCharField", DataType: schemapb.DataType_VarChar},
		{FieldID: 107, Name: "NullableInt64Field", DataType: schemapb.DataType_Int64, Nullable: true},
		{FieldID: 108, Name: "NullableVarCharField", DataType: schemapb.DataType_VarChar, Nullable: true},
	}}
	helper, err := typeutil.CreateSchemaHelper(schema)
	require.NoError(t, err)

	for _, tc := range sameColumnRewriteCases {
		t.Run(tc.name, func(t *testing.T) {
			input, err := parser.ParseExpr(helper, tc.input, nil)
			require.NoError(t, err)
			expected, err := parser.ParseExpr(helper, tc.expected, nil)
			require.NoError(t, err)
			if tc.reason != "" {
				t.Skip(tc.reason)
			}
			require.True(t, proto.Equal(input, expected),
				"input=%q\ncandidate=%s\nexpected=%s",
				tc.input, prototext.Format(input), prototext.Format(expected))
		})
	}
}
