package translation

import (
	"testing"

	"github.com/lie-yan/predicate-optimization/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/parameterutil"
)

func TestVarCharBoundCompatibility(t *testing.T) {
	for _, tc := range []struct {
		name, bound string
		valid       bool
	}{
		{"plain", "32", true},
		{"signed positive", "+32", true},
		{"missing", "", false},
		{"zero", "0", false},
		{"negative", "-32", false},
		{"malformed", "bad", false},
		{"signed overflow", "9223372036854775808", false},
		{"unsigned overflow", "18446744073709551616", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tr, _, cols := operandFixture(t)
			field, supported, err := tr.view.CheckColumn(cols[9])
			require.NoError(t, err)
			require.True(t, supported)
			field.TypeParams = nil
			if tc.name != "missing" {
				field.TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: tc.bound}}
			}
			before := proto.Clone(field)
			defer func() { require.True(t, proto.Equal(before, field), "borrowed schema changed") }()
			// The shared schema reader accepts signed positive decimal spellings.
			upstream, upstreamErr := parameterutil.GetMaxLength(field)
			if tc.valid {
				require.NoError(t, upstreamErr)
				require.Equal(t, int64(32), upstream)
			}
			if tc.name == "signed overflow" || tc.name == "unsigned overflow" {
				require.Error(t, upstreamErr)
			}
			operand, reason, err := tr.readFieldOperand(cols[9])
			if !tc.valid {
				assert.Error(t, err)
				assert.Nil(t, operand.typ, "invalid schema bound must not yield a Type")
				return
			}
			require.NoError(t, err)
			require.Equal(t, noLimitation, reason)
			typ, ok := operand.typ.(*types.VarCharType)
			require.True(t, ok)
			bound, bounded := typ.MaxBytes()
			require.True(t, bounded)
			require.Equal(t, uint64(32), bound)
			require.Equal(t, tr.primitives.BoolNonNull.Nullability(), typ.Nullability())
			for _, value := range []string{"", "éééééééééééééééé", "ééééééééééééééééé"} {
				literal := &planpb.GenericValue{Val: &planpb.GenericValue_StringVal{StringVal: value}}
				before := proto.Clone(literal)
				_, reason, err := tr.readLiteralOperand(literal, typ)
				require.NoError(t, err)
				if len(value) > 32 {
					require.Equal(t, excludedDomain, reason)
				} else {
					require.Equal(t, noLimitation, reason)
				}
				require.True(t, proto.Equal(before, literal))
			}
		})
	}
}
