package segments

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/util/indexparamcheck"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
)

func TestComposeIndexMeta(t *testing.T) {
	ctx := context.Background()
	schema := mock_segcore.GenTestCollectionSchema("test", schemapb.DataType_Int64, false)
	indexInfos := mock_segcore.GenTestIndexInfoList(1, schema)

	meta := ComposeIndexMeta(ctx, indexInfos, schema)
	require.NotNil(t, meta)
	require.NotEmpty(t, meta.GetIndexMetas())
	require.Greater(t, meta.GetMaxIndexRowCount(), int64(0))
}

func TestIndexedFieldHasRawData(t *testing.T) {
	for _, idxType := range []string{
		indexparamcheck.IndexSTLSORT,
		indexparamcheck.IndexAsceneding,
		indexparamcheck.IndexTRIE,
		indexparamcheck.IndexTrie,
		indexparamcheck.IndexMarisaTrie,
	} {
		require.True(t, IndexedFieldHasRawData(nil, &IndexedFieldInfo{
			IndexInfo: &querypb.FieldIndexInfo{
				FieldID:     101,
				IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: idxType}},
			},
		}), idxType)
	}
	for _, idxType := range []string{
		indexparamcheck.IndexINVERTED,
		indexparamcheck.IndexBitmap,
		indexparamcheck.IndexHybrid,
		indexparamcheck.IndexNGRAM,
		indexparamcheck.IndexFMINDEX,
		indexparamcheck.IndexRTREE,
		"MARISA_TRIE",
	} {
		require.False(t, IndexedFieldHasRawData(nil, &IndexedFieldInfo{
			IndexInfo: &querypb.FieldIndexInfo{
				FieldID:     101,
				IndexParams: []*commonpb.KeyValuePair{{Key: common.IndexTypeKey, Value: idxType}},
			},
		}), idxType)
	}
}
