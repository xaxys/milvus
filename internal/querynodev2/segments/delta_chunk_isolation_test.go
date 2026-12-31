// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package segments

import (
	"context"
	"io"
	"testing"

	"github.com/apache/arrow/go/v17/arrow"
	"github.com/apache/arrow/go/v17/arrow/array"
	"github.com/apache/arrow/go/v17/arrow/memory"
	"github.com/bytedance/mockey"
	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/require"
	"go.uber.org/atomic"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/querynodev2/segments/state"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/internal/util/segcore"
	"github.com/milvus-io/milvus/internal/util/segcore/loadresource"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexcgopb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

type recordingChunkDeltaSegment struct {
	Segment
	id           int64
	collectionID int64
	watermark    uint64
	chunkRows    []int64
	firstPtr     *storage.DeltaData
	reusedPtr    bool
	failOnChunk  int
}

func (s *recordingChunkDeltaSegment) ID() int64                  { return s.id }
func (s *recordingChunkDeltaSegment) Collection() int64          { return s.collectionID }
func (s *recordingChunkDeltaSegment) LastDeltaTimestamp() uint64 { return s.watermark }

func (s *recordingChunkDeltaSegment) LoadDeltaData(_ context.Context, deltaData *storage.DeltaData) error {
	if s.firstPtr == nil {
		s.firstPtr = deltaData
		s.reusedPtr = true
	} else if deltaData != s.firstPtr {
		s.reusedPtr = false
	}
	s.chunkRows = append(s.chunkRows, deltaData.DeleteRowCount())
	if s.failOnChunk > 0 && len(s.chunkRows) == s.failOnChunk {
		return errors.New("injected chunk load failure")
	}
	for _, ts := range deltaData.DeleteTimestamps() {
		if ts > s.watermark {
			s.watermark = ts
		}
	}
	return nil
}

type fixedDeltaRecordReader struct {
	records []storage.Record
	idx     int
}

func (r *fixedDeltaRecordReader) Next() (storage.Record, error) {
	if r.idx >= len(r.records) {
		return nil, io.EOF
	}
	rec := r.records[r.idx]
	r.idx++
	return rec, nil
}

func (r *fixedDeltaRecordReader) Close() error { return nil }

func buildDeltaBatchRecord(t *testing.T, pks []int64, tss []int64) storage.Record {
	t.Helper()
	arrowSchema := arrow.NewSchema([]arrow.Field{
		{Name: "pk", Type: arrow.PrimitiveTypes.Int64},
		{Name: "ts", Type: arrow.PrimitiveTypes.Int64},
	}, nil)
	b := array.NewRecordBuilder(memory.DefaultAllocator, arrowSchema)
	defer b.Release()
	b.Field(0).(*array.Int64Builder).AppendValues(pks, nil)
	b.Field(1).(*array.Int64Builder).AppendValues(tss, nil)
	return storage.NewSimpleArrowRecord(b.NewRecord(), map[storage.FieldID]int{0: 0, 1: 1})
}

func TestLoadDeltalogsChunkedStreaming(t *testing.T) {
	paramtable.Init()
	initcore.InitExecExpressionFunctionFactory()
	ctx := context.Background()

	// Each int64 row contributes 16 bytes (8B PK + 8B TS), so 32 bytes flushes every 2 rows.
	oldWindow := paramtable.Get().QueryNodeCfg.LoadFieldDataReadWindowSizeBytes.SwapTempValue("32")
	defer paramtable.Get().QueryNodeCfg.LoadFieldDataReadWindowSizeBytes.SwapTempValue(oldWindow)

	schema := &schemapb.CollectionSchema{
		Name: "docs",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		},
	}
	manager := NewManager()
	require.NoError(t, manager.Collection.PutOrRef(1, schema, nil, &querypb.LoadMetaInfo{
		LoadType:     querypb.LoadType_LoadCollection,
		CollectionID: 1,
	}))
	defer manager.Collection.Unref(1, 1)

	loader := &segmentLoader{manager: manager}

	patchReader := mockey.Mock(storage.NewDeltalogReader).To(
		func(context.Context, schemapb.DataType, []string, ...storage.RwOption) (storage.RecordReader, error) {
			return &fixedDeltaRecordReader{
				records: []storage.Record{
					buildDeltaBatchRecord(t, []int64{10, 20, 30, 40, 50}, []int64{100, 200, 300, 400, 500}),
				},
			}, nil
		},
	).Build()
	defer patchReader.UnPatch()

	seg := &recordingChunkDeltaSegment{id: 10, collectionID: 1}
	info := &querypb.SegmentLoadInfo{
		SegmentID:    10,
		CollectionID: 1,
		Deltalogs: []*datapb.FieldBinlog{{
			Binlogs: []*datapb.Binlog{{LogPath: "/tmp/delta1", EntriesNum: 5, TimestampTo: 500}},
		}},
	}

	require.NoError(t, loader.LoadDeltaLogsWithoutResource(ctx, seg, info))
	// 5 rows at 2 rows/chunk -> 2 full chunks of 2 rows + 1 trailing chunk of 1 row = 3 chunks.
	require.Equal(t, []int64{2, 2, 1}, seg.chunkRows)
	require.True(t, seg.reusedPtr, "chunked delta streaming must reuse a single DeltaData buffer via Reset")
	require.EqualValues(t, 500, seg.LastDeltaTimestamp())
}

func TestDeltaLoadStateCopyFromClearsEmptyAdoption(t *testing.T) {
	native := &readinessNativeSegment{}
	local := &LocalSegment{
		baseSegment:  baseSegment{loadInfo: atomic.NewPointer(&querypb.SegmentLoadInfo{SegmentID: 10})},
		rowNum:       atomic.NewInt64(100),
		fieldIndexes: typeutil.NewConcurrentMap[int64, *IndexedFieldInfo](),
		ptrLock:      state.NewLoadStateLock(state.LoadStateDataLoaded),
		csegment:     native,
	}
	// Stream watermark must remain monotonically preserved even when historical
	// delta state rolls back to an earlier empty-delta ReadState.
	local.advanceLastDeltaTimestamp([]typeutil.Timestamp{15})

	defer mockey.Mock(segcore.AdoptSealedReadState).Return(nil).Build().UnPatch()

	readV2 := &sealedReadState{Segment: local, parent: local, native: native}
	readV2.deltaState.recordLoadedPaths([]string{"_delta/d1.parquet", "_delta/d2.parquet"})
	readV2.deltaState.advanceTimestamp([]typeutil.Timestamp{200})

	require.NoError(t, local.AdoptReadState(readV2))
	require.True(t, local.deltaState.hasLoadedPath("_delta/d1.parquet"))
	require.True(t, local.deltaState.hasLoadedPath("_delta/d2.parquet"))
	require.EqualValues(t, 200, local.LastDeltaTimestamp())

	// Adopting an older empty-delta ReadState must clear both loadedPaths and
	// historical delta watermark on Go side to match C++ PublishedSegmentState.
	readV1Empty := &sealedReadState{Segment: local, parent: local, native: native}
	require.NoError(t, local.AdoptReadState(readV1Empty))
	require.False(t, local.deltaState.hasLoadedPath("_delta/d1.parquet"))
	require.False(t, local.deltaState.hasLoadedPath("_delta/d2.parquet"))
	require.Zero(t, local.deltaState.LastTimestamp())
	require.EqualValues(t, 15, local.LastDeltaTimestamp())
}

func TestAdmitNativePlanCapsV3StreamingDeltasAndBoundsReaderBuffer(t *testing.T) {
	paramtable.Init()
	const windowBytes = int64(4 << 20)
	oldWindow := paramtable.Get().QueryNodeCfg.LoadFieldDataReadWindowSizeBytes.SwapTempValue("4194304")
	defer paramtable.Get().QueryNodeCfg.LoadFieldDataReadWindowSizeBytes.SwapTempValue(oldWindow)

	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		},
	}

	loader := newResourceTestLoader(t, true)
	var reserved []LoadResource
	defer mockey.Mock(tryReserveLoadingResource).To(func(r LoadResource) bool {
		reserved = append(reserved, r)
		return true
	}).Build().UnPatch()
	defer mockey.Mock(releaseLoadingResource).To(func(LoadResource) {}).Build().UnPatch()

	const (
		numRows    = int64(100_000)
		hugeDelta  = int64(512 << 20)
		nativeBase = uint64(1024)
	)
	info := &querypb.SegmentLoadInfo{
		SegmentID:      20,
		CollectionID:   1,
		Level:          datapb.SegmentLevel_L1,
		NumOfRows:      numRows,
		StorageVersion: storage.StorageV3,
		ManifestPath:   "base/_metadata/manifest-2.avro",
		Deltalogs: []*datapb.FieldBinlog{{
			Binlogs: []*datapb.Binlog{{LogID: 7, EntriesNum: 2_000_000, MemorySize: hugeDelta}},
		}},
		Stats: &datapb.Statistics{
			DeleteNumRows:   2_000_000,
			DeltaBinlogSize: hugeDelta,
		},
	}
	plan := &segcore.SegmentLoadPlan{NativeLoading: loadresource.SegmentResourceUsage{MemoryBytes: nativeBase}}
	wantCappedDelta := uint64(windowBytes)*10 + uint64(numRows)*40

	for _, mode := range []pkLoadMode{skipPK, reusePK} {
		admission, err := loader.admitNativePlan(t.Context(), schema, info, plan, mode, 0)
		require.NoError(t, err)
		require.NotNil(t, admission)
		admission.Release()
	}
	require.Equal(t, []LoadResource{
		{MemorySize: nativeBase + wantCappedDelta},
		{MemorySize: nativeBase + wantCappedDelta},
	}, reserved)

	// Verify V3 manifest deltalog loading forwards LoadFieldDataReadWindowSizeBytes
	// to storage.NewDeltalogReader so PackedRecordBatchReader bounds row-group buffering.
	manager := NewManager()
	require.NoError(t, manager.Collection.PutOrRef(1, schema, nil, &querypb.LoadMetaInfo{
		LoadType:     querypb.LoadType_LoadCollection,
		CollectionID: 1,
	}))
	defer manager.Collection.Unref(1, 1)

	var gotPaths []string
	var gotBufferSize int64
	defer mockey.Mock(packed.GetDeltaLogPathsFromManifest).Return([]string{"base/_delta/1.parquet"}, nil).Build().UnPatch()
	defer mockey.Mock(packed.NewPackedReaderWithExtfs).To(
		func(filePaths []string, _ *arrow.Schema, bufferSize int64, _ *indexpb.StorageConfig, _ *indexcgopb.StoragePluginContext, _ packed.ExternalReaderContext, _ ...packed.ReaderOption) (*packed.PackedReader, error) {
			gotPaths = append([]string(nil), filePaths...)
			gotBufferSize = bufferSize
			return &packed.PackedReader{}, nil
		},
	).Build().UnPatch()

	seg := &recordingChunkDeltaSegment{id: 20, collectionID: 1}
	streamLoader := &segmentLoader{manager: manager}
	require.NoError(t, streamLoader.LoadDeltaLogsWithoutResource(t.Context(), seg, info))
	require.Equal(t, []string{"base/_delta/1.parquet"}, gotPaths)
	require.EqualValues(t, windowBytes, gotBufferSize)
}
