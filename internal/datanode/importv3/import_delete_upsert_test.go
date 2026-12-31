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

package importv3

import (
	"context"
	"fmt"
	"path"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/pkindex/codec"
	"github.com/milvus-io/milvus/internal/pkindex/sst"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/internal/util/importutilv2"
	importcommon "github.com/milvus-io/milvus/internal/util/importutilv2/common"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/objectstorage"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	importv3pb "github.com/milvus-io/milvus/pkg/v3/proto/importv3pb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func TestPreImportV3DeleteProjectsPKOnlyAndSkipsExtraColumns(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Name:               "docs",
		EnableDynamicField: true,
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", IsPrimaryKey: true, AutoID: true, DataType: schemapb.DataType_Int64},
			{
				FieldID: 101, Name: "text", DataType: schemapb.DataType_VarChar,
				TypeParams: []*commonpb.KeyValuePair{{Key: common.MaxLengthKey, Value: "128"}},
			},
			{
				FieldID: 102, Name: "vec", DataType: schemapb.DataType_FloatVector,
				TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "4"}},
			},
			{FieldID: 103, Name: "sparse", DataType: schemapb.DataType_SparseFloatVector, IsFunctionOutput: true},
		},
		Functions: []*schemapb.FunctionSchema{{
			Name:           "bm25",
			Type:           schemapb.FunctionType_BM25,
			InputFieldIds:  []int64{101},
			OutputFieldIds: []int64{103},
		}},
	}

	for _, tc := range []struct {
		name    string
		path    string
		content string
		wantRow int64
	}{
		{
			name:    "csv_pk_plus_redundant_columns",
			path:    "delete.csv",
			content: "pk,extra_col,text\n10,ignored1,hello\n20,ignored2,world\n",
			wantRow: 2,
		},
		{
			name:    "json_pk_plus_redundant_columns",
			path:    "delete.json",
			content: `[{"pk": 100, "extra": "skip"}, {"pk": 200, "vec": [1,2,3,4]}]`,
			wantRow: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cm := mocks.NewChunkManager(t)
			cm.EXPECT().Reader(mock.Anything, mock.Anything).RunAndReturn(func(context.Context, string) (storage.FileReader, error) {
				return importcommon.NewMockReader(tc.content), nil
			})
			cm.EXPECT().Size(mock.Anything, mock.Anything).Return(int64(len(tc.content)), nil)

			req := &datapb.PreImportRequest{
				JobID: 1, TaskID: 2, CollectionID: 3,
				Schema:        schema,
				ImportFiles:   []*internalpb.ImportFile{{Id: 1, Paths: []string{tc.path}}},
				WriteMode:     internalpb.WriteMode_WRITE_MODE_DELETE,
				StorageConfig: &indexpb.StorageConfig{},
			}
			res, err := NewPreImportTask(req, cm, taskcommon.Resource{}).Execute(context.Background())
			require.NoError(t, err)
			stats := res.([]*datapb.ImportV3FileStats)
			require.Len(t, stats, 1)
			require.Equal(t, tc.wantRow, stats[0].GetTotalRows())
		})
	}
}

func pkOnlyFragmentSource(t *testing.T, ids []int64, pkSchema *schemapb.CollectionSchema) fragmentReaderFactory {
	t.Helper()
	data := &storage.InsertData{Data: map[int64]storage.FieldData{
		100: &storage.Int64FieldData{Data: append([]int64(nil), ids...)},
	}}
	return func() (storage.RecordReader, error) {
		return storage.NewInsertDataRecordReader(data, pkSchema)
	}
}

func readCommittedL0ManifestInt64PKs(t *testing.T, manifestPath string, cfg *indexpb.StorageConfig) ([]int64, []uint64) {
	t.Helper()
	ctx := context.Background()
	fields, err := packed.GetDeltaLogsFromManifestWithExtfs(manifestPath, cfg, packed.ExternalSpecContext{})
	require.NoError(t, err)
	var files []*datapb.Binlog
	for _, f := range fields {
		files = append(files, f.GetBinlogs()...)
	}
	require.NotEmpty(t, files)
	reader, err := storage.NewDeltalogReaderFromBinlogs(ctx, schemapb.DataType_Int64, files,
		storage.WithStorageConfig(cfg),
		storage.WithVersion(storage.StorageV3),
	)
	require.NoError(t, err)
	defer reader.Close()

	var pks []int64
	var tss []uint64
	require.NoError(t, storage.VisitDeltalog(ctx, reader, schemapb.DataType_Int64, func(batch *storage.DeleteBatch) error {
		for i, pk := range batch.Pks {
			pks = append(pks, pk.GetValue().(int64))
			tss = append(tss, batch.Tss[i])
		}
		return nil
	}))
	return pks, tss
}

func readCommittedL0ManifestVarCharPKs(t *testing.T, manifestPath string, cfg *indexpb.StorageConfig) ([]string, []uint64) {
	t.Helper()
	ctx := context.Background()
	fields, err := packed.GetDeltaLogsFromManifestWithExtfs(manifestPath, cfg, packed.ExternalSpecContext{})
	require.NoError(t, err)
	var files []*datapb.Binlog
	for _, f := range fields {
		files = append(files, f.GetBinlogs()...)
	}
	require.NotEmpty(t, files)
	reader, err := storage.NewDeltalogReaderFromBinlogs(ctx, schemapb.DataType_VarChar, files,
		storage.WithStorageConfig(cfg),
		storage.WithVersion(storage.StorageV3),
	)
	require.NoError(t, err)
	defer reader.Close()

	var pks []string
	var tss []uint64
	require.NoError(t, storage.VisitDeltalog(ctx, reader, schemapb.DataType_VarChar, func(batch *storage.DeleteBatch) error {
		for i, pk := range batch.Pks {
			pks = append(pks, pk.GetValue().(string))
			tss = append(tss, batch.Tss[i])
		}
		return nil
	}))
	return pks, tss
}

func readLocalPKSSTEntries(t *testing.T, cm storage.ChunkManager, remoteKey string) (keys [][]byte, vals [][]byte) {
	t.Helper()
	r, err := openRemoteSSTReader(context.Background(), cm, &importv3pb.SSTDescriptor{Path: remoteKey}, sstMinReadaheadBytes)
	require.NoError(t, err)
	defer r.Close()
	it, err := r.NewIter()
	require.NoError(t, err)
	defer it.Close()
	for ok := it.First(); ok; ok = it.Next() {
		keys = append(keys, append([]byte(nil), it.Key()...))
		vals = append(vals, append([]byte(nil), it.Value()...))
	}
	require.NoError(t, it.Error())
	return keys, vals
}

func writeCustomSST(t *testing.T, cm storage.ChunkManager, remoteKey string, keys [][]byte) *importv3pb.SSTDescriptor {
	t.Helper()
	dir := t.TempDir()
	w, err := sst.NewWriter(dir, 1, sst.WithNoFilter(), sst.WithBlockSize(tempSSTBlockSize), sst.WithAnchorCollector())
	require.NoError(t, err)
	var pkBytes int64
	for _, k := range keys {
		require.NoError(t, w.Add(k, nil))
		pkBytes += int64(len(k))
	}
	info, err := w.Close()
	require.NoError(t, err)
	localPath := filepath.Join(dir, sst.FileName(1))
	require.NoError(t, uploadTempSST(context.Background(), cm, remoteKey, localPath))
	return &importv3pb.SSTDescriptor{
		Path:            remoteKey,
		Rows:            int64(len(keys)),
		PkLogicalBytes:  pkBytes,
		CompressedBytes: info.Size,
		MinKey:          info.MinKey,
		MaxKey:          info.MaxKey,
	}
}

func TestExecuteImportPlanPKSSTOutput(t *testing.T) {
	initReshardPipelineParams(t)
	dir := t.TempDir()
	initcore.InitLocalArrowFileSystem(dir)
	cfg := &indexpb.StorageConfig{RootPath: dir, StorageType: "local"}
	cm := storage.NewLocalChunkManager(objectstorage.RootPath(dir))
	schema := importPlanTestSchema()
	pkOnly := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{schema.GetFields()[0]}}

	t.Run("delete_skip_l1_emits_deduplicated_pk_sst_and_projects_pk_only", func(t *testing.T) {
		sources := map[string]fragmentReaderFactory{
			"f1": pkOnlyFragmentSource(t, []int64{10, 20, 30}, pkOnly),
			"f2": pkOnlyFragmentSource(t, []int64{20, 30, 40}, pkOnly),
		}
		var projectedMu sync.Mutex
		var projectedFieldIDs [][]int64
		srcMock := mockey.Mock(storage.NewImportFragmentRecordReader).To(
			func(_ context.Context, spec storage.ImportFragmentReaderSpec, readerSchema *schemapb.CollectionSchema, _ ...storage.RwOption) (storage.RecordReader, error) {
				var ids []int64
				for _, f := range readerSchema.GetFields() {
					ids = append(ids, f.GetFieldID())
				}
				projectedMu.Lock()
				projectedFieldIDs = append(projectedFieldIDs, ids)
				projectedMu.Unlock()
				return sources[spec.Path]()
			},
		).Build()
		defer srcMock.UnPatch()

		req := &datapb.ImportTaskV3Request{
			JobId: 10, TaskId: 20, RunId: 1, Slot: 1,
			StorageConfig: cfg,
			Plan: &importv3pb.ImportTaskPlan{
				CollectionId:       1,
				PartitionId:        common.AllPartitionsID,
				Rows:               6,
				FanIn:              16,
				CollectionSchema:   schema,
				DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_DEDUP,
				SstWriter:          &importv3pb.SSTWriterSpec{EmitAnchors: true},
				Fragments: []*importv3pb.FragmentRef{
					{Path: "f1", Rows: 3},
					{Path: "f2", Rows: 3},
				},
			},
		}

		results, err := executeImportPlan(context.Background(), cm, req, req.GetPlan(), nil, 0)
		require.NoError(t, err)
		require.Len(t, results, 1)
		require.Equal(t, [][]int64{{100}, {100}}, projectedFieldIDs, "SST-only task without WriterSpec must project only primary key")
		require.EqualValues(t, 4, results[0].GetRows())
		require.Empty(t, results[0].GetManifestPath())
		desc := results[0].GetOutputSst()
		require.NotNil(t, desc)
		require.EqualValues(t, 4, desc.GetRows())
		require.Equal(t, codec.EncodeInt64PK(10), desc.GetMinKey())
		require.Equal(t, codec.EncodeInt64PK(40), desc.GetMaxKey())

		keys, vals := readLocalPKSSTEntries(t, cm, desc.GetPath())
		require.Len(t, keys, 4)
		for i, want := range []int64{10, 20, 30, 40} {
			got, decErr := codec.DecodeInt64PK(keys[i])
			require.NoError(t, decErr)
			require.Equal(t, want, got)
			require.Empty(t, vals[i])
		}
	})

	t.Run("upsert_l1_tees_ordered_pk_sst_with_ts_and_rowid_and_rejects_intra_task_duplicate", func(t *testing.T) {
		fragSchema := importutilv2.FragmentSchema(schema, false)
		writeRealFragment := func(relName string, pks []int64, notes []string, rowIDs []int64) string {
			fragPath := filepath.Join(dir, relName)
			w, err := newImportV3PackedRecordWriter("", []string{fragPath}, fragSchema, 64<<10, cfg, nil)
			require.NoError(t, err)
			rr, err := storage.NewInsertDataRecordReader(&storage.InsertData{
				Data: map[int64]storage.FieldData{
					100:               &storage.Int64FieldData{Data: pks},
					101:               &storage.StringFieldData{Data: notes},
					common.RowIDField: &storage.Int64FieldData{Data: rowIDs},
				},
			}, fragSchema)
			require.NoError(t, err)
			defer rr.Close()
			for {
				rec, nextErr := rr.Next()
				if nextErr != nil {
					break
				}
				require.NoError(t, w.Write(rec))
			}
			require.NoError(t, w.Close())
			return fragPath
		}

		frag1 := writeRealFragment("u_l1_f1.parquet", []int64{10, 30}, []string{"a", "c"}, []int64{1001, 1003})
		frag2 := writeRealFragment("u_l1_f2.parquet", []int64{20, 40}, []string{"b", "d"}, []int64{1002, 1004})
		writerSpec := defaultImportPlanWriterSpec(schema)
		writerSpec.StorageVersion = storage.StorageV3

		req := &datapb.ImportTaskV3Request{
			JobId: 13, TaskId: 23, RunId: 1, SegmentId: 9005, Slot: 1,
			LogRange:      &datapb.IDRange{Begin: 800, End: 900},
			StorageConfig: cfg,
			Plan: &importv3pb.ImportTaskPlan{
				CollectionId:       1,
				PartitionId:        10,
				Rows:               4,
				FanIn:              16,
				Writer:             writerSpec,
				CollectionSchema:   schema,
				DataTs:             555,
				DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT,
				SstWriter:          &importv3pb.SSTWriterSpec{EmitAnchors: true},
				Fragments: []*importv3pb.FragmentRef{
					{Path: frag1, Rows: 2},
					{Path: frag2, Rows: 2},
				},
			},
		}

		results, err := executeImportPlan(context.Background(), cm, req, req.GetPlan(), nil, 0)
		require.NoError(t, err)
		require.Len(t, results, 1)
		require.NotEmpty(t, results[0].GetManifestPath())
		desc := results[0].GetOutputSst()
		require.NotNil(t, desc)
		require.EqualValues(t, 4, desc.GetRows())
		require.EqualValues(t, 32, desc.GetPkLogicalBytes())

		keys, vals := readLocalPKSSTEntries(t, cm, desc.GetPath())
		require.Len(t, keys, 4)
		wantPKs := []int64{10, 20, 30, 40}
		for i := range wantPKs {
			gotPK, decErr := codec.DecodeInt64PK(keys[i])
			require.NoError(t, decErr)
			require.Equal(t, wantPKs[i], gotPK)
			require.Empty(t, vals[i], "Phase 1 PK SST entries must carry 0-byte values")
		}

		// Duplicate PK across fragments within the same task fails with ErrImportFailed.
		fragDup := writeRealFragment("u_l1_dup.parquet", []int64{20, 50}, []string{"x", "y"}, []int64{2001, 2002})
		req.TaskId = 24
		req.SegmentId = 9006
		req.LogRange = &datapb.IDRange{Begin: 900, End: 1000}
		req.Plan.Fragments = []*importv3pb.FragmentRef{{Path: frag1, Rows: 2}, {Path: frag2, Rows: 2}, {Path: fragDup, Rows: 2}}
		_, err = executeImportPlan(context.Background(), cm, req, req.GetPlan(), nil, 0)
		require.ErrorIs(t, err, merr.ErrImportFailed)
		require.ErrorContains(t, err, "duplicate primary key in import: 20")
	})
}

func TestExecuteReducePlanMergeRangeSplitDedupAndReject(t *testing.T) {
	initReshardPipelineParams(t)
	dir := t.TempDir()
	initcore.InitLocalArrowFileSystem(dir)
	cfg := &indexpb.StorageConfig{RootPath: dir, StorageType: "local"}
	cm := storage.NewLocalChunkManager(objectstorage.RootPath(dir))
	intSchema := importPlanTestSchema()
	varcharSchema := &schemapb.CollectionSchema{
		Name: "vdocs",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_VarChar, IsPrimaryKey: true},
		},
	}

	t.Run("deterministic_datanode_range_split_int64_and_empty_tail", func(t *testing.T) {
		// Write two anchored SSTs (25k keys each -> multiple 256 KiB anchors) with
		// overlapping keys [20000..24999] so TotalRanges=2 splits deterministically
		// on the worker with zero overlaps and zero missing keys.
		keys1 := make([][]byte, 0, 25000)
		for i := range int64(25000) {
			keys1 = append(keys1, codec.EncodeInt64PK(i))
		}
		keys2 := make([][]byte, 0, 25000)
		for i := int64(20000); i < 45000; i++ {
			keys2 = append(keys2, codec.EncodeInt64PK(i))
		}
		sst1 := writeCustomSST(t, cm, path.Join(dir, "sst", "r1.sst"), keys1)
		sst2 := writeCustomSST(t, cm, path.Join(dir, "sst", "r2.sst"), keys2)

		var allPKs []int64
		for rIdx := range int32(2) {
			res, err := executeReducePlan(context.Background(), cm, &datapb.ReduceTaskRequest{
				JobId: 100, TaskId: int64(rIdx + 1), RunId: 1, SegmentId: int64(9101 + rIdx),
				LogRange: &datapb.IDRange{Begin: int64(rIdx + 1), End: int64(rIdx + 2)},
				Slot:     1, StorageConfig: cfg,
			}, &importv3pb.ReduceTaskPlan{
				CollectionId: 1, PartitionId: common.AllPartitionsID, CollectionSchema: intSchema,
				Inputs: []*importv3pb.SSTDescriptor{sst1, sst2}, DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_DEDUP,
				RangeIndex: rIdx, TotalRanges: 2, EmitL0: true,
			}, nil, 0)
			require.NoError(t, err)
			require.Positive(t, res.GetRows())
			pks, tss := readCommittedL0ManifestInt64PKs(t, res.GetManifestPath(), cfg)
			require.Equal(t, int(res.GetRows()), len(pks))
			for _, ts := range tss {
				require.Zero(t, ts)
			}
			allPKs = append(allPKs, pks...)
		}
		require.Len(t, allPKs, 45000)
		for i := range 45000 {
			require.Equal(t, int64(i), allPKs[i])
		}

		// When TotalRanges exceeds distinct anchors (e.g. tiny SST with 1 anchor, R=4),
		// tail slice r=3 is deterministically empty (Rows=0, empty manifest, nil stats).
		tiny := writeCustomSST(t, cm, path.Join(dir, "sst", "tiny.sst"), [][]byte{
			codec.EncodeInt64PK(1),
			codec.EncodeInt64PK(2),
		})
		resEmpty, err := executeReducePlan(context.Background(), cm, &datapb.ReduceTaskRequest{
			JobId: 100, TaskId: 3, RunId: 1, SegmentId: 9103, LogRange: &datapb.IDRange{Begin: 3, End: 4},
			Slot: 1, StorageConfig: cfg,
		}, &importv3pb.ReduceTaskPlan{
			CollectionId: 1, PartitionId: common.AllPartitionsID, CollectionSchema: intSchema,
			Inputs: []*importv3pb.SSTDescriptor{tiny}, DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_DEDUP,
			RangeIndex: 3, TotalRanges: 4, EmitL0: true,
		}, nil, 0)
		require.NoError(t, err)
		require.Zero(t, resEmpty.GetRows())
		require.Empty(t, resEmpty.GetManifestPath())
		require.Nil(t, resEmpty.GetStatistics())
	})

	t.Run("varchar_with_empty_string_pk_and_range_split", func(t *testing.T) {
		v1 := make([][]byte, 0, 12000)
		v1 = append(v1, codec.EncodeVarcharPK(""))
		for i := range 11999 {
			v1 = append(v1, codec.EncodeVarcharPK(fmt.Sprintf("a_%05d_padding_for_anchors", i)))
		}
		v2 := make([][]byte, 0, 12000)
		for i := range 12000 {
			v2 = append(v2, codec.EncodeVarcharPK(fmt.Sprintf("b_%05d_padding_for_anchors", i)))
		}
		sst1 := writeCustomSST(t, cm, path.Join(dir, "sst", "v1.sst"), v1)
		sst2 := writeCustomSST(t, cm, path.Join(dir, "sst", "v2.sst"), v2)

		var allPKs []string
		for rIdx := range int32(2) {
			res, err := executeReducePlan(context.Background(), cm, &datapb.ReduceTaskRequest{
				JobId: 101, TaskId: int64(rIdx + 1), RunId: 1, SegmentId: int64(9201 + rIdx),
				LogRange: &datapb.IDRange{Begin: int64(10 + rIdx), End: int64(11 + rIdx)},
				Slot:     1, StorageConfig: cfg,
			}, &importv3pb.ReduceTaskPlan{
				CollectionId: 2, PartitionId: common.AllPartitionsID, CollectionSchema: varcharSchema,
				Inputs: []*importv3pb.SSTDescriptor{sst1, sst2}, DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT,
				RangeIndex: rIdx, TotalRanges: 2, EmitL0: true,
			}, nil, 0)
			require.NoError(t, err)
			require.Positive(t, res.GetRows())
			pks, _ := readCommittedL0ManifestVarCharPKs(t, res.GetManifestPath(), cfg)
			allPKs = append(allPKs, pks...)
		}
		require.Len(t, allPKs, 24000)
		require.Equal(t, "", allPKs[0])
		require.Equal(t, "b_11999_padding_for_anchors", allPKs[len(allPKs)-1])
	})

	t.Run("multi_round_over_64_inputs_streaming_open_readable", func(t *testing.T) {
		// 70 SSTs exceed reduceMergeFanIn=64 -> triggers bounded 64-way intermediate merge.
		inputs := make([]*importv3pb.SSTDescriptor, 0, 70)
		for i := range 70 {
			desc := writeCustomSST(t, cm, path.Join(dir, "sst", fmt.Sprintf("mr_%02d.sst", i)), [][]byte{
				codec.EncodeInt64PK(42),
				codec.EncodeInt64PK(int64(1000 + i)),
			})
			inputs = append(inputs, desc)
		}

		res, err := executeReducePlan(context.Background(), cm, &datapb.ReduceTaskRequest{
			JobId: 102, TaskId: 1, RunId: 1, SegmentId: 9301, LogRange: &datapb.IDRange{Begin: 20, End: 21},
			Slot: 1, StorageConfig: cfg,
		}, &importv3pb.ReduceTaskPlan{
			CollectionId: 1, PartitionId: common.AllPartitionsID, CollectionSchema: intSchema,
			Inputs: inputs, DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_DEDUP,
			RangeIndex: 0, TotalRanges: 1, EmitL0: true,
		}, nil, 0)
		require.NoError(t, err)
		require.EqualValues(t, 71, res.GetRows())
		pks, _ := readCommittedL0ManifestInt64PKs(t, res.GetManifestPath(), cfg)
		require.Len(t, pks, 71)
		require.Equal(t, int64(42), pks[0])
		require.Equal(t, int64(1069), pks[70])
	})

	t.Run("reject_cross_segment_duplicate_and_emit_l0_false", func(t *testing.T) {
		sst1 := writeCustomSST(t, cm, path.Join(dir, "sst", "rej1.sst"), [][]byte{
			codec.EncodeInt64PK(1),
			codec.EncodeInt64PK(25),
		})
		sst2 := writeCustomSST(t, cm, path.Join(dir, "sst", "rej2.sst"), [][]byte{
			codec.EncodeInt64PK(25),
			codec.EncodeInt64PK(99),
		})

		_, err := executeReducePlan(context.Background(), cm, &datapb.ReduceTaskRequest{
			JobId: 103, TaskId: 1, RunId: 1, SegmentId: 9401, LogRange: &datapb.IDRange{Begin: 30, End: 31},
			Slot: 1, StorageConfig: cfg,
		}, &importv3pb.ReduceTaskPlan{
			CollectionId: 1, PartitionId: common.AllPartitionsID, CollectionSchema: intSchema,
			Inputs: []*importv3pb.SSTDescriptor{sst1, sst2}, DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT,
			RangeIndex: 0, TotalRanges: 1, EmitL0: true,
		}, nil, 0)
		require.ErrorIs(t, err, merr.ErrImportFailed)
		require.ErrorContains(t, err, "duplicate primary key in import: 25")

		// EmitL0=false still counts unique rows when no conflict exists.
		sst3 := writeCustomSST(t, cm, path.Join(dir, "sst", "ok3.sst"), [][]byte{
			codec.EncodeInt64PK(100),
		})
		resNoL0, err := executeReducePlan(context.Background(), cm, &datapb.ReduceTaskRequest{
			JobId: 103, TaskId: 2, RunId: 1, Slot: 1, StorageConfig: cfg,
		}, &importv3pb.ReduceTaskPlan{
			CollectionId: 1, PartitionId: common.AllPartitionsID, CollectionSchema: intSchema,
			Inputs: []*importv3pb.SSTDescriptor{sst1, sst3}, DuplicateKeyPolicy: importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT,
			RangeIndex: 0, TotalRanges: 1, EmitL0: false,
		}, nil, 0)
		require.NoError(t, err)
		require.EqualValues(t, 3, resNoL0.GetRows())
		require.Empty(t, resNoL0.GetManifestPath())
	})

	t.Run("open_readable_transient_readat_retry_and_retryable_classification", func(t *testing.T) {
		sst1 := writeCustomSST(t, cm, path.Join(dir, "sst", "retry.sst"), [][]byte{
			codec.EncodeInt64PK(7),
			codec.EncodeInt64PK(11),
		})

		// First ReadAt returns transient ErrServiceUnavailable; retry recovers cleanly.
		var attempts atomic.Int32
		flakyCM := mocks.NewChunkManager(t)
		flakyCM.EXPECT().ReadAt(mock.Anything, sst1.GetPath(), mock.Anything, mock.Anything).RunAndReturn(
			func(ctx context.Context, p string, off, length int64) ([]byte, error) {
				if attempts.Add(1) == 1 {
					return nil, merr.WrapErrServiceUnavailable("transient s3 503")
				}
				return cm.ReadAt(ctx, p, off, length)
			})
		r, err := openRemoteSSTReader(context.Background(), flakyCM, sst1, sstMinReadaheadBytes)
		require.NoError(t, err)
		require.NoError(t, r.Close())
		require.GreaterOrEqual(t, attempts.Load(), int32(2))

		// Persistent ErrServiceUnavailable remains non-terminal so importv3.Scheduler retries.
		downCM := mocks.NewChunkManager(t)
		downCM.EXPECT().ReadAt(mock.Anything, sst1.GetPath(), mock.Anything, mock.Anything).
			Return(nil, merr.WrapErrServiceUnavailable("persistent s3 503"))
		_, err = openRemoteSSTReader(context.Background(), downCM, sst1, sstMinReadaheadBytes)
		require.ErrorIs(t, err, merr.ErrServiceUnavailable)
		require.False(t, importcommon.IsTerminalImportV3Err(err))
	})
}

func TestReshardPolicyFieldIdsAndExplicitFinalFlag(t *testing.T) {
	schema := importPlanTestSchema()
	req := &datapb.ReshardTaskRequest{JobId: 1, TaskId: 2, RunId: 1, Slot: 1}
	plan := &importv3pb.ReshardTaskPlan{
		CollectionId:     1,
		CollectionSchema: schema,
		Vchannels:        []string{"v0"},
		PartitionIds:     []int64{common.AllPartitionsID},
		FragmentSize:     8 << 20,
		FieldIds:         []int64{100},
		Final:            true,
	}
	policy, err := getReshardPolicy(req, plan, 64<<20)
	require.NoError(t, err)
	require.True(t, policy.source.final)
	require.Len(t, policy.source.collectionSchema.GetFields(), 1)
	require.Equal(t, int64(100), policy.source.collectionSchema.GetFields()[0].GetFieldID())
	require.Len(t, policy.write.fragmentSchema.GetFields(), 1, "final=true projected reshard fragment must not append RowID")

	// Without Final=true, FieldIds only projects columns while still appending RowID.
	planNonFinal := &importv3pb.ReshardTaskPlan{
		CollectionId:     1,
		CollectionSchema: schema,
		Vchannels:        []string{"v0"},
		PartitionIds:     []int64{10},
		FragmentSize:     8 << 20,
		FieldIds:         []int64{100},
		Final:            false,
	}
	policyNonFinal, err := getReshardPolicy(req, planNonFinal, 64<<20)
	require.NoError(t, err)
	require.False(t, policyNonFinal.source.final)
	require.Len(t, policyNonFinal.write.fragmentSchema.GetFields(), 2, "final=false projected reshard fragment keeps RowID")
}

func TestPreImportV3UpsertAutoIDRequiresExplicitPK(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Name:               "docs",
		EnableDynamicField: true,
		Properties:         []*commonpb.KeyValuePair{{Key: common.AllowInsertAutoIDKey, Value: "true"}},
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", IsPrimaryKey: true, AutoID: true, DataType: schemapb.DataType_Int64},
			{FieldID: 101, Name: "val", DataType: schemapb.DataType_Int64},
			{FieldID: 9999, Name: "$meta", DataType: schemapb.DataType_JSON, IsDynamic: true},
		},
	}
	for _, tc := range []struct {
		name    string
		path    string
		content string
		wantErr bool
	}{
		{"csv_missing_pk_rejected", "missing.csv", "val,extra\n1,a\n", true},
		{"csv_explicit_pk_accepted", "ok.csv", "pk,val,extra\n10,1,a\n", false},
		{"json_missing_pk_rejected", "missing.json", `[{"val": 1, "extra": "a"}]`, true},
		{"json_explicit_pk_accepted", "ok.json", `[{"pk": 10, "val": 1, "extra": "a"}]`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cm := mocks.NewChunkManager(t)
			cm.EXPECT().Reader(mock.Anything, mock.Anything).RunAndReturn(func(context.Context, string) (storage.FileReader, error) {
				return importcommon.NewMockReader(tc.content), nil
			})
			cm.EXPECT().Size(mock.Anything, mock.Anything).Return(int64(len(tc.content)), nil).Maybe()

			req := &datapb.PreImportRequest{
				JobID: 1, TaskID: 2, CollectionID: 3,
				Schema:        schema,
				ImportFiles:   []*internalpb.ImportFile{{Id: 1, Paths: []string{tc.path}}},
				WriteMode:     internalpb.WriteMode_WRITE_MODE_UPSERT,
				StorageConfig: &indexpb.StorageConfig{},
			}
			_, err := NewPreImportTask(req, cm, taskcommon.Resource{}).Execute(context.Background())
			if tc.wantErr {
				require.ErrorIs(t, err, merr.ErrImportFailed)
			} else {
				require.NoError(t, err)
			}
		})
	}
}
