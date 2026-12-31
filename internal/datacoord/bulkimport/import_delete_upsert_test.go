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

package bulkimport

import (
	"context"
	"os"
	"path"
	"path/filepath"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	mocks2 "github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/pkindex/codec"
	"github.com/milvus-io/milvus/internal/pkindex/sst"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/objectstorage"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	importv3pb "github.com/milvus-io/milvus/pkg/v3/proto/importv3pb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/metautil"
	"github.com/milvus-io/milvus/pkg/v3/util/tsoutil"
)

func importDeleteUpsertTestSchema(withPartitionKey bool) *schemapb.CollectionSchema {
	fields := []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}
	if withPartitionKey {
		fields = append(fields, &schemapb.FieldSchema{
			FieldID: 101, Name: "category", DataType: schemapb.DataType_Int64, IsPartitionKey: true,
		})
	}
	return &schemapb.CollectionSchema{Name: "docs", Fields: fields}
}

func writeTestAnchoredPKSST(t *testing.T, cm storage.ChunkManager, remoteKey string, startPK, count int64) *importv3pb.SSTDescriptor {
	t.Helper()
	dir := t.TempDir()
	w, err := sst.NewWriter(dir, 1, sst.WithNoFilter(), sst.WithBlockSize(32*1024), sst.WithAnchorCollector())
	require.NoError(t, err)
	for i := range count {
		require.NoError(t, w.Add(codec.EncodeInt64PK(startPK+i), nil))
	}
	info, err := w.Close()
	require.NoError(t, err)
	data, err := os.ReadFile(filepath.Join(dir, sst.FileName(1)))
	require.NoError(t, err)
	require.NoError(t, cm.Write(context.Background(), remoteKey, data))
	return &importv3pb.SSTDescriptor{
		Path:            remoteKey,
		Rows:            count,
		PkLogicalBytes:  count * 8,
		CompressedBytes: info.Size,
		MinKey:          info.MinKey,
		MaxKey:          info.MaxKey,
	}
}

func TestImportV3DeletePlanningImportingReducingAndGCLifecycle(t *testing.T) {
	ctx := context.Background()
	oldLoon := Params.CommonCfg.UseLoonFFI.SwapTempValue("true")
	defer Params.CommonCfg.UseLoonFFI.SwapTempValue(oldLoon)
	oldQuotaEnabled := Params.QuotaConfig.DiskProtectionEnabled.SwapTempValue("true")
	defer Params.QuotaConfig.DiskProtectionEnabled.SwapTempValue(oldQuotaEnabled)
	oldDiskQuota := Params.QuotaConfig.DiskQuota.SwapTempValue("1") // 1 byte quota: delete must bypass DiskQuota.
	defer Params.QuotaConfig.DiskQuota.SwapTempValue(oldDiskQuota)
	oldWaitIndex := Params.DataCoordCfg.WaitForIndex.SwapTempValue("true")
	defer Params.DataCoordCfg.WaitForIndex.SwapTempValue(oldWaitIndex)

	im := newTestImportMeta(t)
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	mt.ChunkManager = storage.NewLocalChunkManager(objectstorage.RootPath(t.TempDir()))
	schema := importDeleteUpsertTestSchema(false)
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})

	nextID := int64(7000)
	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocID(mock.Anything).RunAndReturn(func(context.Context) (int64, error) {
		nextID++
		return nextID, nil
	}).Maybe()
	alloc.EXPECT().AllocN(mock.Anything).RunAndReturn(func(n int64) (int64, int64, error) {
		start := nextID + 1
		nextID += n
		return start, nextID + 1, nil
	}).Maybe()

	checker := NewImportCheckerV3(ctx, mt, nil, alloc, im, nil, ImportCheckerHooks{}).(*importCheckerV3)

	job := &Job{ImportJob: &datapb.ImportJob{
		JobID:               501,
		CollectionID:        10,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Resharding,
		AutoCommit:          false,
		CommitByCoordinator: true,
		DataTs:              250,
		PartitionIDs:        []int64{common.AllPartitionsID},
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              schema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_DELETE,
		CleanupTs:           tsoutil.ComposeTSByTime(time.Now().Add(time.Hour)),
	}}
	require.NoError(t, im.AddJob(ctx, job))

	reshardTask := newReshardTask(&datapb.ReshardTask{
		JobId:        501,
		TaskId:       601,
		RunId:        1,
		NodeId:       meta.NullNodeID,
		CollectionId: 10,
		State:        datapb.ImportTaskStateV2_Completed,
	}, im, mt, alloc)
	require.NoError(t, im.AddTask(ctx, reshardTask))

	manifest := &importv3pb.ReshardManifest{
		Fragments: []*importv3pb.FragmentDescriptor{{
			Path:          "/tmp/frag_v0.parquet",
			VchannelIndex: 0,
			PartitionId:   common.AllPartitionsID,
			Seq:           0,
			Rows:          4,
			LogicalBytes:  64,
		}},
	}
	patchLoadManifest := mockey.Mock(loadReshardResultManifest).Return(manifest, nil).Build()
	defer patchLoadManifest.UnPatch()

	// 1. Resharding -> Planning -> Importing (creates skip_l1=true ImportTaskV3 without segment or log range, bypasses DiskQuota).
	checker.processJob(501)
	require.Equal(t, internalpb.ImportJobState_Importing, im.GetJob(ctx, 501).GetState())

	v3Tasks := im.GetTaskByJob(ctx, 501, WithType(ImportTaskV3Type))
	require.Len(t, v3Tasks, 1)
	v3TaskObj := v3Tasks[0].(*importTaskV3)
	delTask := v3TaskObj.task.Load()
	require.Zero(t, delTask.GetSegmentId())
	require.Nil(t, delTask.GetLogRange())
	require.Equal(t, common.AllPartitionsID, delTask.GetPartitionId())
	require.Equal(t, int64(1024<<20), CapSegmentMaxSizeByRows(im.GetJob(ctx, 501), 1024<<20, 32<<20, 4_000_000),
		"delete packing must not shrink segment size by row count cap")

	cfg := getImportV3Config()
	rPlan, err := reshardPlan(im.GetJob(ctx, 501), &datapb.ReshardTask{JobId: 501, TaskId: 601}, cfg)
	require.NoError(t, err)
	require.Equal(t, []int64{100}, rPlan.GetFieldIds())
	require.True(t, rPlan.GetFinal())

	delPlan, err := importPlan(im.GetJob(ctx, 501), delTask, cfg)
	require.NoError(t, err)
	require.Nil(t, delPlan.GetWriter())
	require.NotNil(t, delPlan.GetSstWriter())
	require.True(t, delPlan.GetSstWriter().GetEmitAnchors())
	require.Equal(t, importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_DEDUP, delPlan.GetDuplicateKeyPolicy())

	// Retry on SST-only DELETE ImportTaskV3 bumps run_id without allocating any segment or log range.
	v3TaskObj.prepareRetry(nil)
	retriedTask := v3TaskObj.task.Load()
	require.Equal(t, int64(2), retriedTask.GetRunId())
	require.Zero(t, retriedTask.GetSegmentId())
	require.Nil(t, retriedTask.GetLogRange())

	// 2. Complete ImportTaskV3 with SST descriptor -> Importing transitions to Reducing and creates single-segment ReduceTask.
	sstKey := path.Join(mt.ChunkManager.RootPath(), metautil.BuildImportV3JobPath(501), "pk_sst", "del.sst")
	sstDesc := writeTestAnchoredPKSST(t, mt.ChunkManager, sstKey, 10, 4)
	require.NoError(t, im.UpdateTask(ctx, retriedTask.GetTaskId(),
		UpdateState(datapb.ImportTaskStateV2_Completed),
		UpdateOutputSST(sstDesc),
	))

	checker.processJob(501)
	require.Equal(t, internalpb.ImportJobState_Reducing, im.GetJob(ctx, 501).GetState())

	// Progress maps Reducing externally to Importing.
	progress, state, _, totalRows, _ := GetJobProgress(ctx, im.GetJob(ctx, 501), im, mt, nil)
	require.Equal(t, internalpb.ImportJobState_Importing, state)
	require.EqualValues(t, 60, progress)
	require.EqualValues(t, 4, totalRows)

	reduceTasks := im.GetTaskByJob(ctx, 501, WithType(ReduceTaskType))
	require.Len(t, reduceTasks, 1)
	reduceObj := reduceTasks[0].(*reduceTask)
	rt := reduceObj.task.Load()
	require.EqualValues(t, 0, rt.GetRangeIndex())
	require.EqualValues(t, 1, rt.GetTotalRanges())
	require.Equal(t, int64(1), rt.GetLogRange().GetEnd()-rt.GetLogRange().GetBegin())
	initialL0Seg := rt.GetSegmentId()
	require.Positive(t, initialL0Seg)

	// ReduceTask retry allocates 1 fresh L0 segment + width-1 log range and records old segment.
	reduceObj.prepareRetry(nil)
	retriedRT := reduceObj.task.Load()
	require.Equal(t, int64(2), retriedRT.GetRunId())
	require.Equal(t, []int64{initialL0Seg}, retriedRT.GetOldSegmentIds())
	require.Equal(t, int64(1), retriedRT.GetLogRange().GetEnd()-retriedRT.GetLogRange().GetBegin())

	// 3. Complete ReduceTask with StorageV3 L0 segment -> Reducing transitions directly to Uncommitted (skipping IndexBuilding).
	l0SegID := retriedRT.GetSegmentId()
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID:             l0SegID,
		CollectionID:   10,
		PartitionID:    common.AllPartitionsID,
		InsertChannel:  "v0",
		State:          commonpb.SegmentState_Flushed,
		Level:          datapb.SegmentLevel_L0,
		StorageVersion: storage.StorageV3,
		ManifestPath:   "/tmp/insert_log/10/-1/l0@1",
		IsImporting:    true,
		NumOfRows:      4,
		Stats:          &datapb.Statistics{DeltaBinlogSize: 64, DeltaBinlogCount: 1, DeleteNumRows: 4},
	})))
	require.NoError(t, im.UpdateTask(ctx, retriedRT.GetTaskId(),
		UpdateState(datapb.ImportTaskStateV2_Completed),
	))

	checker.processJob(501)
	require.Equal(t, internalpb.ImportJobState_Uncommitted, im.GetJob(ctx, 501).GetState())

	// GetImportSegmentIDsByVchannel excludes L0 while GetImportL0Segments returns it both healthy and retired.
	require.Empty(t, GetImportSegmentIDsByVchannel(ctx, im, mt, 501, "v0"))
	l0Segs := GetImportL0Segments(ctx, im, mt, 501)
	require.Len(t, l0Segs, 1)
	require.Equal(t, l0SegID, l0Segs[0].GetID())

	require.NoError(t, mt.UpdateSegmentsInfo(ctx,
		meta.UpdateStatusOperator(l0SegID, commonpb.SegmentState_Dropped),
		meta.UpdateCompactedOperator(l0SegID),
	))
	require.Len(t, GetImportL0Segments(ctx, im, mt, 501), 1)

	// Completed job GC deletes job temporary prefix (including pk_sst/*).
	require.NoError(t, im.UpdateJob(ctx, 501, UpdateJobState(internalpb.ImportJobState_Completed)))
	checker.CheckGC(im.GetJob(ctx, 501))
	exist, err := mt.ChunkManager.Exist(ctx, sstKey)
	require.NoError(t, err)
	require.False(t, exist, "completed job GC must delete temporary PK SSTs under job prefix")
}

func TestImportV3UpsertRangeSplitReduceAndLifecycle(t *testing.T) {
	ctx := context.Background()
	oldLoon := Params.CommonCfg.UseLoonFFI.SwapTempValue("true")
	defer Params.CommonCfg.UseLoonFFI.SwapTempValue(oldLoon)
	oldMaxSize := Params.DataCoordCfg.SegmentMaxSize.SwapTempValue("1") // 1 MiB max segment size
	defer Params.DataCoordCfg.SegmentMaxSize.SwapTempValue(oldMaxSize)

	im := newTestImportMeta(t)
	mt, metaDomains, err := index.NewMemoryMetaWithIndex(t)
	require.NoError(t, err)
	// Strict mock with zero expectations proves DataCoord does zero object-store
	// I/O when planning ReduceTasks (DataNodes compute boundaries from anchors).
	mt.ChunkManager = mocks2.NewChunkManager(t)
	pkSchema := importDeleteUpsertTestSchema(true) // PartitionKey collection
	mt.AddCollection(&meta.CollectionInfo{ID: 20, Schema: pkSchema, VChannelNames: []string{"v0"}})

	nextID := int64(8000)
	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocID(mock.Anything).RunAndReturn(func(context.Context) (int64, error) {
		nextID++
		return nextID, nil
	}).Maybe()
	alloc.EXPECT().AllocN(mock.Anything).RunAndReturn(func(n int64) (int64, int64, error) {
		start := nextID + 1
		nextID += n
		return start, nextID + 1, nil
	}).Maybe()

	checker := NewImportCheckerV3(ctx, mt, metaDomains.IndexMeta, alloc, im, nil, ImportCheckerHooks{}).(*importCheckerV3)

	job := &Job{ImportJob: &datapb.ImportJob{
		JobID:               601,
		CollectionID:        20,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Planning,
		CommitByCoordinator: true,
		DataTs:              300,
		PartitionIDs:        []int64{10, 20},
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              pkSchema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_UPSERT,
	}}
	require.NoError(t, im.AddJob(ctx, job))
	require.NoError(t, im.AddTask(ctx, newReshardTask(&datapb.ReshardTask{
		JobId: 601, TaskId: 611, RunId: 1, NodeId: meta.NullNodeID, CollectionId: 20,
		State: datapb.ImportTaskStateV2_Completed,
	}, im, mt, alloc)))

	manifest := &importv3pb.ReshardManifest{
		Fragments: []*importv3pb.FragmentDescriptor{
			{Path: "/tmp/u_f1.parquet", VchannelIndex: 0, PartitionId: 10, Seq: 0, Rows: 100000, LogicalBytes: 1 << 20},
			{Path: "/tmp/u_f2.parquet", VchannelIndex: 0, PartitionId: 20, Seq: 1, Rows: 100000, LogicalBytes: 1 << 20},
		},
	}
	patchLoad := mockey.Mock(loadReshardResultManifest).Return(manifest, nil).Build()
	defer patchLoad.UnPatch()

	// 1. Planning creates ONLY 2 pure L1 ImportTaskV3s (zero L0 tasks mixed in).
	checker.processJob(601)
	require.Equal(t, internalpb.ImportJobState_Importing, im.GetJob(ctx, 601).GetState())

	v3Tasks := im.GetTaskByJob(ctx, 601, WithType(ImportTaskV3Type))
	require.Len(t, v3Tasks, 2, "UPSERT planning must create only L1 ImportTaskV3s")

	cfg := getImportV3Config()
	var l1SegIDs []int64
	for i, rawTask := range v3Tasks {
		v3Obj := rawTask.(*importTaskV3)
		persisted := v3Obj.task.Load()
		require.Positive(t, persisted.GetSegmentId())
		plan, planErr := importPlan(im.GetJob(ctx, 601), persisted, cfg)
		require.NoError(t, planErr)
		require.NotNil(t, plan.GetWriter())
		require.NotNil(t, plan.GetSstWriter())
		require.True(t, plan.GetSstWriter().GetEmitAnchors())
		require.Equal(t, importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT, plan.GetDuplicateKeyPolicy())

		l1SegIDs = append(l1SegIDs, persisted.GetSegmentId())
		require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
			ID:             persisted.GetSegmentId(),
			CollectionID:   20,
			PartitionID:    persisted.GetPartitionId(),
			InsertChannel:  persisted.GetVchannel(),
			State:          commonpb.SegmentState_Flushed,
			Level:          datapb.SegmentLevel_L1,
			StorageVersion: storage.StorageV3,
			ManifestPath:   "/tmp/insert_log/seg@1",
			IsImporting:    true,
			NumOfRows:      persisted.GetRows(),
		})))

		// Report 800 KiB PK logical bytes per task (total 1.6 MiB > 1 MiB SegmentMaxSize -> R=2).
		desc := &importv3pb.SSTDescriptor{
			Path:            path.Join("/tmp/import_v3/601/pk_sst", "u"+string(rune('0'+i))+".sst"),
			Rows:            100000,
			PkLogicalBytes:  800 << 10,
			CompressedBytes: 400 << 10,
		}
		require.NoError(t, im.UpdateTask(ctx, persisted.GetTaskId(),
			UpdateState(datapb.ImportTaskStateV2_Completed),
			UpdateOutputSST(desc),
		))
	}

	// 2. Importing -> Reducing: computes R=2 by integer division with zero S3 I/O and zero PK bytes in etcd.
	checker.processJob(601)
	require.Equal(t, internalpb.ImportJobState_Reducing, im.GetJob(ctx, 601).GetState())

	reduceTasks := im.GetTaskByJob(ctx, 601, WithType(ReduceTaskType))
	require.Len(t, reduceTasks, 2, "1.6 MiB PKs with 1 MiB SegmentMaxSize must create 2 ReduceTasks")

	// Calling planAndCreateReduceTasks again (even after SegmentMaxSize changes) must be idempotent.
	prevMax := Params.DataCoordCfg.SegmentMaxSize.SwapTempValue("64")
	hasReduce, err := planAndCreateReduceTasks(newImportV3JobContext(checker, im.GetJob(ctx, 601)), v3Tasks)
	Params.DataCoordCfg.SegmentMaxSize.SwapTempValue(prevMax)
	require.NoError(t, err)
	require.True(t, hasReduce)
	require.Len(t, im.GetTaskByJob(ctx, 601, WithType(ReduceTaskType)), 2)

	var l0SegIDs []int64
	var rangeIndices []int32
	for _, rawRT := range reduceTasks {
		rt := rawRT.(*reduceTask).task.Load()
		require.EqualValues(t, 2, rt.GetTotalRanges())
		rangeIndices = append(rangeIndices, rt.GetRangeIndex())
		require.Equal(t, int64(1), rt.GetLogRange().GetEnd()-rt.GetLogRange().GetBegin())
		rPlan, planErr := reducePlan(im.GetJob(ctx, 601), rt, im, cfg)
		require.NoError(t, planErr)
		require.Equal(t, common.AllPartitionsID, rPlan.GetPartitionId(), "PartitionKey upsert L0 must target AllPartitionsID (-1)")
		require.Equal(t, importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT, rPlan.GetDuplicateKeyPolicy())
		require.True(t, rPlan.GetEmitL0())
		require.Equal(t, rt.GetRangeIndex(), rPlan.GetRangeIndex())
		require.EqualValues(t, 2, rPlan.GetTotalRanges())
		require.Len(t, rPlan.GetInputs(), 2)

		l0SegIDs = append(l0SegIDs, rt.GetSegmentId())
		require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
			ID:             rt.GetSegmentId(),
			CollectionID:   20,
			PartitionID:    rPlan.GetPartitionId(),
			InsertChannel:  rt.GetVchannel(),
			State:          commonpb.SegmentState_Flushed,
			Level:          datapb.SegmentLevel_L0,
			StorageVersion: storage.StorageV3,
			ManifestPath:   "/tmp/insert_log/l0@1",
			IsImporting:    true,
			NumOfRows:      100000,
		})))
		require.NoError(t, im.UpdateTask(ctx, rt.GetTaskId(),
			UpdateState(datapb.ImportTaskStateV2_Completed),
		))
	}
	require.ElementsMatch(t, []int32{0, 1}, rangeIndices)

	// 3. Reducing -> IndexBuilding -> Uncommitted (for UPSERT).
	require.NoError(t, reducingHandler{}.Handle(newImportV3JobContext(checker, im.GetJob(ctx, 601))))
	require.Equal(t, internalpb.ImportJobState_IndexBuilding, im.GetJob(ctx, 601).GetState())
	checker.processJob(601)
	require.Equal(t, internalpb.ImportJobState_Uncommitted, im.GetJob(ctx, 601).GetState())

	importedRows, totalRows := getImportRowsInfo(ctx, im.GetJob(ctx, 601), im, mt)
	require.EqualValues(t, 200000, totalRows, "reduce L0 tasks must not double-count upsert rows")
	require.EqualValues(t, 200000, importedRows)

	require.ElementsMatch(t, l1SegIDs, GetImportSegmentIDsByVchannel(ctx, im, mt, 601, "v0"))
	l0Segs := GetImportL0Segments(ctx, im, mt, 601)
	require.Len(t, l0Segs, 2)
	require.ElementsMatch(t, l0SegIDs, []int64{l0Segs[0].GetID(), l0Segs[1].GetID()})
}
