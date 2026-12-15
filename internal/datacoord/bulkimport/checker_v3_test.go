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
	"fmt"
	"path"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/session"
	task2 "github.com/milvus-io/milvus/internal/datacoord/task"
	"github.com/milvus-io/milvus/internal/metastore/mocks"
	"github.com/milvus-io/milvus/internal/metastore/model"
	mocks2 "github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/importutilv2"
	importcommon "github.com/milvus-io/milvus/internal/util/importutilv2/common"
	"github.com/milvus-io/milvus/internal/util/importutilv2/reshardmem"
	"github.com/milvus-io/milvus/pkg/v3/objectstorage"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/etcdpb"
	importv3pb "github.com/milvus-io/milvus/pkg/v3/proto/importv3pb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metautil"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/replicateutil"
	"github.com/milvus-io/milvus/pkg/v3/util/timerecord"
	"github.com/milvus-io/milvus/pkg/v3/util/tsoutil"
)

func TestImportCheckerV3FailedJobAbortsStagedChange(t *testing.T) {
	ctx := t.Context()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	mt.ChunkManager = storage.NewLocalChunkManager(objectstorage.RootPath(t.TempDir()))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 1001, CollectionID: 10, PartitionID: 100, InsertChannel: "ch-1",
		State: commonpb.SegmentState_Importing, Level: datapb.SegmentLevel_L1,
		IsInvisible: true, IsImporting: true, NumOfRows: 10,
	})))
	require.NoError(t, mt.AddSegmentChangeGroup(ctx, &model.SegmentChangeGroup{
		GroupID: 1001, Source: model.SegmentChangeSourceImportJob, SourceJobID: 8000,
		CollectionID: 10, VChannel: "ch-1", State: model.SegmentChangeStateStaged,
		NewSegmentIDs: []int64{1001}, AwaitCommitFence: true,
	}))
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 8000, Version: internalpb.ImportVersion_ImportVersionV3,
		State: internalpb.ImportJobState_Failed, AutoCommit: true,
		CleanupTs: tsoutil.ComposeTSByTime(time.Now().Add(time.Hour)),
	}}
	importMeta := NewMockImportMeta(t)
	cluster := session.NewMockCluster(t)
	checker := &importCheckerV3{ctx: ctx, meta: mt, importMeta: importMeta, cluster: cluster}
	importMeta.EXPECT().GetTaskByJob(mock.Anything, int64(8000), mock.Anything).Return(nil).Once()
	checker.checkJob(job)
	require.Equal(t, model.SegmentChangeStateStaged, mt.GetSegmentChangeGroup(ctx, 10, 1001).State,
		"the state machine must not reclaim a segment before GC has stopped its worker")
	task := newReshardTask(&datapb.ReshardTask{
		JobId: 8000, TaskId: 9000, State: datapb.ImportTaskStateV2_InProgress, NodeId: 5,
	}, importMeta, nil, nil)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, int64(8000)).Return([]ImportTask{task}).Twice()
	cluster.EXPECT().DropReshard(int64(5), mock.Anything).Return(nil).Once()
	importMeta.EXPECT().UpdateTask(mock.Anything, int64(9000), mock.Anything).Return(nil).Once()
	checker.CheckGC(job)
	require.Equal(t, model.SegmentChangeStateStaged, mt.GetSegmentChangeGroup(ctx, 10, 1001).State,
		"a bound worker keeps the group alive")
	task.task.Load().NodeId = meta.NullNodeID
	checker.CheckGC(job)
	require.Equal(t, model.SegmentChangeStateAborted, mt.GetSegmentChangeGroup(ctx, 10, 1001).State)
	require.Equal(t, commonpb.SegmentState_Dropped, mt.GetSegment(ctx, 1001).GetState())
}

func TestImportCheckerV3FailedJobRetainsCommittedFence(t *testing.T) {
	ctx := t.Context()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 1001, CollectionID: 10, PartitionID: 100, InsertChannel: "ch-1",
		State: commonpb.SegmentState_Importing, Level: datapb.SegmentLevel_L1,
		IsInvisible: true, IsImporting: true, NumOfRows: 10,
	})))
	require.NoError(t, mt.AddSegmentChangeGroup(ctx, &model.SegmentChangeGroup{
		GroupID: 1001, Source: model.SegmentChangeSourceImportJob, SourceJobID: 8000,
		CollectionID: 10, VChannel: "ch-1", State: model.SegmentChangeStateStaged,
		NewSegmentIDs: []int64{1001}, AwaitCommitFence: true, CommitTS: 100,
	}))
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 8000, Version: internalpb.ImportVersion_ImportVersionV3,
		State: internalpb.ImportJobState_Failed, AutoCommit: true,
	}}
	checker := &importCheckerV3{ctx: ctx, meta: mt, importMeta: NewMockImportMeta(t)}
	checker.CheckGC(job)
	require.Equal(t, model.SegmentChangeStateStaged, mt.GetSegmentChangeGroup(ctx, 10, 1001).State)
	require.Equal(t, commonpb.SegmentState_Importing, mt.GetSegment(ctx, 1001).GetState())
}

func TestImportCheckerV3TimeoutRespectsCommitBroadcastMarker(t *testing.T) {
	checker := &importCheckerV3{ctx: t.Context(), importMeta: NewMockImportMeta(t)}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 8000, Version: internalpb.ImportVersion_ImportVersionV3,
		State:                  internalpb.ImportJobState_Uncommitted,
		TimeoutTs:              tsoutil.ComposeTSByTime(time.Now().Add(-time.Hour)),
		CommitBroadcastStarted: true,
	}}
	checker.TryTimeoutJob(job)
}

func TestCalculateImportV3TaskSlots(t *testing.T) {
	const mib = int64(1024 * 1024)

	// The model charges the whole per-task footprint scaled by the expansion
	// factor: fixed IO (the real parquet read stream 64MiB plus one packed
	// writer buffer 32MiB per detached write) + 6R pipeline (96MiB) + resident
	// buckets + detached fragment inputs + their structural overhead + one sort
	// copy per detached write. With R=16MiB, F=128MiB, N=2, an explicit 1.2
	// factor and a 15-field schema the single-bucket footprint is ~864MiB and
	// the charge is ceil(1.2*864/160)=7. The explicit factor keeps these
	// numbers independent of the configured default; the formula is what this
	// test pins.
	mem := reshardmem.Model{ReadBuffer: 16 * mib, FragmentTarget: 128 * mib, FlushConcurrency: 2, ExpansionFactor: 1.2}
	require.Equal(t, int64(7), calculateReshardTaskSlot(mem, 160*mib, 1, 16, 15))
	// A 340 MiB per-slot limit fits the ~1037 MiB working set in four slots.
	require.Equal(t, int64(4), calculateReshardTaskSlot(mem, 340*mib, 1, 16, 15))
	// Full in-flight coverage: each bucket up to the cap adds one scaled
	// fragmentTarget, so the DataNode's resident ceiling covers every bucket
	// (ceil(1498/160)=10 and ceil(3347.8/160)=21 slots).
	require.Equal(t, int64(10), calculateReshardTaskSlot(mem, 160*mib, 4, 16, 15))
	require.Equal(t, int64(21), calculateReshardTaskSlot(mem, 160*mib, 16, 16, 15))
	// Beyond the cap the resident demand flattens (the excess in-flight data
	// spills), but the structural term keeps growing with the bucket count:
	// 128 buckets charge 22 slots, while 2048 buckets shred the live set enough
	// to charge 27.
	require.Equal(t, int64(22), calculateReshardTaskSlot(mem, 160*mib, 128, 16, 15))
	require.Equal(t, int64(27), calculateReshardTaskSlot(mem, 160*mib, 2048, 16, 15))
	// Degenerate inputs clamp to the single-bucket base estimate.
	require.Equal(t, int64(7), calculateReshardTaskSlot(mem, 160*mib, 8, 0, 15))
	require.Equal(t, int64(7), calculateReshardTaskSlot(mem, 160*mib, 0, 16, 15))
	// What the detached concurrency costs a scheduler: one write instead of two
	// drops one writer buffer, one in-flight fragment input and one sort copy,
	// so the same shapes charge ceil(691.2/160)=5 and ceil(3002.2/160)=19.
	serial := reshardmem.Model{ReadBuffer: 16 * mib, FragmentTarget: 128 * mib, FlushConcurrency: 1, ExpansionFactor: 1.2}
	require.Equal(t, int64(5), calculateReshardTaskSlot(serial, 160*mib, 1, 16, 15))
	require.Equal(t, int64(19), calculateReshardTaskSlot(serial, 160*mib, 16, 16, 15))
	// The import (final merge) charge uses the same model and expansion factor:
	// fanIn 16 readers at 2R each plus the 3R merge and the 32 MiB writer
	// buffer is 1.2 * 592 MiB, which charges ceil(710.4/160) = 5 slots.
	require.Equal(t, int64(5), calculateImportTaskV3Slot(mem, 160*mib, 32*mib, 0, 16))
	// TEXT columns stage their LOB writer buffers beside the converted batch.
	// 8 columns x the 16 MiB flush threshold raise the footprint to 1.2 * 720
	// MiB, which charges ceil(864/160) = 6 slots.
	require.Equal(t, int64(6), calculateImportTaskV3Slot(mem, 160*mib, 32*mib, 128*mib, 16))
	require.Equal(t, int64(1), calculateImportV3Slots(1, 160*mib))
	require.Equal(t, int64(2), calculateImportV3Slots(160*mib+1, 160*mib))
	// The slot helper must not divide by zero when the configured per-slot
	// memory limit is invalid; paramtable validation remains the primary guard.
	require.Equal(t, int64(1), calculateImportV3Slots(1, 0))
	require.Equal(t, int64(1), calculateImportV3Slots(1, -1))
}

func TestTextWriterBuffer(t *testing.T) {
	cfg := importV3Config{textFlushThresholdBytes: 16 * 1024 * 1024}
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{DataType: schemapb.DataType_Text},
		{DataType: schemapb.DataType_VarChar},
		{DataType: schemapb.DataType_Text},
	}}
	require.Equal(t, int64(2*16*1024*1024), textWriterBuffer(cfg, schema))
	require.Zero(t, textWriterBuffer(cfg, nil))
	require.Zero(t, textWriterBuffer(cfg, &schemapb.CollectionSchema{}))
}

func TestEffectiveImportV3FanIn(t *testing.T) {
	require.Equal(t, 16, getImportV3FanIn(16, 0))
	require.Equal(t, 16, getImportV3FanIn(16, 100))
	require.Equal(t, 5, getImportV3FanIn(16, 5))
	require.Equal(t, 2, getImportV3FanIn(16, 1))
	require.Equal(t, 2, getImportV3FanIn(2, 1))
}

// TestCreateImportV3TaskWritesPendingWithoutSegment pins the new Planning
// contract: the task is persisted directly as Pending (not None), carrying the
// reserved segment id but no segment record. The segment is only created later,
// at dispatch, so a task never owns a segment it does not use.
func TestCreateImportV3TaskWritesPendingWithoutSegment(t *testing.T) {
	ctx := context.Background()
	mt, metaDomains, err := index.NewMemoryMetaWithIndex(t)
	require.NoError(t, err)
	importMeta := NewMockImportMeta(t)
	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocN(int64(1)).Return(int64(200), int64(201), nil).Once()
	checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: metaDomains.IndexMeta, importMeta: importMeta, alloc: alloc}
	job := &Job{ImportJob: &datapb.ImportJob{JobID: 1, CollectionID: 2, DataTs: 1, Schema: &schemapb.CollectionSchema{Version: 3}}}

	var task *importTaskV3
	// A single AddTask write; the strict mock fails the test if Planning issues
	// any follow-up UpdateTask (the Pending state is written up front).
	importMeta.EXPECT().AddTask(mock.Anything, mock.Anything).Run(func(_ context.Context, added ImportTask) {
		task = added.(*importTaskV3)
	}).Return(nil).Once()

	err = createImportTaskV3(
		newImportV3JobContext(checker, job),
		&importv3pb.WriterSpec{StorageVersion: 1},
		10, 100,
		importTaskV3Spec{channel: "v0", partitionID: 4, fragments: []*importv3pb.FragmentRef{{Path: "f0", Rows: 1}}, rows: 5},
	)
	require.NoError(t, err)
	require.Equal(t, datapb.ImportTaskStateV2_Pending, task.GetState())
	p := task.task.Load()
	require.Equal(t, int64(100), p.GetSegmentId())
	require.Equal(t, "v0", p.GetVchannel())
	require.Equal(t, int64(4), p.GetPartitionId())
	require.Len(t, p.GetFragments(), 1)
	require.Equal(t, "f0", p.GetFragments()[0].GetPath())
	require.Equal(t, int64(1), importSlot(len(p.GetFragments()), getImportV3Config(), job.GetSchema()))
	// Planning creates no segment record.
	require.Nil(t, mt.GetSegment(ctx, 100))
}

func TestCreateReshardTasksKeepsExistingAndAddsMissingSources(t *testing.T) {
	ctx := context.Background()
	importMeta := NewMockImportMeta(t)
	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocN(int64(1)).Return(int64(20), int64(21), nil).Once()
	mt, metaDomains, err := index.NewMemoryMetaWithIndex(t)
	require.NoError(t, err)
	// Sizing must come from the PreImportV3 stats, not the object store: the
	// chunk manager is a strict mock with no expectations, so any Size or
	// WalkWithPrefix call would fail the test.
	mt.ChunkManager = mocks2.NewChunkManager(t)
	checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: metaDomains.IndexMeta, importMeta: importMeta, alloc: alloc}
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true}}}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, Schema: schema, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
		State: internalpb.ImportJobState_Pending,
		Files: []*internalpb.ImportFile{{Id: 1, Paths: []string{"existing.json"}}, {Id: 2, Paths: []string{"missing.json"}}},
	}, Tr: timerecord.NewTimeRecorder("import job")}
	existing := newReshardTask(&datapb.ReshardTask{
		JobId: 1, TaskId: 10, CollectionId: 2, State: datapb.ImportTaskStateV2_InProgress, FileIds: []int64{1},
	}, importMeta, checker.meta, alloc)
	// The preimport stats supply every file's packing size.
	sized := newPreImportTaskV3(&datapb.PreImportTaskV3{
		JobId: 1, TaskId: 11, CollectionId: 2, State: datapb.ImportTaskStateV2_Completed,
		FileStats: []*datapb.ImportV3FileStats{
			{FileId: 1, TotalMemorySize: 4096},
			{FileId: 2, FileSize: 4096},
		},
	}, importMeta)
	// CreateTasks queries the reshard set (for covered sources) and the
	// preimport set (for the packing-size input); probe the filter instead of
	// relying on call order.
	reshardProbe := newReshardTask(&datapb.ReshardTask{}, importMeta, nil, nil)
	preimportProbe := newPreImportTaskV3(&datapb.PreImportTaskV3{}, importMeta)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).
		RunAndReturn(func(_ context.Context, _ int64, filters ...ImportTaskFilter) []ImportTask {
			if len(filters) != 1 {
				return nil
			}
			switch {
			case filters[0](reshardProbe):
				return []ImportTask{existing}
			case filters[0](preimportProbe):
				return []ImportTask{sized}
			}
			return nil
		}).Times(2)
	importMeta.EXPECT().AddTask(mock.Anything, mock.Anything).Run(func(_ context.Context, added ImportTask) {
		p := added.(*reshardTask).task.Load()
		// One bucket, one temp-schema field and the default two detached
		// writes: the whole per-task footprint (fixed IO 128 + pipeline 96 +
		// resident 128 + in-flight 256 + sort 256 MiB, structural negligible)
		// is expanded by the default 1.5 factor to ~1296MiB, which needs 3
		// slots at the 512MiB node slot unit (8GiB / workerSlotUnit 16 /
		// buildParallel 1). The slot is no longer persisted; it is derived at
		// dispatch.
		require.Equal(t, int64(3), reshardSlot(job, getImportV3Config()))
		require.Equal(t, []int64{2}, p.GetFileIds())
	}).Return(nil).Once()
	importMeta.EXPECT().UpdateJob(mock.Anything, int64(1), mock.Anything).Return(nil).Once()

	require.NoError(t, createReshardTasks(newImportV3JobContext(checker, job)))
}

// TestGroupSourcesSizesFromPreImportV3Stats pins that the BFD packing unit comes
// from the job's PreImportV3 task stats — the decoded total_memory_size when the
// worker measured one, else the physical file_size — and never from an
// object-store stat. The chunk manager is a strict mock with no expectations, so
// any Size/WalkWithPrefix call would fail the test.
func TestGroupSourcesSizesFromPreImportV3Stats(t *testing.T) {
	ctx := context.Background()
	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: ctx, meta: &meta.Meta{ChunkManager: mocks2.NewChunkManager(t)}, importMeta: importMeta}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
		Files: []*internalpb.ImportFile{
			{Id: 1, Paths: []string{"a"}},
			{Id: 2, Paths: []string{"b"}},
			{Id: 3, Paths: []string{"c"}},
		},
	}, Tr: timerecord.NewTimeRecorder("import job")}
	sized := newPreImportTaskV3(&datapb.PreImportTaskV3{
		JobId: 1, TaskId: 10, CollectionId: 2, State: datapb.ImportTaskStateV2_Completed,
		FileStats: []*datapb.ImportV3FileStats{
			{FileId: 1, FileSize: 7, TotalMemorySize: 200}, // decoded size wins
			{FileId: 2, FileSize: 50, TotalMemorySize: 0},  // physical fallback
			{FileId: 3, FileSize: 0, TotalMemorySize: 0},   // empty
		},
	}, importMeta)
	preimportProbe := newPreImportTaskV3(&datapb.PreImportTaskV3{}, importMeta)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, int64(1), mock.Anything).
		RunAndReturn(func(_ context.Context, _ int64, filters ...ImportTaskFilter) []ImportTask {
			if len(filters) == 1 && filters[0](preimportProbe) {
				return []ImportTask{sized}
			}
			return nil
		}).Once()

	groups, err := groupSources(newImportV3JobContext(checker, job), job.GetFiles())
	require.NoError(t, err)
	// All three fit the default target, so one bin, sorted by the stats' sizes.
	require.Len(t, groups, 1)
	require.Len(t, groups[0], 3)
	require.Equal(t, []int64{200, 50, 0}, []int64{groups[0][0].size, groups[0][1].size, groups[0][2].size})
	require.Equal(t, []int64{1, 2, 3}, []int64{
		groups[0][0].file.GetId(), groups[0][1].file.GetId(), groups[0][2].file.GetId(),
	})
}

// TestPendingHandlerBackupCreatesPreImportV3Tasks pins the backup flow: a backup
// job no longer skips preimport and goes straight to Resharding; its Pending
// handler runs the count-only PreImportV3 stage like every other job.
func TestPendingHandlerBackupCreatesPreImportV3Tasks(t *testing.T) {
	ctx := context.Background()
	importMeta := NewMockImportMeta(t)
	alloc := allocator.NewMockAllocator(t)
	checker := &importCheckerV3{ctx: ctx, importMeta: importMeta, alloc: alloc}
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true, AutoID: true},
	}}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, Schema: schema, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
		State:   internalpb.ImportJobState_Pending,
		Options: []*commonpb.KeyValuePair{{Key: importutilv2.BackupFlag, Value: "true"}},
		Files: []*internalpb.ImportFile{
			{Id: 1, Paths: []string{"insert", "delta"}},
			{Id: 2, Paths: []string{"insert2"}},
		},
	}, Tr: timerecord.NewTimeRecorder("import job")}
	require.False(t, importV3NeedsIDRanges(job), "a backup job needs no ID ranges")

	importMeta.EXPECT().GetTaskByJob(mock.Anything, int64(1), mock.Anything).Return(nil).Once()
	alloc.EXPECT().AllocN(int64(1)).Return(int64(20), int64(21), nil).Once()
	var added ImportTask
	importMeta.EXPECT().AddTask(mock.Anything, mock.Anything).Run(func(_ context.Context, t ImportTask) {
		added = t
	}).Return(nil).Once()
	importMeta.EXPECT().UpdateJob(mock.Anything, int64(1), mock.Anything).RunAndReturn(
		func(_ context.Context, _ int64, actions ...UpdateJobAction) error {
			for _, a := range actions {
				a(job)
			}
			return nil
		}).Once()

	require.NoError(t, pendingHandler{}.Handle(newImportV3JobContext(checker, job)))
	require.NotNil(t, added, "the Pending handler must create a PreImportV3 task")
	preimport, ok := added.(*preImportV3Task)
	require.True(t, ok, "expected a preImportV3Task, got %T", added)
	require.Equal(t, PreImportTaskV3Type, preimport.GetType())
	stats := preimport.GetV3FileStats()
	require.Len(t, stats, 2)
	require.Equal(t, []int64{1, 2}, []int64{stats[0].GetFileId(), stats[1].GetFileId()})
	require.Equal(t, internalpb.ImportJobState_PreImporting, job.GetState())
}

func TestBuildReshardTaskPlanDerivesExecutionInput(t *testing.T) {
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, Schema: schema, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
		Files: []*internalpb.ImportFile{{Id: 1, Paths: []string{"a.json"}}, {Id: 2, Paths: []string{"b.json"}}},
	}}
	task := &datapb.ReshardTask{JobId: 1, TaskId: 10, CollectionId: 2, FileIds: []int64{2}}
	plan, err := reshardPlan(job, task, getImportV3Config())
	require.NoError(t, err)
	require.Equal(t, int64(2), plan.GetCollectionId())
	require.Len(t, plan.GetFiles(), 1)
	require.Equal(t, int64(2), plan.GetFiles()[0].GetId())
	require.Equal(t, []string{"v0"}, plan.GetVchannels())
	require.Equal(t, []int64{3}, plan.GetPartitionIds())
	require.NotNil(t, plan.GetCollectionSchema())
	require.Greater(t, plan.GetFragmentSize(), int64(0))

	task.FileIds = []int64{9}
	_, err = reshardPlan(job, task, getImportV3Config())
	require.Error(t, err)
}

// fragmentSizeInMB is refreshable but validated only at startup; a hot refresh
// to an invalid value must fail both the plan derivation and task creation with
// a terminal error, so the checker fails the job loudly instead of reaching the
// DataNode as a zero fragment target (which would flush every non-empty bucket
// after every batch) or reserving a bogus slot.
func TestCreateReshardTaskRejectsInvalidFragmentSize(t *testing.T) {
	liveKey := paramtable.Get().DataCoordCfg.ImportFragmentSizeInMB.Key
	defer paramtable.Get().Reset(liveKey)

	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, Schema: schema, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
		Files: []*internalpb.ImportFile{{Id: 1, Paths: []string{"a.json"}}},
	}}
	task := &datapb.ReshardTask{JobId: 1, TaskId: 10, CollectionId: 2, FileIds: []int64{1}}
	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: context.Background(), importMeta: importMeta}

	for _, invalid := range []string{"0", "", "not-a-number", "-4"} {
		paramtable.Get().Save(liveKey, invalid)
		_, err := reshardPlan(job, task, getImportV3Config())
		require.Error(t, err, "value=%q", invalid)
		require.Contains(t, err.Error(), "fragmentSizeInMB")

		err = createTask(newImportV3JobContext(checker, job), 10, []reshardSource{{file: &internalpb.ImportFile{Id: 1}, size: 1}})
		require.Error(t, err, "value=%q", invalid)
		require.Contains(t, err.Error(), "fragmentSizeInMB")
		require.True(t, errors.Is(err, merr.ErrImportSysFailed), "value=%q", invalid)
	}
}

func TestCreateImportV3TaskRejectsMissingDataTs(t *testing.T) {
	checker := &importCheckerV3{ctx: context.Background()}
	job := &Job{ImportJob: &datapb.ImportJob{JobID: 1, CollectionID: 2}}
	err := createImportTaskV3(
		newImportV3JobContext(checker, job),
		&importv3pb.WriterSpec{},
		10, 100,
		importTaskV3Spec{channel: "v0", partitionID: 4},
	)
	require.Error(t, err)
}

func TestReshardTasksAllCompletedStates(t *testing.T) {
	ctx := context.Background()
	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: ctx, importMeta: importMeta}
	job := &Job{ImportJob: &datapb.ImportJob{JobID: 1}}

	newTask := func(state datapb.ImportTaskStateV2, taskID int64) *reshardTask {
		return newReshardTask(&datapb.ReshardTask{
			JobId: 1, TaskId: taskID, State: state,
		}, importMeta, nil, nil)
	}

	t.Run("failed task terminates the job", func(t *testing.T) {
		importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).
			Return([]ImportTask{newTask(datapb.ImportTaskStateV2_Failed, 10)}).Once()
		completed, err := reshardTasksAllCompleted(newImportV3JobContext(checker, job))
		require.False(t, completed)
		require.Error(t, err)
	})

	t.Run("incomplete task waits without reading manifests", func(t *testing.T) {
		// The status-only check must not touch object storage: no chunkManager
		// is wired into the checker, so any manifest read would nil-panic.
		importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).
			Return([]ImportTask{
				newTask(datapb.ImportTaskStateV2_Completed, 10),
				newTask(datapb.ImportTaskStateV2_InProgress, 11),
			}).Once()
		completed, err := reshardTasksAllCompleted(newImportV3JobContext(checker, job))
		require.False(t, completed)
		require.NoError(t, err)
	})

	t.Run("all completed", func(t *testing.T) {
		importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).
			Return([]ImportTask{
				newTask(datapb.ImportTaskStateV2_Completed, 10),
				newTask(datapb.ImportTaskStateV2_Completed, 11),
			}).Once()
		completed, err := reshardTasksAllCompleted(newImportV3JobContext(checker, job))
		require.True(t, completed)
		require.NoError(t, err)
	})
}

// TestBuildImportV3SegmentPlansPacksDefaultFragmentTarget pins the documented
// premise that one segment plan holds about 8 default-sized fragments: eight
// 128MiB fragments fit a 1GiB target in one plan, and the ninth fragment
// opens a second plan. A single oversized fragment still owns a plan alone.
func TestBuildImportV3SegmentPlansPacksDefaultFragmentTarget(t *testing.T) {
	const mib = int64(1024 * 1024)
	newFragments := func(n int) []importV3PlanningFragment {
		fragments := make([]importV3PlanningFragment, 0, n)
		for i := 0; i < n; i++ {
			fragments = append(fragments, importV3PlanningFragment{
				sourceID: 1, channelIndex: 0, partitionID: 10,
				seq: int64(i), path: fmt.Sprintf("f%d", i), rows: 100, bytes: 128 * mib,
			})
		}
		return fragments
	}
	plans := buildImportV3SegmentPlans(newFragments(8), []string{"v0"}, 1024*mib)
	require.Len(t, plans, 1)
	require.Len(t, plans[0].fragments, 8)

	plans = buildImportV3SegmentPlans(newFragments(9), []string{"v0"}, 1024*mib)
	require.Len(t, plans, 2)
	require.Len(t, plans[0].fragments, 8)
	require.Len(t, plans[1].fragments, 1)

	oversized := []importV3PlanningFragment{
		{sourceID: 1, channelIndex: 0, partitionID: 10, seq: 0, path: "big", rows: 1, bytes: 2 * 1024 * mib},
		{sourceID: 1, channelIndex: 0, partitionID: 10, seq: 1, path: "small", rows: 1, bytes: 128 * mib},
	}
	plans = buildImportV3SegmentPlans(oversized, []string{"v0"}, 1024*mib)
	require.Len(t, plans, 2)
	require.Equal(t, "big", plans[0].fragments[0].GetPath())
	require.Equal(t, "small", plans[1].fragments[0].GetPath())
}

func TestMissingImportTaskV3Specs(t *testing.T) {
	fragments := []importV3PlanningFragment{
		{sourceID: 1, channelIndex: 0, partitionID: 10, seq: 1, path: "f1", rows: 1, bytes: 4},
		{sourceID: 1, channelIndex: 0, partitionID: 10, seq: 2, path: "f2", rows: 100, bytes: 4},
		{sourceID: 1, channelIndex: 0, partitionID: 10, seq: 3, path: "f3", rows: 100, bytes: 4},
	}
	existing := []*importv3pb.FragmentRef{{Path: "f1", Rows: 1}}
	missing, err := missingImportTaskV3Specs(fragments, existing, []string{"v0"}, 10)
	require.NoError(t, err)
	require.Len(t, missing, 1)
	require.Equal(t, []string{"f2", "f3"}, []string{missing[0].fragments[0].GetPath(), missing[0].fragments[1].GetPath()})
	require.Equal(t, int64(200), missing[0].rows)

	// A ready ref counts even if the row count differs: the match is by path,
	// so the mismatch is reported (as an integrity error naming both counts)
	// rather than silently covering the fragment.
	_, err = missingImportTaskV3Specs(fragments, []*importv3pb.FragmentRef{{Path: "f1", Rows: 999}}, []string{"v0"}, 10)
	require.ErrorContains(t, err, "row count 999 does not match the manifest row count 1")

	// A ref whose path is no longer in the planning input, and two refs for one
	// path, are integrity errors.
	_, err = missingImportTaskV3Specs(fragments, []*importv3pb.FragmentRef{{Path: "gone", Rows: 1}}, []string{"v0"}, 10)
	require.ErrorContains(t, err, "outside current planning input")
	_, err = missingImportTaskV3Specs(fragments, []*importv3pb.FragmentRef{{Path: "f1", Rows: 1}, {Path: "f1", Rows: 1}}, []string{"v0"}, 10)
	require.ErrorContains(t, err, "duplicate fragment")
}

func TestLoadExistingImportV3Fragments(t *testing.T) {
	ctx := context.Background()
	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: ctx, importMeta: importMeta}
	job := &Job{ImportJob: &datapb.ImportJob{JobID: 1, CollectionID: 2}}
	task := NewImportTaskV3(&datapb.ImportTaskV3{
		JobId: 1, TaskId: 10, CollectionId: 2, State: datapb.ImportTaskStateV2_Pending,
		SegmentId: 100, Vchannel: "v0", PartitionId: 4,
		Fragments: []*importv3pb.FragmentRef{{Path: "f0", Rows: 5}},
	}, importMeta, nil, nil)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).Return([]ImportTask{task}).Once()

	fragments, err := loadExistingFragments(newImportV3JobContext(checker, job))
	require.NoError(t, err)
	require.Len(t, fragments, 1)
	require.Equal(t, "f0", fragments[0].GetPath())
}

func TestLoadExistingImportV3FragmentsRejectsIncompleteTask(t *testing.T) {
	ctx := context.Background()
	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: ctx, importMeta: importMeta}
	job := &Job{ImportJob: &datapb.ImportJob{JobID: 1, CollectionID: 2}}
	task := NewImportTaskV3(&datapb.ImportTaskV3{
		JobId: 1, TaskId: 10, CollectionId: 2, State: datapb.ImportTaskStateV2_Pending, SegmentId: 100,
	}, importMeta, nil, nil)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).Return([]ImportTask{task}).Once()

	_, err := loadExistingFragments(newImportV3JobContext(checker, job))
	require.Error(t, err)
}

func TestValidateImportV3StorageVersion(t *testing.T) {
	textSchema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, DataType: schemapb.DataType_Text},
	}}
	plainSchema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}}
	paramtable.Get().Save("common.storage.useLoonFFI", "false")
	defer paramtable.Get().Reset("common.storage.useLoonFFI")
	require.Error(t, validateImportV3StorageVersion(textSchema, importStorageVersion(false)))
	require.NoError(t, validateImportV3StorageVersion(plainSchema, importStorageVersion(false)))
	paramtable.Get().Save("common.storage.useLoonFFI", "true")
	require.NoError(t, validateImportV3StorageVersion(textSchema, importStorageVersion(false)))
}

func TestBuildImportV3TaskPlanDerivesExecutionInput(t *testing.T) {
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}}
	job := &Job{ImportJob: &datapb.ImportJob{JobID: 1, CollectionID: 2, Schema: schema, DataTs: 7}}
	task := &datapb.ImportTaskV3{
		JobId: 1, TaskId: 10, CollectionId: 2, Vchannel: "v0", PartitionId: 4, Rows: 5,
		Fragments: []*importv3pb.FragmentRef{{Path: "f0", Rows: 5}},
	}
	plan, _, err := importPlan(job, task, getImportV3Config())
	require.NoError(t, err)
	require.Equal(t, int64(4), plan.GetPartitionId())
	require.Equal(t, int64(5), plan.GetRows())
	require.Equal(t, uint64(7), plan.GetDataTs())
	require.Equal(t, int64(2), plan.GetCollectionId())
	require.NotNil(t, plan.GetCollectionSchema())
	require.False(t, plan.GetBackup())

	task.Rows = 0
	_, _, err = importPlan(job, task, getImportV3Config())
	require.Error(t, err)
}

// TestImportCheckerV3PlanningQuotaFailsJob pins the disk-quota
// exhaustion during Planning, driving the production checkPlanningJob ->
// planImportV3Job -> CheckImportV3DiskQuota path end to end: the job fails immediately
// with the quota reason instead of retrying silently every 2s tick with a
// fixed 40% progress and an empty reason. A transient planning error (here, a
// missing reshard manifest surfacing a raw object-store read error) must
// instead leave the job in Planning for the next tick.
func TestImportCheckerV3PlanningQuotaFailsJob(t *testing.T) {
	ctx := context.Background()
	mt, metaDomains, err := index.NewMemoryMetaWithIndex(t)
	require.NoError(t, err)
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{{FieldID: 100, DataType: schemapb.DataType_Int64, IsPrimaryKey: true}}}
	mt.AddCollection(&meta.CollectionInfo{ID: 2, Schema: schema})
	mt.ChunkManager = storage.NewLocalChunkManager(objectstorage.RootPath(t.TempDir()))
	cm := mt.ChunkManager

	// LogicalBytes feeds CheckImportV3DiskQuota's requestSize; the DiskQuota
	// param is MB-scaled by its formatter, so size the fragment above the
	// configured quota.
	manifest := &importv3pb.ReshardManifest{Fragments: []*importv3pb.FragmentDescriptor{{
		Path: "frag-0-0-0.parquet", Rows: 5, LogicalBytes: 200 << 20, VchannelIndex: 0, PartitionId: 3,
	}}}
	payload, err := proto.Marshal(manifest)
	require.NoError(t, err)
	manifestPath := path.Join(cm.RootPath(), metautil.BuildImportReshardResultPath(1, 10, 2))
	require.NoError(t, cm.Write(ctx, manifestPath, payload))

	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: metaDomains.IndexMeta, importMeta: importMeta}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, State: internalpb.ImportJobState_Planning,
		Schema: schema, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
	}}
	reshard := newReshardTask(&datapb.ReshardTask{
		JobId: 1, TaskId: 10, CollectionId: 2, RunId: 2, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)
	// loadExistingFragments queries the ImportTaskV3 set (empty here);
	// planImportV3Job then queries the reshard set. Probe the filter instead of
	// relying on call order.
	importTaskV3Probe := NewImportTaskV3(&datapb.ImportTaskV3{}, importMeta, nil, nil)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, mock.Anything, mock.Anything).
		RunAndReturn(func(_ context.Context, _ int64, filters ...ImportTaskFilter) []ImportTask {
			if len(filters) == 1 && filters[0](importTaskV3Probe) {
				return nil
			}
			return []ImportTask{reshard}
		}).Times(2)
	importMeta.EXPECT().GetActiveJobs(mock.Anything).Return(nil).Once()

	paramtable.Get().Save(paramtable.Get().QuotaConfig.DiskProtectionEnabled.Key, "true")
	paramtable.Get().Save(paramtable.Get().QuotaConfig.DiskQuota.Key, "100")
	defer paramtable.Get().Reset(paramtable.Get().QuotaConfig.DiskQuota.Key)
	defer paramtable.Get().Reset(paramtable.Get().QuotaConfig.DiskProtectionEnabled.Key)

	importMeta.EXPECT().UpdateJob(mock.Anything, int64(1), mock.Anything, mock.Anything).
		Run(func(_ context.Context, _ int64, actions ...UpdateJobAction) {
			applied := &Job{ImportJob: &datapb.ImportJob{}}
			for _, action := range actions {
				action(applied)
			}
			require.Equal(t, internalpb.ImportJobState_Failed, applied.GetState())
			require.Contains(t, applied.GetReason(), "disk quota exceeded")
		}).Return(nil).Once()

	checker.checkJob(job)

	// Transient half: an unwarmed collection cache makes validateImportV3Schema
	// return ErrServiceNotReady (retriable by design -- datacoord repopulates
	// the cache after a restart). No UpdateJob expectation is registered on
	// this mock, so any fail-the-job call fails the test; the job stays in
	// Planning for the next tick. (A missing manifest object is deliberately
	// NOT used here: it surfaces key-not-found, a permanent error the shared
	// denylist fails fast on.)
	freshMeta, freshMetaDomains, err := index.NewMemoryMetaWithIndex(t)
	require.NoError(t, err)
	freshMeta.ChunkManager = cm
	transientMeta := NewMockImportMeta(t)
	transientChecker := &importCheckerV3{ctx: ctx, meta: freshMeta, indexMeta: freshMetaDomains.IndexMeta, importMeta: transientMeta}
	transientChecker.checkJob(job)
	require.Equal(t, internalpb.ImportJobState_Planning, job.GetState())
}

// newImportV3PlanningTestMeta builds a memory meta with a PK-only collection and
// a local chunk manager, the minimum planImportV3 needs.
func newImportV3PlanningTestMeta(t *testing.T) (*meta.Meta, *index.IndexMeta, storage.ChunkManager, *schemapb.CollectionSchema) {
	t.Helper()
	m, dm, err := index.NewMemoryMetaWithIndex(t)
	require.NoError(t, err)
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
	}}
	m.AddCollection(&meta.CollectionInfo{ID: 2, Schema: schema})
	cm := storage.NewLocalChunkManager(objectstorage.RootPath(t.TempDir()))
	m.ChunkManager = cm
	return m, dm.IndexMeta, cm, schema
}

// newPlanImportV3ProbeImportMeta registers the two task-set probes planImportV3
// makes (the ImportTaskV3 set for recovery, the ReshardTask set for manifests).
func newPlanImportV3ProbeImportMeta(t *testing.T, importMeta *MockImportMeta, reshard []ImportTask) {
	t.Helper()
	importTaskProbe := NewImportTaskV3(&datapb.ImportTaskV3{}, importMeta, nil, nil)
	importMeta.EXPECT().GetTaskByJob(mock.Anything, int64(1), mock.Anything).
		RunAndReturn(func(_ context.Context, _ int64, filters ...ImportTaskFilter) []ImportTask {
			if len(filters) == 1 && filters[0](importTaskProbe) {
				return nil
			}
			return reshard
		}).Times(2)
}

// TestPlanImportV3CanonicalFragmentOrder drives planImportV3 end to end and pins
// the canonical fragment sort: channel ordinal, then partition, then source,
// then seq — regardless of manifest order.
func TestPlanImportV3CanonicalFragmentOrder(t *testing.T) {
	ctx := context.Background()
	paramtable.Get().Save(paramtable.Get().QuotaConfig.DiskProtectionEnabled.Key, "false")
	defer paramtable.Get().Reset(paramtable.Get().QuotaConfig.DiskProtectionEnabled.Key)

	mt, im, cm, schema := newImportV3PlanningTestMeta(t)
	// Each manifest lists its fragments out of canonical order.
	writeReshardManifest(t, cm, 1, 20, 1, &importv3pb.ReshardManifest{Fragments: []*importv3pb.FragmentDescriptor{
		{Path: "a2", Rows: 1, LogicalBytes: 10, VchannelIndex: 0, PartitionId: 3, Seq: 2},
		{Path: "a1", Rows: 1, LogicalBytes: 10, VchannelIndex: 0, PartitionId: 3, Seq: 1},
	}})
	writeReshardManifest(t, cm, 1, 30, 1, &importv3pb.ReshardManifest{Fragments: []*importv3pb.FragmentDescriptor{
		{Path: "b2", Rows: 1, LogicalBytes: 10, VchannelIndex: 1, PartitionId: 3, Seq: 2},
		{Path: "b1", Rows: 1, LogicalBytes: 10, VchannelIndex: 1, PartitionId: 3, Seq: 1},
	}})

	importMeta := NewMockImportMeta(t)
	checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: im, importMeta: importMeta, alloc: meta.NewMockAllocator(t)}
	job := &Job{ImportJob: &datapb.ImportJob{
		JobID: 1, CollectionID: 2, State: internalpb.ImportJobState_Planning, DataTs: 1,
		Schema: schema, Vchannels: []string{"v0", "v1"}, PartitionIDs: []int64{3},
	}}
	// The reshard set is returned out of task order too, so the sort — not the
	// query order — must decide the layout.
	reshard30 := newReshardTask(&datapb.ReshardTask{JobId: 1, TaskId: 30, CollectionId: 2, RunId: 1, State: datapb.ImportTaskStateV2_Completed}, importMeta, mt, nil)
	reshard20 := newReshardTask(&datapb.ReshardTask{JobId: 1, TaskId: 20, CollectionId: 2, RunId: 1, State: datapb.ImportTaskStateV2_Completed}, importMeta, mt, nil)
	newPlanImportV3ProbeImportMeta(t, importMeta, []ImportTask{reshard30, reshard20})

	var paths []string
	importMeta.EXPECT().AddTask(mock.Anything, mock.Anything).Run(func(_ context.Context, added ImportTask) {
		for _, f := range added.(*importTaskV3).task.Load().GetFragments() {
			paths = append(paths, f.GetPath())
		}
	}).Return(nil).Times(2)
	importMeta.EXPECT().UpdateJob(mock.Anything, int64(1), mock.Anything, mock.Anything).
		Run(func(_ context.Context, _ int64, actions ...UpdateJobAction) {
			require.Equal(t, internalpb.ImportJobState_Importing, applyJobActions(actions...).GetState())
		}).Return(nil).Once()

	require.NoError(t, planImportV3(newImportV3JobContext(checker, job)))
	require.Equal(t, []string{"a1", "a2", "b1", "b2"}, paths)
}

// TestPlanImportV3RejectsInvalidFragment pins the two ErrDataIntegrity gates a
// manifest fragment must pass: its channel ordinal must index the job's
// vchannels, and its partition must be one of the job's partitions.
func TestPlanImportV3RejectsInvalidFragment(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name string
		frag *importv3pb.FragmentDescriptor
		want string
	}{
		{
			name: "channel ordinal out of range",
			frag: &importv3pb.FragmentDescriptor{Path: "x", Rows: 1, LogicalBytes: 10, VchannelIndex: 5, PartitionId: 3},
			want: "channel ordinal is out of range",
		},
		{
			name: "partition outside the job",
			frag: &importv3pb.FragmentDescriptor{Path: "x", Rows: 1, LogicalBytes: 10, VchannelIndex: 0, PartitionId: 99},
			want: "outside the job",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mt, im, cm, schema := newImportV3PlanningTestMeta(t)
			writeReshardManifest(t, cm, 1, 20, 1, &importv3pb.ReshardManifest{Fragments: []*importv3pb.FragmentDescriptor{tc.frag}})
			importMeta := NewMockImportMeta(t)
			checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: im, importMeta: importMeta, alloc: meta.NewMockAllocator(t)}
			job := &Job{ImportJob: &datapb.ImportJob{
				JobID: 1, CollectionID: 2, State: internalpb.ImportJobState_Planning, DataTs: 1,
				Schema: schema, Vchannels: []string{"v0"}, PartitionIDs: []int64{3},
			}}
			reshard := newReshardTask(&datapb.ReshardTask{JobId: 1, TaskId: 20, CollectionId: 2, RunId: 1, State: datapb.ImportTaskStateV2_Completed}, importMeta, mt, nil)
			newPlanImportV3ProbeImportMeta(t, importMeta, []ImportTask{reshard})

			err := planImportV3(newImportV3JobContext(checker, job))
			require.ErrorContains(t, err, tc.want)
			require.ErrorIs(t, err, merr.ErrDataIntegrity)
		})
	}
}

// TestGroupSourcesBFDInvariants pins the one-dimensional BFD invariants beyond
// the trivial all-fit case: an oversized file owns its own bin, equal-size files
// keep their job ordinal (deterministic packing), and a set of files larger than
// the bin target spreads across multiple bins.
func TestGroupSourcesBFDInvariants(t *testing.T) {
	const mib = int64(1024 * 1024)
	// With the default 128MiB fragment target, one vchannel and one partition the
	// BFD bin target is 256MiB.
	build := func(t *testing.T, sizes []int64) [][]reshardSource {
		importMeta := NewMockImportMeta(t)
		files := make([]*internalpb.ImportFile, 0, len(sizes))
		stats := make([]*datapb.ImportV3FileStats, 0, len(sizes))
		for i, size := range sizes {
			id := int64(i + 1)
			files = append(files, &internalpb.ImportFile{Id: id})
			stats = append(stats, &datapb.ImportV3FileStats{FileId: id, TotalMemorySize: size})
		}
		job := &Job{ImportJob: &datapb.ImportJob{
			JobID: 1, CollectionID: 2, Vchannels: []string{"v0"}, PartitionIDs: []int64{3}, Files: files,
		}, Tr: timerecord.NewTimeRecorder("import job")}
		checker := &importCheckerV3{ctx: context.Background(), meta: &meta.Meta{ChunkManager: mocks2.NewChunkManager(t)}, importMeta: importMeta}
		sized := newPreImportTaskV3(&datapb.PreImportTaskV3{
			JobId: 1, TaskId: 10, CollectionId: 2, State: datapb.ImportTaskStateV2_Completed, FileStats: stats,
		}, importMeta)
		preimportProbe := newPreImportTaskV3(&datapb.PreImportTaskV3{}, importMeta)
		importMeta.EXPECT().GetTaskByJob(mock.Anything, int64(1), mock.Anything).
			RunAndReturn(func(_ context.Context, _ int64, filters ...ImportTaskFilter) []ImportTask {
				if len(filters) == 1 && filters[0](preimportProbe) {
					return []ImportTask{sized}
				}
				return nil
			}).Once()

		groups, err := groupSources(newImportV3JobContext(checker, job), job.GetFiles())
		require.NoError(t, err)
		return groups
	}

	t.Run("oversized file owns its own bin", func(t *testing.T) {
		groups := build(t, []int64{300 * mib, 100 * mib})
		require.Len(t, groups, 2)
		require.Equal(t, []int64{300 * mib}, []int64{groups[0][0].size})
		require.Equal(t, []int64{100 * mib}, []int64{groups[1][0].size})
	})

	t.Run("equal sizes keep their job ordinal", func(t *testing.T) {
		// file2 is the largest, so the two equal 100MiB files (1 and 3) pack in
		// job-ordinal order into the second bin.
		groups := build(t, []int64{100 * mib, 200 * mib, 100 * mib})
		require.Len(t, groups, 2)
		require.Equal(t, []int64{2}, []int64{groups[0][0].file.GetId()})
		require.Equal(t, []int64{1, 3}, []int64{groups[1][0].file.GetId(), groups[1][1].file.GetId()})
	})

	t.Run("files spread across multiple bins", func(t *testing.T) {
		groups := build(t, []int64{200 * mib, 200 * mib, 100 * mib})
		require.Len(t, groups, 3)
		require.Equal(t, []int64{200 * mib, 200 * mib, 100 * mib},
			[]int64{groups[0][0].size, groups[1][0].size, groups[2][0].size})
		for _, g := range groups {
			require.Len(t, g, 1)
		}
	})
}

// TestIsTerminalImportV3JobErr pins the shared denylist plus disk-quota
// exhaustion: the terminal codes fail the job immediately, while retriable
// errors (service not ready, a bare timeout) are left for the next tick.
func TestIsTerminalImportV3JobErr(t *testing.T) {
	require.True(t, importcommon.IsTerminalImportV3Err(merr.WrapErrDataIntegrityMsg("bad data")))
	require.True(t, importcommon.IsTerminalImportV3Err(merr.WrapErrImportSysFailedMsg("system failure")))
	require.True(t, importcommon.IsTerminalImportV3Err(merr.WrapErrImportFailedMsg("input defect")))
	require.True(t, importcommon.IsTerminalImportV3Err(merr.WrapErrServiceQuotaExceeded("disk quota exceeded")))
	require.False(t, importcommon.IsTerminalImportV3Err(merr.WrapErrServiceNotReadyMsg("collection cache warming")))
	require.False(t, importcommon.IsTerminalImportV3Err(context.DeadlineExceeded))
	require.False(t, importcommon.IsTerminalImportV3Err(nil))
}

// TestImportCheckerV3CheckJobNonPlanningDispatch pins checkJob's shared error
// policy on a non-Planning state: a terminal handler error fails the job with
// its reason, while a retriable error leaves it in place for the next tick.
func TestImportCheckerV3CheckJobNonPlanningDispatch(t *testing.T) {
	ctx := context.Background()

	t.Run("terminal handler error fails the job", func(t *testing.T) {
		mt, metaDomains, err := index.NewMemoryMetaWithIndex(t)
		require.NoError(t, err)
		// The cached collection schema disagrees with the frozen job schema, so
		// importingHandler's validateImportV3Schema returns a terminal error.
		mt.AddCollection(&meta.CollectionInfo{ID: 2, Schema: &schemapb.CollectionSchema{
			Fields: []*schemapb.FieldSchema{{FieldID: 1, DataType: schemapb.DataType_Int64}},
		}})
		importMeta := NewMockImportMeta(t)
		checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: metaDomains.IndexMeta, importMeta: importMeta}
		job := &Job{ImportJob: &datapb.ImportJob{
			JobID: 1, CollectionID: 2, State: internalpb.ImportJobState_Importing,
			Schema: newPreimportV3TestSchema(),
		}}
		importMeta.EXPECT().UpdateJob(mock.Anything, int64(1), mock.Anything, mock.Anything).
			Run(func(_ context.Context, _ int64, actions ...UpdateJobAction) {
				applied := applyJobActions(actions...)
				require.Equal(t, internalpb.ImportJobState_Failed, applied.GetState())
				require.Contains(t, applied.GetReason(), "schema projection mismatch")
			}).Return(nil).Once()

		checker.checkJob(job)
	})

	t.Run("transient handler error keeps the job retriable", func(t *testing.T) {
		mt, metaDomains, err := index.NewMemoryMetaWithIndex(t)
		require.NoError(t, err) // no collection cached yet
		importMeta := NewMockImportMeta(t)
		checker := &importCheckerV3{ctx: ctx, meta: mt, indexMeta: metaDomains.IndexMeta, importMeta: importMeta}
		job := &Job{ImportJob: &datapb.ImportJob{
			JobID: 1, CollectionID: 2, State: internalpb.ImportJobState_Importing,
			Schema: newPreimportV3TestSchema(),
		}}
		// No UpdateJob expectation: an unwarmed cache is retriable, not terminal.

		checker.checkJob(job)
		require.Equal(t, internalpb.ImportJobState_Importing, job.GetState())
	})
}

// TestImportV3LogRangeWidth pins the reserved log-ID width per imported segment:
// one manifest plus one log per BM25 output field, and for StorageV2 one packed
// binlog per column group.
func TestImportV3LogRangeWidth(t *testing.T) {
	groups := []*importv3pb.ColumnGroupSpec{{Id: 0}, {Id: 1}}

	v3 := &importv3pb.WriterSpec{StorageVersion: storage.StorageV3, Groups: groups}
	width, err := importV3LogRangeWidth(v3, 0)
	require.NoError(t, err)
	require.Equal(t, int64(1), width, "V3 reserves the manifest only")
	width, err = importV3LogRangeWidth(v3, 2)
	require.NoError(t, err)
	require.Equal(t, int64(3), width, "V3 adds one log per BM25 field")

	v2 := &importv3pb.WriterSpec{StorageVersion: storage.StorageV2, Groups: groups}
	width, err = importV3LogRangeWidth(v2, 2)
	require.NoError(t, err)
	require.Equal(t, int64(5), width, "V2 adds one packed binlog per column group")
}

// TestBM25OutputFieldCount pins the BM25 output-column count: only BM25
// functions contribute, and each contributes all of its output field ids.
func TestBM25OutputFieldCount(t *testing.T) {
	schema := &schemapb.CollectionSchema{Functions: []*schemapb.FunctionSchema{
		{Type: schemapb.FunctionType_BM25, OutputFieldIds: []int64{101, 102}},
		{Type: schemapb.FunctionType_MinHash, OutputFieldIds: []int64{200}},
		{Type: schemapb.FunctionType_BM25, OutputFieldIds: []int64{103}},
	}}
	require.Equal(t, 3, bm25OutputFieldCount(schema))
	require.Equal(t, 0, bm25OutputFieldCount(&schemapb.CollectionSchema{}))
}

func TestImportCheckerV3CheckCollection(t *testing.T) {
	tests := []struct {
		name     string
		coll     *meta.CollectionInfo
		state    internalpb.ImportJobState
		wantFail bool
	}{
		{"created", &meta.CollectionInfo{ID: 2}, internalpb.ImportJobState_Importing, false},
		{"dropping", &meta.CollectionInfo{ID: 2, State: etcdpb.CollectionState_CollectionDropping}, internalpb.ImportJobState_Importing, true},
		{"missing", nil, internalpb.ImportJobState_Importing, true},
		{"missing keeps committing", nil, internalpb.ImportJobState_Committing, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			importMeta := NewMockImportMeta(t)
			m := meta.NewMetaWithCollections()
			if tc.coll != nil {
				m.AddCollection(tc.coll)
			}
			checker := &importCheckerV3{ctx: context.Background(), meta: m, importMeta: importMeta}
			job := &Job{ImportJob: &datapb.ImportJob{JobID: 1, CollectionID: 2, State: tc.state}}
			if tc.wantFail {
				importMeta.EXPECT().UpdateJob(mock.Anything, int64(1), mock.Anything, mock.Anything).
					Run(func(_ context.Context, _ int64, actions ...UpdateJobAction) {
						require.Equal(t, internalpb.ImportJobState_Failed, applyJobActions(actions...).GetState())
					}).Return(nil).Once()
			}
			checker.CheckCollection(2, []ImportJob{job})
		})
	}
}

func newTestImportMeta(t *testing.T) ImportMeta {
	t.Helper()
	catalog := mocks.NewDataCoordCatalog(t)
	catalog.EXPECT().ListImportJobs(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListPreImportTasks(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListImportTasks(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListPreImportTasksV3(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListReshardTasks(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListImportTasksV3(mock.Anything).Return(nil, nil)
	catalog.EXPECT().SaveImportJob(mock.Anything, mock.Anything).Return(nil).Maybe()
	catalog.EXPECT().SavePreImportTaskV3(mock.Anything, mock.Anything).Return(nil).Maybe()
	catalog.EXPECT().SaveReshardTask(mock.Anything, mock.Anything).Return(nil).Maybe()
	catalog.EXPECT().SaveImportTaskV3(mock.Anything, mock.Anything).Return(nil).Maybe()
	im, err := NewImportMeta(context.Background(), catalog, nil, nil)
	require.NoError(t, err)
	return im
}

func newAtomicAllocator(t *testing.T, start int64) *allocator.MockAllocator {
	t.Helper()
	var next atomic.Int64
	next.Store(start)
	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocN(mock.Anything).RunAndReturn(func(n int64) (int64, int64, error) {
		end := next.Add(n)
		return end - n, end, nil
	}).Maybe()
	return alloc
}

func TestImportCheckerV3ParallelExecutionAndNoHeadOfLineBlocking(t *testing.T) {
	ctx := context.Background()
	im := newTestImportMeta(t)
	alloc := newAtomicAllocator(t, 1000)

	job1Started := make(chan struct{})
	releaseJob1 := make(chan struct{})
	var job1Once sync.Once

	checker := NewImportCheckerV3(ctx, nil, nil, alloc, im, nil, ImportCheckerHooks{
		AssignImportIDRange: func(callCtx context.Context, job ImportJob, fileRows []int64) error {
			if job.GetJobID() == 1 {
				job1Once.Do(func() { close(job1Started) })
				select {
				case <-releaseJob1:
				case <-callCtx.Done():
					return callCtx.Err()
				}
			}
			ranges := make([]*commonpb.IDRange, len(fileRows))
			var cursor int64 = 1
			for i, rows := range fileRows {
				ranges[i] = &commonpb.IDRange{Begin: cursor, End: cursor + rows}
				cursor += rows
			}
			return im.UpdateJob(callCtx, job.GetJobID(), UpdateJobIDRanges(ranges))
		},
	}).(*importCheckerV3)
	checker.workers = 4

	schema := newPreimportV3TestSchema()
	for _, jobID := range []int64{1, 2} {
		require.NoError(t, im.AddJob(ctx, &Job{
			ImportJob: &datapb.ImportJob{
				JobID:          jobID,
				CollectionID:   10 + jobID,
				Version:        internalpb.ImportVersion_ImportVersionV3,
				State:          internalpb.ImportJobState_AssigningIDRange,
				Vchannels:      []string{"v0"},
				ReadyVchannels: []string{"v0"},
				PartitionIDs:   []int64{100},
				Schema:         schema,
				Files:          []*internalpb.ImportFile{{Id: 1, Paths: []string{"a.parquet"}}},
			},
			Tr: timerecord.NewTimeRecorder("import job"),
		}))
		pt := newPreImportTaskV3(&datapb.PreImportTaskV3{
			JobId:        jobID,
			TaskId:       jobID * 10,
			CollectionId: 10 + jobID,
			State:        datapb.ImportTaskStateV2_Completed,
			FileStats:    []*datapb.ImportV3FileStats{{FileId: 1, TotalRows: 50, TotalMemorySize: 1024}},
		}, im)
		require.NoError(t, im.AddTask(ctx, pt))
	}

	oldInterval := Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue("60")
	defer Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue(oldInterval)

	go checker.Start()
	defer checker.Close()

	<-job1Started

	// Job 2 must complete AssigningIDRange -> Resharding while job 1 is still
	// parked inside AssignImportIDRange.
	require.Eventually(t, func() bool {
		return im.GetJob(ctx, 2).GetState() == internalpb.ImportJobState_Resharding
	}, 2*time.Second, 10*time.Millisecond)
	require.Equal(t, internalpb.ImportJobState_AssigningIDRange, im.GetJob(ctx, 1).GetState())
	require.Len(t, im.GetTaskByJob(ctx, 2, WithType(ReshardTaskType)), 1)

	close(releaseJob1)
	require.Eventually(t, func() bool {
		return im.GetJob(ctx, 1).GetState() == internalpb.ImportJobState_Resharding
	}, 2*time.Second, 10*time.Millisecond)
}

func TestImportCheckerV3PerJobMutualExclusionAndDirtyCoalescing(t *testing.T) {
	ctx := context.Background()
	im := newTestImportMeta(t)
	alloc := newAtomicAllocator(t, 2000)

	var activeCount atomic.Int32
	var maxConcurrent atomic.Int32
	var calls atomic.Int32
	firstEntered := make(chan struct{})
	releaseFirst := make(chan struct{})
	var firstOnce sync.Once

	checker := NewImportCheckerV3(ctx, nil, nil, alloc, im, nil, ImportCheckerHooks{
		AssignImportIDRange: func(callCtx context.Context, job ImportJob, fileRows []int64) error {
			cur := activeCount.Add(1)
			for {
				prev := maxConcurrent.Load()
				if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
					break
				}
			}
			defer activeCount.Add(-1)

			n := calls.Add(1)
			if n == 1 {
				firstOnce.Do(func() { close(firstEntered) })
				<-releaseFirst
				// Return transient error on first pass so the job stays in AssigningIDRange
				// and the coalesced dirty flag drives a second pass.
				return merr.WrapErrServiceUnavailable("transient")
			}
			ranges := []*commonpb.IDRange{{Begin: 1, End: 1 + fileRows[0]}}
			return im.UpdateJob(callCtx, job.GetJobID(), UpdateJobIDRanges(ranges))
		},
	}).(*importCheckerV3)
	checker.workers = 8

	require.NoError(t, im.AddJob(ctx, &Job{
		ImportJob: &datapb.ImportJob{
			JobID:          1,
			CollectionID:   10,
			Version:        internalpb.ImportVersion_ImportVersionV3,
			State:          internalpb.ImportJobState_AssigningIDRange,
			Vchannels:      []string{"v0"},
			ReadyVchannels: []string{"v0"},
			PartitionIDs:   []int64{100},
			Schema:         newPreimportV3TestSchema(),
			Files:          []*internalpb.ImportFile{{Id: 1, Paths: []string{"a.parquet"}}},
		},
		Tr: timerecord.NewTimeRecorder("import job"),
	}))
	require.NoError(t, im.AddTask(ctx, newPreImportTaskV3(&datapb.PreImportTaskV3{
		JobId:        1,
		TaskId:       10,
		CollectionId: 10,
		State:        datapb.ImportTaskStateV2_Completed,
		FileStats:    []*datapb.ImportV3FileStats{{FileId: 1, TotalRows: 10, TotalMemorySize: 256}},
	}, im)))

	oldInterval := Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue("60")
	defer Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue(oldInterval)

	go checker.Start()
	defer checker.Close()

	<-firstEntered

	// Burst notifications while job 1 is running: must coalesce into dirty and
	// never execute two workers for job 1 concurrently.
	for range 20 {
		checker.notifyJob(1)
	}
	close(releaseFirst)

	require.Eventually(t, func() bool {
		return im.GetJob(ctx, 1).GetState() == internalpb.ImportJobState_Resharding
	}, 2*time.Second, 10*time.Millisecond)
	require.Equal(t, int32(1), maxConcurrent.Load(), "same jobID must never run concurrently")
	require.Equal(t, int32(2), calls.Load(), "dirty wakeup must re-run the job once after the first pass")
}

func TestImportCheckerV3EventDrivenEndToEndChaining(t *testing.T) {
	ctx := context.Background()
	mt, indexMeta, cm, schema := newImportV3PlanningTestMeta(t)
	im := newTestImportMeta(t)
	alloc := newAtomicAllocator(t, 5000)

	// Deduplicate scheduler.Enqueue by taskID just like GlobalScheduler does.
	var seenMu sync.Mutex
	seenTask := make(map[int64]bool)
	enqueuedCh := make(chan ImportTask, 16)
	scheduler := task2.NewMockGlobalScheduler(t)
	scheduler.EXPECT().Enqueue(mock.Anything).Run(func(task task2.Task) {
		it := task.(ImportTask)
		seenMu.Lock()
		first := !seenTask[it.GetTaskID()]
		seenTask[it.GetTaskID()] = true
		seenMu.Unlock()
		if first {
			enqueuedCh <- it
		}
	}).Maybe()

	oldWait := Params.DataCoordCfg.WaitForIndex.SwapTempValue("false")
	defer Params.DataCoordCfg.WaitForIndex.SwapTempValue(oldWait)
	oldCheckInterval := Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue("60")
	defer Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue(oldCheckInterval)
	oldSchedInterval := Params.DataCoordCfg.ImportScheduleInterval.SwapTempValue("60")
	defer Params.DataCoordCfg.ImportScheduleInterval.SwapTempValue(oldSchedInterval)

	// Run Inspector and importCheckerV3 together with 60s tickers: all progress
	// must be driven by ImportMeta events (Meta -> CheckerV3 -> Meta -> Inspector -> GlobalScheduler).
	inspector := NewImportInspector(ctx, mt, im, scheduler, nil)
	checker := NewImportCheckerV3(ctx, mt, indexMeta, alloc, im, nil, ImportCheckerHooks{
		AssignImportIDRange: func(callCtx context.Context, job ImportJob, fileRows []int64) error {
			ranges := make([]*commonpb.IDRange, len(fileRows))
			var cursor int64 = 1
			for i, rows := range fileRows {
				ranges[i] = &commonpb.IDRange{Begin: cursor, End: cursor + rows}
				cursor += rows
			}
			return im.UpdateJob(callCtx, job.GetJobID(), UpdateJobIDRanges(ranges))
		},
		CommitImport: func(callCtx context.Context, job ImportJob) error {
			return im.UpdateJob(callCtx, job.GetJobID(),
				UpdateJobState(internalpb.ImportJobState_Completed),
				UpdateJobCompleteTime(time.Now().Format(time.RFC3339)),
			)
		},
	}).(*importCheckerV3)
	checker.workers = 4

	go inspector.Start()
	defer inspector.Close()
	go checker.Start()
	defer checker.Close()

	// Wait until both Inspector and CheckerV3 have subscribed to ImportMeta.
	require.Eventually(t, func() bool {
		m := im.(*Meta)
		m.listenersMu.RLock()
		defer m.listenersMu.RUnlock()
		return len(m.listeners) == 2
	}, time.Second, 5*time.Millisecond)

	// 1. AddJob wakes CheckerV3 (Pending -> PreImporting) and Inspector dispatches PreImportTaskV3.
	require.NoError(t, im.AddJob(ctx, &Job{
		ImportJob: &datapb.ImportJob{
			JobID:          1,
			CollectionID:   2,
			Version:        internalpb.ImportVersion_ImportVersionV3,
			State:          internalpb.ImportJobState_Pending,
			Vchannels:      []string{"v0"},
			ReadyVchannels: []string{"v0"},
			PartitionIDs:   []int64{3},
			Schema:         schema,
			DataTs:         100,
			AutoCommit:     true,
			Files:          []*internalpb.ImportFile{{Id: 1, Paths: []string{"f0.parquet"}}},
		},
		Tr: timerecord.NewTimeRecorder("import job"),
	}))

	var preImportTask ImportTask
	select {
	case preImportTask = <-enqueuedCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for PreImportTaskV3 dispatch via Inspector")
	}
	require.Equal(t, PreImportTaskV3Type, preImportTask.GetType())
	require.Eventually(t, func() bool {
		return im.GetJob(ctx, 1).GetState() == internalpb.ImportJobState_PreImporting
	}, time.Second, 5*time.Millisecond)

	// 2. Completing PreImportTaskV3 wakes CheckerV3 -> chains PreImporting -> AssigningIDRange -> Resharding,
	// and Inspector immediately dispatches ReshardTask.
	require.NoError(t, im.UpdateTask(ctx, preImportTask.GetTaskID(),
		UpdateV3FileStats([]*datapb.ImportV3FileStats{{FileId: 1, TotalRows: 10, TotalMemorySize: 1024}}),
		UpdateState(datapb.ImportTaskStateV2_Completed),
	))
	var reshard ImportTask
	select {
	case reshard = <-enqueuedCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for ReshardTask dispatch via Inspector")
	}
	require.Equal(t, ReshardTaskType, reshard.GetType())
	require.Equal(t, internalpb.ImportJobState_Resharding, im.GetJob(ctx, 1).GetState())

	// 3. Completing ReshardTask wakes CheckerV3 -> chains Resharding -> Planning -> Importing,
	// and Inspector immediately dispatches ImportTaskV3.
	manifest := &importv3pb.ReshardManifest{Fragments: []*importv3pb.FragmentDescriptor{{
		Path: "frag-0.parquet", Rows: 10, LogicalBytes: 1024, VchannelIndex: 0, PartitionId: 3,
	}}}
	payload, err := proto.Marshal(manifest)
	require.NoError(t, err)
	reshardProto := reshard.(*reshardTask).task.Load()
	manifestPath := path.Join(cm.RootPath(), metautil.BuildImportReshardResultPath(1, reshardProto.GetTaskId(), reshardProto.GetRunId()))
	require.NoError(t, cm.Write(ctx, manifestPath, payload))

	require.NoError(t, im.UpdateTask(ctx, reshard.GetTaskID(), UpdateState(datapb.ImportTaskStateV2_Completed)))
	var importTask ImportTask
	select {
	case importTask = <-enqueuedCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for ImportTaskV3 dispatch via Inspector")
	}
	require.Equal(t, ImportTaskV3Type, importTask.GetType())
	require.Eventually(t, func() bool {
		return im.GetJob(ctx, 1).GetState() == internalpb.ImportJobState_Importing
	}, time.Second, 5*time.Millisecond)

	// 4. Completing ImportTaskV3 wakes CheckerV3 -> chains Importing -> IndexBuilding -> Uncommitted -> Completed.
	require.NoError(t, im.UpdateTask(ctx, importTask.GetTaskID(), UpdateState(datapb.ImportTaskStateV2_Completed)))
	require.Eventually(t, func() bool {
		return im.GetJob(ctx, 1).GetState() == internalpb.ImportJobState_Completed
	}, 2*time.Second, 10*time.Millisecond)
	require.Empty(t, im.GetActionableJobs(ctx))
	require.Zero(t, im.CountActiveJobs(ctx))
}

func TestImportCheckerV3ChainingStopsOnNonProgressStatesAndIgnoresV2(t *testing.T) {
	ctx := context.Background()
	im := newTestImportMeta(t)
	var assignCalls atomic.Int32

	checker := &importCheckerV3{
		ctx:        ctx,
		importMeta: im,
		hooks: ImportCheckerHooks{
			GetReplicationRole: func(context.Context) (replicateutil.Role, bool, error) {
				assignCalls.Add(1)
				return replicateutil.RoleSecondary, true, nil
			},
		},
	}
	require.NoError(t, im.AddJob(ctx, &Job{
		ImportJob: &datapb.ImportJob{
			JobID:          1,
			CollectionID:   2,
			Version:        internalpb.ImportVersion_ImportVersionV3,
			State:          internalpb.ImportJobState_AssigningIDRange,
			Vchannels:      []string{"v0"},
			ReadyVchannels: []string{"v0"},
			Files:          []*internalpb.ImportFile{{Id: 1}},
		},
		Tr: timerecord.NewTimeRecorder("import job"),
	}))

	// Secondary waits for replicated UpdateImport without looping.
	checker.processJob(1)
	require.Equal(t, int32(1), assignCalls.Load())
	require.Equal(t, internalpb.ImportJobState_AssigningIDRange, im.GetJob(ctx, 1).GetState())

	// Manual-commit Uncommitted job stops after one check.
	require.NoError(t, im.AddJob(ctx, &Job{
		ImportJob: &datapb.ImportJob{
			JobID:          2,
			CollectionID:   2,
			Version:        internalpb.ImportVersion_ImportVersionV3,
			State:          internalpb.ImportJobState_Uncommitted,
			AutoCommit:     false,
			Vchannels:      []string{"v0"},
			ReadyVchannels: []string{"v0"},
		},
		Tr: timerecord.NewTimeRecorder("import job"),
	}))
	checker.processJob(2)
	require.Equal(t, internalpb.ImportJobState_Uncommitted, im.GetJob(ctx, 2).GetState())

	// V2 job passed to processJob must be ignored so V3 handlers never mutate V2 state.
	require.NoError(t, im.AddJob(ctx, &Job{
		ImportJob: &datapb.ImportJob{
			JobID:          3,
			CollectionID:   2,
			Version:        internalpb.ImportVersion_ImportVersionV2,
			State:          internalpb.ImportJobState_Pending,
			Vchannels:      []string{"v0"},
			ReadyVchannels: []string{"v0"},
			Files:          []*internalpb.ImportFile{{Id: 1}},
		},
		Tr: timerecord.NewTimeRecorder("import job"),
	}))
	checker.processJob(3)
	require.Equal(t, internalpb.ImportJobState_Pending, im.GetJob(ctx, 3).GetState())
	require.Empty(t, im.GetTaskByJob(ctx, 3))
}

func TestImportCheckerV3ConcurrentPlanningDiskQuotaReservation(t *testing.T) {
	ctx := context.Background()
	mt, indexMeta, cm, schema := newImportV3PlanningTestMeta(t)

	job1InAddTask := make(chan struct{})
	releaseJob1AddTask := make(chan struct{})
	var job1Once sync.Once

	catalog := mocks.NewDataCoordCatalog(t)
	catalog.EXPECT().ListImportJobs(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListPreImportTasks(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListImportTasks(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListPreImportTasksV3(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListReshardTasks(mock.Anything).Return(nil, nil)
	catalog.EXPECT().ListImportTasksV3(mock.Anything).Return(nil, nil)
	catalog.EXPECT().SaveImportJob(mock.Anything, mock.Anything).Return(nil).Maybe()
	catalog.EXPECT().SaveReshardTask(mock.Anything, mock.Anything).Return(nil).Maybe()
	catalog.EXPECT().SaveImportTaskV3(mock.Anything, mock.Anything).RunAndReturn(
		func(_ context.Context, task *datapb.ImportTaskV3) error {
			if task.GetJobId() == 1 {
				job1Once.Do(func() { close(job1InAddTask) })
				<-releaseJob1AddTask
			}
			return nil
		}).Maybe()

	im, err := NewImportMeta(ctx, catalog, nil, nil)
	require.NoError(t, err)
	alloc := newAtomicAllocator(t, 9000)

	// Quota allows one 100 MiB job (150 MiB limit) + one 40 MiB job,
	// but not two concurrent 100 MiB jobs.
	Params.Save(Params.QuotaConfig.DiskProtectionEnabled.Key, "true")
	Params.Save(Params.QuotaConfig.DiskQuota.Key, "150")
	defer Params.Reset(Params.QuotaConfig.DiskQuota.Key)
	defer Params.Reset(Params.QuotaConfig.DiskProtectionEnabled.Key)

	for _, jobID := range []int64{1, 2} {
		manifest := &importv3pb.ReshardManifest{Fragments: []*importv3pb.FragmentDescriptor{{
			Path: fmt.Sprintf("frag-%d.parquet", jobID), Rows: 10, LogicalBytes: 100 << 20, VchannelIndex: 0, PartitionId: 3,
		}}}
		payload, err := proto.Marshal(manifest)
		require.NoError(t, err)
		manifestPath := path.Join(cm.RootPath(), metautil.BuildImportReshardResultPath(jobID, jobID*10, 1))
		require.NoError(t, cm.Write(ctx, manifestPath, payload))

		require.NoError(t, im.AddJob(ctx, &Job{
			ImportJob: &datapb.ImportJob{
				JobID:          jobID,
				CollectionID:   2,
				Version:        internalpb.ImportVersion_ImportVersionV3,
				State:          internalpb.ImportJobState_Planning,
				Vchannels:      []string{"v0"},
				ReadyVchannels: []string{"v0"},
				PartitionIDs:   []int64{3},
				Schema:         schema,
				DataTs:         100,
			},
			Tr: timerecord.NewTimeRecorder("import job"),
		}))
		require.NoError(t, im.AddTask(ctx, newReshardTask(&datapb.ReshardTask{
			JobId: jobID, TaskId: jobID * 10, CollectionId: 2, RunId: 1, State: datapb.ImportTaskStateV2_Completed,
		}, im, mt, alloc)))
	}

	checker := NewImportCheckerV3(ctx, mt, indexMeta, alloc, im, nil, ImportCheckerHooks{}).(*importCheckerV3)
	defer checker.Close()

	// 1. Start job 1 planning and pause it right after quota reservation, before RequestedDiskSize is persisted.
	job1Done := make(chan struct{})
	go func() {
		defer close(job1Done)
		checker.checkJob(im.GetJob(ctx, 1))
	}()
	<-job1InAddTask

	// Concurrently plan job 2 (100 MiB): must observe job 1's in-flight reservation and fail with quota exceeded.
	checker.checkJob(im.GetJob(ctx, 2))
	require.Equal(t, internalpb.ImportJobState_Failed, im.GetJob(ctx, 2).GetState())
	require.Contains(t, im.GetJob(ctx, 2).GetReason(), "disk quota exceeded")

	close(releaseJob1AddTask)
	<-job1Done
	require.Equal(t, internalpb.ImportJobState_Importing, im.GetJob(ctx, 1).GetState())
	require.Equal(t, int64(100<<20), im.GetJob(ctx, 1).GetRequestedDiskSize())
	require.Empty(t, checker.reservedByJob)

	// 2. Verify no double-counting even if job 1's RequestedDiskSize is already persisted
	// while its in-flight reservation entry has not been deleted yet.
	checker.reservedByJob[1] = diskQuotaReservation{collectionID: 2, bytes: 100 << 20}
	defer delete(checker.reservedByJob, 1)
	job3 := &Job{ImportJob: &datapb.ImportJob{JobID: 3, CollectionID: 2, Version: internalpb.ImportVersion_ImportVersionV3}}
	reserved, release, err := checker.reserveDiskQuota(ctx, job3, 40<<20)
	require.NoError(t, err, "persisted job 1 must not be double-counted with its in-flight reservation")
	require.Equal(t, int64(40<<20), reserved)
	release()
}

func TestImportCheckerV3CommitBroadcastTransientErrorDoesNotSpin(t *testing.T) {
	ctx := context.Background()
	im := newTestImportMeta(t)

	var commitCalls atomic.Int32
	firstCalled := make(chan struct{})
	var firstOnce sync.Once

	checker := NewImportCheckerV3(ctx, nil, nil, nil, im, nil, ImportCheckerHooks{
		CommitImport: func(callCtx context.Context, job ImportJob) error {
			// Mirror Server.broadcastCommitImportMessage when SegmentChangeEnabled=true:
			// persist CommitBroadcastStarted in-place before returning a transient broadcast error.
			if err := im.UpdateJob(callCtx, job.GetJobID(), UpdateJobCommitBroadcastStarted); err != nil {
				return err
			}
			commitCalls.Add(1)
			firstOnce.Do(func() { close(firstCalled) })
			return merr.WrapErrServiceUnavailable("transient broadcast failure")
		},
	}).(*importCheckerV3)
	checker.workers = 2

	require.NoError(t, im.AddJob(ctx, &Job{
		ImportJob: &datapb.ImportJob{
			JobID:          1,
			CollectionID:   2,
			Version:        internalpb.ImportVersion_ImportVersionV3,
			State:          internalpb.ImportJobState_Uncommitted,
			AutoCommit:     true,
			Vchannels:      []string{"v0"},
			ReadyVchannels: []string{"v0"},
		},
		Tr: timerecord.NewTimeRecorder("import job"),
	}))

	oldInterval := Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue("60")
	defer Params.DataCoordCfg.ImportCheckIntervalHigh.SwapTempValue(oldInterval)

	go checker.Start()
	defer checker.Close()

	select {
	case <-firstCalled:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for CommitImport")
	}

	// In-place CommitBroadcastStarted update must not re-dirty the job into a 0ms retry spin.
	time.Sleep(100 * time.Millisecond)
	require.Equal(t, int32(1), commitCalls.Load())
	require.True(t, im.GetJob(ctx, 1).GetCommitBroadcastStarted())
}
