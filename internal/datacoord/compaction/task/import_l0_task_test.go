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

package task

import (
	"context"
	"sync/atomic"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/msgpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
)

func importL0TestSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{
		Name: "docs",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		},
	}
}

func TestImportL0CompactionTask_FastFinishRetiresL0AndDefersPublicationToCommitCallback(t *testing.T) {
	ctx := context.Background()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	mt.AddCollection(&meta.CollectionInfo{ID: 1, Schema: importL0TestSchema(), VChannelNames: []string{"v0"}})

	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID:              701,
		CollectionID:    1,
		PartitionID:     common.AllPartitionsID,
		InsertChannel:   "v0",
		State:           commonpb.SegmentState_Flushed,
		Level:           datapb.SegmentLevel_L0,
		StorageVersion:  storage.StorageV3,
		ManifestPath:    "/tmp/insert_log/1/-1/701@1",
		IsImporting:     true,
		CommitTimestamp: 900,
		NumOfRows:       5,
		Stats:           &datapb.Statistics{DeltaBinlogSize: 128, DeltaBinlogCount: 1, DeleteNumRows: 5},
	})))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID:              5001,
		CollectionID:    1,
		PartitionID:     10,
		InsertChannel:   "v0",
		State:           commonpb.SegmentState_Flushed,
		Level:           datapb.SegmentLevel_L1,
		StorageVersion:  storage.StorageV3,
		ManifestPath:    "/tmp/insert_log/1/10/5001@1",
		IsImporting:     true,
		CommitTimestamp: 0,
		NumOfRows:       5,
	})))

	var recomputeCalls atomic.Int32
	patchRecompute := mockey.Mock((*meta.Meta).RecomputeCompactionDataView).To(func(*meta.Meta, context.Context, int64) {
		recomputeCalls.Add(1)
	}).Build()
	defer patchRecompute.UnPatch()

	patchSaveTask := mockey.Mock((*L0CompactionTask).saveTaskMeta).Return(nil).Build()
	defer patchSaveTask.UnPatch()

	task := NewL0CompactionTask(&datapb.CompactionTask{
		PlanID:        801,
		TriggerID:     77,
		CollectionID:  1,
		PartitionID:   common.AllPartitionsID,
		Channel:       "v0",
		Type:          datapb.CompactionType_ImportLevel0DeleteCompaction,
		State:         datapb.CompactionTaskState_pipelining,
		Schema:        importL0TestSchema(),
		Pos:           &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 900},
		InputSegments: []int64{701},
		TotalRows:     5,
	}, allocator.NewMockAllocator(t), mt, nil)

	task.CreateTaskOnWorker(1, nil, taskcommon.Resource{})
	require.Equal(t, datapb.CompactionTaskState_meta_saved, task.GetTaskProto().GetState())
	require.True(t, task.Process())
	require.Equal(t, datapb.CompactionTaskState_completed, task.GetTaskProto().GetState())
	require.Equal(t, datapb.CompactionTaskState_completed, task.GetTaskProto().GetTerminalState())

	retired := mt.GetSegment(ctx, 701)
	require.Equal(t, commonpb.SegmentState_Dropped, retired.GetState())
	require.True(t, retired.GetCompacted())
	require.True(t, retired.GetIsImporting(), "retired import L0 keeps IsImporting pin until job reaches Completed")

	upsertSeg := mt.GetSegment(ctx, 5001)
	require.True(t, upsertSeg.GetIsImporting(), "Phase-1 L0 compaction must never publish S_upsert before SegmentChangeGroup Phase 2")
	require.Zero(t, recomputeCalls.Load(), "ImportLevel0DeleteCompaction defers DataView recomputation until CommitImportV2AckCallback Phase 2")
}

func TestImportL0CompactionTask_CapsMemoryBasisExcludesImportingSegmentsAndFastForwardsRecovery(t *testing.T) {
	ctx := context.Background()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	mt.AddCollection(&meta.CollectionInfo{ID: 1, Schema: importL0TestSchema(), VChannelNames: []string{"v0"}})

	// Existing target segment (created before T_commit=900).
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID:             200,
		CollectionID:   1,
		PartitionID:    10,
		InsertChannel:  "v0",
		State:          commonpb.SegmentState_Flushed,
		Level:          datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3,
		ManifestPath:   "/tmp/insert_log/1/10/200@1",
		DmlPosition:    &msgpb.MsgPosition{Timestamp: 500},
		NumOfRows:      100,
		Stats:          &datapb.Statistics{StatsBinlogSize: 1 << 20},
	})))
	// Large streaming import L0 segment (20 GiB uncompressed delta size, IsImporting=true, CommitTimestamp=900).
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID:              702,
		CollectionID:    1,
		PartitionID:     common.AllPartitionsID,
		InsertChannel:   "v0",
		State:           commonpb.SegmentState_Flushed,
		Level:           datapb.SegmentLevel_L0,
		StorageVersion:  storage.StorageV3,
		ManifestPath:    "/tmp/insert_log/1/-1/702@1",
		IsImporting:     true,
		CommitTimestamp: 900,
		NumOfRows:       50_000_000,
		Stats:           &datapb.Statistics{DeltaBinlogSize: 20 << 30, DeltaBinlogCount: 320, DeleteNumRows: 50_000_000},
	})))
	// Upsert L1 segment from the same job (IsImporting=true) must NOT be selected as target.
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID:             5002,
		CollectionID:   1,
		PartitionID:    10,
		InsertChannel:  "v0",
		State:          commonpb.SegmentState_Flushed,
		Level:          datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3,
		ManifestPath:   "/tmp/insert_log/1/10/5002@1",
		IsImporting:    true,
		NumOfRows:      50,
	})))

	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocN(mock.Anything).Return(int64(10000), int64(10010), nil)

	task := NewL0CompactionTask(&datapb.CompactionTask{
		PlanID:        802,
		TriggerID:     78,
		CollectionID:  1,
		PartitionID:   common.AllPartitionsID,
		Channel:       "v0",
		Type:          datapb.CompactionType_ImportLevel0DeleteCompaction,
		State:         datapb.CompactionTaskState_pipelining,
		Schema:        importL0TestSchema(),
		Pos:           &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 900},
		InputSegments: []int64{702},
		TotalRows:     50_000_000,
	}, alloc, mt, nil)

	res := task.GetTaskResource()
	require.Less(t, res.Memory, int64(8<<30), "ImportLevel0DeleteCompaction must cap streaming delta memory basis")

	plan, err := task.BuildCompactionRequest()
	require.NoError(t, err)
	require.Len(t, plan.GetSegmentBinlogs(), 2, "must include 1 input L0 segment and 1 older target L1 segment")
	require.Equal(t, int64(702), plan.GetSegmentBinlogs()[0].GetSegmentID())
	require.Equal(t, uint64(900), plan.GetSegmentBinlogs()[0].GetCommitTimestamp())
	require.Equal(t, int64(200), plan.GetSegmentBinlogs()[1].GetSegmentID())

	var recomputeCalls atomic.Int32
	patchRecompute := mockey.Mock((*meta.Meta).RecomputeCompactionDataView).To(func(*meta.Meta, context.Context, int64) {
		recomputeCalls.Add(1)
	}).Build()
	defer patchRecompute.UnPatch()
	patchSaveTask := mockey.Mock((*L0CompactionTask).saveTaskMeta).Return(nil).Build()
	defer patchSaveTask.UnPatch()

	require.NoError(t, task.SaveSegmentMeta(nil))
	require.Equal(t, commonpb.SegmentState_Dropped, mt.GetSegment(ctx, 702).GetState())
	require.True(t, mt.GetSegment(ctx, 702).GetCompacted())
	require.True(t, mt.GetSegment(ctx, 5002).GetIsImporting())
	require.Zero(t, recomputeCalls.Load())

	// Simulate crash after SaveSegmentMeta committed (702 is Dropped && Compacted) before SetState(meta_saved):
	// both executing (QueryTaskOnWorker with nil cluster, proving l0MutationApplied runs before any RPC)
	// and pipelining (CreateTaskOnWorker) must fast-forward cleanly.
	recoveredExec := NewL0CompactionTask(&datapb.CompactionTask{
		PlanID:        802,
		TriggerID:     78,
		CollectionID:  1,
		PartitionID:   common.AllPartitionsID,
		Channel:       "v0",
		Type:          datapb.CompactionType_ImportLevel0DeleteCompaction,
		State:         datapb.CompactionTaskState_executing,
		NodeID:        9,
		Schema:        importL0TestSchema(),
		Pos:           &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 900},
		InputSegments: []int64{702},
	}, alloc, mt, nil)
	recoveredExec.QueryTaskOnWorker(nil)
	require.Equal(t, datapb.CompactionTaskState_completed, recoveredExec.GetTaskProto().GetState())

	recoveredPipe := NewL0CompactionTask(&datapb.CompactionTask{
		PlanID:        803,
		TriggerID:     78,
		CollectionID:  1,
		PartitionID:   common.AllPartitionsID,
		Channel:       "v0",
		Type:          datapb.CompactionType_ImportLevel0DeleteCompaction,
		State:         datapb.CompactionTaskState_pipelining,
		Schema:        importL0TestSchema(),
		Pos:           &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 900},
		InputSegments: []int64{702},
	}, alloc, mt, nil)
	recoveredPipe.CreateTaskOnWorker(1, nil, taskcommon.Resource{})
	require.Equal(t, datapb.CompactionTaskState_meta_saved, recoveredPipe.GetTaskProto().GetState())
	require.True(t, recoveredPipe.Process())
	require.Equal(t, datapb.CompactionTaskState_completed, recoveredPipe.GetTaskProto().GetState())
}
