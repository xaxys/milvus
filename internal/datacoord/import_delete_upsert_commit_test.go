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

package datacoord

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/msgpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/bulkimport"
	"github.com/milvus-io/milvus/internal/datacoord/compaction"
	ctask "github.com/milvus-io/milvus/internal/datacoord/compaction/task"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/dataview"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/internal/streamingcoord/server/broadcaster"
	"github.com/milvus-io/milvus/internal/streamingcoord/server/broadcaster/broadcast"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/messagespb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/workerpb"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func importMutationCollectionSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{
		Name: "docs",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		},
	}
}

func TestImportWriteModeAdmissionGates(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()

	oldV3 := Params.DataCoordCfg.EnableImportV3.SwapTempValue("true")
	defer Params.DataCoordCfg.EnableImportV3.SwapTempValue(oldV3)
	oldLoon := Params.CommonCfg.UseLoonFFI.SwapTempValue("true")
	defer Params.CommonCfg.UseLoonFFI.SwapTempValue(oldLoon)

	newServer := func() *Server {
		s := &Server{}
		s.stateCode.Store(commonpb.StateCode_Healthy)
		s.ddl = newDDLCallbacks(s)
		return s
	}

	t.Run("enableImportDelete_gate_disabled_rejects_delete_and_upsert", func(t *testing.T) {
		oldGate := Params.DataCoordCfg.EnableImportDelete.SwapTempValue("false")
		defer Params.DataCoordCfg.EnableImportDelete.SwapTempValue(oldGate)

		s := newServer()
		for _, mode := range []internalpb.WriteMode{
			internalpb.WriteMode_WRITE_MODE_DELETE,
			internalpb.WriteMode_WRITE_MODE_UPSERT,
		} {
			resp, err := s.ImportV2(ctx, &internalpb.ImportRequestInternal{
				JobID:        1,
				CollectionID: 100,
				PartitionIDs: []int64{common.AllPartitionsID},
				Schema:       importMutationCollectionSchema(),
				Files:        []*internalpb.ImportFile{{Id: 1, Paths: []string{"/tmp/a.parquet"}}},
				WriteMode:    mode,
			})
			require.NoError(t, err)
			require.ErrorIs(t, merr.Error(resp.GetStatus()), merr.ErrServiceUnavailable)
			require.Contains(t, resp.GetStatus().GetReason(), "enableImportDelete")
		}
	})

	t.Run("enableCompaction_disabled_rejects_delete_and_upsert_with_service_unavailable", func(t *testing.T) {
		oldGate := Params.DataCoordCfg.EnableImportDelete.SwapTempValue("true")
		defer Params.DataCoordCfg.EnableImportDelete.SwapTempValue(oldGate)
		oldComp := Params.DataCoordCfg.EnableCompaction.SwapTempValue("false")
		defer Params.DataCoordCfg.EnableCompaction.SwapTempValue(oldComp)

		s := newServer()
		resp, err := s.ImportV2(ctx, &internalpb.ImportRequestInternal{
			JobID:        1,
			CollectionID: 100,
			PartitionIDs: []int64{common.AllPartitionsID},
			Schema:       importMutationCollectionSchema(),
			Files:        []*internalpb.ImportFile{{Id: 1, Paths: []string{"/tmp/a.parquet"}}},
			WriteMode:    internalpb.WriteMode_WRITE_MODE_DELETE,
		})
		require.NoError(t, err)
		require.ErrorIs(t, merr.Error(resp.GetStatus()), merr.ErrServiceUnavailable)
		require.Contains(t, resp.GetStatus().GetReason(), "enableCompaction")
	})

	t.Run("ack_callback_rejects_delete_with_multiple_target_partitions", func(t *testing.T) {
		oldGate := Params.DataCoordCfg.EnableImportDelete.SwapTempValue("true")
		defer Params.DataCoordCfg.EnableImportDelete.SwapTempValue(oldGate)
		oldComp := Params.DataCoordCfg.EnableCompaction.SwapTempValue("true")
		defer Params.DataCoordCfg.EnableCompaction.SwapTempValue(oldComp)

		type ackAllocator struct{ allocator.Allocator }
		type ackHandler struct{ meta.Handler }
		type ackMeta struct{ bulkimport.ImportMeta }
		allocate := mockey.Mock((*ackAllocator).AllocN).Return(int64(10), int64(11), nil).Build()
		defer allocate.UnPatch()
		getCollection := mockey.Mock((*ackHandler).GetCollection).Return(
			&meta.CollectionInfo{ID: 100, Schema: importMutationCollectionSchema(), VChannelNames: []string{"v0"}}, nil).Build()
		defer getCollection.UnPatch()
		var saved bulkimport.ImportJob
		saveJob := mockey.Mock((*ackMeta).AddJob).To(func(_ *ackMeta, _ context.Context, job bulkimport.ImportJob) error {
			saved = job
			return nil
		}).Build()
		defer saveJob.UnPatch()

		broadcastMsg := message.NewImportMessageBuilderV1().
			WithHeader(&message.ImportMessageHeader{
				CommitByCoordinator: true,
				WriteMode:           internalpb.WriteMode_WRITE_MODE_DELETE,
			}).
			WithBody(&msgpb.ImportMsg{
				CollectionID: 100,
				PartitionIDs: []int64{10, 20},
				JobID:        88,
				Schema:       importMutationCollectionSchema(),
				Files:        []*msgpb.ImportFile{{Id: 1, Paths: []string{"/tmp/a.parquet"}}},
				Version:      int64(internalpb.ImportVersion_ImportVersionV3),
			}).
			WithBroadcast([]string{"v0"}).
			MustBuildBroadcast().
			OverwriteBroadcastHeader(1)
		result := message.BroadcastResultImportMessageV1{
			Message: message.MustAsSpecializedBroadcastMessage[*message.ImportMessageHeader, *msgpb.ImportMsg](broadcastMsg),
			Results: map[string]*message.AppendResult{"v0": {TimeTick: 100}},
		}
		server := &Server{allocator: &ackAllocator{}, handler: &ackHandler{}, importMeta: &ackMeta{}}
		server.stateCode.Store(commonpb.StateCode_Healthy)
		require.NoError(t, newDDLCallbacks(server).ImportV1AckCallback(ctx, result))
		require.NotNil(t, saved)
		require.Equal(t, internalpb.ImportJobState_Failed, saved.GetState())
		require.Contains(t, saved.GetReason(), "single target partition")
	})
}

func TestBroadcastCommitImportMessage_IdempotencyKeyFlushAndUpsertPreparation(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()
	oldSegChange := Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue("true")
	defer Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue(oldSegChange)
	oldWaitIdx := Params.DataCoordCfg.WaitForIndex.SwapTempValue("false")
	defer Params.DataCoordCfg.WaitForIndex.SwapTempValue(oldWaitIdx)
	oldPKPolicy := Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue("either")
	defer Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue(oldPKPolicy)

	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	schema := importMutationCollectionSchema()
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})

	importMeta, err := bulkimport.NewImportMeta(ctx, mt.Catalog, nil, mt)
	require.NoError(t, err)

	job := &bulkimport.Job{ImportJob: &datapb.ImportJob{
		JobID:               901,
		CollectionID:        10,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Uncommitted,
		CommitByCoordinator: true,
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              schema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_UPSERT,
	}}
	require.NoError(t, importMeta.AddJob(ctx, job))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 3001, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/3001", 1),
		IsImporting: true, IsSorted: true, NumOfRows: 10,
	})))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewImportTaskV3(&datapb.ImportTaskV3{
		JobId: 901, TaskId: 911, CollectionId: 10, Vchannel: "v0", PartitionId: 1,
		SegmentId: 3001, Rows: 10, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))

	capture := &meta.CaptureBroadcastAPI{}
	mockBroadcast := mockey.Mock(broadcast.StartBroadcastWithResourceKeys).To(
		func(_ context.Context, _ ...message.ResourceKey) (broadcaster.BroadcastAPI, error) {
			return capture, nil
		}).Build()
	defer mockBroadcast.UnPatch()

	server := &Server{meta: mt, importMeta: importMeta}
	server.ddl = newDDLCallbacks(server)
	require.NoError(t, server.broadcastCommitImportMessage(ctx, job))

	require.NotNil(t, capture.Captured)
	require.Equal(t, "commit-import-901", message.IdempotencyKeyOf(capture.Captured).ClientKey())
	commitMsg, err := message.AsBroadcastCommitImportMessageV2(capture.Captured)
	require.NoError(t, err)
	require.True(t, commitMsg.Header().GetFlush())
	require.Equal(t, message.BroadcastAckModeBarrier, capture.Captured.WithBroadcastID(1).SplitIntoMutableMessage()[0].BroadcastHeader().AckMode)

	groups := mt.ProducerChangeGroups(model.SegmentChangeSourceImportJob, 901, "v0")
	require.Len(t, groups, 1)
	require.Equal(t, model.SegmentChangeStateReady, groups[0].State)
	require.Equal(t, []int64{3001}, groups[0].NewSegmentIDs)
	require.True(t, mt.SegmentChangeL0Channels(nil).Contain("v0"),
		"prepared upsert SegmentChangeGroup must block online WAL L0 on v0 before CommitImport ACK")
	require.Empty(t, mt.SegmentChangeSupersedingChannels().Collect())
}

type fakeImportCompactionInspector struct {
	compaction.CompactionInspector
	onEnqueue func(plan *datapb.CompactionTask) error
	hasTask   func(planID int64) bool
}

func (f *fakeImportCompactionInspector) EnqueueCompaction(plan *datapb.CompactionTask) error {
	return f.onEnqueue(plan)
}

func (f *fakeImportCompactionInspector) HasCompactionTask(planID int64) bool {
	if f.hasTask != nil {
		return f.hasTask(planID)
	}
	return false
}

func buildVchannelCommitImportResult(jobID int64, channelTicks map[string]uint64) message.BroadcastResultCommitImportMessageV2 {
	vchannels := make([]string, 0, len(channelTicks)+1)
	results := make(map[string]*message.AppendResult, len(channelTicks)+1)
	for ch, tt := range channelTicks {
		vchannels = append(vchannels, ch)
		results[ch] = &message.AppendResult{TimeTick: tt}
	}
	cchan := "by-dev-rootcoord-dml_0_vcchan"
	vchannels = append(vchannels, cchan)
	results[cchan] = &message.AppendResult{TimeTick: 99999}
	broadcastMsg := message.NewCommitImportMessageBuilderV2().
		WithHeader(&message.CommitImportMessageHeader{JobId: jobID, CommitByCoordinator: true, Flush: true}).
		WithBody(&messagespb.CommitImportMessageBody{}).
		WithBroadcast(vchannels).
		MustBuildBroadcast()
	broadcastMsg = message.WithBroadcastControlChannel(broadcastMsg, cchan)
	return message.BroadcastResultCommitImportMessageV2{
		Message: message.MustAsSpecializedBroadcastMessage[*message.CommitImportMessageHeader, *messagespb.CommitImportMessageBody](broadcastMsg),
		Results: results,
	}
}

func TestCommitImportV2AckCallback_UpsertTwoPhaseOrderingAndRetryFenceIdempotency(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()
	oldSegChange := Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue("true")
	defer Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue(oldSegChange)
	oldWaitIdx := Params.DataCoordCfg.WaitForIndex.SwapTempValue("false")
	defer Params.DataCoordCfg.WaitForIndex.SwapTempValue(oldWaitIdx)
	oldPKPolicy := Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue("either")
	defer Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue(oldPKPolicy)

	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	schema := importMutationCollectionSchema()
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})
	compactionTasks, err := ctask.NewCompactionTaskMeta(ctx, mt.Catalog)
	require.NoError(t, err)

	importMeta, err := bulkimport.NewImportMeta(ctx, mt.Catalog, nil, mt)
	require.NoError(t, err)

	job := &bulkimport.Job{ImportJob: &datapb.ImportJob{
		JobID:               902,
		CollectionID:        10,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Uncommitted,
		CommitByCoordinator: true,
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              schema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_UPSERT,
	}}
	require.NoError(t, importMeta.AddJob(ctx, job))

	// Existing visible L1 segment (4000) @1 that Phase-1 compaction will advance to @2.
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4000, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4000", 1),
		IsSorted: true, NumOfRows: 10, CommitTimestamp: 100,
	})))
	// Offline companion L0 segment (4001) and upsert L1 segment (4002).
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4001, CollectionID: 10, PartitionID: common.AllPartitionsID, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L0,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/-1/4001", 1),
		IsImporting: true, NumOfRows: 5,
	})))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4002, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4002", 1),
		IsImporting: true, IsSorted: true, NumOfRows: 5,
	})))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewReduceTask(&datapb.ReduceTask{
		JobId: 902, TaskId: 921, CollectionId: 10, Vchannel: "v0",
		SegmentId: 4001, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewImportTaskV3(&datapb.ImportTaskV3{
		JobId: 902, TaskId: 922, CollectionId: 10, Vchannel: "v0", PartitionId: 1,
		SegmentId: 4002, Rows: 5, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))

	dvm, err := dataview.RecoverManager(t.Context(), mt.Catalog, func(context.Context, int64) (bool, error) { return true, nil }, mt.LoadableProjection, nil, nil)
	require.NoError(t, err)
	_, err = dvm.OnCreateCollection(ctx, dataview.CreateCollectionDataViewEvent{
		CollectionID: 10, VChannels: []string{"v0"}, TransformStarts: map[string]uint64{"v0": 50},
	})
	require.NoError(t, err)
	_, err = dvm.RecomputeNow(ctx, 10, mt.LoadableProjection)
	require.NoError(t, err)
	mt.DataViewManager = dvm
	mt.IsDataViewPublicationDeferred = func(ctx context.Context, collectionID int64) bool {
		return hasInFlightImportMutationCommit(ctx, mt, importMeta, collectionID)
	}
	initRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	initCompactVer := initRef.Version().GetCompactVersion()
	initRef.Deref()

	nextID := int64(50000)
	alloc := allocator.NewMockAllocator(t)
	allocCalls := 0
	alloc.EXPECT().AllocID(mock.Anything).RunAndReturn(func(context.Context) (int64, error) {
		allocCalls++
		nextID++
		return nextID, nil
	}).Once()

	server := &Server{
		meta:            mt,
		importMeta:      importMeta,
		allocator:       alloc,
		dataViewManager: dvm,
		domainMetas:     domainMetas{compactionTaskMeta: compactionTasks},
	}
	server.stateCode.Store(commonpb.StateCode_Healthy)
	callbacks := newDDLCallbacks(server)
	require.NoError(t, server.prepareImportPublication(ctx, job))

	// Attempt 1 (T_1 = 500): first enqueue persists a failed (not yet cleaned) task,
	// second tick waits without re-submitting while State == failed, and once cleaned
	// re-submits reusing the same durable PlanID before interruption.
	attempt1Ctx, cancel1 := context.WithCancel(ctx)
	var firstPlanID int64
	enqueues := 0
	hasInFlightTask := false
	server.compactionInspector = &fakeImportCompactionInspector{
		hasTask: func(planID int64) bool {
			return hasInFlightTask && planID == firstPlanID
		},
		onEnqueue: func(plan *datapb.CompactionTask) error {
			enqueues++
			if enqueues == 1 {
				firstPlanID = plan.GetPlanID()
				require.Equal(t, datapb.CompactionType_ImportLevel0DeleteCompaction, plan.GetType())
				require.Equal(t, uint64(500), plan.GetPos().GetTimestamp())
				require.True(t, mt.GetSegment(ctx, 4002).GetIsInvisible())
				require.False(t, mt.GetSegment(ctx, 4002).GetIsImporting())
				require.Zero(t, mt.GetSegment(ctx, 4002).GetCommitTimestamp())
				require.True(t, mt.UnpublishedSegmentMembers(ctx, 10).Contain(4002))
				groups := mt.ProducerChangeGroups(model.SegmentChangeSourceImportJob, 902, "v0")
				require.Len(t, groups, 1)
				require.Zero(t, groups[0].CommitTS)
				bgInspector := newSegmentChangeInspector(ctx, mt, alloc)
				bgInspector.checkGroup(ctx, groups[0].GroupID)
				bgInspector.Stop()
				require.True(t, mt.GetSegment(ctx, 4002).GetIsInvisible(), "background inspector must not publish S_upsert during Phase 1")
				require.True(t, mt.SegmentChangeL0Channels(nil).Contain("v0"))
				require.Empty(t, mt.SegmentChangeSupersedingChannels().Collect())

				persistedAttempt := proto.Clone(plan).(*datapb.CompactionTask)
				persistedAttempt.State = datapb.CompactionTaskState_cleaned
				persistedAttempt.TerminalState = datapb.CompactionTaskState_failed
				require.NoError(t, compactionTasks.SaveCompactionTask(ctx, persistedAttempt))
				return nil
			}
			require.Equal(t, firstPlanID, plan.GetPlanID(), "cleaned retry must reuse durable PlanID without burning allocator IDs")
			cancel1()
			return nil
		},
	}
	err = callbacks.CommitImportV2AckCallback(attempt1Ctx, buildVchannelCommitImportResult(902, map[string]uint64{"v0": 500}))
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 1, allocCalls)
	require.Equal(t, 2, enqueues)
	require.NotZero(t, firstPlanID)
	require.Equal(t, uint64(500), mt.GetSegment(ctx, 4001).GetCommitTimestamp())
	require.True(t, mt.GetSegment(ctx, 4002).GetIsInvisible(), "interrupted Phase 1 must never expose S_upsert")

	// Attempt 2 (retried broadcast carrying T_2 = 900 > T_1 = 500):
	// Reuses durable firstPlanID, preserves original fence T_1 = 500 on both L0 and
	// S_upsert, advances old segment 4000 @1 -> @2, and publishes S_upsert (4002)
	// together with 4000@2 in ONE single atomic DataView version bump!
	server.compactionInspector = &fakeImportCompactionInspector{
		onEnqueue: func(plan *datapb.CompactionTask) error {
			require.Equal(t, firstPlanID, plan.GetPlanID(), "replay after cleaned task must reuse durable PlanID")
			require.Equal(t, uint64(500), plan.GetPos().GetTimestamp(), "retry with T_2=900 must preserve original fence T_1=500")
			require.Equal(t, uint64(500), mt.GetSegment(ctx, 4001).GetCommitTimestamp(), "retry must not overwrite offline L0 CommitTimestamp")
			require.True(t, mt.GetSegment(ctx, 4002).GetIsInvisible(), "S_upsert must remain hidden until Phase 1 completes")

			// Simulate Phase-1 ImportLevel0DeleteCompaction advancing 4000 to @2 and retiring 4001.
			require.NoError(t, mt.UpdateSegmentsInfo(ctx,
				func(pack *meta.UpdateSegmentPack) bool {
					if seg := pack.Get(4000); seg != nil {
						seg.ManifestPath = packed.MarshalManifestPath("/tmp/insert_log/10/1/4000", 2)
					}
					return true
				},
				meta.UpdateStatusOperator(4001, commonpb.SegmentState_Dropped),
				meta.UpdateCompactedOperator(4001),
			))
			// Even right after the last L0 retires, IsInvisible=true on 4002 MUST keep DataView deferred!
			require.True(t, hasInFlightImportMutationCommit(ctx, mt, importMeta, 10),
				"DataView deferral must hold across Phase 1->2 while S_upsert is still IsInvisible=true")
			mt.RecomputeDataView(ctx, 10)
			midRef, midErr := dvm.Latest(ctx, 10)
			require.NoError(t, midErr)
			require.Equal(t, initCompactVer, midRef.Version().GetCompactVersion(),
				"background RecomputeDataView must silently skip while S_upsert is still invisible")
			midRef.Deref()

			completed := proto.Clone(plan).(*datapb.CompactionTask)
			completed.State = datapb.CompactionTaskState_cleaned
			completed.TerminalState = datapb.CompactionTaskState_completed
			return compactionTasks.SaveCompactionTask(ctx, completed)
		},
	}

	require.NoError(t, callbacks.CommitImportV2AckCallback(ctx, buildVchannelCommitImportResult(902, map[string]uint64{"v0": 900})))
	require.Equal(t, 1, allocCalls, "durable PlanID reused across retries without extra AllocID calls")

	// Verify final post-Phase-2 state AND single atomic DataView version bump (initCompactVer + 1):
	require.Equal(t, internalpb.ImportJobState_Completed, importMeta.GetJob(ctx, 902).GetState())
	retiredL0 := mt.GetSegment(ctx, 4001)
	require.Equal(t, commonpb.SegmentState_Dropped, retiredL0.GetState())
	require.True(t, retiredL0.GetCompacted())
	require.False(t, retiredL0.GetIsImporting(), "Completed callback must release retired L0 IsImporting pin for GC")

	publishedUpsert := mt.GetSegment(ctx, 4002)
	require.False(t, publishedUpsert.GetIsImporting())
	require.False(t, publishedUpsert.GetIsInvisible(), "Phase 2 must publish S_upsert via SegmentChangeGroup")
	require.Equal(t, uint64(500), publishedUpsert.GetCommitTimestamp(), "published S_upsert must carry original fence T_1=500, never T_2=900")

	finalRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	defer finalRef.Deref()
	require.Equal(t, initCompactVer+1, finalRef.Version().GetCompactVersion(),
		"Phase 2 must publish old segment @2 and S_upsert in a single DataView version without an intermediate duplicate-PK version")
	part := finalRef.DataView().GetShards()[0].GetPartitions()[0]
	manifestBySeg := make(map[int64]int64)
	for i, segID := range part.GetSegmentIds() {
		manifestBySeg[segID] = part.GetSegmentManifestVersions()[i]
	}
	require.Equal(t, map[int64]int64{4000: 2, 4002: 1}, manifestBySeg)

	// A racing background segmentChangeInspector holding a pre-commit READY clone
	// must converge idempotently instead of failing an already-Committed group.
	committedGroups := mt.ProducerChangeGroups(model.SegmentChangeSourceImportJob, 902, "v0")
	require.Len(t, committedGroups, 1)
	staleReady := committedGroups[0].Clone()
	staleReady.State = model.SegmentChangeStateReady
	require.NoError(t, mt.PublishGroup(ctx, staleReady, alloc))
	bgInspector := newSegmentChangeInspector(ctx, mt, alloc)
	bgInspector.tryPublish(ctx, staleReady)
	bgInspector.Stop()
	require.Equal(t, model.SegmentChangeStateCommitted, mt.GetSegmentChangeGroup(ctx, 10, staleReady.GroupID).State)
}

func TestCommitImportV2AckCallback_DeleteTwoPhaseCompletesWithoutSegmentChangeGroup(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()
	oldSegChange := Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue("true")
	defer Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue(oldSegChange)

	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	schema := importMutationCollectionSchema()
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})
	compactionTasks, err := ctask.NewCompactionTaskMeta(ctx, mt.Catalog)
	require.NoError(t, err)

	importMeta, err := bulkimport.NewImportMeta(ctx, mt.Catalog, nil, mt)
	require.NoError(t, err)

	job := &bulkimport.Job{ImportJob: &datapb.ImportJob{
		JobID:               903,
		CollectionID:        10,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Uncommitted,
		CommitByCoordinator: true,
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              schema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_DELETE,
	}}
	require.NoError(t, importMeta.AddJob(ctx, job))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4101, CollectionID: 10, PartitionID: common.AllPartitionsID, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L0,
		StorageVersion: storage.StorageV3, ManifestPath: "/tmp/insert_log/10/-1/4101@1",
		IsImporting: true, NumOfRows: 3,
	})))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewReduceTask(&datapb.ReduceTask{
		JobId: 903, TaskId: 931, CollectionId: 10, Vchannel: "v0",
		SegmentId: 4101, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))

	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocID(mock.Anything).Return(int64(60001), nil).Once()

	server := &Server{
		meta:        mt,
		importMeta:  importMeta,
		allocator:   alloc,
		domainMetas: domainMetas{compactionTaskMeta: compactionTasks},
	}
	callbacks := newDDLCallbacks(server)
	callbacks.RefreshImportDataView = func(context.Context, int64) (dataview.DataViewRef, error) { return nil, nil }
	server.compactionInspector = &fakeImportCompactionInspector{
		onEnqueue: func(plan *datapb.CompactionTask) error {
			require.Equal(t, datapb.CompactionType_ImportLevel0DeleteCompaction, plan.GetType())
			require.Equal(t, []int64{4101}, plan.GetInputSegments())
			require.NoError(t, mt.UpdateSegmentsInfo(ctx,
				meta.UpdateStatusOperator(4101, commonpb.SegmentState_Dropped),
				meta.UpdateCompactedOperator(4101),
			))
			completed := proto.Clone(plan).(*datapb.CompactionTask)
			completed.State = datapb.CompactionTaskState_completed
			completed.TerminalState = datapb.CompactionTaskState_completed
			return compactionTasks.SaveCompactionTask(ctx, completed)
		},
	}

	require.NoError(t, callbacks.CommitImportV2AckCallback(ctx, buildVchannelCommitImportResult(903, map[string]uint64{"v0": 450})))
	require.Equal(t, internalpb.ImportJobState_Completed, importMeta.GetJob(ctx, 903).GetState())
	require.Empty(t, mt.ProducerChangeGroups(model.SegmentChangeSourceImportJob, 903, ""))
	require.False(t, mt.GetSegment(ctx, 4101).GetIsImporting())
}

func TestImportMutationPhase1DataViewFreezeOnlineL0FenceAndForwardConvergence(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()
	// Verify default SegmentChangeEnabled=false still fences online L0, freezes
	// intermediate DataViews, waits for failed -> cleaned before re-submitting,
	// and never rolls back past the durable WAL CommitImport point of no return.
	oldSegChange := Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue("false")
	defer Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue(oldSegChange)

	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	schema := importMutationCollectionSchema()
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})
	compactionTasks, err := ctask.NewCompactionTaskMeta(ctx, mt.Catalog)
	require.NoError(t, err)

	importMeta, err := bulkimport.NewImportMeta(ctx, mt.Catalog, nil, mt)
	require.NoError(t, err)

	job := &bulkimport.Job{ImportJob: &datapb.ImportJob{
		JobID:                  904,
		CollectionID:           10,
		Version:                internalpb.ImportVersion_ImportVersionV3,
		State:                  internalpb.ImportJobState_Uncommitted,
		CommitByCoordinator:    true,
		CommitBroadcastStarted: true,
		Vchannels:              []string{"v0"},
		ReadyVchannels:         []string{"v0"},
		Schema:                 schema,
		WriteMode:              internalpb.WriteMode_WRITE_MODE_UPSERT,
	}}
	require.NoError(t, importMeta.AddJob(ctx, job))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4201, CollectionID: 10, PartitionID: common.AllPartitionsID, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L0,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/-1/4201", 1),
		IsImporting: true, NumOfRows: 2,
	})))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewReduceTask(&datapb.ReduceTask{
		JobId: 904, TaskId: 941, CollectionId: 10, Vchannel: "v0",
		SegmentId: 4201, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))

	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocID(mock.Anything).Return(int64(70001), nil).Once()

	server := &Server{
		meta:        mt,
		importMeta:  importMeta,
		allocator:   alloc,
		domainMetas: domainMetas{compactionTaskMeta: compactionTasks},
	}
	mt.IsDataViewPublicationDeferred = func(ctx context.Context, collectionID int64) bool {
		return hasInFlightImportMutationCommit(ctx, mt, importMeta, collectionID)
	}
	callbacks := newDDLCallbacks(server)
	callbacks.RefreshImportDataView = func(context.Context, int64) (dataview.DataViewRef, error) { return nil, nil }

	// Before CommitImport ACK even arrives, CommitBroadcastStarted=true already fences online L0 on v0.
	require.True(t, server.importFencedL0Channels().Contain("v0"))

	enqueues := 0
	server.compactionInspector = &fakeImportCompactionInspector{
		onEnqueue: func(plan *datapb.CompactionTask) error {
			enqueues++
			_, projErr := mt.LoadableProjection(ctx, 10, &viewpb.DataViewOfCollection{CollectionId: 10})
			require.ErrorIs(t, projErr, merr.ErrServiceNotReady)
			require.True(t, server.importFencedL0Channels().Contain("v0"))

			if enqueues < 6 {
				failed := proto.Clone(plan).(*datapb.CompactionTask)
				failed.State = datapb.CompactionTaskState_cleaned
				failed.TerminalState = datapb.CompactionTaskState_failed
				failed.FailReason = "transient worker failure"
				return compactionTasks.SaveCompactionTask(ctx, failed)
			}
			require.NoError(t, mt.UpdateSegmentsInfo(ctx,
				meta.UpdateStatusOperator(4201, commonpb.SegmentState_Dropped),
				meta.UpdateCompactedOperator(4201),
			))
			completed := proto.Clone(plan).(*datapb.CompactionTask)
			completed.State = datapb.CompactionTaskState_cleaned
			completed.TerminalState = datapb.CompactionTaskState_completed
			return compactionTasks.SaveCompactionTask(ctx, completed)
		},
	}

	require.NoError(t, callbacks.CommitImportV2AckCallback(ctx, buildVchannelCommitImportResult(904, map[string]uint64{"v0": 600})))
	require.Equal(t, 6, enqueues, "Phase 1 must converge forward past 5 transient failures instead of rolling back durable commit")
	require.Equal(t, internalpb.ImportJobState_Completed, importMeta.GetJob(ctx, 904).GetState())
	require.False(t, hasInFlightImportMutationCommit(ctx, mt, importMeta, 10))
}

func TestCommitImportV2AckCallback_ConcurrentCompactionGroupsConvergeWithoutDeadlock(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()
	oldSegChange := Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue("true")
	defer Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue(oldSegChange)
	oldWaitIdx := Params.DataCoordCfg.WaitForIndex.SwapTempValue("false")
	defer Params.DataCoordCfg.WaitForIndex.SwapTempValue(oldWaitIdx)
	oldPKPolicy := Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue("either")
	defer Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue(oldPKPolicy)

	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	schema := importMutationCollectionSchema()
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})
	compactionTasks, err := ctask.NewCompactionTaskMeta(ctx, mt.Catalog)
	require.NoError(t, err)
	importMeta, err := bulkimport.NewImportMeta(ctx, mt.Catalog, nil, mt)
	require.NoError(t, err)

	// Initial visible segments 4300, 4301 (being replaced by MixCompaction -> 4302)
	// and 4303 (being replaced by BumpSchema -> 4304).
	for _, seg := range []*datapb.SegmentInfo{
		{
			ID: 4300, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
			State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
			StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4300", 1),
			IsSorted: true, NumOfRows: 5, CommitTimestamp: 80,
			StartPosition: &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 80},
			DmlPosition:   &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 80},
		},
		{
			ID: 4301, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
			State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
			StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4301", 1),
			IsSorted: true, NumOfRows: 5, CommitTimestamp: 90,
			StartPosition: &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 90},
			DmlPosition:   &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 90},
		},
		{
			ID: 4302, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
			State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
			StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4302", 1),
			IsSorted: true, IsInvisible: true, CreatedByCompaction: true, CompactionFrom: []int64{4300, 4301}, NumOfRows: 10,
			TransformStartAfterTimetick: 80,
			StartPosition:               &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 80},
			DmlPosition:                 &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 90},
		},
		{
			ID: 4303, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
			State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
			StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4303", 1),
			IsSorted: true, NumOfRows: 5, CommitTimestamp: 95,
			StartPosition: &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 95},
			DmlPosition:   &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 95},
		},
		{
			ID: 4304, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
			State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
			StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4304", 1),
			IsSorted: true, IsInvisible: true, CreatedByCompaction: true, CompactionFrom: []int64{4303}, NumOfRows: 5,
			TransformStartAfterTimetick: 95,
			StartPosition:               &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 95},
			DmlPosition:                 &msgpb.MsgPosition{ChannelName: "v0", Timestamp: 95},
		},
	} {
		require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(seg)))
	}

	// Stage both concurrent compaction groups (MixCompaction and BumpSchema) on v0.
	require.NoError(t, mt.AddSegmentChangeGroup(ctx, &model.SegmentChangeGroup{
		GroupID: 8001, Source: model.SegmentChangeSourceMixCompaction,
		CollectionID: 10, PartitionID: 1, SourceJobID: 8001, VChannel: "v0",
		State: model.SegmentChangeStateStaged, NewSegmentIDs: []int64{4302}, SupersededSegmentIDs: []int64{4300, 4301},
		CreateTS: 100,
	}))
	require.NoError(t, mt.AddSegmentChangeGroup(ctx, &model.SegmentChangeGroup{
		GroupID: 8002, Source: model.SegmentChangeSourceBumpSchema,
		CollectionID: 10, PartitionID: 1, SourceJobID: 8002, VChannel: "v0",
		State: model.SegmentChangeStateStaged, NewSegmentIDs: []int64{4304}, SupersededSegmentIDs: []int64{4303},
		CreateTS: 100,
	}))

	// Offline companion L0 (4305) and upsert L1 (4306) for import job 905.
	job := &bulkimport.Job{ImportJob: &datapb.ImportJob{
		JobID:               905,
		CollectionID:        10,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Uncommitted,
		CommitByCoordinator: true,
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              schema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_UPSERT,
	}}
	require.NoError(t, importMeta.AddJob(ctx, job))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4305, CollectionID: 10, PartitionID: common.AllPartitionsID, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L0,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/-1/4305", 1),
		IsImporting: true, NumOfRows: 4,
	})))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4306, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4306", 1),
		IsImporting: true, IsSorted: true, NumOfRows: 4,
	})))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewReduceTask(&datapb.ReduceTask{
		JobId: 905, TaskId: 951, CollectionId: 10, Vchannel: "v0",
		SegmentId: 4305, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewImportTaskV3(&datapb.ImportTaskV3{
		JobId: 905, TaskId: 952, CollectionId: 10, Vchannel: "v0", PartitionId: 1,
		SegmentId: 4306, Rows: 4, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))

	dvm, err := dataview.RecoverManager(t.Context(), mt.Catalog, func(context.Context, int64) (bool, error) { return true, nil }, mt.LoadableProjection, nil, nil)
	require.NoError(t, err)
	_, err = dvm.OnCreateCollection(ctx, dataview.CreateCollectionDataViewEvent{
		CollectionID: 10, VChannels: []string{"v0"}, TransformStarts: map[string]uint64{"v0": 50},
	})
	require.NoError(t, err)
	_, err = dvm.RecomputeNow(ctx, 10, mt.LoadableProjection)
	require.NoError(t, err)
	mt.DataViewManager = dvm
	mt.IsDataViewPublicationDeferred = func(ctx context.Context, collectionID int64) bool {
		return hasInFlightImportMutationCommit(ctx, mt, importMeta, collectionID)
	}
	initRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	initCompactVer := initRef.Version().GetCompactVersion()
	initRef.Deref()

	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocID(mock.Anything).Return(int64(85001), nil).Once()
	alloc.EXPECT().AllocTimestamp(mock.Anything).Return(uint64(1234), nil).Maybe()

	server := &Server{
		meta:            mt,
		importMeta:      importMeta,
		allocator:       alloc,
		dataViewManager: dvm,
		domainMetas:     domainMetas{compactionTaskMeta: compactionTasks},
	}
	server.stateCode.Store(commonpb.StateCode_Healthy)
	callbacks := newDDLCallbacks(server)
	require.NoError(t, server.prepareImportPublication(ctx, job))

	server.compactionInspector = &fakeImportCompactionInspector{
		onEnqueue: func(plan *datapb.CompactionTask) error {
			// Initially, non-terminal MixCompaction (8001) and BumpSchema (8002) groups
			// protect v0 in SegmentChangeSupersedingChannels.
			require.True(t, hasInFlightImportMutationCommit(ctx, mt, importMeta, 10))
			require.True(t, mt.SegmentChangeSupersedingChannels().Contain("v0"))

			// Background segmentChangeInspector evaluates and publishes 8001 & 8002
			// while DataView publication is deferred: both must commit into SegmentMeta
			// without deadlocking and without publishing an intermediate DataView!
			bgInspector := newSegmentChangeInspector(ctx, mt, alloc)
			bgInspector.checkGroup(ctx, 8001)
			bgInspector.checkGroup(ctx, 8002)
			bgInspector.Stop()

			require.Equal(t, model.SegmentChangeStateCommitted, mt.GetSegmentChangeGroup(ctx, 10, 8001).State)
			require.Equal(t, model.SegmentChangeStateCommitted, mt.GetSegmentChangeGroup(ctx, 10, 8002).State)
			require.Empty(t, mt.SegmentChangeSupersedingChannels().Collect(),
				"committed concurrent compaction groups must immediately unblock ImportLevel0DeleteCompaction")

			midRef, midErr := dvm.Latest(ctx, 10)
			require.NoError(t, midErr)
			require.Equal(t, initCompactVer, midRef.Version().GetCompactVersion(),
				"deferred compaction group commit must not publish an intermediate DataView")
			midRef.Deref()

			// Phase-1 L0 target selection must now pick the newly compacted segments
			// (4302 and 4304) and exclude retired parents (4300, 4301, 4303) & S_upsert (4306).
			l0Task := ctask.NewL0CompactionTask(plan, alloc, mt, compactionTasks)
			targets, _, selErr := l0Task.SelectFlushedSegment()
			require.NoError(t, selErr)
			targetIDs := make([]int64, 0, len(targets))
			for _, seg := range targets {
				targetIDs = append(targetIDs, seg.GetID())
			}
			require.ElementsMatch(t, []int64{4302, 4304}, targetIDs)

			// Apply offline deltalog @2 onto 4302 & 4304 and retire L0 4305.
			require.NoError(t, mt.UpdateSegmentsInfo(ctx,
				func(pack *meta.UpdateSegmentPack) bool {
					if seg := pack.Get(4302); seg != nil {
						seg.ManifestPath = packed.MarshalManifestPath("/tmp/insert_log/10/1/4302", 2)
					}
					if seg := pack.Get(4304); seg != nil {
						seg.ManifestPath = packed.MarshalManifestPath("/tmp/insert_log/10/1/4304", 2)
					}
					return true
				},
				meta.UpdateStatusOperator(4305, commonpb.SegmentState_Dropped),
				meta.UpdateCompactedOperator(4305),
			))
			completed := proto.Clone(plan).(*datapb.CompactionTask)
			completed.State = datapb.CompactionTaskState_cleaned
			completed.TerminalState = datapb.CompactionTaskState_completed
			return compactionTasks.SaveCompactionTask(ctx, completed)
		},
	}

	require.NoError(t, callbacks.CommitImportV2AckCallback(ctx, buildVchannelCommitImportResult(905, map[string]uint64{"v0": 500})))
	require.Equal(t, internalpb.ImportJobState_Completed, importMeta.GetJob(ctx, 905).GetState())

	// Single atomic DataView version bump (initCompactVer + 1) containing {4302@2, 4304@2, 4306@1}:
	finalRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	defer finalRef.Deref()
	require.Equal(t, initCompactVer+1, finalRef.Version().GetCompactVersion())
	part := finalRef.DataView().GetShards()[0].GetPartitions()[0]
	manifestBySeg := make(map[int64]int64)
	for i, segID := range part.GetSegmentIds() {
		manifestBySeg[segID] = part.GetSegmentManifestVersions()[i]
	}
	require.Equal(t, map[int64]int64{4302: 2, 4304: 2, 4306: 1}, manifestBySeg)
}

func TestCommitImportV2AckCallback_SegmentChangeDisabledWaitsForCompactionTargetIndexReadiness(t *testing.T) {
	paramtable.Init()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	oldSegChange := Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue("false")
	defer Params.DataCoordCfg.SegmentChangeEnabled.SwapTempValue(oldSegChange)
	oldWaitIdx := Params.DataCoordCfg.WaitForIndex.SwapTempValue("false")
	defer Params.DataCoordCfg.WaitForIndex.SwapTempValue(oldWaitIdx)
	oldPKPolicy := Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue("either")
	defer Params.DataCoordCfg.SegmentPKReadyPolicy.SwapTempValue(oldPKPolicy)

	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	schema := importMutationCollectionSchema()
	mt.AddCollection(&meta.CollectionInfo{ID: 10, Schema: schema, VChannelNames: []string{"v0"}})
	idxMeta, err := index.NewIndexMeta(ctx, mt.Catalog, nil)
	require.NoError(t, err)
	idxMeta.SetCollectionSchemaGetter(func(int64) *schemapb.CollectionSchema { return schema })
	require.NoError(t, idxMeta.CreateIndex(ctx, &model.Index{
		CollectionID: 10, FieldID: 100, IndexID: 8001, IndexName: "pk_idx",
		IndexParams: []*commonpb.KeyValuePair{{Key: "index_type", Value: "STL_SORT"}},
	}))
	mt.IndexCatalog = idxMeta

	compactionTasks, err := ctask.NewCompactionTaskMeta(ctx, mt.Catalog)
	require.NoError(t, err)
	importMeta, err := bulkimport.NewImportMeta(ctx, mt.Catalog, nil, mt)
	require.NoError(t, err)

	// Ancestor 4400 (Dropped && Compacted, index Finished) was compacted into 4401
	// (Flushed, CompactionFrom=[4400], index still InProgress) before CommitImport.
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4400, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Dropped, Compacted: true, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4400", 1),
		IsSorted: true, NumOfRows: 10, CommitTimestamp: 80,
	})))
	require.NoError(t, idxMeta.AddSegmentIndex(ctx, &model.SegmentIndex{
		SegmentID: 4400, CollectionID: 10, PartitionID: 1, NumRows: 10, IndexID: 8001, BuildID: 9001, IndexState: commonpb.IndexState_Finished,
	}))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4401, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4401", 1),
		IsSorted: true, CreatedByCompaction: true, CompactionFrom: []int64{4400}, NumOfRows: 10, CommitTimestamp: 90,
	})))
	require.NoError(t, idxMeta.AddSegmentIndex(ctx, &model.SegmentIndex{
		SegmentID: 4401, CollectionID: 10, PartitionID: 1, NumRows: 10, IndexID: 8001, BuildID: 9002, IndexState: commonpb.IndexState_InProgress,
	}))

	dvm, err := dataview.RecoverManager(t.Context(), mt.Catalog, func(context.Context, int64) (bool, error) { return true, nil }, mt.LoadableProjection, nil, nil)
	require.NoError(t, err)
	_, err = dvm.OnCreateCollection(ctx, dataview.CreateCollectionDataViewEvent{
		CollectionID: 10, VChannels: []string{"v0"}, TransformStarts: map[string]uint64{"v0": 50},
	})
	require.NoError(t, err)
	_, err = dvm.RecomputeNow(ctx, 10, mt.LoadableProjection)
	require.NoError(t, err)
	mt.DataViewManager = dvm
	mt.IsDataViewPublicationDeferred = func(ctx context.Context, collectionID int64) bool {
		return hasInFlightImportMutationCommit(ctx, mt, importMeta, collectionID)
	}
	initRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	initCompactVer := initRef.Version().GetCompactVersion()
	require.Equal(t, []int64{4400}, initRef.DataView().GetShards()[0].GetPartitions()[0].GetSegmentIds(),
		"before 4401 finishes indexing, DataView falls back to Dropped ancestor 4400")
	initRef.Deref()

	// Upsert job 906 with 2 parallel offline L0 segments (4402, 4403) and S_upsert (4404).
	job := &bulkimport.Job{ImportJob: &datapb.ImportJob{
		JobID:               906,
		CollectionID:        10,
		Version:             internalpb.ImportVersion_ImportVersionV3,
		State:               internalpb.ImportJobState_Uncommitted,
		CommitByCoordinator: true,
		Vchannels:           []string{"v0"},
		ReadyVchannels:      []string{"v0"},
		Schema:              schema,
		WriteMode:           internalpb.WriteMode_WRITE_MODE_UPSERT,
	}}
	require.NoError(t, importMeta.AddJob(ctx, job))
	for i, segID := range []int64{4402, 4403} {
		require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
			ID: segID, CollectionID: 10, PartitionID: common.AllPartitionsID, InsertChannel: "v0",
			State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L0,
			StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/-1/l0", int64(i+1)),
			IsImporting: true, NumOfRows: 5,
		})))
		require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewReduceTask(&datapb.ReduceTask{
			JobId: 906, TaskId: int64(961 + i), CollectionId: 10, Vchannel: "v0",
			SegmentId: segID, State: datapb.ImportTaskStateV2_Completed,
		}, importMeta, mt, nil)))
	}
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4404, CollectionID: 10, PartitionID: 1, InsertChannel: "v0",
		State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1,
		StorageVersion: storage.StorageV3, ManifestPath: packed.MarshalManifestPath("/tmp/insert_log/10/1/4404", 1),
		IsImporting: true, IsSorted: true, NumOfRows: 10,
	})))
	require.NoError(t, idxMeta.AddSegmentIndex(ctx, &model.SegmentIndex{
		SegmentID: 4404, CollectionID: 10, PartitionID: 1, NumRows: 10, IndexID: 8001, BuildID: 9003, IndexState: commonpb.IndexState_Finished,
	}))
	require.NoError(t, importMeta.AddTask(ctx, bulkimport.NewImportTaskV3(&datapb.ImportTaskV3{
		JobId: 906, TaskId: 963, CollectionId: 10, Vchannel: "v0", PartitionId: 1,
		SegmentId: 4404, Rows: 10, State: datapb.ImportTaskStateV2_Completed,
	}, importMeta, mt, nil)))

	nextPlanID := int64(95000)
	alloc := allocator.NewMockAllocator(t)
	alloc.EXPECT().AllocID(mock.Anything).RunAndReturn(func(context.Context) (int64, error) {
		nextPlanID++
		return nextPlanID, nil
	}).Twice()

	server := &Server{
		meta:            mt,
		importMeta:      importMeta,
		allocator:       alloc,
		dataViewManager: dvm,
		domainMetas:     domainMetas{indexMeta: idxMeta, compactionTaskMeta: compactionTasks},
	}
	server.stateCode.Store(commonpb.StateCode_Healthy)
	callbacks := newDDLCallbacks(server)

	var enqueuedMu sync.Mutex
	var enqueuedSegs []int64
	allL0Retired := make(chan struct{})
	server.compactionInspector = &fakeImportCompactionInspector{
		onEnqueue: func(plan *datapb.CompactionTask) error {
			require.Len(t, plan.GetInputSegments(), 1, "each offline L0 segment must dispatch as its own parallel plan")
			segID := plan.GetInputSegments()[0]
			require.NoError(t, mt.UpdateSegmentsInfo(ctx,
				func(pack *meta.UpdateSegmentPack) bool {
					if seg := pack.Get(4401); seg != nil {
						seg.ManifestPath = packed.MarshalManifestPath("/tmp/insert_log/10/1/4401", 2)
					}
					return true
				},
				meta.UpdateStatusOperator(segID, commonpb.SegmentState_Dropped),
				meta.UpdateCompactedOperator(segID),
			))
			completed := proto.Clone(plan).(*datapb.CompactionTask)
			completed.State = datapb.CompactionTaskState_cleaned
			completed.TerminalState = datapb.CompactionTaskState_completed
			require.NoError(t, compactionTasks.SaveCompactionTask(ctx, completed))

			enqueuedMu.Lock()
			enqueuedSegs = append(enqueuedSegs, segID)
			done := len(enqueuedSegs) == 2
			enqueuedMu.Unlock()
			if done {
				close(allL0Retired)
			}
			return nil
		},
	}

	callbackDone := make(chan error, 1)
	go func() {
		callbackDone <- callbacks.CommitImportV2AckCallback(ctx, buildVchannelCommitImportResult(906, map[string]uint64{"v0": 500}))
	}()

	<-allL0Retired
	// Give materializeImportDeletes one polling tick: because 4401's index is still
	// InProgress, LoadableProjection would fall back to un-deleted ancestor 4400, so
	// Phase 1 MUST hold off exposing S_upsert (4404) and keep DataView deferred!
	time.Sleep(250 * time.Millisecond)
	select {
	case cbErr := <-callbackDone:
		t.Fatalf("CommitImportV2AckCallback completed before compaction target index became ready: %v", cbErr)
	default:
	}
	require.True(t, mt.GetSegment(ctx, 4404).GetIsImporting(), "S_upsert must remain IsImporting=true while 4401 would fall back to 4400")
	require.True(t, hasInFlightImportMutationCommit(ctx, mt, importMeta, 10))
	mt.RecomputeDataView(ctx, 10)
	midRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	require.Equal(t, initCompactVer, midRef.Version().GetCompactVersion(), "DataView must stay frozen at pre-upsert snapshot")
	midRef.Deref()

	// Finish 4401's index build: callback must immediately converge and publish {4401@2, 4404@1}!
	require.NoError(t, idxMeta.FinishTask(&workerpb.IndexTaskInfo{
		BuildID: 9002, State: commonpb.IndexState_Finished,
	}))
	require.NoError(t, <-callbackDone)
	require.ElementsMatch(t, []int64{4402, 4403}, enqueuedSegs)
	require.Equal(t, internalpb.ImportJobState_Completed, importMeta.GetJob(ctx, 906).GetState())

	finalRef, err := dvm.Latest(ctx, 10)
	require.NoError(t, err)
	defer finalRef.Deref()
	require.Equal(t, initCompactVer+1, finalRef.Version().GetCompactVersion(),
		"DataView must jump directly from {4400@1} to {4401@2, 4404@1} without any 2x duplicate-row intermediate")
	part := finalRef.DataView().GetShards()[0].GetPartitions()[0]
	manifestBySeg := make(map[int64]int64)
	for i, segID := range part.GetSegmentIds() {
		manifestBySeg[segID] = part.GetSegmentManifestVersions()[i]
	}
	require.Equal(t, map[int64]int64{4401: 2, 4404: 1}, manifestBySeg)
}
