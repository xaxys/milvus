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

package compaction

import (
	"github.com/stretchr/testify/mock"

	ctask "github.com/milvus-io/milvus/internal/datacoord/compaction/task"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/task"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func (s *CompactionPlanHandlerSuite) TestImportL0CompactionSchedulingAndRetention() {
	s.Run("import_l0_waits_in_queue_for_superseding_compaction_group_while_exempting_import_groups", func() {
		s.SetupTest()
		ctx := s.T().Context()
		realMeta, err := meta.NewMemoryMeta(s.T())
		s.Require().NoError(err)
		compactionTaskMeta, err := ctask.NewCompactionTaskMeta(ctx, realMeta.Catalog)
		s.Require().NoError(err)
		s.handler.meta = realMeta
		s.handler.compactionTaskMeta = compactionTaskMeta
		s.handler.scheduler.(*task.MockGlobalScheduler).EXPECT().Enqueue(mock.Anything).Return().Once()

		// Foreign compaction group superseding old segment 400 on ch-1 must hold
		// ImportLevel0DeleteCompaction in queue, whereas import groups (which carry
		// no SupersededSegmentIDs) do not block Phase-1 delete materialization.
		foreignGroup := &model.SegmentChangeGroup{
			GroupID: 1, Source: model.SegmentChangeSourceMixCompaction, SourceJobID: 8888,
			CollectionID: 100, VChannel: "ch-1", NewSegmentIDs: []int64{401}, SupersededSegmentIDs: []int64{400},
			State: model.SegmentChangeStateStaged,
		}
		s.Require().NoError(realMeta.AddSegmentChangeGroup(ctx, foreignGroup))

		ownGroup := &model.SegmentChangeGroup{
			GroupID: 2, Source: model.SegmentChangeSourceImportJob, SourceJobID: 9001,
			CollectionID: 100, VChannel: "ch-1", NewSegmentIDs: []int64{402},
			State: model.SegmentChangeStateReady,
		}
		s.Require().NoError(realMeta.AddSegmentChangeGroup(ctx, ownGroup))

		tQueued := ctask.NewL0CompactionTask(&datapb.CompactionTask{
			PlanID:       102,
			TriggerID:    9001,
			CollectionID: 100,
			Type:         datapb.CompactionType_ImportLevel0DeleteCompaction,
			State:        datapb.CompactionTaskState_pipelining,
			Channel:      "ch-1",
		}, nil, realMeta, compactionTaskMeta)
		s.Require().NoError(s.handler.submitTask(tQueued))

		scheduled := s.handler.schedule()
		s.Empty(scheduled, "import L0 must stay queued while a superseding compaction change group is unpublished")
		s.Equal(datapb.CompactionTaskState_pipelining, tQueued.GetTaskProto().GetState())
		s.True(s.handler.HasCompactionTask(102))

		// Abort/retire the superseding compaction group while leaving ownGroup unpublished:
		// ImportLevel0DeleteCompaction must now schedule cleanly against pre-commit targets!
		aborted := foreignGroup.Clone()
		aborted.State = model.SegmentChangeStateAborted
		s.Require().NoError(realMeta.UpdateSegmentChangeGroup(ctx, aborted))

		scheduled = s.handler.schedule()
		s.Require().Len(scheduled, 1)
		s.Equal(int64(102), scheduled[0].GetTaskProto().GetPlanID())
	})

	s.Run("import_l0_tasks_run_in_parallel_while_blocking_mix_on_channel", func() {
		s.SetupTest()
		s.handler.scheduler.(*task.MockGlobalScheduler).EXPECT().Enqueue(mock.Anything).Return().Twice()

		built, err := s.handler.newCompactionTask(&datapb.CompactionTask{
			PlanID:    201,
			TriggerID: 9002,
			Type:      datapb.CompactionType_ImportLevel0DeleteCompaction,
			State:     datapb.CompactionTaskState_pipelining,
			Channel:   "ch-mix",
		})
		s.Require().NoError(err)

		secondImportL0, err := s.handler.newCompactionTask(&datapb.CompactionTask{
			PlanID:    202,
			TriggerID: 9002,
			Type:      datapb.CompactionType_ImportLevel0DeleteCompaction,
			State:     datapb.CompactionTaskState_pipelining,
			Channel:   "ch-mix",
		})
		s.Require().NoError(err)

		tMix := ctask.NewMixCompactionTask(&datapb.CompactionTask{
			PlanID:  203,
			Type:    datapb.CompactionType_MixCompaction,
			State:   datapb.CompactionTaskState_pipelining,
			Channel: "ch-mix",
		}, nil, s.mockMeta, s.compactionTaskMeta, index.NewTestVersionManager())

		s.Require().NoError(s.handler.submitTask(built))
		s.Require().NoError(s.handler.submitTask(secondImportL0))
		s.Require().NoError(s.handler.submitTask(tMix))

		scheduled := s.handler.schedule()
		s.Require().Len(scheduled, 2, "multiple per-segment ImportLevel0DeleteCompaction tasks must schedule concurrently while holding off MixCompaction")
		s.Equal([]int64{201, 202}, []int64{scheduled[0].GetTaskProto().GetPlanID(), scheduled[1].GetTaskProto().GetPlanID()})
	})

	s.Run("import_fenced_channels_block_online_l0_and_mix_while_allowing_sort_and_prioritizing_import_l0", func() {
		s.SetupTest()
		s.handler.ImportFencedL0Channels = func() typeutil.Set[string] {
			return typeutil.NewSet("ch-upsert")
		}
		s.handler.scheduler.(*task.MockGlobalScheduler).EXPECT().Enqueue(mock.Anything).Return().Times(3)

		// Even when SegmentChangeEnabled=false, ImportFencedL0Channels must reject
		// online WAL Level0DeleteCompaction on ch-upsert so online deletes cannot
		// skip unpublished S_upsert segments.
		onlineL0 := &datapb.CompactionTask{
			PlanID:  301,
			Type:    datapb.CompactionType_Level0DeleteCompaction,
			State:   datapb.CompactionTaskState_pipelining,
			Channel: "ch-upsert",
		}
		s.Error(s.handler.EnqueueCompaction(onlineL0))

		// On an import-fenced channel, new MixCompaction and ClusteringCompaction
		// tasks stay deferred so continuous flushes cannot livelock index convergence,
		// whereas SortCompaction on ch-upsert and MixCompaction on ch-other proceed.
		tMixFenced := ctask.NewMixCompactionTask(&datapb.CompactionTask{
			PlanID:  302,
			Type:    datapb.CompactionType_MixCompaction,
			State:   datapb.CompactionTaskState_pipelining,
			Channel: "ch-upsert",
		}, nil, s.mockMeta, s.compactionTaskMeta, index.NewTestVersionManager())
		tClusterFenced, err := s.handler.newCompactionTask(&datapb.CompactionTask{
			PlanID:  303,
			Type:    datapb.CompactionType_ClusteringCompaction,
			State:   datapb.CompactionTaskState_pipelining,
			Channel: "ch-upsert",
		})
		s.Require().NoError(err)
		tSortFenced, err := s.handler.newCompactionTask(&datapb.CompactionTask{
			PlanID:  304,
			Type:    datapb.CompactionType_SortCompaction,
			State:   datapb.CompactionTaskState_pipelining,
			Channel: "ch-upsert",
		})
		s.Require().NoError(err)
		tMixOther := ctask.NewMixCompactionTask(&datapb.CompactionTask{
			PlanID:  305,
			Type:    datapb.CompactionType_MixCompaction,
			State:   datapb.CompactionTaskState_pipelining,
			Channel: "ch-other",
		}, nil, s.mockMeta, s.compactionTaskMeta, index.NewTestVersionManager())
		importL0, err := s.handler.newCompactionTask(&datapb.CompactionTask{
			PlanID:    306,
			TriggerID: 9004,
			Type:      datapb.CompactionType_ImportLevel0DeleteCompaction,
			State:     datapb.CompactionTaskState_pipelining,
			Channel:   "ch-upsert",
		})
		s.Require().NoError(err)

		s.Less(DefaultPrioritizer(importL0), DefaultPrioritizer(tMixOther))
		s.Less(LevelPrioritizer(importL0), LevelPrioritizer(tMixOther))
		s.Less(MixFirstPrioritizer(importL0), MixFirstPrioritizer(tMixOther))

		s.Require().NoError(s.handler.submitTask(tMixFenced))
		s.Require().NoError(s.handler.submitTask(tClusterFenced))
		s.Require().NoError(s.handler.submitTask(tSortFenced))
		s.Require().NoError(s.handler.submitTask(tMixOther))
		s.Require().NoError(s.handler.submitTask(importL0))

		scheduled := s.handler.schedule()
		s.Require().Len(scheduled, 2)
		s.Equal([]int64{306, 305}, []int64{
			scheduled[0].GetTaskProto().GetPlanID(),
			scheduled[1].GetTaskProto().GetPlanID(),
		})

		// After ImportLevel0DeleteCompaction (306) finishes, ch-upsert remains
		// import-fenced while waiting for compaction outputs to finish PK/index
		// readiness: SortCompaction (304) must now schedule while MixCompaction
		// (302) and ClusteringCompaction (303) stay deferred.
		s.handler.executingGuard.Lock()
		delete(s.handler.executingTasks, 306)
		s.handler.executingGuard.Unlock()

		scheduledAfterL0 := s.handler.schedule()
		s.Require().Len(scheduledAfterL0, 1)
		s.Equal(int64(304), scheduledAfterL0[0].GetTaskProto().GetPlanID())
	})
}
