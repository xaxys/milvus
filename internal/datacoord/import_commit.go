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
	"slices"
	"time"

	"github.com/milvus-io/milvus-proto/go-api/v3/msgpb"
	"github.com/milvus-io/milvus/internal/datacoord/bulkimport"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func isImportMutationJob(job bulkimport.ImportJob) bool {
	return job != nil &&
		(job.GetWriteMode() == internalpb.WriteMode_WRITE_MODE_DELETE ||
			job.GetWriteMode() == internalpb.WriteMode_WRITE_MODE_UPSERT)
}

func importDeleteTargetPartitions(job bulkimport.ImportJob) []int64 {
	if job.GetWriteMode() == internalpb.WriteMode_WRITE_MODE_UPSERT {
		return []int64{common.AllPartitionsID}
	}
	return job.GetPartitionIDs()
}

// hasInFlightImportMutationCommit reports whether collectionID has a Committing
// DELETE/UPSERT import job. Background DataView recomputes and external
// broadcast refreshes defer while the job is Committing so readers never observe
// half-deleted old segments or partial multi-channel publications before the
// commit callback's single unfenced RefreshImportDataView call.
func hasInFlightImportMutationCommit(ctx context.Context, mt *meta.Meta, imports bulkimport.ImportMeta, collectionID int64) bool {
	if mt == nil || imports == nil || !mt.GetCollection(collectionID).IsCreated() {
		return false
	}
	jobs := imports.GetJobBy(ctx,
		bulkimport.WithCollectionID(collectionID),
		bulkimport.WithJobStates(internalpb.ImportJobState_Committing),
	)
	return slices.ContainsFunc(jobs, isImportMutationJob)
}

// importFencedL0Channels returns all vchannels on which an active DELETE/UPSERT
// import job already has a durable WAL CommitImport fence (including replicated
// pending ACKs on a CDC secondary before the local job reaches Uncommitted).
// Online WAL Level0DeleteCompaction is deferred on these channels until the
// import commit finishes or fails so online deletes > T_commit cannot skip
// unpublished S_upsert segments.
func (s *Server) importFencedL0Channels() typeutil.Set[string] {
	channels := typeutil.NewSet[string]()
	if s.importMeta == nil {
		return channels
	}
	jobs := s.importMeta.GetJobBy(context.TODO(),
		bulkimport.WithoutJobStates(internalpb.ImportJobState_Completed, internalpb.ImportJobState_Failed),
	)
	for _, job := range jobs {
		if !isImportMutationJob(job) {
			continue
		}
		commitStarted := job.GetCommitBroadcastStarted() || job.GetState() == internalpb.ImportJobState_Committing
		for _, ch := range job.GetVchannels() {
			if commitStarted || importCommitFence(job, ch) > 0 {
				channels.Insert(ch)
			}
		}
	}
	return channels
}

func (s *Server) isImportMutationJobActive(ctx context.Context, jobID int64) bool {
	if s.importMeta == nil {
		return false
	}
	job := s.importMeta.GetJob(ctx, jobID)
	return isImportMutationJob(job) &&
		job.GetState() != internalpb.ImportJobState_Completed &&
		job.GetState() != internalpb.ImportJobState_Failed
}

// autoCommitImportJob dispatches automatic CommitImport broadcasts from the V3
// import checker. APPEND jobs run synchronously on the checker tick; DELETE and
// UPSERT commits hold the collection broadcast lock across Phase-1 L0 delete
// materialization, so they run single-flight in the background without occupying
// the fixed import checker worker pool.
func (s *Server) autoCommitImportJob(ctx context.Context, job bulkimport.ImportJob) error {
	if !isImportMutationJob(job) {
		return s.broadcastCommitImportMessage(ctx, job)
	}
	jobID := job.GetJobID()
	if !s.importJobLock.TryLock(jobID) {
		return nil
	}
	go func() {
		defer s.importJobLock.Unlock(jobID)
		if err := s.broadcastCommitImportMessage(ctx, job); err != nil {
			mlog.Warn(ctx, "auto-commit broadcast failed, will retry on next tick",
				mlog.FieldJobID(jobID),
				mlog.Err(err))
		}
	}()
	return nil
}

// materializeImportDeletes drives Phase 1 of delete/upsert commit while the
// CommitImport broadcast callback holds the collection resource key. Once
// CommitImport is durable in the WAL, Phase 1 never rolls back to Failed: it
// converges forward until every offline L0 segment is retired as Dropped &&
// Compacted (or the collection itself is dropped).
func (s *Server) materializeImportDeletes(ctx context.Context, job bulkimport.ImportJob) error {
	if s.meta == nil || !s.meta.GetCollection(job.GetCollectionID()).IsCreated() {
		return nil
	}
	if s.compactionInspector == nil || s.compactionTaskMeta == nil || s.allocator == nil {
		return merr.WrapErrServiceUnavailableMsg("import compaction scheduler is not ready")
	}
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()

	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		current := s.importMeta.GetJob(ctx, job.GetJobID())
		if current == nil ||
			current.GetState() == internalpb.ImportJobState_Failed ||
			current.GetState() == internalpb.ImportJobState_Completed ||
			!s.meta.GetCollection(current.GetCollectionID()).IsCreated() {
			return nil
		}

		fences := current.(*bulkimport.Job).GetTransformCommitTimeticks()
		var healthy []*meta.SegmentInfo
		for _, segment := range bulkimport.GetImportL0Segments(ctx, s.importMeta, s.meta, current.GetJobID()) {
			if !meta.IsSegmentHealthy(segment) {
				continue
			}
			if fences[segment.GetInsertChannel()] == 0 {
				return merr.WrapErrDataIntegrityMsg("import job %d missing commit fence for channel %s", current.GetJobID(), segment.GetInsertChannel())
			}
			healthy = append(healthy, segment)
		}
		if len(healthy) == 0 {
			if !s.meta.HasUnreadyCompactionTargetsBeforeFence(ctx, current.GetCollectionID(), importDeleteTargetPartitions(current), fences) {
				return nil
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-ticker.C:
			}
			continue
		}
		slices.SortFunc(healthy, func(a, b *meta.SegmentInfo) int {
			if a.GetID() < b.GetID() {
				return -1
			}
			if a.GetID() > b.GetID() {
				return 1
			}
			return 0
		})

		persisted := make(map[int64]*datapb.CompactionTask)
		for _, task := range s.compactionTaskMeta.GetCompactionTasksByTriggerID(current.GetJobID()) {
			if task.GetType() != datapb.CompactionType_ImportLevel0DeleteCompaction {
				continue
			}
			for _, segID := range task.GetInputSegments() {
				if prev := persisted[segID]; prev == nil || task.GetPlanID() > prev.GetPlanID() {
					persisted[segID] = task
				}
			}
		}

		for _, segment := range healthy {
			segID := segment.GetID()
			plan := &datapb.CompactionTask{
				TriggerID:     current.GetJobID(),
				CollectionID:  current.GetCollectionID(),
				PartitionID:   segment.GetPartitionID(),
				Channel:       segment.GetInsertChannel(),
				Type:          datapb.CompactionType_ImportLevel0DeleteCompaction,
				State:         datapb.CompactionTaskState_pipelining,
				NodeID:        meta.NullNodeID,
				Pos:           &msgpb.MsgPosition{ChannelName: segment.GetInsertChannel(), Timestamp: fences[segment.GetInsertChannel()]},
				Schema:        current.GetSchema(),
				InputSegments: []int64{segID},
				TotalRows:     segment.GetNumOfRows(),
			}
			if previous := persisted[segID]; previous != nil {
				if previous.GetTerminalState() == datapb.CompactionTaskState_completed {
					continue
				}
				switch previous.GetState() {
				case datapb.CompactionTaskState_cleaned:
					// Cleanup released the previous attempt's input locks; reuse
					// its durable PlanID instead of burning a fresh ID on retry.
					plan.PlanID = previous.GetPlanID()
				case datapb.CompactionTaskState_pipelining:
					if s.compactionInspector.HasCompactionTask(previous.GetPlanID()) {
						continue
					}
					plan.PlanID = previous.GetPlanID()
				default:
					// Wait for executing / metaSaved / failed / timeout to finish
					// or transition to cleaned before re-submitting.
					continue
				}
			}
			if plan.PlanID == 0 {
				id, err := s.allocator.AllocID(ctx)
				if err != nil {
					return err
				}
				plan.PlanID = id
			}
			if err := s.compactionInspector.EnqueueCompaction(plan); err != nil {
				if ctx.Err() != nil {
					return ctx.Err()
				}
				mlog.Warn(ctx, "enqueue import L0 compaction deferred, will retry",
					mlog.FieldJobID(current.GetJobID()),
					mlog.FieldSegmentID(segID),
					mlog.Int64("planID", plan.PlanID),
					mlog.Err(err))
			}
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}
