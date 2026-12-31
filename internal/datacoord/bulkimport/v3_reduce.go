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
	"sort"
	"time"

	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	importv3pb "github.com/milvus-io/milvus/pkg/v3/proto/importv3pb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

const maxReduceTasksPerVchannel = 128

func reduceEmitsL0(job ImportJob) bool {
	return job.GetWriteMode() == internalpb.WriteMode_WRITE_MODE_DELETE ||
		job.GetWriteMode() == internalpb.WriteMode_WRITE_MODE_UPSERT
}

func resolveReduceL0Partition(job ImportJob) int64 {
	parts := job.GetPartitionIDs()
	if typeutil.HasPartitionKey(job.GetSchema()) || len(parts) != 1 || parts[0] <= 0 {
		return common.AllPartitionsID
	}
	return parts[0]
}

func collectChannelOutputSSTs(importMeta ImportMeta, jobID int64, vchannel string) []*importv3pb.SSTDescriptor {
	importTasks := importMeta.GetTaskByJob(context.TODO(), jobID, WithType(ImportTaskV3Type))
	sort.Slice(importTasks, func(i, j int) bool {
		return importTasks[i].GetTaskID() < importTasks[j].GetTaskID()
	})
	inputs := make([]*importv3pb.SSTDescriptor, 0)
	for _, generic := range importTasks {
		t, ok := generic.(*importTaskV3)
		if !ok {
			continue
		}
		persisted := t.task.Load()
		if persisted.GetVchannel() != vchannel {
			continue
		}
		desc := persisted.GetOutputSst()
		if desc != nil && desc.GetPath() != "" && desc.GetRows() > 0 {
			inputs = append(inputs, desc)
		}
	}
	return inputs
}

func reduceSourceBytes(importMeta ImportMeta, p *datapb.ReduceTask) int64 {
	var total int64
	for _, d := range collectChannelOutputSSTs(importMeta, p.GetJobId(), p.GetVchannel()) {
		b := d.GetPkLogicalBytes()
		if b <= 0 {
			b = d.GetCompressedBytes()
		}
		total += max(int64(0), b)
	}
	totalRanges := max(int64(1), int64(p.GetTotalRanges()))
	return max(int64(1), (total+totalRanges-1)/totalRanges)
}

type reduceTaskKey struct {
	vchannel   string
	rangeIndex int32
}

type reduceTaskSpec struct {
	vchannel           string
	rangeIndex         int32
	totalRanges        int32
	segmentTargetBytes int64
}

// planAndCreateReduceTasks inspects the completed ImportTaskV3 SST outputs and
// idempotently creates R parallel ReduceTasks per vchannel. DataCoord does zero
// object-store I/O and stores no user primary keys in etcd: each ReduceTask
// records only (vchannel, range_index, total_ranges) plus its segment ownership
// and derives its exact [start, end) boundary deterministically on the worker.
// Returns hasReduce=false when no ImportTaskV3 emitted a non-empty SST.
func planAndCreateReduceTasks(jc *importV3JobContext, importTasks []ImportTask) (bool, error) {
	ctx, job := jc.ctx, jc.job
	sstsByChannel := make(map[string][]*importv3pb.SSTDescriptor, len(job.GetVchannels()))
	orderedTasks := append([]ImportTask(nil), importTasks...)
	sort.Slice(orderedTasks, func(i, j int) bool {
		return orderedTasks[i].GetTaskID() < orderedTasks[j].GetTaskID()
	})
	hasSST := false
	for _, generic := range orderedTasks {
		t, ok := generic.(*importTaskV3)
		if !ok {
			continue
		}
		persisted := t.task.Load()
		desc := persisted.GetOutputSst()
		if desc == nil || desc.GetPath() == "" || desc.GetRows() <= 0 {
			continue
		}
		hasSST = true
		sstsByChannel[persisted.GetVchannel()] = append(sstsByChannel[persisted.GetVchannel()], desc)
	}
	if !hasSST {
		return false, nil
	}

	existingTasks := jc.importMeta.GetTaskByJob(ctx, job.GetJobID(), WithType(ReduceTaskType))
	existingKeys := make(map[reduceTaskKey]struct{}, len(existingTasks))
	existingTotals := make(map[string]int32, len(job.GetVchannels()))
	for _, generic := range existingTasks {
		rt, ok := generic.(*reduceTask)
		if !ok {
			return false, merr.WrapErrDataIntegrityMsg("import v3 reduce task set contains unexpected task type")
		}
		if rt.GetState() == datapb.ImportTaskStateV2_Failed {
			return false, merr.WrapErrImportSysFailedMsg("import v3 reduce task %d failed: %s", rt.GetTaskID(), rt.GetReason())
		}
		p := rt.task.Load()
		existingKeys[reduceTaskKey{vchannel: p.GetVchannel(), rangeIndex: p.GetRangeIndex()}] = struct{}{}
		if p.GetTotalRanges() > 0 {
			existingTotals[p.GetVchannel()] = p.GetTotalRanges()
		}
	}

	emitL0 := reduceEmitsL0(job)
	l0Target := GetSegmentMaxSize(job, jc.indexMeta)

	var missing []reduceTaskSpec
	for _, ch := range job.GetVchannels() {
		descs := sstsByChannel[ch]
		if len(descs) == 0 {
			continue
		}
		var totalPKBytes int64
		for _, d := range descs {
			b := d.GetPkLogicalBytes()
			if b <= 0 {
				b = d.GetCompressedBytes()
			}
			totalPKBytes += max(int64(0), b)
		}
		// Reuse existing total_ranges on crash-recovery replays so a dynamic
		// SegmentMaxSize change mid-creation cannot produce mismatched totals.
		totalRanges := existingTotals[ch]
		if totalRanges <= 0 {
			totalRanges = 1
			if l0Target > 0 && totalPKBytes > l0Target {
				totalRanges = int32(min(int64(maxReduceTasksPerVchannel), (totalPKBytes+l0Target-1)/l0Target))
			}
		}
		for r := range totalRanges {
			if _, exists := existingKeys[reduceTaskKey{vchannel: ch, rangeIndex: r}]; exists {
				continue
			}
			missing = append(missing, reduceTaskSpec{
				vchannel:           ch,
				rangeIndex:         r,
				totalRanges:        totalRanges,
				segmentTargetBytes: l0Target,
			})
		}
	}

	if len(missing) > 0 {
		taskStart, _, err := jc.alloc.AllocN(int64(len(missing)))
		if err != nil {
			return false, err
		}
		var segStart, logStart int64
		if emitL0 {
			segStart, _, err = jc.alloc.AllocN(int64(len(missing)))
			if err != nil {
				return false, err
			}
			logStart, _, err = jc.alloc.AllocN(int64(len(missing)))
			if err != nil {
				return false, err
			}
		}
		now := time.Now().Format(time.RFC3339)
		for i, spec := range missing {
			protoTask := &datapb.ReduceTask{
				JobId:              job.GetJobID(),
				TaskId:             taskStart + int64(i),
				CollectionId:       job.GetCollectionID(),
				State:              datapb.ImportTaskStateV2_Pending,
				RunId:              1,
				NodeId:             meta.NullNodeID,
				Vchannel:           spec.vchannel,
				RangeIndex:         spec.rangeIndex,
				TotalRanges:        spec.totalRanges,
				SegmentTargetBytes: spec.segmentTargetBytes,
				CreatedTime:        now,
			}
			if emitL0 {
				protoTask.SegmentId = segStart + int64(i)
				protoTask.LogRange = &datapb.IDRange{Begin: logStart + int64(i), End: logStart + int64(i) + 1}
			}
			if err := jc.importMeta.AddTask(ctx, NewReduceTask(protoTask, jc.importMeta, jc.meta, jc.alloc)); err != nil {
				return false, err
			}
		}
		mlog.Info(ctx, "import v3 created reduce tasks",
			mlog.FieldJobID(job.GetJobID()),
			mlog.Int("reduceTasks", len(missing)),
			mlog.Bool("emitL0", emitL0))
	}
	return true, nil
}

// reducePlan builds one ReduceTask's execution plan at dispatch from the job
// and completed ImportTaskV3 SST outputs ordered deterministically by task ID.
func reducePlan(job ImportJob, p *datapb.ReduceTask, importMeta ImportMeta, cfg importV3Config) (*importv3pb.ReduceTaskPlan, error) {
	emitL0 := reduceEmitsL0(job)
	if emitL0 && cfg.storageVersion != storage.StorageV3 {
		return nil, merr.WrapErrImportSysFailedMsg("import v3 L0 segment requires common.storage.useLoonFFI")
	}
	return &importv3pb.ReduceTaskPlan{
		CollectionId:       job.GetCollectionID(),
		PartitionId:        resolveReduceL0Partition(job),
		CollectionSchema:   job.GetSchema(),
		Inputs:             collectChannelOutputSSTs(importMeta, job.GetJobID(), p.GetVchannel()),
		DuplicateKeyPolicy: importV3DuplicateKeyPolicy(job.GetWriteMode()),
		RangeIndex:         p.GetRangeIndex(),
		TotalRanges:        p.GetTotalRanges(),
		EmitL0:             emitL0,
	}, nil
}

// reducingHandler waits for every ReduceTask of the job to complete, then
// advances the job to Uncommitted (DELETE) or IndexBuilding (UPSERT / dedup L1).
type reducingHandler struct{}

func (h reducingHandler) Handle(jc *importV3JobContext) error {
	if _, err := validateImportV3Schema(jc.meta, jc.job.GetCollectionID(), jc.job.GetSchema()); err != nil {
		return err
	}
	tasks := jc.importMeta.GetTaskByJob(jc.ctx, jc.job.GetJobID(), WithType(ReduceTaskType))
	if len(tasks) == 0 {
		return nil
	}
	if failed, done := allTasksDone(tasks); failed != nil {
		jc.failJob(fmt.Sprintf("import v3 reduce task %d failed: %s", failed.GetTaskID(), failed.GetReason()))
		return nil
	} else if !done {
		return nil
	}
	nextState := internalpb.ImportJobState_IndexBuilding
	if jc.job.GetWriteMode() == internalpb.WriteMode_WRITE_MODE_DELETE {
		nextState = internalpb.ImportJobState_Uncommitted
	}
	if err := jc.transitionTo(nextState); err != nil {
		return nil
	}
	jc.log.Info(jc.ctx, "import v3 reduce done")
	return nil
}
