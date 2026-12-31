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
	"time"

	"github.com/cockroachdb/errors"
	"go.uber.org/atomic"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/session"
	"github.com/milvus-io/milvus/internal/datacoord/taskresource"
	"github.com/milvus-io/milvus/internal/json"
	"github.com/milvus-io/milvus/internal/storage"
	importcommon "github.com/milvus-io/milvus/internal/util/importutilv2/common"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metricsinfo"
	"github.com/milvus-io/milvus/pkg/v3/util/timerecord"
)

type reduceTask struct {
	task       atomic.Pointer[datapb.ReduceTask]
	importMeta ImportMeta
	meta       *meta.Meta
	alloc      allocator.Allocator
	tr         *timerecord.TimeRecorder
	times      *taskcommon.Times
	metrics    importTaskMetrics
}

func NewReduceTask(p *datapb.ReduceTask, importMeta ImportMeta, mt *meta.Meta, alloc allocator.Allocator) *reduceTask {
	t := &reduceTask{
		importMeta: importMeta,
		meta:       mt,
		alloc:      alloc,
		tr:         newTaskRecorder("import v3 reduce task", p.GetCreatedTime()),
		times:      taskcommon.NewTimes(),
		metrics:    newImportTaskMetrics(ReduceTaskType),
	}
	t.task.Store(p)
	return t
}

func (t *reduceTask) GetJobID() int64        { return t.task.Load().GetJobId() }
func (t *reduceTask) GetTaskID() int64       { return t.task.Load().GetTaskId() }
func (t *reduceTask) GetCollectionID() int64 { return t.task.Load().GetCollectionId() }
func (t *reduceTask) GetNodeID() int64       { return t.task.Load().GetNodeId() }
func (t *reduceTask) GetType() TaskType      { return ReduceTaskType }
func (t *reduceTask) GetState() datapb.ImportTaskStateV2 {
	return t.task.Load().GetState()
}
func (t *reduceTask) GetReason() string                       { return t.task.Load().GetReason() }
func (t *reduceTask) GetFileStats() []*datapb.ImportFileStats { return nil }
func (t *reduceTask) GetSource() datapb.ImportTaskSourceV2 {
	return datapb.ImportTaskSourceV2_Request
}
func (t *reduceTask) GetTR() *timerecord.TimeRecorder { return t.tr }
func (t *reduceTask) GetTaskType() taskcommon.Type    { return taskcommon.Reduce }
func (t *reduceTask) GetTaskState() taskcommon.State {
	return taskcommon.FromImportState(t.task.Load().GetState())
}
func (t *reduceTask) GetTaskNodeID() int64 { return t.GetNodeID() }
func (t *reduceTask) GetTaskSlot() int64 {
	p := t.task.Load()
	return taskresource.MemorySlots(taskresource.ImportV3(reduceSourceBytes(t.importMeta, p), p.GetSegmentTargetBytes()).Memory)
}
func (t *reduceTask) GetTaskVersion() int64 { return t.task.Load().GetRunId() }

func (t *reduceTask) GetTaskResource() taskcommon.Resource {
	if job := t.importMeta.GetJob(context.TODO(), t.GetJobID()); job == nil {
		return taskresource.Default()
	}
	p := t.task.Load()
	return taskresource.ImportV3(reduceSourceBytes(t.importMeta, p), p.GetSegmentTargetBytes())
}

func (t *reduceTask) SetTaskTime(tt taskcommon.TimeType, tm time.Time) { t.times.SetTaskTime(tt, tm) }
func (t *reduceTask) GetTaskTime(tt taskcommon.TimeType) time.Time     { return tt.GetTaskTime(t.times) }

func (t *reduceTask) setState(state datapb.ImportTaskStateV2) {
	t.task.Load().State = state
}

func (t *reduceTask) setReason(reason string) {
	t.task.Load().Reason = reason
}

func (t *reduceTask) setNodeID(nodeID int64) {
	t.task.Load().NodeId = nodeID
}

func (t *reduceTask) setRunID(runID int64) {
	t.task.Load().RunId = runID
}

func (t *reduceTask) setLogRange(logRange *datapb.IDRange) {
	if logRange == nil {
		t.task.Load().LogRange = nil
		return
	}
	t.task.Load().LogRange = proto.Clone(logRange).(*datapb.IDRange)
}

func (t *reduceTask) setSegmentIDs(segmentIDs []UniqueID) {
	if len(segmentIDs) == 0 {
		return
	}
	t.task.Load().SegmentId = segmentIDs[0]
}

func (t *reduceTask) setOldSegmentIDs(segmentIDs []UniqueID) {
	if len(segmentIDs) == 0 {
		t.task.Load().OldSegmentIds = nil
		return
	}
	t.task.Load().OldSegmentIds = append([]int64(nil), segmentIDs...)
}

func (t *reduceTask) CreateTaskOnWorker(nodeID int64, cluster session.Cluster, resource taskcommon.Resource) {
	p := t.task.Load()
	job := t.importMeta.GetJob(context.TODO(), p.GetJobId())
	if job == nil {
		t.Fail("import v3 reduce task job is missing")
		return
	}
	emitL0 := reduceEmitsL0(job)
	if p.GetRunId() == 0 || (emitL0 && (p.GetSegmentId() == 0 || p.GetLogRange() == nil)) {
		t.Fail("import v3 reduce task has no run resources")
		return
	}
	if job.GetState() != internalpb.ImportJobState_Importing && job.GetState() != internalpb.ImportJobState_Reducing {
		t.Fail(fmt.Sprintf("import v3 reduce task cannot start: job %d is in state %s", p.GetJobId(), job.GetState()))
		return
	}
	plan, err := reducePlan(job, p, t.importMeta, getImportV3Config())
	if err != nil {
		t.Fail(err.Error())
		return
	}
	req := &datapb.ReduceTaskRequest{
		ReadBasisBytes: taskresource.BoundedSegmentBasis(reduceSourceBytes(t.importMeta, p), p.GetSegmentTargetBytes()),
		JobId:          p.GetJobId(),
		TaskId:         p.GetTaskId(),
		RunId:          p.GetRunId(),
		SegmentId:      p.GetSegmentId(),
		LogRange:       p.GetLogRange(),
		Slot:           t.GetTaskSlot(),
		StorageConfig:  meta.CreateStorageConfig(),
		Plan:           plan,
	}
	if err := meta.WrapPluginContext(t.GetCollectionID(), job.GetSchema().GetProperties(), req); err != nil {
		mlog.Warn(context.TODO(), "failed to prepare reduce task plugin context", WrapTaskLog(t, mlog.Err(err))...)
		if merr.IsRetryableErr(err) || merr.IsCanceledOrTimeout(err) {
			return
		}
		t.Fail(err.Error())
		return
	}
	if oldSegmentIDs := p.GetOldSegmentIds(); len(oldSegmentIDs) > 0 {
		if err := t.meta.UpdateSegmentsInfo(context.TODO(), dropImportV3Segments(oldSegmentIDs)); err != nil {
			mlog.Warn(context.TODO(), "drop superseded reduce task segments failed transiently, will retry",
				WrapTaskLog(t, mlog.Int64s("segmentIDs", oldSegmentIDs), mlog.Err(err))...)
			return
		}
	}
	if emitL0 && t.meta.GetSegment(context.TODO(), p.GetSegmentId()) == nil {
		if _, err := addImportSegment(
			context.TODO(),
			t.meta,
			p.GetSegmentId(),
			p.GetJobId(),
			p.GetTaskId(),
			p.GetCollectionId(),
			plan.GetPartitionId(),
			p.GetVchannel(),
			datapb.SegmentLevel_L0,
			storage.StorageV3,
			job.GetSchema().GetVersion(),
		); err != nil {
			mlog.Warn(context.TODO(), "create reduce task L0 segment failed transiently, will retry",
				WrapTaskLog(t, mlog.Err(err))...)
			return
		}
	}
	if err := t.importMeta.UpdateTask(
		context.TODO(),
		t.GetTaskID(),
		UpdateState(datapb.ImportTaskStateV2_InProgress),
		UpdateNodeID(nodeID),
		UpdateOldSegmentIDs(nil),
	); err != nil {
		mlog.Warn(context.TODO(), "persist reduce task running state failed", WrapTaskLog(t, mlog.Err(err))...)
		return
	}
	if err := cluster.CreateReduce(nodeID, req, t.GetCollectionID(), resource); err != nil {
		mlog.Warn(context.TODO(), "create reduce task failed", WrapTaskLog(t, mlog.Err(err))...)
		if importcommon.IsTerminalImportV3Err(err) {
			t.Fail(err.Error())
		} else {
			t.prepareRetry(cluster)
		}
		return
	}
	pendingDuration := t.GetTR().RecordSpan()
	t.metrics.observe(metrics.ImportStagePending, pendingDuration)
}

func (t *reduceTask) QueryTaskOnWorker(cluster session.Cluster) {
	if t.GetState() != datapb.ImportTaskStateV2_InProgress {
		return
	}
	p := t.task.Load()
	resp, err := cluster.QueryReduce(t.GetNodeID(), &datapb.QueryReduceTaskRequest{
		JobId:  p.GetJobId(),
		TaskId: p.GetTaskId(),
		RunId:  p.GetRunId(),
	})
	if err != nil {
		t.prepareRetry(cluster)
		return
	}
	if resp.GetState() == datapb.ImportTaskStateV2_Retry {
		t.prepareRetry(cluster)
		return
	}
	if resp.GetState() == datapb.ImportTaskStateV2_Failed {
		t.Fail(resp.GetReason())
		return
	}
	if resp.GetState() == datapb.ImportTaskStateV2_Completed {
		if t.GetState() != datapb.ImportTaskStateV2_InProgress {
			return
		}
		job := t.importMeta.GetJob(context.TODO(), p.GetJobId())
		if job == nil || job.GetState() != internalpb.ImportJobState_Reducing {
			return
		}
		res := resp.GetResult()
		if res == nil {
			t.Fail("import v3 reduce task completed without result")
			return
		}
		if reduceEmitsL0(job) {
			if err := t.acceptResult(res); err != nil {
				if importcommon.IsTerminalImportV3Err(err) {
					t.Fail(err.Error())
					return
				}
				mlog.Warn(context.TODO(), "accept reduce task result failed transiently, will retry", WrapTaskLog(t, mlog.Err(err))...)
				return
			}
		} else if res.GetRows() < 0 {
			t.Fail(fmt.Sprintf("invalid reduce task row count %d", res.GetRows()))
			return
		}
		if err := t.importMeta.UpdateTask(
			context.TODO(),
			t.GetTaskID(),
			UpdateState(datapb.ImportTaskStateV2_Completed),
		); err != nil {
			mlog.Warn(context.TODO(), "persist accepted reduce task marker failed", WrapTaskLog(t, mlog.Err(err))...)
			return
		}
		reduceDuration := t.GetTR().RecordSpan()
		t.metrics.observe(metrics.ImportStageReduce, reduceDuration)
	}
}

func (t *reduceTask) acceptResult(result *datapb.ImportTaskV3Result) error {
	if t.meta == nil {
		return merr.WrapErrImportSysFailedMsg("import v3 reduce metadata is unavailable")
	}
	p := t.task.Load()
	job := t.importMeta.GetJob(context.TODO(), p.GetJobId())
	if job == nil {
		return merr.WrapErrImportSysFailedMsg("import v3 job is unavailable during reduce acceptance")
	}
	schemaVersion, err := validateImportV3Schema(t.meta, p.GetCollectionId(), job.GetSchema())
	if err != nil {
		return err
	}
	results := []*datapb.ImportTaskV3Result{result}
	if err := validateImportResults(results, 1); err != nil {
		return err
	}
	return applyImportResults(context.TODO(), t.meta, p.GetCollectionId(), schemaVersion, []int64{p.GetSegmentId()}, true, results)
}

func (t *reduceTask) prepareRetry(cluster session.Cluster) {
	p := t.task.Load()
	job := t.importMeta.GetJob(context.TODO(), p.GetJobId())
	if job == nil || (job.GetState() != internalpb.ImportJobState_Importing && job.GetState() != internalpb.ImportJobState_Reducing) {
		t.Fail(fmt.Sprintf("import v3 reduce task cannot retry: job %d is unavailable or terminal", p.GetJobId()))
		return
	}
	if t.GetNodeID() != meta.NullNodeID {
		_ = cluster.DropReduce(t.GetNodeID(), &datapb.DropReduceTaskRequest{
			JobId:  p.GetJobId(),
			TaskId: p.GetTaskId(),
			RunId:  p.GetRunId(),
		})
	}
	newRun := p.GetRunId() + 1
	actions := []UpdateAction{
		UpdateRunID(newRun),
		UpdateNodeID(meta.NullNodeID),
		UpdateState(datapb.ImportTaskStateV2_Pending),
		UpdateReason(""),
	}
	if reduceEmitsL0(job) {
		if t.alloc == nil || t.meta == nil || p.GetLogRange() == nil {
			t.Fail("import v3 reduce retry resources are unavailable")
			return
		}
		newSegmentID, err := t.alloc.AllocID(context.TODO())
		if err != nil {
			mlog.Warn(context.TODO(), "reduce task retry segment allocation failed transiently, will retry",
				WrapTaskLog(t, mlog.Err(err))...)
			return
		}
		begin, end, err := t.alloc.AllocN(1)
		if err != nil {
			mlog.Warn(context.TODO(), "reduce task retry log range allocation failed transiently, will retry",
				WrapTaskLog(t, mlog.Err(err))...)
			return
		}
		oldSegmentIDs := append([]int64(nil), p.GetOldSegmentIds()...)
		if p.GetSegmentId() != 0 {
			oldSegmentIDs = append(oldSegmentIDs, p.GetSegmentId())
		}
		actions = append(actions,
			UpdateSegmentIDs([]int64{newSegmentID}),
			UpdateLogRange(&datapb.IDRange{Begin: begin, End: end}),
			UpdateOldSegmentIDs(oldSegmentIDs),
		)
	}
	if err := t.importMeta.UpdateTask(context.TODO(), t.GetTaskID(), actions...); err != nil {
		mlog.Warn(context.TODO(), "reduce task retry repoint failed transiently, will retry",
			WrapTaskLog(t, mlog.Err(err))...)
	}
}

func (t *reduceTask) DropTaskOnWorker(cluster session.Cluster) {
	p := t.task.Load()
	if t.GetNodeID() != meta.NullNodeID {
		err := cluster.DropReduce(t.GetNodeID(), &datapb.DropReduceTaskRequest{
			JobId:  p.GetJobId(),
			TaskId: p.GetTaskId(),
			RunId:  p.GetRunId(),
		})
		if err != nil && !errors.Is(err, merr.ErrNodeNotFound) {
			return
		}
	}
	_ = t.importMeta.UpdateTask(context.TODO(), t.GetTaskID(), UpdateNodeID(meta.NullNodeID))
}

func (t *reduceTask) Fail(reason string) {
	if err := t.importMeta.UpdateTask(context.TODO(), t.GetTaskID(), UpdateState(datapb.ImportTaskStateV2_Failed), UpdateReason(reason)); err != nil {
		mlog.Warn(context.TODO(), "failed to mark reduce task failed", WrapTaskLog(t, mlog.Err(err))...)
	}
}

func (t *reduceTask) Clone() ImportTask {
	c := NewReduceTask(proto.Clone(t.task.Load()).(*datapb.ReduceTask), t.importMeta, t.meta, t.alloc)
	c.tr, c.times = t.tr, t.times
	return c
}

func (t *reduceTask) MarshalJSON() ([]byte, error) {
	return json.Marshal(
		metricsinfo.ImportTask{
			JobID:        t.GetJobID(),
			TaskID:       t.GetTaskID(),
			CollectionID: t.GetCollectionID(),
			NodeID:       t.GetNodeID(),
			State:        t.GetState().String(),
			Reason:       t.GetReason(),
			TaskType:     t.GetType().String(),
		},
	)
}
