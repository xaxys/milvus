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

// importCheckerV3 is only the orchestrator: it owns the two checker loops (the
// high-frequency state machine and the low-frequency pass) and their dispatch.
// The terminal-job reclamation itself lives in import_v3_gc.go; everything else
// a tick does to one job lives in import_v3_handler.go and the
// import_v3_handler_<state>.go files (with the generic helpers in
// import_v3_job_context.go), the preimport stage in import_v3_preimport.go, the
// reshard and planning stages in import_v3_reshard.go and
// import_v3_planning.go, and the job-to-plan derivation in import_v3_plan.go.

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/samber/lo"

	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/session"
	importcommon "github.com/milvus-io/milvus/internal/util/importutilv2/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/hardware"
	"github.com/milvus-io/milvus/pkg/v3/util/tsoutil"
)

// importCheckerV3 is the ImportTaskV3 state machine. It only owns V3 jobs
// (ImportJob.version == ImportVersionV3) and never touches the legacy
// PreImportTask/ImportTaskV2 path, which remains fully owned by importChecker.
type importCheckerV3 struct {
	ctx        context.Context
	cancel     context.CancelFunc
	meta       *meta.Meta
	indexMeta  *index.IndexMeta
	alloc      allocator.Allocator
	importMeta ImportMeta
	cluster    session.Cluster

	hooks ImportCheckerHooks

	workers int

	// Level-triggered workqueue (dirty + running sets): at most one worker runs
	// a given jobID at any instant (preventing duplicate broadcasts or task
	// writes), while independent jobs execute concurrently without head-of-line
	// blocking.
	workMu  sync.Mutex
	dirty   map[int64]struct{}
	running map[int64]struct{}
	wakeCh  chan struct{}

	// Per-jobID in-memory disk quota reservations shared across concurrent
	// planImportV3 workers to prevent over-admission before RequestedDiskSize
	// is persisted on the job.
	quotaMu       sync.Mutex
	reservedByJob map[int64]diskQuotaReservation

	closeOnce sync.Once
}

func NewImportCheckerV3(ctx context.Context,
	mt *meta.Meta,
	indexMeta *index.IndexMeta,
	alloc allocator.Allocator,
	importMeta ImportMeta,
	cluster session.Cluster,
	hooks ImportCheckerHooks,
) ImportChecker {
	checkerCtx, cancel := context.WithCancel(ctx) //nolint:gosec // G118: cancel is stored in struct and called in Close()
	workers := max(hardware.GetCPUNum()*2, 1)
	return &importCheckerV3{
		ctx:           checkerCtx,
		cancel:        cancel,
		meta:          mt,
		indexMeta:     indexMeta,
		alloc:         alloc,
		importMeta:    importMeta,
		cluster:       cluster,
		hooks:         hooks,
		workers:       workers,
		dirty:         make(map[int64]struct{}),
		running:       make(map[int64]struct{}),
		wakeCh:        make(chan struct{}, 1),
		reservedByJob: make(map[int64]diskQuotaReservation),
	}
}

// isV3Job reports whether a job belongs to the Import V3 path. V3 and the
// legacy V1/V2 path are driven by two separate checkers that never touch each
// other's jobs.
func isV3Job(job ImportJob) bool {
	return job.GetVersion() == internalpb.ImportVersion_ImportVersionV3
}

func (c *importCheckerV3) signalWake() {
	select {
	case c.wakeCh <- struct{}{}:
	default:
	}
}

// notifyJob marks jobID dirty and wakes an idle worker without blocking.
// Repeated notifications for the same jobID coalesce; if the job is currently
// running, releaseJob re-signals wakeCh so it runs once more with fresh state.
func (c *importCheckerV3) notifyJob(jobID int64) {
	c.workMu.Lock()
	c.dirty[jobID] = struct{}{}
	c.workMu.Unlock()
	c.signalWake()
}

func (c *importCheckerV3) claimJob() (int64, bool) {
	c.workMu.Lock()
	defer c.workMu.Unlock()
	for jobID := range c.dirty {
		if _, busy := c.running[jobID]; busy {
			continue
		}
		delete(c.dirty, jobID)
		c.running[jobID] = struct{}{}
		if len(c.dirty) > 0 {
			c.signalWake()
		}
		return jobID, true
	}
	return 0, false
}

func (c *importCheckerV3) releaseJob(jobID int64) {
	c.workMu.Lock()
	delete(c.running, jobID)
	_, stillDirty := c.dirty[jobID]
	c.workMu.Unlock()
	if stillDirty {
		c.signalWake()
	}
}

func (c *importCheckerV3) workerLoop() {
	for {
		if c.ctx.Err() != nil {
			return
		}
		if jobID, ok := c.claimJob(); ok {
			c.processJob(jobID)
			c.releaseJob(jobID)
			continue
		}
		select {
		case <-c.ctx.Done():
			return
		case <-c.wakeCh:
		}
	}
}

// Start runs the checker loops until Close. The state-machine loop and the
// timeout/GC loop deliberately run on separate goroutines: checkGC's rollback
// broadcast can park on the ctx-insensitive resource-key lock (see checkGC), and
// isolating it guarantees the state machine keeps making progress no matter how
// long GC blocks. All state shared by the two loops lives behind importMeta's
// per-key locks (which already serve concurrent RPC and ack-callback goroutines),
// and UpdateJob refuses transitions out of Completed/Failed, so the loops cannot
// resurrect or regress each other's terminal states.
func (c *importCheckerV3) Start() {
	if c.ctx.Err() != nil {
		return
	}
	mlog.Info(c.ctx, "start import checker v3")
	unsubscribe := c.importMeta.Subscribe(func(evt ImportEvent) {
		if evt.Kind&ImportEventJobReady != 0 && evt.Version == internalpb.ImportVersion_ImportVersionV3 {
			c.notifyJob(evt.JobID)
		}
	})
	defer unsubscribe()

	for range c.workers {
		go c.workerLoop()
	}
	go c.runGCLoop()
	c.enqueueActionableJobs()
	c.runStateMachineLoop()
}

func (c *importCheckerV3) enqueueActionableJobs() {
	jobs := c.importMeta.GetActionableJobs(c.ctx, WithJobVersions(internalpb.ImportVersion_ImportVersionV3))
	if len(jobs) == 0 {
		return
	}
	c.workMu.Lock()
	for _, job := range jobs {
		c.dirty[job.GetJobID()] = struct{}{}
	}
	c.workMu.Unlock()
	c.signalWake()
}

func (c *importCheckerV3) runStateMachineLoop() {
	ticker := time.NewTicker(Params.DataCoordCfg.ImportCheckIntervalHigh.GetAsDuration(time.Second)) // 2s
	defer ticker.Stop()
	for {
		select {
		case <-c.ctx.Done():
			mlog.Info(c.ctx, "import checker v3 state-machine loop exited")
			return
		case <-ticker.C:
			c.enqueueActionableJobs()
		}
	}
}

// processJob advances a single V3 job through any immediately-ready states in
// one worker turn (e.g. PreImporting -> AssigningIDRange -> Broadcast ->
// Resharding, Resharding -> Planning -> Importing, Importing -> IndexBuilding
// -> Uncommitted -> CommitImport -> Completed), stopping as soon as the job
// waits on worker tasks, external callbacks, or a transient retry.
func (c *importCheckerV3) processJob(jobID int64) {
	for {
		if c.ctx.Err() != nil {
			return
		}
		job := c.importMeta.GetJob(c.ctx, jobID)
		if job == nil || !isV3Job(job) {
			return
		}
		if !funcutil.SliceSetEqual[string](job.GetVchannels(), job.GetReadyVchannels()) {
			// wait for all channels to send signals
			mlog.Info(c.ctx, "waiting for all channels to send signals",
				mlog.Strings("vchannels", job.GetVchannels()),
				mlog.Strings("readyVchannels", job.GetReadyVchannels()),
				mlog.FieldJobID(job.GetJobID()))
			return
		}
		beforeState := job.GetState()
		handler := handlerFor(beforeState)
		if handler == nil {
			return
		}
		beforeRanges := JobIDRangesSet(job)

		c.runHandler(job, handler)

		after := c.importMeta.GetJob(c.ctx, jobID)
		if after == nil {
			return
		}
		afterState := after.GetState()
		progressed := afterState != beforeState ||
			(beforeState == internalpb.ImportJobState_AssigningIDRange && !beforeRanges && JobIDRangesSet(after))
		if !progressed {
			return
		}
		switch afterState {
		case internalpb.ImportJobState_PreImporting,
			internalpb.ImportJobState_Resharding,
			internalpb.ImportJobState_Importing,
			internalpb.ImportJobState_Completed:
			return
		}
	}
}

// reserveDiskQuota runs the disk quota check while accounting for bytes already
// reserved by other concurrent planImportV3 workers whose jobs have not yet
// persisted RequestedDiskSize. Reservations are keyed by jobID and deduplicated
// against persisted RequestedDiskSize so there is no double-counting window.
func (c *importCheckerV3) reserveDiskQuota(ctx context.Context, job ImportJob, fragmentBytes int64) (int64, func(), error) {
	c.quotaMu.Lock()
	defer c.quotaMu.Unlock()

	requestedDiskSize, err := checkImportDiskQuota(ctx, job, c.meta, c.importMeta, fragmentBytes, c.reservedByJob)
	if err != nil || requestedDiskSize <= 0 {
		return requestedDiskSize, func() {}, err
	}
	jobID := job.GetJobID()
	c.reservedByJob[jobID] = diskQuotaReservation{
		collectionID: job.GetCollectionID(),
		bytes:        requestedDiskSize,
	}
	return requestedDiskSize, func() {
		c.quotaMu.Lock()
		delete(c.reservedByJob, jobID)
		c.quotaMu.Unlock()
	}, nil
}

// checkJob runs one state-machine tick for a single job: it resolves the
// state handler, runs it, and applies the shared error policy. A terminal
// error fails the job with the error as the reason; anything else is logged
// and retried on the next tick.
func (c *importCheckerV3) checkJob(job ImportJob) {
	handler := handlerFor(job.GetState())
	if handler == nil {
		// Completed and None have no per-tick state work; the GC loop owns
		// timeout and cleanup. Return silently instead of warning every tick
		// for the whole retention window.
		return
	}
	c.runHandler(job, handler)
}

func (c *importCheckerV3) runHandler(job ImportJob, handler importV3StateHandler) {
	jc := newImportV3JobContext(c, job)
	if err := handler.Handle(jc); err != nil {
		jc.log.Warn(jc.ctx, "import v3 job state handle failed", mlog.String("state", job.GetState().String()), mlog.Err(err))
		if importcommon.IsTerminalImportV3Err(err) {
			jc.failJob(err.Error())
		}
	}
}

// runGCLoop is the checker's low-frequency pass. It runs the terminal-state
// policies, fails the jobs of dropped collections and then reclaims each
// terminal job's resources.
func (c *importCheckerV3) runGCLoop() {
	ticker := time.NewTicker(Params.DataCoordCfg.ImportCheckIntervalLow.GetAsDuration(time.Second))
	defer ticker.Stop()
	for {
		select {
		case <-c.ctx.Done():
			mlog.Info(c.ctx, "import checker v3 gc loop exited")
			return
		case <-ticker.C:
			jobs := c.importMeta.GetJobBy(c.ctx, WithJobVersions(internalpb.ImportVersion_ImportVersionV3))
			for _, job := range jobs {
				c.TryTimeoutJob(job)
				c.CheckGC(job)
			}
			jobsByColl := lo.GroupBy(jobs, func(job ImportJob) int64 {
				return job.GetCollectionID()
			})
			for collID, collJobs := range jobsByColl {
				c.CheckCollection(collID, collJobs)
			}
			c.LogJobStats(jobs)
			c.LogTaskStats()
		}
	}
}

// Close stops dispatching new work and cancels in-flight handler contexts.
// Workers are deliberately not joined synchronously because a WAL broadcast
// can park on the ctx-insensitive resource-key lock during shutdown (matching
// the V2 checker's shutdown contract).
func (c *importCheckerV3) Close() {
	c.closeOnce.Do(func() {
		c.cancel()
	})
}

// checkGC runs one GC tick for a job. The pipeline itself lives in import_v3_gc.go.
func (c *importCheckerV3) CheckGC(job ImportJob) {
	collectImportV3JobGC(newImportV3JobContext(c, job))
}

// LogJobStats reports the V3 job counts by state. The checker loads only V3
// jobs (see WithJobVersions), so it only sets the V3 gauge; the legacy checker
// reports V1.
func (c *importCheckerV3) LogJobStats(jobs []ImportJob) {
	stateNum := make(map[string]int)
	byState := lo.GroupBy(jobs, func(job ImportJob) string { return job.GetState().String() })
	for state := range internalpb.ImportJobState_value {
		if state == internalpb.ImportJobState_None.String() {
			continue
		}
		num := len(byState[state])
		stateNum[state] = num
		importV3Stats{}.setJobState(state, internalpb.ImportVersion_ImportVersionV3, num)
	}
	mlog.Info(c.ctx, "import job stats", mlog.Any("stateNum", stateNum))
}

func (c *importCheckerV3) LogTaskStats() {
	stats := importV3Stats{}
	logFunc := func(tasks []ImportTask, taskType TaskType) {
		byState := lo.GroupBy(tasks, func(t ImportTask) datapb.ImportTaskStateV2 {
			return t.GetState()
		})
		pending := len(byState[datapb.ImportTaskStateV2_Pending])
		inProgress := len(byState[datapb.ImportTaskStateV2_InProgress])
		completed := len(byState[datapb.ImportTaskStateV2_Completed])
		failed := len(byState[datapb.ImportTaskStateV2_Failed])
		mlog.Info(c.ctx, "import task stats", mlog.String("type", taskType.String()),
			mlog.Int("pending", pending), mlog.Int("inProgress", inProgress),
			mlog.Int("completed", completed), mlog.Int("failed", failed))
		stats.setTaskCount(taskType, datapb.ImportTaskStateV2_Pending, pending)
		stats.setTaskCount(taskType, datapb.ImportTaskStateV2_InProgress, inProgress)
		stats.setTaskCount(taskType, datapb.ImportTaskStateV2_Completed, completed)
		stats.setTaskCount(taskType, datapb.ImportTaskStateV2_Failed, failed)
	}
	tasks := c.importMeta.GetTaskBy(c.ctx, WithType(PreImportTaskV3Type))
	logFunc(tasks, PreImportTaskV3Type)
	tasks = c.importMeta.GetTaskBy(c.ctx, WithType(ReshardTaskType))
	logFunc(tasks, ReshardTaskType)
	tasks = c.importMeta.GetTaskBy(c.ctx, WithType(ImportTaskV3Type))
	logFunc(tasks, ImportTaskV3Type)
}

// Terminal-state policies. Neither is an execution error: the job cannot make
// progress any more, so the pass moves it to Failed and the GC pipeline
// (import_v3_gc.go) reclaims it on the same or the next pass.
//
// tryTimeoutJob fails a job that outlived its timeout. Committing is exempt:
// the commit ack callback, not the checker, owns that transition.
func (c *importCheckerV3) TryTimeoutJob(job ImportJob) {
	if job.GetState() == internalpb.ImportJobState_Failed ||
		job.GetState() == internalpb.ImportJobState_Completed ||
		job.GetState() == internalpb.ImportJobState_Committing ||
		job.GetCommitBroadcastStarted() {
		return
	}
	timeoutTime := tsoutil.PhysicalTime(job.GetTimeoutTs())
	if time.Now().After(timeoutTime) {
		mlog.Warn(c.ctx, "Import timeout, expired the specified time limit",
			mlog.FieldJobID(job.GetJobID()), mlog.Time("timeoutTime", timeoutTime))
		_ = ImportV3JobTransitTo(c.ctx, c.importMeta, job, internalpb.ImportJobState_Failed, UpdateJobReason("import timeout"))
	}
}

// checkCollection fails the jobs whose collection has been dropped. Committing
// is exempt: the broadcast is already durable and its ack callback owns the
// transition to Completed, retried until it succeeds, so the ack still
// terminates the job when the collection disappears mid-commit. Nothing else
// would -- the terminal-job GC only runs for Completed/Failed jobs.
func (c *importCheckerV3) CheckCollection(collectionID int64, jobs []ImportJob) {
	if len(jobs) == 0 {
		return
	}

	// A Dropping collection counts as dropped.
	if !c.meta.GetCollection(collectionID).IsCreated() {
		jobs = lo.Filter(jobs, func(job ImportJob, _ int) bool {
			return job.GetState() != internalpb.ImportJobState_Failed &&
				job.GetState() != internalpb.ImportJobState_Completed &&
				job.GetState() != internalpb.ImportJobState_Committing
		})
		for _, job := range jobs {
			_ = ImportV3JobTransitTo(c.ctx, c.importMeta, job, internalpb.ImportJobState_Failed, UpdateJobReason(fmt.Sprintf("collection %d dropped", collectionID)))
		}
	}
}
