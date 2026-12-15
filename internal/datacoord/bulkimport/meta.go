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
	"maps"
	"slices"
	"sync"
	"time"

	"github.com/hashicorp/golang-lru/v2/expirable"
	"github.com/samber/lo"

	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/json"
	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/internal/util/importutilv2"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/lock"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/timerecord"
)

// ImportEventKind classifies storage-level mutation notifications emitted by
// ImportMeta so subscribers (job checker and task inspector) only wake for
// relevant mutations without polling retained terminal jobs.
type ImportEventKind uint8

const (
	// ImportEventTaskReady signals that a job's tasks may need inspection or
	// scheduling (dispatchable pending task added/reset, job entered Resharding,
	// or a failed task needs cleanup).
	ImportEventTaskReady ImportEventKind = 1 << iota
	// ImportEventJobReady signals that a job's state machine may need
	// re-evaluation (job added, failed with live tasks, ID ranges applied,
	// commit vchannels satisfied, or a task completed/failed).
	ImportEventJobReady
)

// ImportEvent describes a mutation committed to ImportMeta.
type ImportEvent struct {
	JobID   int64
	Version internalpb.ImportVersion
	Kind    ImportEventKind
}

type ImportMeta interface {
	AddJob(ctx context.Context, job ImportJob) error
	UpdateJob(ctx context.Context, jobID int64, actions ...UpdateJobAction) error
	GetJob(ctx context.Context, jobID int64) ImportJob
	GetJobBy(ctx context.Context, filters ...ImportJobFilter) []ImportJob
	GetActiveJobs(ctx context.Context, filters ...ImportJobFilter) []ImportJob
	GetActionableJobs(ctx context.Context, filters ...ImportJobFilter) []ImportJob
	CountJobBy(ctx context.Context, filters ...ImportJobFilter) int
	CountActiveJobs(ctx context.Context) int
	RemoveJob(ctx context.Context, jobID int64) error
	HandleCommitVchannel(ctx context.Context, jobID int64, vchannel string, callback func() error) error

	AddTask(ctx context.Context, task ImportTask) error
	UpdateTask(ctx context.Context, taskID int64, actions ...UpdateAction) error
	GetTask(ctx context.Context, taskID int64) ImportTask
	GetTaskBy(ctx context.Context, filters ...ImportTaskFilter) []ImportTask
	GetTaskByJob(ctx context.Context, jobID int64, filters ...ImportTaskFilter) []ImportTask
	RemoveTask(ctx context.Context, taskID int64) error
	TaskStatsJSON(ctx context.Context) string

	Subscribe(fn func(ImportEvent)) func()
}

type importTasks struct {
	tasks          map[int64]ImportTask
	taskIDsByJobID map[int64]map[int64]struct{}
	taskStats      *expirable.LRU[int64, ImportTask]
}

func newImportTasks() *importTasks {
	return &importTasks{
		tasks:          make(map[int64]ImportTask),
		taskIDsByJobID: make(map[int64]map[int64]struct{}),
		taskStats:      expirable.NewLRU[UniqueID, ImportTask](512, nil, time.Minute*30),
	}
}

func (t *importTasks) get(taskID int64) ImportTask {
	ret, ok := t.tasks[taskID]
	if !ok {
		return nil
	}
	return ret
}

func (t *importTasks) add(task ImportTask) {
	taskID := task.GetTaskID()
	jobID := task.GetJobID()
	if oldTask, ok := t.tasks[taskID]; ok && oldTask.GetJobID() != jobID {
		t.removeFromJob(oldTask.GetJobID(), taskID)
	}
	t.tasks[taskID] = task
	if _, ok := t.taskIDsByJobID[jobID]; !ok {
		t.taskIDsByJobID[jobID] = make(map[int64]struct{})
	}
	t.taskIDsByJobID[jobID][taskID] = struct{}{}
	t.taskStats.Add(taskID, task)
}

func (t *importTasks) remove(taskID int64) {
	task, ok := t.tasks[taskID]
	if ok {
		delete(t.tasks, taskID)
		t.removeFromJob(task.GetJobID(), taskID)
		t.taskStats.Add(task.GetTaskID(), task)
	}
}

func (t *importTasks) removeFromJob(jobID, taskID int64) {
	taskIDs := t.taskIDsByJobID[jobID]
	delete(taskIDs, taskID)
	if len(taskIDs) == 0 {
		delete(t.taskIDsByJobID, jobID)
	}
}

func (t *importTasks) listTasks() []ImportTask {
	return slices.Collect(maps.Values(t.tasks))
}

func (t *importTasks) listTasksByJob(jobID int64) []ImportTask {
	taskIDs := t.taskIDsByJobID[jobID]
	tasks := make([]ImportTask, 0, len(taskIDs))
	for taskID := range taskIDs {
		if task, ok := t.tasks[taskID]; ok {
			tasks = append(tasks, task)
		}
	}
	return tasks
}

func (t *importTasks) listTaskStats() []ImportTask {
	return t.taskStats.Values()
}

type jobEventListener struct {
	id uint64
	fn func(ImportEvent)
}

type Meta struct {
	Mu      lock.RWMutex // guards in-memory Jobs, ID indexes, and tasks (never held across Catalog I/O)
	Jobs    map[int64]ImportJob
	tasks   *importTasks
	Catalog metastore.DataCoordCatalog

	// Pure-ID secondary indexes initialized by NewImportMeta. Lookups always
	// read the latest value from Jobs[id] so there is a single source of truth.
	activeJobIDs        map[int64]struct{}
	failedCleanupJobIDs map[int64]struct{}

	jobMu  *lock.KeyLock[int64]
	taskMu *lock.KeyLock[int64]

	listenersMu    sync.RWMutex
	nextListenerID uint64
	listeners      []jobEventListener // copy-on-write slice
}

func (m *Meta) Subscribe(fn func(ImportEvent)) func() {
	m.listenersMu.Lock()
	m.nextListenerID++
	id := m.nextListenerID
	m.listeners = slices.Concat(m.listeners, []jobEventListener{{id: id, fn: fn}})
	m.listenersMu.Unlock()

	return func() {
		m.listenersMu.Lock()
		if i := slices.IndexFunc(m.listeners, func(l jobEventListener) bool { return l.id == id }); i >= 0 {
			m.listeners = slices.Delete(slices.Clone(m.listeners), i, i+1)
		}
		m.listenersMu.Unlock()
	}
}

func (m *Meta) notify(evt ImportEvent) {
	if evt.Kind == 0 {
		return
	}
	m.listenersMu.RLock()
	listeners := m.listeners
	m.listenersMu.RUnlock()
	for _, l := range listeners {
		l.fn(evt)
	}
}

func isActiveJobState(state internalpb.ImportJobState) bool {
	return state != internalpb.ImportJobState_Completed && state != internalpb.ImportJobState_Failed
}

func taskNeedsFailedCleanup(t ImportTask) bool {
	if t.GetState() != datapb.ImportTaskStateV2_Failed {
		return true
	}
	v2Task, ok := t.(*Task)
	return ok && (len(v2Task.GetSegmentIDs()) > 0 || len(v2Task.GetSortedSegmentIDs()) > 0)
}

func (m *Meta) jobNeedsFailedCleanupLocked(jobID int64) bool {
	return slices.ContainsFunc(m.tasks.listTasksByJob(jobID), taskNeedsFailedCleanup)
}

func (m *Meta) updateJobIndexLocked(job ImportJob) {
	jobID := job.GetJobID()
	state := job.GetState()
	if isActiveJobState(state) {
		m.activeJobIDs[jobID] = struct{}{}
		delete(m.failedCleanupJobIDs, jobID)
		return
	}
	delete(m.activeJobIDs, jobID)
	if state == internalpb.ImportJobState_Failed && m.jobNeedsFailedCleanupLocked(jobID) {
		m.failedCleanupJobIDs[jobID] = struct{}{}
	} else {
		delete(m.failedCleanupJobIDs, jobID)
	}
}

// refreshFailedCleanupIndexLocked reconciles failedCleanupJobIDs for jobID
// after a task mutation. It reports whether a Failed job newly entered the
// cleanup set.
func (m *Meta) refreshFailedCleanupIndexLocked(jobID int64) bool {
	job, ok := m.Jobs[jobID]
	if !ok || job.GetState() != internalpb.ImportJobState_Failed {
		delete(m.failedCleanupJobIDs, jobID)
		return false
	}
	if m.jobNeedsFailedCleanupLocked(jobID) {
		_, existed := m.failedCleanupJobIDs[jobID]
		m.failedCleanupJobIDs[jobID] = struct{}{}
		return !existed
	}
	delete(m.failedCleanupJobIDs, jobID)
	return false
}

func matchJobFilters(job ImportJob, filters []ImportJobFilter) bool {
	for _, f := range filters {
		if !f(job) {
			return false
		}
	}
	return true
}

func normalizeImportVersion(jobVersion internalpb.ImportVersion) (internalpb.ImportVersion, error) {
	switch jobVersion {
	case internalpb.ImportVersion_ImportVersionUnspecified:
		return internalpb.ImportVersion_ImportVersionV2, nil
	case internalpb.ImportVersion_ImportVersionV2, internalpb.ImportVersion_ImportVersionV3:
		return jobVersion, nil
	default:
		return internalpb.ImportVersion_ImportVersionUnspecified, merr.WrapErrDataIntegrityMsg(
			"unsupported import job version %d; supported versions are %d and %d",
			jobVersion,
			internalpb.ImportVersion_ImportVersionV2,
			internalpb.ImportVersion_ImportVersionV3)
	}
}

// normalizeImportJobAutoCommit restores auto_commit for jobs persisted before
// the field existed. Every job created by the current code sets AutoCommit from
// IsAutoCommit(options), and manual-commit jobs carry auto_commit=false in
// options. A job written by an older release (e.g. 2.6, before 2PC import) has
// no auto_commit field, so it decodes as false and would otherwise sit in
// Uncommitted forever waiting for a CommitImport that its caller never sends.
// Terminal jobs are skipped: the unsupported-version envelope job is created
// Failed without persisting options, and AutoCommit no longer drives progress
// once a job is Completed or Failed.
func normalizeImportJobAutoCommit(ctx context.Context, job *datapb.ImportJob) {
	if job.GetAutoCommit() ||
		job.GetState() == internalpb.ImportJobState_Completed ||
		job.GetState() == internalpb.ImportJobState_Failed ||
		!importutilv2.IsAutoCommit(job.GetOptions()) {
		return
	}
	job.AutoCommit = true
	mlog.Info(ctx, "restored auto_commit for import job persisted without it",
		mlog.FieldJobID(job.GetJobID()), mlog.String("state", job.GetState().String()))
}

func NewImportMeta(ctx context.Context, catalog metastore.DataCoordCatalog, alloc allocator.Allocator, mt *meta.Meta) (ImportMeta, error) {
	tasks := newImportTasks()

	importMeta := &Meta{}
	restoredReshardTasks, err := catalog.ListReshardTasks(ctx)
	if err != nil {
		return nil, err
	}
	for _, task := range restoredReshardTasks {
		t := newReshardTask(task, importMeta, mt, alloc)
		tasks.add(t)
	}
	restoredImportTasksV3, err := catalog.ListImportTasksV3(ctx)
	if err != nil {
		return nil, err
	}
	for _, task := range restoredImportTasksV3 {
		t := NewImportTaskV3(task, importMeta, mt, alloc)
		tasks.add(t)
	}
	restoredPreImportTaskV3s, err := catalog.ListPreImportTasksV3(ctx)
	if err != nil {
		return nil, err
	}
	for _, task := range restoredPreImportTaskV3s {
		t := newPreImportTaskV3(task, importMeta)
		tasks.add(t)
	}

	restoredPreImportTasks, err := catalog.ListPreImportTasks(ctx)
	if err != nil {
		return nil, err
	}
	restoredImportTasks, err := catalog.ListImportTasks(ctx)
	if err != nil {
		return nil, err
	}
	restoredJobs, err := catalog.ListImportJobs(ctx)
	if err != nil {
		return nil, err
	}

	for _, task := range restoredPreImportTasks {
		t := &PreImportTask{
			ImportMeta: importMeta,
			Tr:         newTaskRecorder("preimport task", task.GetCreatedTime()),
			times:      taskcommon.NewTimes(),
		}
		t.Task.Store(task)
		tasks.add(t)
	}
	for _, task := range restoredImportTasks {
		t := &Task{
			alloc:      alloc,
			meta:       mt,
			ImportMeta: importMeta,
			Tr:         newTaskRecorder("import task", task.GetCreatedTime()),
			times:      taskcommon.NewTimes(),
		}
		t.Task.Store(task)
		tasks.add(t)
	}

	jobs := make(map[int64]ImportJob)
	for _, job := range restoredJobs {
		jobVersion, err := normalizeImportVersion(job.GetVersion())
		if err != nil {
			return nil, err
		}
		job.Version = jobVersion
		normalizeImportJobAutoCommit(ctx, job)
		jobs[job.GetJobID()] = &Job{
			ImportJob: job,
			Tr:        timerecord.NewTimeRecorder("import job"),
		}
	}

	importMeta.Jobs = jobs
	importMeta.tasks = tasks
	importMeta.Catalog = catalog
	importMeta.activeJobIDs = make(map[int64]struct{})
	importMeta.failedCleanupJobIDs = make(map[int64]struct{})
	importMeta.jobMu = lock.NewKeyLock[int64]()
	importMeta.taskMu = lock.NewKeyLock[int64]()
	for _, job := range jobs {
		importMeta.updateJobIndexLocked(job)
	}
	return importMeta, nil
}

func (m *Meta) AddJob(ctx context.Context, job ImportJob) error {
	jobVersion, err := normalizeImportVersion(job.GetVersion())
	if err != nil {
		return err
	}
	jobID := job.GetJobID()
	m.jobMu.Lock(jobID)
	var eventKind ImportEventKind
	err = func() error {
		defer m.jobMu.Unlock(jobID)
		m.Mu.RLock()
		originJob := m.Jobs[jobID]
		m.Mu.RUnlock()

		job.(*Job).Version = jobVersion
		jobToSave := job
		if originJob != nil {
			merged := originJob.Clone()
			merged.(*Job).ReadyVchannels = lo.Union(originJob.GetReadyVchannels(), job.GetReadyVchannels())
			jobToSave = merged
		}
		if err := m.Catalog.SaveImportJob(ctx, jobToSave.(*Job).ImportJob); err != nil {
			return err
		}
		m.Mu.Lock()
		m.Jobs[jobToSave.GetJobID()] = jobToSave
		m.updateJobIndexLocked(jobToSave)
		if isActiveJobState(jobToSave.GetState()) {
			eventKind = ImportEventJobReady
			if len(m.tasks.taskIDsByJobID[jobID]) > 0 {
				eventKind |= ImportEventTaskReady
			}
		}
		m.Mu.Unlock()
		return nil
	}()
	if err != nil {
		return err
	}
	m.notify(ImportEvent{JobID: jobID, Version: jobVersion, Kind: eventKind})
	return nil
}

func (m *Meta) UpdateJob(ctx context.Context, jobID int64, actions ...UpdateJobAction) error {
	m.jobMu.Lock(jobID)
	var (
		version   internalpb.ImportVersion
		eventKind ImportEventKind
	)
	err := func() error {
		defer m.jobMu.Unlock(jobID)
		m.Mu.RLock()
		job, ok := m.Jobs[jobID]
		m.Mu.RUnlock()
		if !ok {
			return nil
		}
		beforeState := job.GetState()
		if beforeState == internalpb.ImportJobState_Completed ||
			beforeState == internalpb.ImportJobState_Failed {
			// import job is already completed or failed, no need to update
			return nil
		}
		beforeRanges := JobIDRangesSet(job)

		updatedJob := job.Clone()
		for _, action := range actions {
			action(updatedJob)
		}
		if err := m.Catalog.SaveImportJob(ctx, updatedJob.(*Job).ImportJob); err != nil {
			return err
		}
		afterState := updatedJob.GetState()
		version = updatedJob.GetVersion()
		m.Mu.Lock()
		m.Jobs[updatedJob.GetJobID()] = updatedJob
		m.updateJobIndexLocked(updatedJob)
		switch {
		case afterState == internalpb.ImportJobState_Failed:
			if m.jobNeedsFailedCleanupLocked(jobID) {
				eventKind = ImportEventJobReady | ImportEventTaskReady
			}
		case afterState != beforeState && afterState == internalpb.ImportJobState_Resharding:
			// ReshardTasks are persisted before advancing to Resharding; wake
			// the task inspector now that reshardDispatchable is true.
			eventKind = ImportEventTaskReady
		case afterState != beforeState && afterState == internalpb.ImportJobState_Committing &&
			len(updatedJob.GetCommittedVchannels()) >= len(updatedJob.GetVchannels()):
			// Degenerate zero-vchannel commit (or all vchannels already recorded).
			eventKind = ImportEventJobReady
		case !beforeRanges && JobIDRangesSet(updatedJob):
			// UpdateImport ack callback just populated per-file ID ranges.
			eventKind = ImportEventJobReady
		}
		m.Mu.Unlock()
		return nil
	}()
	if err != nil {
		return err
	}
	m.notify(ImportEvent{JobID: jobID, Version: version, Kind: eventKind})
	return nil
}

func (m *Meta) GetJob(ctx context.Context, jobID int64) ImportJob {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return m.Jobs[jobID]
}

func (m *Meta) GetJobBy(ctx context.Context, filters ...ImportJobFilter) []ImportJob {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return m.getJobBy(filters...)
}

func (m *Meta) collectJobsLocked(filters []ImportJobFilter, idSets ...map[int64]struct{}) []ImportJob {
	total := 0
	for _, set := range idSets {
		total += len(set)
	}
	ret := make([]ImportJob, 0, total)
	for _, set := range idSets {
		for jobID := range set {
			if job, ok := m.Jobs[jobID]; ok && matchJobFilters(job, filters) {
				ret = append(ret, job)
			}
		}
	}
	return ret
}

// GetActiveJobs returns all non-terminal jobs matching filters via the
// in-memory activeJobIDs index, avoiding scans over retained terminal jobs.
func (m *Meta) GetActiveJobs(ctx context.Context, filters ...ImportJobFilter) []ImportJob {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return m.collectJobsLocked(filters, m.activeJobIDs)
}

// GetActionableJobs returns all non-terminal jobs plus any Failed job whose
// tasks still need failure marking or segment cleanup. Completed jobs and
// fully cleaned Failed jobs are skipped in O(1).
func (m *Meta) GetActionableJobs(ctx context.Context, filters ...ImportJobFilter) []ImportJob {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return m.collectJobsLocked(filters, m.activeJobIDs, m.failedCleanupJobIDs)
}

func (m *Meta) getJobBy(filters ...ImportJobFilter) []ImportJob {
	ret := make([]ImportJob, 0)
	for _, job := range m.Jobs {
		if matchJobFilters(job, filters) {
			ret = append(ret, job)
		}
	}
	return ret
}

func (m *Meta) CountJobBy(ctx context.Context, filters ...ImportJobFilter) int {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	count := 0
	for _, job := range m.Jobs {
		if matchJobFilters(job, filters) {
			count++
		}
	}
	return count
}

// CountActiveJobs returns the number of non-terminal jobs in O(1) via the
// in-memory activeJobIDs index.
func (m *Meta) CountActiveJobs(ctx context.Context) int {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return len(m.activeJobIDs)
}

func (m *Meta) RemoveJob(ctx context.Context, jobID int64) error {
	m.jobMu.Lock(jobID)
	defer m.jobMu.Unlock(jobID)

	m.Mu.RLock()
	_, ok := m.Jobs[jobID]
	m.Mu.RUnlock()
	if !ok {
		return nil
	}
	if err := m.Catalog.DropImportJob(ctx, jobID); err != nil {
		return err
	}
	m.Mu.Lock()
	delete(m.Jobs, jobID)
	delete(m.activeJobIDs, jobID)
	delete(m.failedCleanupJobIDs, jobID)
	m.Mu.Unlock()
	return nil
}

func (m *Meta) saveTaskToCatalog(ctx context.Context, task ImportTask) error {
	switch task.GetType() {
	case PreImportTaskType:
		return m.Catalog.SavePreImportTask(ctx, task.(*PreImportTask).Task.Load())
	case ImportTaskType:
		return m.Catalog.SaveImportTask(ctx, task.(*Task).Task.Load())
	case ReshardTaskType:
		return m.Catalog.SaveReshardTask(ctx, task.(*reshardTask).task.Load())
	case ImportTaskV3Type:
		return m.Catalog.SaveImportTaskV3(ctx, task.(*importTaskV3).task.Load())
	case PreImportTaskV3Type:
		return m.Catalog.SavePreImportTaskV3(ctx, task.(*preImportV3Task).task.Load())
	default:
		return merr.WrapErrServiceInternalMsg("unsupported import task type: %s", task.GetType())
	}
}

func (m *Meta) dropTaskFromCatalog(ctx context.Context, task ImportTask) error {
	taskID := task.GetTaskID()
	switch task.GetType() {
	case PreImportTaskType:
		return m.Catalog.DropPreImportTask(ctx, taskID)
	case ImportTaskType:
		return m.Catalog.DropImportTask(ctx, taskID)
	case ReshardTaskType:
		return m.Catalog.DropReshardTask(ctx, taskID)
	case ImportTaskV3Type:
		return m.Catalog.DropImportTaskV3(ctx, taskID)
	case PreImportTaskV3Type:
		return m.Catalog.DropPreImportTaskV3(ctx, taskID)
	default:
		return merr.WrapErrServiceInternalMsg("unsupported import task type: %s", task.GetType())
	}
}

func storeUpdatedTaskProto(dst, src ImportTask) {
	switch src.GetType() {
	case PreImportTaskType:
		dst.(*PreImportTask).Task.Store(src.(*PreImportTask).Task.Load())
	case ImportTaskType:
		dst.(*Task).Task.Store(src.(*Task).Task.Load())
	case ReshardTaskType:
		dst.(*reshardTask).task.Store(src.(*reshardTask).task.Load())
	case ImportTaskV3Type:
		dst.(*importTaskV3).task.Store(src.(*importTaskV3).task.Load())
	case PreImportTaskV3Type:
		dst.(*preImportV3Task).task.Store(src.(*preImportV3Task).task.Load())
	}
}

func (m *Meta) AddTask(ctx context.Context, task ImportTask) error {
	taskID := task.GetTaskID()
	jobID := task.GetJobID()
	m.taskMu.Lock(taskID)
	var (
		version   internalpb.ImportVersion
		eventKind ImportEventKind
	)
	err := func() error {
		defer m.taskMu.Unlock(taskID)
		if err := m.saveTaskToCatalog(ctx, task); err != nil {
			return err
		}
		m.Mu.Lock()
		m.tasks.add(task)
		job := m.Jobs[jobID]
		if job != nil {
			version = job.GetVersion()
		}
		switch task.GetState() {
		case datapb.ImportTaskStateV2_Pending:
			if task.GetType() != ReshardTaskType || (job != nil && reshardDispatchable(job.GetState())) {
				eventKind |= ImportEventTaskReady
			}
		case datapb.ImportTaskStateV2_Failed:
			if taskNeedsFailedCleanup(task) {
				eventKind |= ImportEventTaskReady
			}
		}
		if m.refreshFailedCleanupIndexLocked(jobID) {
			eventKind |= ImportEventJobReady | ImportEventTaskReady
		}
		m.Mu.Unlock()
		return nil
	}()
	if err != nil {
		return err
	}
	m.notify(ImportEvent{JobID: jobID, Version: version, Kind: eventKind})
	return nil
}

func (m *Meta) UpdateTask(ctx context.Context, taskID int64, actions ...UpdateAction) error {
	m.taskMu.Lock(taskID)
	var (
		jobID     int64
		version   internalpb.ImportVersion
		eventKind ImportEventKind
	)
	err := func() error {
		defer m.taskMu.Unlock(taskID)
		m.Mu.RLock()
		task := m.tasks.get(taskID)
		m.Mu.RUnlock()
		if task == nil {
			return nil
		}
		jobID = task.GetJobID()
		prevState := task.GetState()
		updatedTask := task.Clone()
		for _, action := range actions {
			action(updatedTask)
		}
		if err := m.saveTaskToCatalog(ctx, updatedTask); err != nil {
			return err
		}
		newState := updatedTask.GetState()
		m.Mu.Lock()
		storeUpdatedTaskProto(task, updatedTask)
		enteredFailedCleanup := m.refreshFailedCleanupIndexLocked(jobID)
		job := m.Jobs[jobID]
		if job != nil {
			version = job.GetVersion()
		}
		if enteredFailedCleanup {
			eventKind |= ImportEventJobReady | ImportEventTaskReady
		}
		if newState != prevState {
			switch newState {
			case datapb.ImportTaskStateV2_Pending:
				if updatedTask.GetType() != ReshardTaskType || (job != nil && reshardDispatchable(job.GetState())) {
					eventKind |= ImportEventTaskReady
				}
			case datapb.ImportTaskStateV2_Completed:
				if job == nil || isActiveJobState(job.GetState()) {
					eventKind |= ImportEventJobReady
				}
			case datapb.ImportTaskStateV2_Failed:
				if taskNeedsFailedCleanup(updatedTask) {
					eventKind |= ImportEventTaskReady
				}
				if job == nil || isActiveJobState(job.GetState()) {
					eventKind |= ImportEventJobReady
				}
			}
		}
		m.Mu.Unlock()
		return nil
	}()
	if err != nil {
		return err
	}
	m.notify(ImportEvent{JobID: jobID, Version: version, Kind: eventKind})
	return nil
}

func (m *Meta) GetTask(ctx context.Context, taskID int64) ImportTask {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return m.tasks.get(taskID)
}

func (m *Meta) GetTaskBy(ctx context.Context, filters ...ImportTaskFilter) []ImportTask {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return filterImportTasks(m.tasks.listTasks(), filters...)
}

func (m *Meta) GetTaskByJob(ctx context.Context, jobID int64, filters ...ImportTaskFilter) []ImportTask {
	m.Mu.RLock()
	defer m.Mu.RUnlock()
	return filterImportTasks(m.tasks.listTasksByJob(jobID), filters...)
}

func filterImportTasks(tasks []ImportTask, filters ...ImportTaskFilter) []ImportTask {
	ret := make([]ImportTask, 0)
OUTER:
	for _, task := range tasks {
		for _, f := range filters {
			if !f(task) {
				continue OUTER
			}
		}
		ret = append(ret, task)
	}
	return ret
}

func (m *Meta) RemoveTask(ctx context.Context, taskID int64) error {
	m.taskMu.Lock(taskID)
	defer m.taskMu.Unlock(taskID)

	m.Mu.RLock()
	task := m.tasks.get(taskID)
	m.Mu.RUnlock()
	if task == nil {
		return nil
	}
	if err := m.dropTaskFromCatalog(ctx, task); err != nil {
		return err
	}
	m.Mu.Lock()
	m.tasks.remove(taskID)
	m.refreshFailedCleanupIndexLocked(task.GetJobID())
	m.Mu.Unlock()
	return nil
}

func (m *Meta) TaskStatsJSON(ctx context.Context) string {
	tasks := m.tasks.listTaskStats()

	ret, err := json.Marshal(tasks)
	if err != nil {
		return ""
	}
	return string(ret)
}

func (m *Meta) HandleCommitVchannel(ctx context.Context, jobID int64, vchannel string, callback func() error) error {
	m.jobMu.Lock(jobID)
	var (
		version   internalpb.ImportVersion
		eventKind ImportEventKind
	)
	err := func() error {
		defer m.jobMu.Unlock(jobID)

		m.Mu.RLock()
		job := m.Jobs[jobID]
		m.Mu.RUnlock()
		if job == nil {
			return merr.WrapErrImportSysFailedMsg("job %d not found", jobID)
		}
		switch job.GetState() {
		case internalpb.ImportJobState_Uncommitted, internalpb.ImportJobState_Committing:
			// continue
		case internalpb.ImportJobState_Completed, internalpb.ImportJobState_Failed:
			return nil
		default:
			// Do not record committed_vchannels while the import task is still
			// importing. The caller must retry after the job becomes Uncommitted;
			// otherwise a later retry would treat this vchannel as committed even
			// though the visibility callback has not run.
			return merr.WrapErrImportSysFailedMsg("job %d is in state %s, waiting for Uncommitted", jobID, job.GetState())
		}
		// Idempotency: if vchannel already committed, skip.
		if slices.Contains(job.GetCommittedVchannels(), vchannel) {
			return nil
		}
		if job.GetState() == internalpb.ImportJobState_Uncommitted {
			updatedJob := job.Clone()
			updatedJob.(*Job).State = internalpb.ImportJobState_Committing
			if err := m.Catalog.SaveImportJob(ctx, updatedJob.(*Job).ImportJob); err != nil {
				return err
			}
			m.Mu.Lock()
			m.Jobs[jobID] = updatedJob
			m.updateJobIndexLocked(updatedJob)
			m.Mu.Unlock()
			job = updatedJob
		}
		// Move the job into commit phase before making any segment visible, then
		// execute the callback before persisting the committed vchannel.
		// If callback fails, we return error without persisting committed_vchannels;
		// the caller retries and the callback will be invoked again. This avoids the
		// scenario where committed_vchannels is persisted but callback fails, causing
		// the idempotency check to skip the callback on retry (data stays invisible
		// forever).
		// The callback (setting is_importing=false) is idempotent, so re-execution on
		// retry after a persist failure is safe.
		//
		// Visibility ordering note: the callback clears segment meta (is_importing=false)
		// before this function persists job meta (committed_vchannels). Therefore a
		// vchannel's imported data can become visible before the job-level transition
		// to Completed (which happens later in checkCommittingJob once all vchannels
		// have been recorded here). This is inherent to per-vchannel commit fences —
		// 2PC for import is per-vchannel-atomic, not job-atomic.
		if err := callback(); err != nil {
			return err
		}
		updatedJob := job.Clone()
		updatedJob.(*Job).CommittedVchannels = append(updatedJob.GetCommittedVchannels(), vchannel)
		if err := m.Catalog.SaveImportJob(ctx, updatedJob.(*Job).ImportJob); err != nil {
			return err
		}
		m.Mu.Lock()
		m.Jobs[jobID] = updatedJob
		m.updateJobIndexLocked(updatedJob)
		m.Mu.Unlock()
		version = updatedJob.GetVersion()
		if len(updatedJob.GetCommittedVchannels()) >= len(updatedJob.GetVchannels()) {
			eventKind = ImportEventJobReady
		}
		return nil
	}()
	if err != nil {
		return err
	}
	m.notify(ImportEvent{JobID: jobID, Version: version, Kind: eventKind})
	return nil
}
