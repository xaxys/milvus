package qnview

import (
	"time"

	"github.com/milvus-io/milvus/pkg/v3/mlog"
)

type segmentScheduleTiming struct {
	enqueuedAt        time.Time
	workerStartedAt   time.Time
	submittedPriority int32
	requestedPriority int32
}

// reportReadyLocked snapshots timings under the resource lock and logs after the
// callback. Only slow post-load readiness for high-priority views is reported.
func (r *segmentResource) reportReadyLocked(binding *segmentBinding) {
	view := binding.view
	cb, partition, id := view.req.OnReady, binding.partitionID, r.id
	if cb == nil {
		return
	}
	priority := view.req.Meta.GetControl().GetPreparationPriority()
	read := binding.prepared
	base := read.base
	if priority < 10 || base.loadedAt.IsZero() || view.acquiredAt.IsZero() {
		go cb(map[int64][]int64{partition: {id}})
		return
	}
	readyAt := time.Now()
	postLoadStart := laterTime(view.acquiredAt, base.loadedAt)
	if readyAt.Sub(postLoadStart) < time.Second {
		go cb(map[int64][]int64{partition: {id}})
		return
	}
	eligibleAt := laterTime(view.acquiredAt, laterTime(read.availableAt, base.catchupPublishedAt))
	loadedAt, catchupDoneAt, catchupPublishedAt := base.loadedAt, base.catchupDoneAt, base.catchupPublishedAt
	availableAt := read.availableAt
	attempt := r.scheduleTiming
	collection := r.collectionID
	go func() {
		callbackAt := time.Now()
		cb(map[int64][]int64{partition: {id}})
		mlog.RatedInfo(view.ctx, 40, "slow query view segment post-load readiness",
			mlog.FieldCollectionID(collection), mlog.FieldSegmentID(id),
			mlog.Stringer("view", view.req.Key),
			mlog.Int32("viewPriority", priority),
			mlog.Int32("submittedPriority", attempt.submittedPriority),
			mlog.Int32("lastRequestedPriority", attempt.requestedPriority),
			mlog.Duration("postLoadToReady", readyAt.Sub(postLoadStart)),
			mlog.Duration("transformCatchup", catchupDoneAt.Sub(loadedAt)),
			mlog.Duration("transformPublishWait", catchupPublishedAt.Sub(catchupDoneAt)),
			mlog.Duration("loadToReadAvailable", availableAt.Sub(loadedAt)),
			mlog.Duration("eligibleToReady", readyAt.Sub(eligibleAt)),
			mlog.Duration("eligibleToEnqueue", attempt.enqueuedAt.Sub(eligibleAt)),
			mlog.Duration("schedulerQueue", attempt.workerStartedAt.Sub(attempt.enqueuedAt)),
			mlog.Duration("callbackDispatch", callbackAt.Sub(readyAt)),
			mlog.Duration("callbackRuntime", time.Since(callbackAt)))
	}()
}

func laterTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}
