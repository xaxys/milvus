package qnview

import (
	"context"
	"time"

	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/segcorepb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

type migrationCacheReader interface {
	SnapshotCacheState() (*segcorepb.SegmentCacheState, error)
	RestoreCacheState(context.Context, *segcorepb.SegmentCacheState) error
}

func (h *QNQueryViewHandler) GetSegmentCacheStates(ctx context.Context, req *viewpb.GetSegmentCacheStatesRequest) *viewpb.GetSegmentCacheStatesResponse {
	response := &viewpb.GetSegmentCacheStatesResponse{}
	manager, ok := h.segMgr.(interface {
		SnapshotSegmentCacheStates(context.Context, qviews.QueryViewKey, []int64) []*segcorepb.SegmentCacheState
	})
	if !ok {
		return response
	}
	for _, view := range req.GetViews() {
		if ctx.Err() != nil {
			break
		}
		if view.GetShardId() == nil || view.GetVersion().GetDataVersion() == nil {
			continue
		}
		key := qviews.QueryViewKey{ShardID: qviews.FromProtoShardID(view.GetShardId()), QueryViewVersion: qviews.FromProtoQueryViewVersion(view.GetVersion())}
		lease, err := h.AcquireReadyView(ctx, key.ShardID, key.QueryViewVersion)
		if err != nil {
			continue
		}
		states := manager.SnapshotSegmentCacheStates(ctx, key, view.GetSegmentIds())
		lease.Release()
		if len(states) > 0 {
			response.Views = append(response.Views, &viewpb.GetSegmentCacheStatesResponse_View{ShardId: view.GetShardId(), Segments: states})
		}
	}
	return response
}

func (m *SegmentResourceManager) SnapshotSegmentCacheStates(ctx context.Context, key qviews.QueryViewKey, ids []int64) []*segcorepb.SegmentCacheState {
	type retainedRead struct {
		reader  migrationCacheReader
		release func()
	}
	reads := make([]retainedRead, 0, len(ids))
	m.mu.Lock()
	if view := m.views[key]; view != nil && !view.failed {
		for _, id := range ids {
			binding := view.bindings[id]
			if binding == nil || binding.prepared == nil || !binding.reported {
				continue
			}
			read := binding.prepared.read
			if reader, ok := read.(migrationCacheReader); ok {
				reads = append(reads, retainedRead{reader, read.RetainReadState()})
			}
		}
	}
	m.mu.Unlock()

	var states []*segcorepb.SegmentCacheState
	for _, retained := range reads {
		if ctx.Err() == nil {
			state, err := retained.reader.SnapshotCacheState()
			if err == nil && state.GetManifestPath() != "" &&
				(len(state.GetInitializedColumnFields()) > 0 || len(state.GetIndexes()) > 0) {
				states = append(states, state)
			}
		}
		retained.release()
	}
	return states
}

// Called with the manager lock held; the operation keeps the read and its
// physical owner alive after unlock, even if the Preparing view is withdrawn.
func (r *segmentResource) restoreMigrationCacheLocked(schedulerCtx context.Context, binding *segmentBinding) {
	manager := r.manager
	state := binding.prewarm
	reader, ok := binding.prepared.read.(migrationCacheReader)
	if !ok {
		binding.prewarm = nil
		return
	}
	read := binding.prepared
	release := read.read.RetainReadState()
	read.base.operationRefs++
	binding.view.operationRefs++
	manager.mu.Unlock()

	ctx, stop := mergeTaskContext(schedulerCtx, binding.view.ctx)
	timeout, cancel := context.WithTimeout(ctx, 5*time.Second)
	if err := reader.RestoreCacheState(timeout, state); err != nil && ctx.Err() == nil {
		mlog.Debug(ctx, "migration cache prewarm skipped", mlog.FieldSegmentID(r.id), mlog.Err(err))
	}
	cancel()
	stop()
	release()

	manager.mu.Lock()
	binding.prewarm = nil
	read.base.operationRefs--
	binding.view.operationRefs--
	manager.mu.Unlock()
	manager.cleanupView(binding.view)
	manager.mu.Lock()
}
