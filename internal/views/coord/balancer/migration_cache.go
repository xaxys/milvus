package balancer

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

const migrationSnapshotTimeout = 200 * time.Millisecond

type MigrationCacheReader func(context.Context, int64, *viewpb.GetSegmentCacheStatesRequest) (*viewpb.GetSegmentCacheStatesResponse, error)

// SetMigrationCacheReader installs the Worker QN transport before Start.
func (b *DefaultBalancer) SetMigrationCacheReader(reader MigrationCacheReader) {
	b.readMigrationCache = reader
}

type migrationSourceBatch struct {
	request *viewpb.GetSegmentCacheStatesRequest
	targets map[qviews.ShardID]map[int64]int64
}

// deferMigrations runs under reconcileMu. Only one migration batch fetches
// cache state at a time. Initial loads and recovery still apply synchronously.
func (b *DefaultBalancer) deferMigrations(ctx context.Context, reader *planningContext, plan *BalancePlan, dirty []qviews.ShardID) {
	for _, shard := range plan.Deferred {
		b.migrationDeferred[shard] = struct{}{}
	}
	if b.migrationPending || b.readMigrationCache == nil || !b.running.Load() {
		return
	}
	batches := make(map[int64]*migrationSourceBatch)
	pending := &BalancePlan{
		Prepares:   make(map[qviews.ShardID]*qviews.QueryViewAtCoordBuilder),
		Migrations: make(map[qviews.ShardID]qviews.QueryViewVersion),
	}
	var order []qviews.ShardID
	for _, shard := range dirty {
		sourceVersion, moving := plan.Migrations[shard]
		if !moving {
			continue
		}
		builder := plan.Prepares[shard]
		stats := reader.GetShardStats(shard)
		if stats == nil || stats.UpPlacement == nil {
			continue
		}
		bySource := make(map[int64]map[int64]int64)
		for target, partitions := range builder.Assignments() {
			for _, segments := range partitions {
				for _, id := range segments {
					if source := stats.UpPlacement.Assignments[id]; source != 0 && source != target {
						if bySource[source] == nil {
							bySource[source] = make(map[int64]int64)
						}
						bySource[source][id] = target
					}
				}
			}
		}
		if len(bySource) == 0 {
			continue
		}
		for source, targets := range bySource {
			batch := batches[source]
			if batch == nil {
				batch = &migrationSourceBatch{
					request: &viewpb.GetSegmentCacheStatesRequest{},
					targets: make(map[qviews.ShardID]map[int64]int64),
				}
				batches[source] = batch
			}
			ids := make([]int64, 0, len(targets))
			for id := range targets {
				ids = append(ids, id)
			}
			slices.Sort(ids)
			batch.request.Views = append(batch.request.Views, &viewpb.GetSegmentCacheStatesRequest_View{
				ShardId: shard.IntoProto(), Version: sourceVersion.IntoProto(), SegmentIds: ids,
			})
			batch.targets[shard] = targets
		}
		order = append(order, shard)
		pending.Prepares[shard] = builder
		pending.Migrations[shard] = sourceVersion
		delete(plan.Prepares, shard)
	}
	if len(order) == 0 {
		return
	}
	b.migrationPending = true
	b.migrationDeferred = make(map[qviews.ShardID]struct{})
	b.migrationWG.Go(func() { b.finishMigrationBatch(ctx, pending, order, batches) })
}

func (b *DefaultBalancer) finishMigrationBatch(ctx context.Context, plan *BalancePlan, order []qviews.ShardID, batches map[int64]*migrationSourceBatch) {
	reqCtx, cancel := context.WithTimeout(ctx, migrationSnapshotTimeout)
	type reply struct {
		batch  *migrationSourceBatch
		states *viewpb.GetSegmentCacheStatesResponse
	}
	replies := make(chan reply, len(batches))
	var requests sync.WaitGroup
	for node, batch := range batches {
		requests.Go(func() {
			if states, err := b.readMigrationCache(reqCtx, node, batch.request); err == nil {
				replies <- reply{batch: batch, states: states}
			}
		})
	}
	requests.Wait()
	cancel()
	close(replies)
	for result := range replies {
		for _, view := range result.states.GetViews() {
			if view.GetShardId() == nil {
				continue
			}
			shard := qviews.FromProtoShardID(view.GetShardId())
			for _, state := range view.GetSegments() {
				if node := result.batch.targets[shard][state.GetSegmentId()]; node != 0 {
					plan.Prepares[shard].AddPrewarm(node, state)
				}
			}
		}
	}

	b.reconcileMu.Lock()
	defer b.reconcileMu.Unlock()
	defer func() {
		b.migrationPending = false
		b.migrationDeferred = nil
	}()
	if ctx.Err() != nil {
		return
	}
	reader := newPlanningContext(b.cache)
	reader.boundedBatch = true
	prepareLayouts(reader, order)
	if len(reader.changedLayouts) > 0 {
		b.discovery.layout(reader.changedLayouts, order)
	}
	deferred := make([]qviews.ShardID, 0, len(b.migrationDeferred))
	for shard := range b.migrationDeferred {
		deferred = append(deferred, shard)
	}
	for _, shard := range order {
		if !b.migrationStillValid(reader, shard, plan) {
			delete(plan.Prepares, shard)
			deferred = append(deferred, shard)
		}
	}
	if err := b.apply(ctx, reader, plan, order); err != nil {
		mlog.Warn(ctx, "failed to apply collected migration preparations", mlog.Err(err))
	}
	b.submitShards(deferred)
}

func (b *DefaultBalancer) migrationStillValid(reader *planningContext, shard qviews.ShardID, plan *BalancePlan) bool {
	switch classifyShard(reader, shard) {
	case actionMayOptimize:
		if b.discovery.refreshingNodes.Load() > 0 || !reader.GetBalanceConfig().OptimizationEnabled {
			return false
		}
	case actionMust:
		if !isGracefulMigration(reader, shard) {
			return false
		}
	default:
		return false
	}
	stats := reader.GetShardStats(shard)
	builder := plan.Prepares[shard]
	collection, loadVersion := builder.LoadIdentity()
	if *stats.UpVersion != plan.Migrations[shard] || loadVersion != reader.ConfigVersion(collection) {
		return false
	}
	dv, ok := reader.DataVersionForCollection(collection)
	if !ok || dv != builder.DataVersion() {
		return false
	}
	targets, managed := reader.TargetNodes(shard)
	for node := range builder.Assignments() {
		if !eligibleShardNode(reader, reader.ConfigForShard(shard), shard, node) ||
			(managed && !slices.Contains(targets, node)) {
			return false
		}
	}
	return true
}
