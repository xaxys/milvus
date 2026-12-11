package balancer

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/views/coord/coordview"
	"github.com/milvus-io/milvus/internal/views/coord/coordview/syncer"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/segcorepb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

func TestGracefulMigrationPrewarm(t *testing.T) {
	for _, scenario := range []string{"snapshot", "timeout", "source lost"} {
		t.Run(scenario, func(t *testing.T) {
			target := make(chan *viewpb.QueryViewOfQueryNode, 1)
			registry := emptyRegistry(t, func(_ context.Context, group syncer.SyncGroup) error {
				for _, views := range group.ViewsByNode {
					for _, v := range views {
						response := v.View.IntoProto()
						if response.Meta.State == viewpb.QueryViewState_QueryViewStatePreparing {
							if qn, ok := v.View.(*qviews.QueryViewAtQueryNode); ok && qn.ViewOfQueryNode().GetNodeId() == 2 {
								target <- qn.ViewOfQueryNode()
							}
							response.Meta.State = viewpb.QueryViewState_QueryViewStateReady
						}
						v.OnSyncResponse(qviews.NewQueryViewAtWorkNodeFromProto(response))
					}
				}
				return nil
			})
			cache := replicaCache(1, 1)
			config := DefaultBalanceConfig()
			config.OptimizationEnabled = false
			cache.UpdateBalanceConfig(config)
			t.Cleanup(registry.RegisterPublicationListener(cache.PublishShard))
			cache.MarkReady()
			b := NewDefaultBalancer(cache, registry, nil, nil)
			b.running.Store(true)
			shard := cacheShard(1, 10)
			dirty := TriggerScope{DirtyShards: []qviews.ShardID{shard}}
			b.Trigger(dirty)
			require.NoError(t, b.Reconcile(t.Context()))
			manager := registry.Get(shard)
			require.Eventually(t, func() bool { return manager.Stats().UpVersion != nil }, 5*time.Second, time.Millisecond)
			original := *manager.Stats().UpVersion

			var source int64
			var request *viewpb.GetSegmentCacheStatesRequest
			b.SetMigrationCacheReader(func(ctx context.Context, node int64, req *viewpb.GetSegmentCacheStatesRequest) (*viewpb.GetSegmentCacheStatesResponse, error) {
				source, request = node, req
				switch scenario {
				case "timeout":
					<-ctx.Done()
					return nil, ctx.Err()
				case "source lost":
					cache.PublishNode(1, nil)
				}
				return &viewpb.GetSegmentCacheStatesResponse{Views: []*viewpb.GetSegmentCacheStatesResponse_View{{
					ShardId:  shard.IntoProto(),
					Segments: []*segcorepb.SegmentCacheState{{SegmentId: 1000, ManifestPath: "manifest", InitializedColumnFields: []int64{100}}},
				}}}, nil
			})
			cache.PublishNode(2, &NodeInfo{NodeID: 2, Alive: true, ResourceGroup: "rg1"})
			cache.PublishNode(1, &NodeInfo{NodeID: 1, Alive: true, Stopping: true, ResourceGroup: "rg1"})
			b.Trigger(dirty)
			require.NoError(t, b.Reconcile(t.Context()))
			b.migrationWG.Wait()
			require.EqualValues(t, 1, source)
			require.Len(t, request.GetViews(), 1)
			require.Equal(t, original, qviews.FromProtoQueryViewVersion(request.GetViews()[0].GetVersion()))
			require.Equal(t, []int64{1000}, request.GetViews()[0].GetSegmentIds())
			if scenario == "source lost" {
				// A late snapshot cannot be applied. Recovery must already be queued.
				require.Equal(t, &original, manager.Stats().UpVersion)
				require.Nil(t, manager.Stats().PreparingVersion)
				require.NoError(t, b.Reconcile(t.Context()))
			}
			require.Eventually(t, func() bool {
				stats := manager.Stats()
				return len(stats.UpNodes) == 1 && stats.UpNodes[0] == 2
			}, 5*time.Second, time.Millisecond)
			select {
			case qn := <-target:
				if scenario == "snapshot" {
					require.Len(t, qn.GetPrewarmSegments(), 1)
					require.EqualValues(t, 1000, qn.GetPrewarmSegments()[0].GetSegmentId())
				} else {
					require.Empty(t, qn.GetPrewarmSegments())
				}
			case <-time.After(5 * time.Second):
				t.Fatal("no Preparing view reached the destination QN")
			}
		})
	}
}

func TestPendingSnapshotDefersDrainButNotAutoLoadOrRecovery(t *testing.T) {
	cache, shard := optionalBalanceFixture()
	cache.PublishNode(1, &NodeInfo{NodeID: 1, Alive: true, Stopping: true, ResourceGroup: "rg1"})
	cold := cacheShard(2, 20)
	cfg := cfgFor(2, 20, []int64{1}, nil)
	cfg.AutoLoad = true
	cache.PublishLoadConfig(2, cfg, 1)
	cache.PublishDataView(2, cacheData(2, cold.VChannel, 100))
	reader := newPlanningContext(cache)
	reader.awaitingMigration = true
	policy := NewDefaultBalancePolicy()
	plan := policy.Plan(reader, []qviews.ShardID{shard, cold})
	require.Equal(t, []qviews.ShardID{shard}, plan.Deferred)
	require.NotContains(t, plan.Prepares, shard)
	require.Contains(t, plan.Prepares, cold)
	require.Empty(t, plan.Migrations)

	cache.PublishNode(1, nil)
	reader = newPlanningContext(cache)
	reader.awaitingMigration = true
	plan = policy.Plan(reader, []qviews.ShardID{shard})
	require.Contains(t, plan.Prepares, shard)
	require.Empty(t, plan.Deferred)
	require.Empty(t, plan.Migrations)
}

func TestMigrationSnapshotBatchesBySourceAndSkipsTimeout(t *testing.T) {
	registry := emptyRegistry(t)
	cache := newTestCache(cfgFor(1, 10, []int64{1}, nil))
	balancer := NewDefaultBalancer(cache, registry, nil, nil)
	balancer.running.Store(true)
	first := cacheShard(1, 10)
	second := cacheShard(2, 20)
	cache.PublishLoadConfig(2, cfgFor(2, 20, []int64{1}, nil), 1)
	version := qviews.DataVersion{StreamingVersion: 1}
	cache.PublishShard(first, upStats(version, placement(1001, 1, 1, coordview.SegmentStateUp), placement(1002, 1, 2, coordview.SegmentStateUp)))
	cache.PublishShard(second, upStats(version, placement(2001, 1, 1, coordview.SegmentStateUp)))
	firstBuilder := qviews.NewQueryViewAtCoordBuilderFromMetadata(first, qviews.QueryViewBuilderMetadata{CollectionID: 1, DataVersion: version}).
		SetAssignments(map[int64]map[int64][]int64{3: {1: {1001, 1002}}})
	secondBuilder := qviews.NewQueryViewAtCoordBuilderFromMetadata(second, qviews.QueryViewBuilderMetadata{CollectionID: 2, DataVersion: version}).
		SetAssignments(map[int64]map[int64][]int64{4: {1: {2001}}})
	reader := newPlanningContext(cache)
	plan := &BalancePlan{
		Prepares:   map[qviews.ShardID]*qviews.QueryViewAtCoordBuilder{first: firstBuilder, second: secondBuilder},
		Migrations: map[qviews.ShardID]qviews.QueryViewVersion{first: *reader.GetShardStats(first).UpVersion, second: *reader.GetShardStats(second).UpVersion},
	}
	type call struct {
		node    int64
		request *viewpb.GetSegmentCacheStatesRequest
	}
	calls := make(chan call, 4)
	balancer.SetMigrationCacheReader(func(ctx context.Context, node int64, req *viewpb.GetSegmentCacheStatesRequest) (*viewpb.GetSegmentCacheStatesResponse, error) {
		calls <- call{node, req}
		if node == 2 {
			<-ctx.Done()
			return nil, ctx.Err()
		}
		response := &viewpb.GetSegmentCacheStatesResponse{}
		for _, view := range req.GetViews() {
			response.Views = append(response.Views, &viewpb.GetSegmentCacheStatesResponse_View{
				ShardId: view.GetShardId(), Segments: []*segcorepb.SegmentCacheState{
					{SegmentId: view.GetSegmentIds()[0], ManifestPath: "manifest", InitializedColumnFields: []int64{100}},
					{SegmentId: 1002, ManifestPath: "unrequested"},
				},
			})
		}
		return response, nil
	})
	balancer.reconcileMu.Lock()
	balancer.deferMigrations(t.Context(), reader, plan, []qviews.ShardID{first, second})
	balancer.reconcileMu.Unlock()
	require.Empty(t, plan.Prepares)
	balancer.migrationWG.Wait()
	require.Len(t, calls, 2)
	close(calls)
	byNode := make(map[int64]*viewpb.GetSegmentCacheStatesRequest)
	for c := range calls {
		byNode[c.node] = c.request
	}
	require.Len(t, byNode[1].GetViews(), 2)
	require.Len(t, byNode[2].GetViews(), 1)
	require.Equal(t, []int64{1001}, byNode[1].GetViews()[0].GetSegmentIds())
	require.Equal(t, []int64{1002}, byNode[2].GetViews()[0].GetSegmentIds())
	firstHints := firstBuilder.Build().GetQueryNode()[0].GetPrewarmSegments()
	secondHints := secondBuilder.Build().GetQueryNode()[0].GetPrewarmSegments()
	require.Len(t, firstHints, 1)
	require.EqualValues(t, 1001, firstHints[0].GetSegmentId())
	require.Len(t, secondHints, 1)
	require.EqualValues(t, 2001, secondHints[0].GetSegmentId())
}
