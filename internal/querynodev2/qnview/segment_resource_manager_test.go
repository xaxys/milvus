package qnview

import (
	"context"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/nodescheduler"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

type resourceTestLoader struct{ PhysicalSegmentLoader }

func (*resourceTestLoader) AdoptReadState(TransformSegment, segments.ReadState) error {
	panic("unpatched")
}

func (*resourceTestLoader) Load(context.Context, *querypb.SegmentLoadInfo, CollectionRuntime) (TransformSegment, error) {
	panic("unpatched")
}

func (*resourceTestLoader) PrepareReadState(context.Context, TransformSegment, segments.ReadState, CollectionRuntime, SegmentLoadInfoSnapshot) (segments.ReadState, error) {
	panic("unpatched")
}

type resourceTestRead struct{ segments.Segment }

func (*resourceTestRead) RetainReadState() func() { panic("unpatched") }
func (*resourceTestRead) ReleaseReadState()       { panic("unpatched") }

type resourceTestMetadata struct{}

func (*resourceTestMetadata) GetQueryViewSegmentLoadInfo(context.Context, int64, int64) (SegmentLoadInfoSnapshot, error) {
	panic("unpatched")
}

type resourceTestFixture struct {
	dependencyMock *mockey.Mocker
	loadMock       *mockey.Mocker
	prepareMock    *mockey.Mocker
	releaseMock    *mockey.Mocker
	registerMock   *mockey.Mocker
	manager        *SegmentResourceManager
	ready          chan int32
	getMock        *mockey.Mocker
	gets           atomic.Int32
	manifest       atomic.Int64
	loads          atomic.Int32
	prepares       atomic.Int32
	releases       atomic.Int32
}

func setupResourceTest(t *testing.T, prepare func(CollectionRuntime) error) *resourceTestFixture {
	mockey.Mock((*resourceTestLoader).AdoptReadState).Return(nil).Build()
	f := &resourceTestFixture{ready: make(chan int32, 20)}
	f.manifest.Store(1)
	f.loadMock = mockey.Mock((*resourceTestLoader).Load).To(func(_ *resourceTestLoader, _ context.Context, info *querypb.SegmentLoadInfo, _ CollectionRuntime) (TransformSegment, error) {
		f.loads.Add(1)
		return &fakeTransformSegment{id: info.SegmentID, partitionID: info.PartitionID}, nil
	}).Build()
	f.prepareMock = mockey.Mock((*resourceTestLoader).PrepareReadState).To(func(_ *resourceTestLoader, _ context.Context, _ TransformSegment, _ segments.ReadState, c CollectionRuntime, _ SegmentLoadInfoSnapshot) (segments.ReadState, error) {
		f.prepares.Add(1)
		if prepare != nil {
			if err := prepare(c); err != nil {
				return nil, err
			}
		}
		return &resourceTestRead{}, nil
	}).Build()
	mockey.Mock((*resourceTestRead).RetainReadState).Return(func() {}).Build()
	mockey.Mock((*resourceTestRead).ReleaseReadState).Return().Build()
	f.releaseMock = mockey.Mock((*fakeTransformSegment).Release).To(func(*fakeTransformSegment, context.Context) error { f.releases.Add(1); return nil }).Build()
	f.getMock = mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
		f.gets.Add(1)
		return resourceSnapshot(collectionID, segmentID, f.manifest.Load()), nil
	}).Build()
	f.dependencyMock = mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
		version := view.IntoProto().Meta.SchemaVersion
		return &fakeCollectionRuntimeGuard{schemaVersion: int64(version), schema: &schemapb.CollectionSchema{Version: version}}, false, nil
	}).Build()
	f.registerMock = mockey.Mock((*fakeTransformLogBuffer).RegisterSegment).Return(instantTransformRegistration{}, nil).Build()
	scheduler := nodescheduler.New(2)
	t.Cleanup(scheduler.Close)
	f.manager = NewSegmentResourceManager(t.Context(), scheduler, &resourceTestLoader{}, nil, &resourceTestMetadata{}, &fakeTransformLogBuffer{}, &fakeQueryViewCollectionRuntimeManager{}, nil)
	return f
}

func (f *resourceTestFixture) request(version int64, schema int32, load uint64) AcquireSegments {
	meta := buildHandlerTestMeta(version)
	meta.SchemaVersion, meta.LoadInfoVersion = schema, load
	view := &viewpb.QueryViewOfQueryNode{NodeId: 1, Partitions: []*viewpb.QueryViewOfPartition{{PartitionId: 10, SegmentIds: []int64{1000}, SegmentManifestVersions: []int64{1}}}}
	req := AcquireSegments{Meta: meta, View: view, Key: qviews.NewQueryViewAtQueryNode(meta, view).QueryViewKey(), OnReady: func(map[int64][]int64, ...map[int64][]int64) { f.ready <- schema }}
	return req
}

func (f *resourceTestFixture) acquire(version int64, schema int32, load uint64) AcquireSegments {
	req := f.request(version, schema, load)
	f.manager.Acquire(req)
	return req
}

func (f *resourceTestFixture) beginDrop(req AcquireSegments) <-chan struct{} {
	done := make(chan struct{})
	f.manager.Release(ReleaseSegments{Key: req.Key, OnDropped: func() { close(done) }})
	return done
}

func (f *resourceTestFixture) drop(t *testing.T, req AcquireSegments) {
	done := f.beginDrop(req)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("release did not complete")
	}
}

func (f *resourceTestFixture) await(t *testing.T, schema int32) {
	select {
	case got := <-f.ready:
		require.Equal(t, schema, got)
	case <-time.After(5 * time.Second):
		t.Fatal("resource did not converge")
	}
}

func TestSegmentResourceOutOfOrderSchemasAndQueryLifetime(t *testing.T) {
	mockey.PatchConvey("older schema prepares after newer schema without reloading shared rows", t, func() {
		f := setupResourceTest(t, nil)
		var retiredCollections atomic.Int32
		mockey.Mock((*fakeCollectionRuntimeGuard).Release).To(func(*fakeCollectionRuntimeGuard) { retiredCollections.Add(1) }).Build()
		newer := f.acquire(2, 2, 99)
		f.await(t, 2)
		older := f.acquire(3, 1, 2)
		f.await(t, 1)
		require.EqualValues(t, 1, f.loads.Load())
		handles, err := f.manager.AcquireSealedSegmentHandles(t.Context(), older.Key, older.View, 0)
		require.NoError(t, err)
		require.EqualValues(t, 1000, handles[0].ID())
		require.EqualValues(t, 10, handles[0].PartitionID())
		require.NotNil(t, handles[0].Segment())
		f.drop(t, newer)
		dropped := f.beginDrop(older)
		requireDropPending(t, dropped)
		require.EqualValues(t, 1, retiredCollections.Load(), "the executing query retains its View's collection")
		require.Zero(t, f.releases.Load(), "executing query owns the concrete resource")
		handles[0].Release()
		handles[0].Release()
		awaitShutdown(t, dropped)
		require.Eventually(t, func() bool { return f.releases.Load() == 1 }, 5*time.Second, time.Millisecond)
		require.Eventually(t, func() bool { return retiredCollections.Load() == 2 }, 5*time.Second, time.Millisecond)
	})
}

func TestSegmentResourceBlockedRequirementDoesNotStarveOthers(t *testing.T) {
	mockey.PatchConvey("unavailable materialization does not block another binding", t, func() {
		var materialized atomic.Bool
		f := setupResourceTest(t, func(c CollectionRuntime) error {
			if c.SchemaVersion() == 2 && !materialized.Load() {
				return merr.WrapErrServiceNotReadyMsg("materialization pending")
			}
			return nil
		})
		pending := f.acquire(1, 2, 99)
		require.Eventually(t, func() bool { return f.prepares.Load() > 0 }, 5*time.Second, time.Millisecond)
		serving := f.acquire(2, 1, 2)
		f.await(t, 1)
		materialized.Store(true)
		f.await(t, 2) // no repeated coordinator push or metadata change
		f.drop(t, pending)
		f.drop(t, serving)
		require.EqualValues(t, 1, f.releases.Load())
	})
}

func TestSegmentResourceFetchesAfterDependencies(t *testing.T) {
	mockey.PatchConvey("metadata is fetched only after dependencies resolve", t, func() {
		f := setupResourceTest(t, nil)
		gate := make(chan struct{})
		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, ctx context.Context, _ *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			select {
			case <-gate:
				return &fakeCollectionRuntimeGuard{schema: &schemapb.CollectionSchema{Version: 1}}, false, nil
			case <-ctx.Done():
				return nil, false, ctx.Err()
			}
		}).Build()
		req := f.acquire(1, 1, 1)
		require.Never(t, func() bool { return f.gets.Load() != 0 }, 50*time.Millisecond, time.Millisecond)
		require.Zero(t, f.loads.Load())
		close(gate)
		f.await(t, 1)
		f.drop(t, req)
	})
}

func TestSegmentResourceReleaseSerializesReconstruction(t *testing.T) {
	mockey.PatchConvey("a late load cannot publish into its same-ID replacement", t, func() {
		f := setupResourceTest(t, nil)
		entered, resume := make(chan struct{}), make(chan struct{})
		var attempts atomic.Int32
		// Delay read preparation after the base exists. Release must cancel and
		// drain this owner before the replacement fetches metadata or loads.
		f.manager.loader = &blockedResourceTestLoader{base: f.manager.loader}
		mockey.Mock((*blockedResourceTestLoader).PrepareReadState).To(func(l *blockedResourceTestLoader, ctx context.Context, segment TransformSegment, reuse segments.ReadState, collection CollectionRuntime, snapshot SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			if attempts.Add(1) == 1 {
				close(entered)
				<-resume
			}
			return l.base.PrepareReadState(ctx, segment, reuse, collection, snapshot)
		}).Build()
		first := f.acquire(1, 1, 1)
		<-entered
		dropped := make(chan struct{})
		f.manager.Release(ReleaseSegments{Key: first.Key, OnDropped: func() { close(dropped) }})
		next := f.acquire(2, 2, 2)
		require.EqualValues(t, 1, f.loads.Load())
		close(resume)
		f.await(t, 2)
		select {
		case <-dropped:
		case <-time.After(5 * time.Second):
			t.Fatal("old release stalled")
		}
		require.EqualValues(t, 2, f.loads.Load())
		require.EqualValues(t, 1, f.releases.Load())
		f.drop(t, next)
		require.EqualValues(t, 2, f.releases.Load())
	})
}

type blockedResourceTestLoader struct {
	PhysicalSegmentLoader
	base PhysicalSegmentLoader
}

func (l *blockedResourceTestLoader) Load(ctx context.Context, info *querypb.SegmentLoadInfo, collection CollectionRuntime) (TransformSegment, error) {
	return l.base.Load(ctx, info, collection)
}

func (*blockedResourceTestLoader) PrepareReadState(context.Context, TransformSegment, segments.ReadState, CollectionRuntime, SegmentLoadInfoSnapshot) (segments.ReadState, error) {
	panic("unpatched")
}

func TestSegmentResourceSameSchemaDifferentScopeAndManifest(t *testing.T) {
	mockey.PatchConvey("new View prepares new manifest while retained Views keep their reads", t, func() {
		f := setupResourceTest(t, nil)
		a := f.acquire(1, 1, 99)
		f.await(t, 1)
		b := f.acquire(2, 1, 2)
		f.await(t, 1)
		require.EqualValues(t, 1, f.loads.Load())
		require.EqualValues(t, 1, f.gets.Load())
		f.manifest.Store(2)
		next := f.request(3, 1, 2)
		next.View.Partitions[0].SegmentManifestVersions = []int64{2}
		f.manager.Acquire(next)
		f.await(t, 1)
		f.manager.mu.Lock()
		require.EqualValues(t, 1, f.manager.views[a.Key].bindings[1000].prepared.manifest)
		require.EqualValues(t, 1, f.manager.views[b.Key].bindings[1000].prepared.manifest)
		require.EqualValues(t, 2, f.manager.views[next.Key].bindings[1000].prepared.manifest)
		f.manager.mu.Unlock()
		require.EqualValues(t, 2, f.gets.Load())
		require.EqualValues(t, 1, f.loads.Load(), "compatible rows share their physical base")
		f.drop(t, a)
		f.drop(t, b)
		f.drop(t, next)
	})
}

func resourceSnapshot(collectionID, segmentID, manifest int64) SegmentLoadInfoSnapshot {
	return SegmentLoadInfoSnapshot{CollectionID: collectionID, SegmentID: segmentID, LoadInfo: &querypb.SegmentLoadInfo{
		CollectionID: collectionID, SegmentID: segmentID, PartitionID: 10, NumOfRows: 10,
		ManifestPath: packed.MarshalManifestPath("test", manifest), StorageVersion: storage.StorageV3, TransformStartAfterTimetick: 50,
	}}
}

func TestSegmentResourceReleaseWhileDependenciesPending(t *testing.T) {
	mockey.PatchConvey("release cancels dependency work and finishes without creating native state", t, func() {
		f := setupResourceTest(t, nil)
		entered := make(chan struct{})
		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, ctx context.Context, _ *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			close(entered)
			<-ctx.Done()
			return nil, false, ctx.Err()
		}).Build()
		req := f.acquire(1, 1, 1)
		<-entered
		f.drop(t, req)
		require.Empty(t, f.ready)
		require.Zero(t, f.loads.Load())
	})
}

func TestSegmentResourceRetriesDependencies(t *testing.T) {
	mockey.PatchConvey("dependency retry wakes the complete binding without another snapshot", t, func() {
		f := setupResourceTest(t, nil)
		f.dependencyMock.UnPatch()
		var calls atomic.Int32
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, _ *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			if calls.Add(1) == 1 {
				return nil, true, merr.WrapErrServiceNotReadyMsg("schema pending")
			}
			return &fakeCollectionRuntimeGuard{schema: &schemapb.CollectionSchema{Version: 1}}, false, nil
		}).Build()
		req := f.acquire(1, 1, 1)
		f.await(t, 1)
		require.EqualValues(t, 2, calls.Load())
		f.drop(t, req)
	})
}

func TestSegmentResourceEmptyAssignmentPreparesDependencies(t *testing.T) {
	mockey.PatchConvey("an empty assignment still prepares schema and buffer", t, func() {
		f := setupResourceTest(t, nil)
		meta := buildHandlerTestMeta(1)
		view := &viewpb.QueryViewOfQueryNode{NodeId: 1}
		ready := make(chan map[int64][]int64, 1)
		req := AcquireSegments{Meta: meta, View: view, Key: qviews.NewQueryViewAtQueryNode(meta, view).QueryViewKey(), OnReady: func(ids map[int64][]int64, _ ...map[int64][]int64) { ready <- ids }}
		f.manager.Acquire(req)
		select {
		case ids := <-ready:
			require.Empty(t, ids)
		case <-time.After(time.Second):
			t.Fatal("empty view stalled")
		}
		f.manager.mu.Lock()
		require.NotNil(t, f.manager.views[req.Key].collection)
		require.NotNil(t, f.manager.views[req.Key].buffer)
		f.manager.mu.Unlock()
		f.drop(t, req)
		require.Zero(t, f.loads.Load())
	})
}

func TestSegmentResourceSharedPreparationSurvivesInitiatorRelease(t *testing.T) {
	mockey.PatchConvey("releasing the initiating view leaves a shared preparation alive", t, func() {
		entered, resume := make(chan struct{}), make(chan struct{})
		var calls atomic.Int32
		f := setupResourceTest(t, func(CollectionRuntime) error {
			if calls.Add(1) == 1 {
				close(entered)
				<-resume
			}
			return nil
		})
		var retiredCollections atomic.Int32
		mockey.Mock((*fakeCollectionRuntimeGuard).Release).To(func(*fakeCollectionRuntimeGuard) { retiredCollections.Add(1) }).Build()
		first := f.acquire(1, 1, 1)
		<-entered
		next := f.acquire(2, 1, 1)
		dropped := f.beginDrop(first)
		requireDropPending(t, dropped)
		require.Zero(t, retiredCollections.Load(), "native preparation still borrows the released View's schema")
		require.Zero(t, f.releases.Load())
		close(resume)
		f.await(t, 1)
		awaitShutdown(t, dropped)
		require.Eventually(t, func() bool { return retiredCollections.Load() == 1 }, 5*time.Second, time.Millisecond)
		require.EqualValues(t, 1, f.loads.Load())
		f.drop(t, next)
	})
}

func (l *blockedResourceTestLoader) AdoptReadState(s TransformSegment, r segments.ReadState) error {
	return l.base.AdoptReadState(s, r)
}

func TestPrunedResourceSlicesReleaseBackingReferences(t *testing.T) {
	first := &segmentBase{caughtUp: true}
	second := &segmentBase{caughtUp: true}
	retired := &preparedSegmentRead{base: first, read: &resourceTestRead{}}
	live := &preparedSegmentRead{base: second, read: &resourceTestRead{}}
	r := &segmentResource{
		reads:    []*preparedSegmentRead{retired, live},
		bases:    []*segmentBase{first, second},
		bindings: []*segmentBinding{{prepared: live}},
	}
	readBacking, baseBacking := r.reads[:], r.bases[:]
	require.Len(t, r.pruneReadsLocked(), 1)
	require.Equal(t, []*preparedSegmentRead{live}, r.reads)
	require.Nil(t, readBacking[1])
	require.Equal(t, []*segmentBase{first}, r.pruneBasesLocked())
	require.Equal(t, []*segmentBase{second}, r.bases)
	require.Nil(t, baseBacking[1])
}

func TestSegmentResourceManagerListsQueryViewCollections(t *testing.T) {
	mockey.PatchConvey("collections are listed while a QueryView holds them", t, func() {
		f := setupResourceTest(t, nil)
		require.Empty(t, f.manager.CollectionIDs())
		first := f.acquire(1, 1, 1)
		second := f.acquire(2, 1, 1)
		require.Equal(t, []int64{testCollectionID}, f.manager.CollectionIDs())
		f.await(t, 1)
		f.await(t, 1)
		f.drop(t, first)
		require.Equal(t, []int64{testCollectionID}, f.manager.CollectionIDs())
		f.drop(t, second)
		require.Empty(t, f.manager.CollectionIDs())
	})
}

func TestSegmentResourceSharesManifestWithinPreparation(t *testing.T) {
	mockey.PatchConvey("each preparation shares one opened revision", t, func() {
		dir := t.TempDir()
		config := &indexpb.StorageConfig{StorageType: "local", RootPath: dir}
		first, err := packed.CreateManifestForSegment(filepath.Join(dir, "segment"), []string{"100"}, "parquet",
			[]packed.Fragment{{FilePath: filepath.Join(dir, "segment", "data.parquet"), EndRow: 10}}, config)
		require.NoError(t, err)
		artifact := packed.ManifestIndexInfo{
			ColumnName: "100", IndexName: "vector", IndexType: "HNSW", FieldID: 100, IndexID: 5,
			BuildID: 30, IndexVersion: 1, Path: "30/1", IndexFileKeys: []string{"index.bin"},
			IndexStorePathVersion: indexpb.IndexStorePathVersion_INDEX_STORE_PATH_VERSION_SEGMENT_ROOTED,
		}
		first, err = packed.CommitManifestUpdates(first, config, &packed.ManifestUpdates{Indexes: []packed.ManifestIndexInfo{artifact}})
		require.NoError(t, err)
		artifact.BuildID, artifact.Path = 31, "31/1"
		second, err := packed.CommitManifestUpdates(first, config, &packed.ManifestUpdates{
			Indexes:   []packed.ManifestIndexInfo{artifact},
			DeltaLogs: []packed.DeltaLogEntry{{Path: "delta.parquet", NumEntries: 1}},
		})
		require.NoError(t, err)
		_, firstVersion, err := packed.UnmarshalManifestPath(first)
		require.NoError(t, err)
		_, secondVersion, err := packed.UnmarshalManifestPath(second)
		require.NoError(t, err)

		f := setupResourceTest(t, nil)
		defer f.manager.Close()
		f.dependencyMock.To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			version := view.IntoProto().Meta.SchemaVersion
			return &fakeCollectionRuntimeGuard{
				schemaVersion: int64(version), schema: &schemapb.CollectionSchema{Version: version},
				updatedIndexes: []*indexpb.IndexInfo{{IndexID: 5, FieldID: 100}},
			}, false, nil
		})
		var prepared []*querypb.SegmentLoadInfo
		var prepareManifests []*packed.LoadManifest
		f.prepareMock.To(func(_ *resourceTestLoader, ctx context.Context, _ TransformSegment, _ segments.ReadState, _ CollectionRuntime, snapshot SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			prepared = append(prepared, snapshot.LoadInfo)
			prepareManifests = append(prepareManifests, packed.LoadManifestFromContext(ctx, snapshot.LoadInfo.GetManifestPath()))
			return &resourceTestRead{}, nil
		})
		f.getMock.UnPatch()
		mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			snapshot := resourceSnapshot(collectionID, segmentID, f.manifest.Load())
			snapshot.LoadInfo.ManifestPath = first
			buildID := int64(30)
			if f.manifest.Load() == secondVersion {
				snapshot.LoadInfo.ManifestPath = second
				snapshot.LoadInfo.TransformStartAfterTimetick = 55
				buildID = 31
			}
			snapshot.ManifestIndexes = &querypb.QueryViewManifestIndexes{Summaries: []*datapb.SegmentIndexSummary{{
				IndexId: 5, FieldId: 100, BuildId: buildID, IndexVersion: 1, HasArtifact: true,
			}}}
			return snapshot, nil
		}).Build()

		var opened []*packed.LoadManifest
		var failedOnce bool
		failed := make(chan struct{})
		retryOpen := make(chan struct{})
		f.manager.openManifest = func(ctx context.Context, path string, _ *indexpb.StorageConfig) (*packed.LoadManifest, error) {
			if packed.SameManifestPath(path, second) {
				if !failedOnce {
					failedOnce = true
					close(failed)
					return nil, merr.ErrServiceUnavailable
				}
				select {
				case <-retryOpen:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			manifest, err := packed.OpenLoadManifest(ctx, path, config)
			opened = append(opened, manifest)
			return manifest, err
		}
		f.manifest.Store(firstVersion)
		one := f.request(1, 1, 1)
		one.View.Partitions[0].SegmentManifestVersions = []int64{firstVersion}
		f.manager.Acquire(one)
		f.await(t, 1)
		require.Len(t, opened, 1)
		require.Len(t, prepared, 1)
		require.EqualValues(t, 30, prepared[0].GetIndexInfos()[0].GetBuildID())
		require.Same(t, opened[0], prepareManifests[0])
		require.Nil(t, opened[0].Native())

		two := f.request(2, 2, 2)
		two.View.Partitions[0].SegmentManifestVersions = []int64{firstVersion}
		f.manager.Acquire(two)
		f.await(t, 2)
		require.Len(t, opened, 2)
		require.Len(t, prepared, 2)
		require.EqualValues(t, 30, prepared[1].GetIndexInfos()[0].GetBuildID())
		require.Same(t, opened[1], prepareManifests[1])
		require.Nil(t, opened[1].Native())

		f.manifest.Store(secondVersion)
		three := f.request(3, 3, 3)
		three.View.Partitions[0].SegmentManifestVersions = []int64{secondVersion}
		f.manager.Acquire(three)
		select {
		case <-failed:
		case <-time.After(5 * time.Second):
			t.Fatal("new revision was not prepared")
		}
		require.Empty(t, f.ready)
		f.manager.mu.Lock()
		previousRead := f.manager.views[one.Key].bindings[1000].prepared
		f.manager.mu.Unlock()
		require.NotNil(t, previousRead)
		require.Equal(t, firstVersion, previousRead.manifest)

		close(retryOpen)
		f.await(t, 3)
		require.Len(t, opened, 3)
		require.Len(t, prepared, 3)
		require.EqualValues(t, 31, prepared[2].GetIndexInfos()[0].GetBuildID())
		require.EqualValues(t, 55, prepared[2].GetTransformStartAfterTimetick())
		require.Same(t, opened[2], prepareManifests[2])
		require.Nil(t, opened[2].Native())
		require.Len(t, opened[2].DeltaPaths(), 1)

		f.drop(t, three)
		f.drop(t, two)
		f.drop(t, one)
	})
}

func TestSegmentResourceLoadsStorageV3WithoutIndexSummaries(t *testing.T) {
	mockey.PatchConvey("legacy index metadata and a shared StorageV3 manifest", t, func() {
		params := paramtable.Get()
		require.False(t, params.DataCoordCfg.SegmentIndexSummariesEnabled.GetAsBool())
		require.True(t, params.CommonCfg.UseLoonFFI.GetAsBool())
		dir := t.TempDir()
		base := filepath.Join(dir, "segment")
		config := &indexpb.StorageConfig{StorageType: "local", RootPath: dir}
		path, err := packed.CreateManifestForSegment(base, []string{"100"}, "parquet",
			[]packed.Fragment{{FilePath: filepath.Join(base, "data.parquet"), EndRow: 10}}, config)
		require.NoError(t, err)
		delta := filepath.Join(base, "delta.parquet")
		path, err = packed.CommitManifestUpdates(path, config, &packed.ManifestUpdates{
			DeltaLogs: []packed.DeltaLogEntry{{Path: delta, NumEntries: 1}},
		})
		require.NoError(t, err)
		_, version, err := packed.UnmarshalManifestPath(path)
		require.NoError(t, err)

		f := setupResourceTest(t, nil)
		defer f.manager.Close()
		f.manifest.Store(version)
		legacyIndex := &querypb.FieldIndexInfo{IndexID: 5, FieldID: 100, BuildID: 30, IndexFilePaths: []string{"index_v1/legacy"}}
		f.dependencyMock.To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			version := view.IntoProto().Meta.SchemaVersion
			return &fakeCollectionRuntimeGuard{
				schemaVersion: int64(version), schema: &schemapb.CollectionSchema{Version: version},
				updatedIndexes: []*indexpb.IndexInfo{{IndexID: 5, FieldID: 100}},
			}, false, nil
		})
		f.getMock.To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			snapshot := resourceSnapshot(collectionID, segmentID, version)
			snapshot.LoadInfo.ManifestPath = path
			snapshot.LoadInfo.IndexInfos = []*querypb.FieldIndexInfo{legacyIndex}
			return snapshot, nil
		})
		var opened, loadManifest, readManifest *packed.LoadManifest
		var openCount int
		var loadIndexes, readIndexes []*querypb.FieldIndexInfo
		f.manager.openManifest = func(ctx context.Context, path string, _ *indexpb.StorageConfig) (*packed.LoadManifest, error) {
			openCount++
			var err error
			opened, err = packed.OpenLoadManifest(ctx, path, config)
			return opened, err
		}
		f.loadMock.To(func(_ *resourceTestLoader, ctx context.Context, info *querypb.SegmentLoadInfo, _ CollectionRuntime) (TransformSegment, error) {
			loadManifest = packed.LoadManifestFromContext(ctx, info.GetManifestPath())
			loadIndexes = info.GetIndexInfos()
			return &fakeTransformSegment{id: info.SegmentID, partitionID: info.PartitionID}, nil
		})
		f.prepareMock.To(func(_ *resourceTestLoader, ctx context.Context, _ TransformSegment, _ segments.ReadState, _ CollectionRuntime, snapshot SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			readManifest = packed.LoadManifestFromContext(ctx, snapshot.LoadInfo.GetManifestPath())
			readIndexes = snapshot.LoadInfo.GetIndexInfos()
			return &resourceTestRead{}, nil
		})
		req := f.request(1, 1, 1)
		req.View.Partitions[0].SegmentManifestVersions = []int64{version}
		f.manager.Acquire(req)
		f.await(t, 1)
		require.Equal(t, 1, openCount)
		require.NotNil(t, opened)
		require.Same(t, opened, loadManifest)
		require.Same(t, opened, readManifest)
		require.Equal(t, []string{delta}, opened.DeltaPaths())
		require.Len(t, loadIndexes, 1)
		require.Equal(t, legacyIndex.GetIndexFilePaths(), loadIndexes[0].GetIndexFilePaths())
		require.Len(t, readIndexes, 1)
		require.Equal(t, legacyIndex.GetBuildID(), readIndexes[0].GetBuildID())
		require.Nil(t, opened.Native())
		f.drop(t, req)
	})
}

func TestSegmentResourceClosesManifestOnRejectedReservation(t *testing.T) {
	mockey.PatchConvey("rejected reservation closes the attempt's manifest", t, func() {
		dir := t.TempDir()
		config := &indexpb.StorageConfig{StorageType: "local", RootPath: dir}
		basePath := filepath.Join(dir, "segment")
		path, err := packed.CreateManifestForSegment(basePath, []string{"100"}, "parquet",
			[]packed.Fragment{{FilePath: filepath.Join(basePath, "data.parquet"), EndRow: 10}}, config)
		require.NoError(t, err)
		_, version, err := packed.UnmarshalManifestPath(path)
		require.NoError(t, err)

		var opened []*packed.LoadManifest
		manager := &SegmentResourceManager{
			estimator: &resourceTestEstimator{},
			openManifest: func(ctx context.Context, path string, _ *indexpb.StorageConfig) (*packed.LoadManifest, error) {
				manifest, err := packed.OpenLoadManifest(ctx, path, config)
				opened = append(opened, manifest)
				return manifest, err
			},
		}
		var admissionManifest *packed.LoadManifest
		mockey.Mock((*resourceTestEstimator).Reserve).To(func(_ *resourceTestEstimator, ctx context.Context, info *querypb.SegmentLoadInfo, _ CollectionRuntime) (ResourceReservation, error) {
			admissionManifest = packed.LoadManifestFromContext(ctx, info.GetManifestPath())
			return nil, merr.ErrServiceUnavailable
		}).Build()

		resource := &segmentResource{manager: manager, id: 1000, collectionID: testCollectionID}
		snapshot := resourceSnapshot(testCollectionID, resource.id, version)
		snapshot.LoadInfo.ManifestPath = path
		snapshot.ManifestIndexes = &querypb.QueryViewManifestIndexes{}
		collection := &fakeCollectionRuntimeGuard{schema: &schemapb.CollectionSchema{}}
		for attempt := 1; attempt <= 2; attempt++ {
			read, err := resource.prepare(t.Context(), &segmentBinding{}, collection, snapshot)
			require.ErrorIs(t, err, merr.ErrServiceUnavailable)
			require.Nil(t, read)
			require.Len(t, opened, attempt)
			require.Same(t, opened[attempt-1], admissionManifest)
			require.Nil(t, admissionManifest.Native())
		}
	})
}

func TestSegmentResourceRetriesWithCurrentManifestAfterArtifactRemoval(t *testing.T) {
	mockey.PatchConvey("an unprepared ordinary binding retries with the current revision", t, func() {
		root := t.TempDir()
		base := filepath.Join(root, "segment")
		cfg := &indexpb.StorageConfig{StorageType: "local", RootPath: root}
		manifest, err := packed.CreateManifestForSegment(base, []string{"100"}, "parquet",
			[]packed.Fragment{{FilePath: filepath.Join(base, "old.parquet"), EndRow: 10}}, cfg)
		require.NoError(t, err)
		artifact := packed.ManifestIndexInfo{
			FieldID: 100, ColumnName: "100", IndexID: 5, IndexName: "idx", IndexType: "HNSW",
			BuildID: 30, IndexVersion: 1, Path: "30/1", IndexFileKeys: []string{"index.bin"},
			IndexStorePathVersion: indexpb.IndexStorePathVersion_INDEX_STORE_PATH_VERSION_SEGMENT_ROOTED,
		}
		old, err := packed.CommitManifestUpdates(manifest, cfg, &packed.ManifestUpdates{Indexes: []packed.ManifestIndexInfo{artifact}})
		require.NoError(t, err)
		_, oldVersion, err := packed.UnmarshalManifestPath(old)
		require.NoError(t, err)
		file := filepath.Join(base, "_index/30/1/index.bin")
		require.NoError(t, os.MkdirAll(filepath.Dir(file), 0o755))
		require.NoError(t, os.WriteFile(file, []byte("artifact"), 0o600))

		f := setupResourceTest(t, nil)
		defer f.manager.Close()
		f.manager.openManifest = func(ctx context.Context, manifest string, _ *indexpb.StorageConfig) (*packed.LoadManifest, error) {
			return packed.OpenLoadManifest(ctx, manifest, cfg)
		}
		f.dependencyMock.To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			version := view.IntoProto().Meta.SchemaVersion
			return &fakeCollectionRuntimeGuard{
				schemaVersion: int64(version), schema: &schemapb.CollectionSchema{Version: version},
				updatedIndexes: []*indexpb.IndexInfo{{IndexID: 5, FieldID: 100}},
			}, false, nil
		})
		f.getMock.To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			snapshot := resourceSnapshot(collectionID, segmentID, oldVersion)
			snapshot.ManifestIndexes = &querypb.QueryViewManifestIndexes{}
			if f.gets.Add(1) == 1 {
				snapshot.LoadInfo.ManifestPath = old
				snapshot.ManifestIndexes.Summaries = []*datapb.SegmentIndexSummary{{
					IndexId: 5, FieldId: 100, BuildId: 30, IndexVersion: 1, HasArtifact: true,
				}}
			} else {
				snapshot.LoadInfo.ManifestPath = manifest
				snapshot.LoadInfo.TransformStartAfterTimetick = 55
			}
			return snapshot, nil
		})
		started := make(chan *querypb.SegmentLoadInfo, 1)
		resume := make(chan struct{})
		retried := make(chan *querypb.SegmentLoadInfo, 1)
		missing := make(chan error, 1)
		f.loadMock.To(func(_ *resourceTestLoader, ctx context.Context, info *querypb.SegmentLoadInfo, _ CollectionRuntime) (TransformSegment, error) {
			if f.loads.Add(1) == 1 {
				started <- info
				select {
				case <-resume:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			if info.GetManifestPath() == old {
				_, err := os.ReadFile(file)
				select {
				case missing <- err:
				default:
				}
				return nil, err
			}
			retried <- info
			return &fakeTransformSegment{id: info.GetSegmentID(), partitionID: info.GetPartitionID()}, nil
		})

		req := f.request(1, 1, 1)
		req.View.Partitions[0].SegmentManifestVersions = []int64{oldVersion}
		f.manager.Acquire(req)
		select {
		case info := <-started:
			require.Equal(t, old, info.GetManifestPath())
			require.Equal(t, []string{file}, info.GetIndexInfos()[0].GetIndexFilePaths())
		case <-time.After(5 * time.Second):
			t.Fatal("load did not receive the original manifest")
		}

		// The GC test exercises this removal through the real orphan scan.
		manifest, err = packed.CommitManifestUpdates(old, cfg, &packed.ManifestUpdates{
			DropColumns: []string{"100"},
			ColumnGroups: []packed.ColumnGroupEntry{{Columns: []string{"100"}, Format: "parquet", Files: []packed.ColumnGroupFileEntry{{
				Path: filepath.Join(base, "new.parquet"), StartIndex: 0, EndIndex: 10,
			}}}},
		})
		require.NoError(t, err)
		require.NoError(t, os.Remove(file))
		close(resume)
		f.await(t, 1)
		require.ErrorIs(t, <-missing, os.ErrNotExist)
		info := <-retried
		require.Equal(t, manifest, info.GetManifestPath())
		require.Empty(t, info.GetIndexInfos(), "the definition stays live, but the retracted build is absent")
		require.EqualValues(t, 55, info.GetTransformStartAfterTimetick())
		require.EqualValues(t, 2, f.gets.Load())
		f.drop(t, req)
	})
}

func TestSegmentResourceReleaseDuringFailedPreparationPreservesSiblingSnapshot(t *testing.T) {
	mockey.PatchConvey("a released binding's failed load leaves the accepted metadata available", t, func() {
		const manifestVersion = 7
		f := setupResourceTest(t, nil)
		defer f.manager.Close()
		started, resume := make(chan struct{}), make(chan struct{})
		defer func() {
			select {
			case <-resume:
			default:
				close(resume)
			}
		}()
		f.getMock.UnPatch()
		mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			if f.gets.Add(1) == 1 {
				return resourceSnapshot(collectionID, segmentID, manifestVersion), nil
			}
			return SegmentLoadInfoSnapshot{}, merr.WrapErrServiceNotReadyMsg("coordinator unavailable")
		}).Build()
		loaded := make(chan *querypb.SegmentLoadInfo, 1)
		f.loadMock.UnPatch()
		mockey.Mock((*resourceTestLoader).Load).To(func(_ *resourceTestLoader, ctx context.Context, info *querypb.SegmentLoadInfo, collection CollectionRuntime) (TransformSegment, error) {
			f.loads.Add(1)
			if collection.SchemaVersion() == 1 {
				close(started)
				select {
				case <-resume:
					return nil, os.ErrNotExist
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			loaded <- info
			return &fakeTransformSegment{id: info.GetSegmentID(), partitionID: info.GetPartitionID()}, nil
		}).Build()
		first := f.request(1, 1, 1)
		first.View.Partitions[0].SegmentManifestVersions[0] = manifestVersion
		f.manager.Acquire(first)
		awaitShutdown(t, started)
		sibling := f.request(2, 2, 2)
		sibling.View.Partitions[0].SegmentManifestVersions[0] = manifestVersion
		f.manager.Acquire(sibling)
		dropped := f.beginDrop(first)
		close(resume)
		awaitShutdown(t, dropped)
		f.await(t, 2)
		info := <-loaded
		require.Equal(t, packed.MarshalManifestPath("test", manifestVersion), info.GetManifestPath())
		require.EqualValues(t, 50, info.GetTransformStartAfterTimetick())
		require.EqualValues(t, 1, f.gets.Load())
		require.EqualValues(t, 2, f.loads.Load())
		f.drop(t, sibling)
	})
}

func TestSegmentResourceRefreshesSnapshotWhenLoadInfoVersionAdvances(t *testing.T) {
	mockey.PatchConvey("advancing LoadInfoVersion with missing required index refreshes StorageV3 snapshot once", t, func() {
		f := setupResourceTest(t, nil)
		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			loadVer := view.IntoProto().GetMeta().GetLoadInfoVersion()
			var indexes []*indexpb.IndexInfo
			if loadVer >= 2 {
				indexes = []*indexpb.IndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return &fakeCollectionRuntimeGuard{schemaVersion: 1, schema: &schemapb.CollectionSchema{Version: 1}, updatedIndexes: indexes}, false, nil
		}).Build()

		v1 := f.acquire(1, 1, 1)
		f.await(t, 1)
		require.EqualValues(t, 1, f.gets.Load())

		// Re-LoadCollection bumps LoadInfoVersion (1 -> 2) requiring IndexID 301 without changing manifest version.
		v2 := f.acquire(2, 1, 2)
		f.await(t, 1)
		require.EqualValues(t, 2, f.gets.Load())
		require.EqualValues(t, 1, f.loads.Load(), "physical base is still shared")

		f.drop(t, v1)
		f.drop(t, v2)
	})

	mockey.PatchConvey("in-flight GetQueryViewSegmentLoadInfo does not stamp concurrent future LoadInfoVersion", t, func() {
		f := setupResourceTest(t, nil)
		entered := make(chan struct{})
		releaseFirst := make(chan struct{})
		var getCall atomic.Int32
		var indexBuilt atomic.Bool

		f.getMock.UnPatch()
		f.getMock = mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			call := getCall.Add(1)
			f.gets.Add(1)
			snap := resourceSnapshot(collectionID, segmentID, f.manifest.Load())
			if call == 1 {
				close(entered)
				<-releaseFirst
			} else if indexBuilt.Load() {
				snap.LoadInfo.IndexInfos = []*querypb.FieldIndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return snap, nil
		}).Build()

		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			loadVer := view.IntoProto().GetMeta().GetLoadInfoVersion()
			var indexes []*indexpb.IndexInfo
			if loadVer >= 2 {
				indexes = []*indexpb.IndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return &fakeCollectionRuntimeGuard{schemaVersion: 1, schema: &schemapb.CollectionSchema{Version: 1}, updatedIndexes: indexes}, false, nil
		}).Build()

		var preparedWith301 atomic.Int32
		f.prepareMock.UnPatch()
		f.prepareMock = mockey.Mock((*resourceTestLoader).PrepareReadState).To(func(_ *resourceTestLoader, _ context.Context, _ TransformSegment, _ segments.ReadState, _ CollectionRuntime, snap SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			f.prepares.Add(1)
			for _, idx := range snap.LoadInfo.GetIndexInfos() {
				if idx.GetIndexID() == 301 {
					preparedWith301.Add(1)
				}
			}
			return &resourceTestRead{}, nil
		}).Build()

		v1 := f.acquire(1, 1, 1)
		<-entered

		// While v1's RPC is in flight, index 301 finishes and v2 (load=2) arrives.
		indexBuilt.Store(true)
		v2 := f.acquire(2, 1, 2)
		// Wait until v2's collection dependency is installed so v2 is in r.bindings with LoadInfoVersion=2.
		require.Eventually(t, func() bool {
			f.manager.mu.Lock()
			defer f.manager.mu.Unlock()
			vr := f.manager.views[v2.Key]
			return vr != nil && vr.collection != nil
		}, 5*time.Second, time.Millisecond)

		close(releaseFirst)
		f.await(t, 1)
		f.await(t, 1)
		require.EqualValues(t, 2, f.gets.Load(), "v2 must trigger its own snapshot refresh instead of inheriting v1's stale snapshot")
		require.EqualValues(t, 1, preparedWith301.Load())

		f.drop(t, v1)
		f.drop(t, v2)
	})

	mockey.PatchConvey("small or unindexed segment stamps snapshotLoadVersion without RPC storm and refreshes on LoadInfoVersion bump", t, func() {
		f := setupResourceTest(t, nil)
		var indexBuilt atomic.Bool

		f.getMock.UnPatch()
		f.getMock = mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			f.gets.Add(1)
			snap := resourceSnapshot(collectionID, segmentID, f.manifest.Load())
			if indexBuilt.Load() {
				snap.LoadInfo.IndexInfos = []*querypb.FieldIndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return snap, nil
		}).Build()

		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			loadVer := view.IntoProto().GetMeta().GetLoadInfoVersion()
			var indexes []*indexpb.IndexInfo
			if loadVer >= 2 {
				indexes = []*indexpb.IndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return &fakeCollectionRuntimeGuard{schemaVersion: 1, schema: &schemapb.CollectionSchema{Version: 1}, updatedIndexes: indexes}, false, nil
		}).Build()

		var preparedWith301 atomic.Int32
		f.prepareMock.UnPatch()
		f.prepareMock = mockey.Mock((*resourceTestLoader).PrepareReadState).To(func(_ *resourceTestLoader, _ context.Context, _ TransformSegment, _ segments.ReadState, _ CollectionRuntime, snap SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			f.prepares.Add(1)
			for _, idx := range snap.LoadInfo.GetIndexInfos() {
				if idx.GetIndexID() == 301 {
					preparedWith301.Add(1)
				}
			}
			return &resourceTestRead{}, nil
		}).Build()

		v1 := f.acquire(1, 1, 1)
		f.await(t, 1)

		// LoadInfoVersion advances to 2 while the segment has no built index 301 (e.g. small segment).
		// v2 refreshes once and stamps snapshotLoadVersion = 2.
		v2 := f.acquire(2, 1, 2)
		f.await(t, 1)
		require.Zero(t, preparedWith301.Load())
		require.EqualValues(t, 2, f.gets.Load())

		// Subsequent QueryView ticks at the same (manifest=1, load=2) MUST NOT re-fetch in a storm.
		v3 := f.acquire(3, 1, 2)
		f.await(t, 1)
		require.EqualValues(t, 2, f.gets.Load(), "v3 at unchanged LoadInfoVersion and manifest must not re-fetch")

		// Once index 301 exists and LoadInfoVersion advances (e.g. RefreshIndexes / LoadCollection),
		// the next view refreshes once and opens index 301.
		indexBuilt.Store(true)
		v4 := f.acquire(4, 1, 3)
		f.await(t, 1)
		require.EqualValues(t, 3, f.gets.Load())
		require.EqualValues(t, 1, preparedWith301.Load(), "v4 with bumped LoadInfoVersion must refresh snapshot and open index 301")

		f.drop(t, v1)
		f.drop(t, v2)
		f.drop(t, v3)
		f.drop(t, v4)
	})

	mockey.PatchConvey("transient RPC error during index refresh retries and opens newly built index", t, func() {
		f := setupResourceTest(t, nil)
		var callCount atomic.Int32

		f.getMock.UnPatch()
		f.getMock = mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			n := callCount.Add(1)
			f.gets.Add(1)
			if n == 2 {
				return SegmentLoadInfoSnapshot{}, merr.WrapErrServiceNotReadyMsg("transient rpc timeout")
			}
			snap := resourceSnapshot(collectionID, segmentID, f.manifest.Load())
			if n >= 3 {
				snap.LoadInfo.IndexInfos = []*querypb.FieldIndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return snap, nil
		}).Build()

		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			loadVer := view.IntoProto().GetMeta().GetLoadInfoVersion()
			var indexes []*indexpb.IndexInfo
			if loadVer >= 2 {
				indexes = []*indexpb.IndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return &fakeCollectionRuntimeGuard{schemaVersion: 1, schema: &schemapb.CollectionSchema{Version: 1}, updatedIndexes: indexes}, false, nil
		}).Build()

		var preparedWith301 atomic.Int32
		f.prepareMock.UnPatch()
		f.prepareMock = mockey.Mock((*resourceTestLoader).PrepareReadState).To(func(_ *resourceTestLoader, _ context.Context, _ TransformSegment, _ segments.ReadState, _ CollectionRuntime, snap SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			f.prepares.Add(1)
			for _, idx := range snap.LoadInfo.GetIndexInfos() {
				if idx.GetIndexID() == 301 {
					preparedWith301.Add(1)
				}
			}
			return &resourceTestRead{}, nil
		}).Build()

		v1 := f.acquire(1, 1, 1)
		f.await(t, 1)

		// v2's first index-refresh RPC fails transiently (n==2); retry (n==3) must NOT be skipped.
		v2 := f.acquire(2, 1, 2)
		f.await(t, 1)
		require.GreaterOrEqual(t, f.gets.Load(), int32(3))
		require.EqualValues(t, 1, preparedWith301.Load())

		f.drop(t, v1)
		f.drop(t, v2)
	})

	mockey.PatchConvey("zero-manifest binding checks its own prepared snapshot when sibling updates shared snapshot", t, func() {
		f := setupResourceTest(t, nil)
		reg := newFakeTransformRegistration()
		v1Prepared := make(chan struct{})
		var getCalls atomic.Int32

		f.registerMock.UnPatch()
		f.registerMock = mockey.Mock((*fakeTransformLogBuffer).RegisterSegment).To(func(*fakeTransformLogBuffer, context.Context, TransformSegment) (TransformRegistration, error) {
			return reg, nil
		}).Build()

		f.getMock.UnPatch()
		f.getMock = mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			n := getCalls.Add(1)
			f.gets.Add(1)
			snap := SegmentLoadInfoSnapshot{
				CollectionID: collectionID,
				SegmentID:    segmentID,
				LoadInfo: &querypb.SegmentLoadInfo{
					CollectionID:                collectionID,
					SegmentID:                   segmentID,
					PartitionID:                 10,
					NumOfRows:                   10,
					StorageVersion:              storage.StorageV2,
					TransformStartAfterTimetick: 50,
				},
			}
			if n >= 2 {
				snap.LoadInfo.IndexInfos = []*querypb.FieldIndexInfo{{FieldID: 100, IndexID: 301}}
			}
			return snap, nil
		}).Build()

		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, _ *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			return &fakeCollectionRuntimeGuard{
				schemaVersion:  1,
				schema:         &schemapb.CollectionSchema{Version: 1},
				updatedIndexes: []*indexpb.IndexInfo{{FieldID: 100, IndexID: 301}},
			}, false, nil
		}).Build()

		f.prepareMock.UnPatch()
		f.prepareMock = mockey.Mock((*resourceTestLoader).PrepareReadState).To(func(_ *resourceTestLoader, _ context.Context, _ TransformSegment, _ segments.ReadState, _ CollectionRuntime, _ SegmentLoadInfoSnapshot) (segments.ReadState, error) {
			if f.prepares.Add(1) == 1 {
				close(v1Prepared)
			}
			return &resourceTestRead{}, nil
		}).Build()

		acquireV2 := func(version int64, load uint64) AcquireSegments {
			meta := buildHandlerTestMeta(version)
			meta.SchemaVersion, meta.LoadInfoVersion = 1, load
			view := &viewpb.QueryViewOfQueryNode{
				NodeId:     1,
				Partitions: []*viewpb.QueryViewOfPartition{{PartitionId: 10, SegmentIds: []int64{1000}, SegmentManifestVersions: []int64{0}}},
			}
			req := AcquireSegments{
				Meta:    meta,
				View:    view,
				Key:     qviews.NewQueryViewAtQueryNode(meta, view).QueryViewKey(),
				OnReady: func(map[int64][]int64, ...map[int64][]int64) { f.ready <- int32(load) },
			}
			f.manager.Acquire(req)
			return req
		}

		v1 := acquireV2(1, 2)
		<-v1Prepared

		// Sibling zero-manifest binding fetches post-build snapshot (containing 301),
		// overwriting shared r.snapshot while v1's b.snapshot and result.snapshot lack 301.
		v2 := acquireV2(2, 3)
		require.Eventually(t, func() bool {
			return f.prepares.Load() == 2
		}, 5*time.Second, time.Millisecond)

		close(reg.waitCh)
		var readyLoads []int32
		for range 2 {
			select {
			case got := <-f.ready:
				readyLoads = append(readyLoads, got)
			case <-time.After(5 * time.Second):
				t.Fatal("zero-manifest bindings did not converge")
			}
		}
		require.ElementsMatch(t, []int32{2, 3}, readyLoads)
		require.EqualValues(t, 2, f.prepares.Load(), "v1 must not spin in PrepareReadState after sibling updates r.snapshot")

		f.drop(t, v1)
		f.drop(t, v2)
	})
}

func TestSegmentResourceManagerPushesLoadedIndexesPerView(t *testing.T) {
	mockey.PatchConvey("Acquire pushes per-view prepared index IDs including 0-index segments", t, func() {
		f := setupResourceTest(t, nil)
		f.getMock.UnPatch()
		mockey.Mock((*resourceTestMetadata).GetQueryViewSegmentLoadInfo).To(func(_ *resourceTestMetadata, _ context.Context, collectionID, segmentID int64) (SegmentLoadInfoSnapshot, error) {
			snap := resourceSnapshot(collectionID, segmentID, 1)
			snap.LoadInfo.IndexInfos = []*querypb.FieldIndexInfo{
				{FieldID: 101, IndexID: 10},
				{FieldID: 101, IndexID: 20},
			}
			return snap, nil
		}).Build()
		f.dependencyMock.UnPatch()
		mockey.Mock((*fakeQueryViewCollectionRuntimeManager).Acquire).To(func(_ *fakeQueryViewCollectionRuntimeManager, _ context.Context, view *qviews.QueryViewAtQueryNode) (CollectionRuntimeGuard, bool, error) {
			loadVer := view.IntoProto().Meta.GetLoadInfoVersion()
			var idxs []*indexpb.IndexInfo
			switch loadVer {
			case 1:
				idxs = []*indexpb.IndexInfo{{FieldID: 101, IndexID: 10}}
			case 2:
				idxs = []*indexpb.IndexInfo{{FieldID: 101, IndexID: 10}, {FieldID: 101, IndexID: 20}}
			case 3:
				idxs = nil
			}
			return &fakeCollectionRuntimeGuard{
				schemaVersion:  1,
				schema:         &schemapb.CollectionSchema{Version: 1},
				updatedIndexes: idxs,
			}, false, nil
		}).Build()

		acquireAndWait := func(version int64, load uint64) (AcquireSegments, map[int64][]int64) {
			req := f.request(version, 1, load)
			pushed := make(chan map[int64][]int64, 1)
			req.OnReady = func(_ map[int64][]int64, loaded ...map[int64][]int64) {
				if len(loaded) > 0 {
					pushed <- loaded[0]
				} else {
					pushed <- nil
				}
			}
			f.manager.Acquire(req)
			select {
			case got := <-pushed:
				return req, got
			case <-time.After(5 * time.Second):
				t.Fatal("OnReady did not fire")
				return req, nil
			}
		}

		v1, ids1 := acquireAndWait(1, 1)
		idsFor1, ok1 := ids1[1000]
		require.True(t, ok1)
		require.Equal(t, []int64{10}, idsFor1)

		v2, ids2 := acquireAndWait(2, 2)
		idsFor2, ok2 := ids2[1000]
		require.True(t, ok2)
		require.Equal(t, []int64{10, 20}, idsFor2)

		v3, ids3 := acquireAndWait(3, 3)
		idsFor3, ok3 := ids3[1000]
		require.True(t, ok3)
		require.Empty(t, idsFor3)

		f.drop(t, v1)
		f.drop(t, v2)
		f.drop(t, v3)
	})
}
