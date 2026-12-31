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

package importv3

import (
	"bytes"
	"container/heap"
	"context"
	"os"
	"path/filepath"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datanode/taskcost"
	"github.com/milvus-io/milvus/internal/pkindex"
	"github.com/milvus-io/milvus/internal/pkindex/codec"
	"github.com/milvus-io/milvus/internal/pkindex/sst"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	importv3pb "github.com/milvus-io/milvus/pkg/v3/proto/importv3pb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexcgopb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metautil"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

type reduceInput struct {
	desc      *importv3pb.SSTDescriptor
	localPath string
}

func resolveRangeBounds(boundaries [][]byte, rangeIndex int) (startKey, endKey []byte, active bool) {
	rangeCount := len(boundaries) + 1
	if rangeIndex < 0 || rangeIndex >= rangeCount {
		return nil, nil, false
	}
	if rangeIndex > 0 {
		startKey = boundaries[rangeIndex-1]
	}
	if rangeIndex < len(boundaries) {
		endKey = boundaries[rangeIndex]
	}
	return startKey, endKey, true
}

func executeReducePlan(
	ctx context.Context,
	cm storage.ChunkManager,
	req *datapb.ReduceTaskRequest,
	plan *importv3pb.ReduceTaskPlan,
	pluginContext *indexcgopb.StoragePluginContext,
	memoryBudget int64,
) (*datapb.ImportTaskV3Result, error) {
	ctx, span := otel.Tracer(typeutil.DataNodeRole).Start(ctx, "ImportV3-Reduce",
		trace.WithAttributes(
			attribute.Int64("job_id", req.GetJobId()),
			attribute.Int64("task_id", req.GetTaskId()),
			attribute.Int64("run_id", req.GetRunId()),
			attribute.Int64("segment_id", req.GetSegmentId()),
		))
	defer span.End()

	if plan == nil || plan.GetCollectionSchema() == nil {
		return nil, merr.WrapErrImportSysFailedMsg("ReduceTask plan or schema is nil")
	}
	pkField, err := typeutil.GetPrimaryFieldSchema(plan.GetCollectionSchema())
	if err != nil {
		return nil, err
	}
	pkType := pkField.GetDataType()
	if pkType != schemapb.DataType_Int64 && pkType != schemapb.DataType_VarChar {
		return nil, merr.WrapErrParameterInvalidMsg("unsupported primary key type for ReduceTask: %s", pkType)
	}

	totalRanges := int(plan.GetTotalRanges())
	rangeIndex := int(plan.GetRangeIndex())
	if totalRanges <= 0 {
		totalRanges = 1
		rangeIndex = 0
	}
	if rangeIndex < 0 || rangeIndex >= totalRanges {
		return nil, merr.WrapErrImportSysFailedMsg("invalid ReduceTask range %d/%d", rangeIndex, totalRanges)
	}

	descs := make([]*importv3pb.SSTDescriptor, 0, len(plan.GetInputs()))
	for _, in := range plan.GetInputs() {
		if in != nil && in.GetPath() != "" && in.GetRows() > 0 {
			descs = append(descs, in)
		}
	}
	if len(descs) == 0 {
		return &datapb.ImportTaskV3Result{Rows: 0}, nil
	}

	basis := taskcost.ImportReadBasis(req.GetReadBasisBytes(), memoryBudget)
	budget := taskcost.NewBudget(basis)
	activeStreams := min(len(descs), reduceMergeFanIn)
	readahead := min(int64(sstMaxReadaheadBytes), max(int64(sstMinReadaheadBytes), budget.ReadBatchBytes(activeStreams)))
	dupPolicy := plan.GetDuplicateKeyPolicy()

	// Fast path (W <= 64): open remote readers once via ChunkManager.ReadAt,
	// reuse the already-fetched 64 KiB footer for anchor splitting when R > 1,
	// and stream directly with zero local disk spill and zero extra S3 GETs.
	if len(descs) <= reduceMergeFanIn {
		readers := make([]*sst.Reader, 0, len(descs))
		defer func() { closeSSTReaders(readers) }()
		for _, desc := range descs {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			r, openErr := openRemoteSSTReader(ctx, cm, desc, readahead)
			if openErr != nil {
				return nil, openErr
			}
			readers = append(readers, r)
		}
		var rangeStart, rangeEnd []byte
		if totalRanges > 1 {
			var allAnchors []sst.Anchor
			for _, r := range readers {
				anchors, anchorErr := r.Anchors()
				if anchorErr != nil {
					return nil, translatePKIndexErr(anchorErr)
				}
				allAnchors = append(allAnchors, anchors...)
			}
			boundaries := sst.PlanRangeSplits(allAnchors, totalRanges)
			var active bool
			rangeStart, rangeEnd, active = resolveRangeBounds(boundaries, rangeIndex)
			if !active {
				return &datapb.ImportTaskV3Result{Rows: 0}, nil
			}
			filtered := make([]*sst.Reader, 0, len(readers))
			for i, r := range readers {
				if SSTOverlapsRange(descs[i], rangeStart, rangeEnd) {
					filtered = append(filtered, r)
				} else {
					_ = r.Close()
					readers[i] = nil
				}
			}
			if len(filtered) == 0 {
				return &datapb.ImportTaskV3Result{Rows: 0}, nil
			}
			return executeFinalReduceMerge(ctx, cm, req, plan, filtered, rangeStart, rangeEnd, pkType, dupPolicy, budget.WriteBufferBytes(1), pluginContext)
		}
		return executeFinalReduceMerge(ctx, cm, req, plan, readers, nil, nil, pkType, dupPolicy, budget.WriteBufferBytes(1), pluginContext)
	}

	// Bounded fan-in path (W > 64, e.g. high-partition collections): collect
	// anchors one table at a time (FD <= 1), prune to overlapping SSTs, then
	// run 64-way hierarchical local merges over only [rangeStart, rangeEnd).
	var rangeStart, rangeEnd []byte
	if totalRanges > 1 {
		var allAnchors []sst.Anchor
		for _, desc := range descs {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			r, openErr := openRemoteSSTReader(ctx, cm, desc, 0)
			if openErr != nil {
				return nil, openErr
			}
			anchors, anchorErr := r.Anchors()
			_ = r.Close()
			if anchorErr != nil {
				return nil, translatePKIndexErr(anchorErr)
			}
			allAnchors = append(allAnchors, anchors...)
		}
		boundaries := sst.PlanRangeSplits(allAnchors, totalRanges)
		var active bool
		rangeStart, rangeEnd, active = resolveRangeBounds(boundaries, rangeIndex)
		if !active {
			return &datapb.ImportTaskV3Result{Rows: 0}, nil
		}
	}

	current := make([]reduceInput, 0, len(descs))
	for _, d := range descs {
		if SSTOverlapsRange(d, rangeStart, rangeEnd) {
			current = append(current, reduceInput{desc: d})
		}
	}
	if len(current) == 0 {
		return &datapb.ImportTaskV3Result{Rows: 0}, nil
	}

	var localDir string
	if len(current) > reduceMergeFanIn {
		localDir = importV3ReduceLocalDir(req.GetJobId(), req.GetTaskId(), req.GetRunId())
		defer func() {
			_ = os.RemoveAll(localDir)
		}()
	}

	var interSeq uint64
	for len(current) > reduceMergeFanIn {
		next := make([]reduceInput, 0, (len(current)+reduceMergeFanIn-1)/reduceMergeFanIn)
		for start := 0; start < len(current); {
			end := min(start+reduceMergeFanIn, len(current))
			group := current[start:end]
			start = end
			if len(group) == 1 {
				next = append(next, group[0])
				continue
			}
			interSeq++
			outPath, rows, mergeErr := mergeIntermediateSSTGroup(
				ctx, cm, localDir, sst.ID(interSeq), group, rangeStart, rangeEnd, readahead, pkType, dupPolicy,
			)
			if mergeErr != nil {
				return nil, mergeErr
			}
			if rows > 0 {
				next = append(next, reduceInput{localPath: outPath})
			}
		}
		if len(next) == 0 {
			return &datapb.ImportTaskV3Result{Rows: 0}, nil
		}
		current = next
	}

	readers, cleanupPaths, err := openReduceGroupReaders(ctx, cm, current, readahead)
	if err != nil {
		return nil, err
	}
	defer func() {
		closeSSTReaders(readers)
		removeLocalFiles(cleanupPaths)
	}()
	return executeFinalReduceMerge(ctx, cm, req, plan, readers, rangeStart, rangeEnd, pkType, dupPolicy, budget.WriteBufferBytes(1), pluginContext)
}

func executeFinalReduceMerge(
	ctx context.Context,
	cm storage.ChunkManager,
	req *datapb.ReduceTaskRequest,
	plan *importv3pb.ReduceTaskPlan,
	readers []*sst.Reader,
	rangeStart, rangeEnd []byte,
	pkType schemapb.DataType,
	dupPolicy importv3pb.DuplicateKeyPolicy,
	writeBytes int64,
	pluginContext *indexcgopb.StoragePluginContext,
) (*datapb.ImportTaskV3Result, error) {
	if !plan.GetEmitL0() {
		var rows int64
		if err := mergeSSTReaders(ctx, readers, rangeStart, rangeEnd, pkType, dupPolicy, func(_ []byte) error {
			rows++
			return nil
		}); err != nil {
			return nil, err
		}
		return &datapb.ImportTaskV3Result{Rows: rows}, nil
	}

	if req.GetSegmentId() <= 0 || req.GetLogRange() == nil || req.GetLogRange().GetBegin() >= req.GetLogRange().GetEnd() {
		return nil, merr.WrapErrImportSysFailedMsg(
			"ReduceTask with emit_l0 requires positive segment_id and non-empty log_range: segment=%d",
			req.GetSegmentId(),
		)
	}
	emitter := newL0DeltaEmitter(ctx, cm, req, plan, pkType, writeBytes, pluginContext)
	if err := mergeSSTReaders(ctx, readers, rangeStart, rangeEnd, pkType, dupPolicy, emitter.Add); err != nil {
		emitter.Abort()
		return nil, err
	}
	res, err := emitter.Finish()
	if err != nil {
		emitter.Abort()
		return nil, err
	}
	return res, nil
}

func mergeIntermediateSSTGroup(
	ctx context.Context,
	cm storage.ChunkManager,
	localDir string,
	tableID sst.ID,
	group []reduceInput,
	rangeStart, rangeEnd []byte,
	readahead int64,
	pkType schemapb.DataType,
	dupPolicy importv3pb.DuplicateKeyPolicy,
) (string, int64, error) {
	readers, cleanupPaths, err := openReduceGroupReaders(ctx, cm, group, readahead)
	if err != nil {
		return "", 0, err
	}
	defer func() {
		closeSSTReaders(readers)
		removeLocalFiles(cleanupPaths)
	}()

	interDir := filepath.Join(localDir, "inter")
	if err := os.MkdirAll(interDir, 0o755); err != nil {
		return "", 0, translatePKIndexErr(pkindex.MarkIO(err, "create intermediate reduce dir %s", interDir))
	}
	var (
		writer *sst.Writer
		rows   int64
	)
	err = mergeSSTReaders(ctx, readers, rangeStart, rangeEnd, pkType, dupPolicy, func(key []byte) error {
		if writer == nil {
			sw, openErr := sst.NewWriter(
				interDir,
				tableID,
				sst.WithNoFilter(),
				sst.WithBlockSize(tempSSTBlockSize),
			)
			if openErr != nil {
				return translatePKIndexErr(openErr)
			}
			writer = sw
		}
		if addErr := writer.Add(key, nil); addErr != nil {
			return translatePKIndexErr(addErr)
		}
		rows++
		return nil
	})
	if err != nil {
		if writer != nil {
			writer.Abort()
		}
		return "", 0, err
	}
	if writer == nil {
		return "", 0, nil
	}
	if _, err := writer.Close(); err != nil {
		return "", 0, translatePKIndexErr(err)
	}
	return filepath.Join(interDir, sst.FileName(tableID)), rows, nil
}

func openReduceGroupReaders(
	ctx context.Context,
	cm storage.ChunkManager,
	group []reduceInput,
	readahead int64,
) ([]*sst.Reader, []string, error) {
	readers := make([]*sst.Reader, 0, len(group))
	cleanupPaths := make([]string, 0, len(group))
	for _, in := range group {
		if err := ctx.Err(); err != nil {
			closeSSTReaders(readers)
			removeLocalFiles(cleanupPaths)
			return nil, nil, err
		}
		var (
			reader *sst.Reader
			err    error
		)
		if in.localPath != "" {
			cleanupPaths = append(cleanupPaths, in.localPath)
			reader, err = sst.OpenReader(in.localPath, nil)
			if err != nil {
				err = translatePKIndexErr(err)
			}
		} else {
			reader, err = openRemoteSSTReader(ctx, cm, in.desc, readahead)
		}
		if err != nil {
			closeSSTReaders(readers)
			removeLocalFiles(cleanupPaths)
			return nil, nil, err
		}
		readers = append(readers, reader)
	}
	return readers, cleanupPaths, nil
}

func closeSSTReaders(readers []*sst.Reader) {
	for _, r := range readers {
		if r != nil {
			_ = r.Close()
		}
	}
}

func removeLocalFiles(paths []string) {
	for _, p := range paths {
		if p != "" {
			_ = os.Remove(p)
		}
	}
}

type sstCursor struct {
	iter  *sst.Iter
	key   []byte
	valid bool
}

type sstCursorHeap []*sstCursor

func (h sstCursorHeap) Len() int { return len(h) }
func (h sstCursorHeap) Less(i, j int) bool {
	return sst.Comparer.Compare(h[i].key, h[j].key) < 0
}
func (h sstCursorHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *sstCursorHeap) Push(x any)   { *h = append(*h, x.(*sstCursor)) }
func (h *sstCursorHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	old[n-1] = nil
	*h = old[:n-1]
	return item
}

func advanceSSTCursor(c *sstCursor, rangeEnd []byte) error {
	if !c.iter.Next() {
		c.valid = false
		return translatePKIndexErr(c.iter.Error())
	}
	k := c.iter.Key()
	if len(rangeEnd) > 0 && sst.Comparer.Compare(k, rangeEnd) >= 0 {
		c.valid = false
		return nil
	}
	c.key = k
	c.valid = true
	return nil
}

func mergeSSTReaders(
	ctx context.Context,
	readers []*sst.Reader,
	rangeStart, rangeEnd []byte,
	pkType schemapb.DataType,
	dupPolicy importv3pb.DuplicateKeyPolicy,
	emit func(key []byte) error,
) error {
	iters := make([]*sst.Iter, 0, len(readers))
	defer func() {
		for _, it := range iters {
			_ = it.Close()
		}
	}()

	h := make(sstCursorHeap, 0, len(readers))
	for _, r := range readers {
		it, err := r.NewIter()
		if err != nil {
			return translatePKIndexErr(err)
		}
		iters = append(iters, it)
		var ok bool
		if len(rangeStart) > 0 {
			ok = it.SeekGE(rangeStart)
		} else {
			ok = it.First()
		}
		if err := it.Error(); err != nil {
			return translatePKIndexErr(err)
		}
		if !ok {
			continue
		}
		k := it.Key()
		if len(rangeEnd) > 0 && sst.Comparer.Compare(k, rangeEnd) >= 0 {
			continue
		}
		h = append(h, &sstCursor{
			iter:  it,
			key:   k,
			valid: true,
		})
	}
	heap.Init(&h)

	var winKey []byte
	for h.Len() > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		top := heap.Pop(&h).(*sstCursor)
		winKey = append(winKey[:0], top.key...)
		if err := advanceSSTCursor(top, rangeEnd); err != nil {
			return err
		}
		if top.valid {
			heap.Push(&h, top)
		}
		for h.Len() > 0 && bytes.Equal(h[0].key, winKey) {
			if dupPolicy == importv3pb.DuplicateKeyPolicy_DUPLICATE_KEY_REJECT {
				return merr.WrapErrImportFailedMsg("duplicate primary key in import: %s", formatDecodedPK(pkType, winKey))
			}
			dup := heap.Pop(&h).(*sstCursor)
			if err := advanceSSTCursor(dup, rangeEnd); err != nil {
				return err
			}
			if dup.valid {
				heap.Push(&h, dup)
			}
		}
		if err := emit(winKey); err != nil {
			return err
		}
	}
	return nil
}

// l0DeltaEmitter batches reduced primary keys into storage.BuildDeleteRecord
// records, writes one StorageV3 deltalog via storage.NewDeltalogWriter, and
// commits the segment manifest on Finish.
type l0DeltaEmitter struct {
	ctx           context.Context
	cm            storage.ChunkManager
	req           *datapb.ReduceTaskRequest
	plan          *importv3pb.ReduceTaskPlan
	pkType        schemapb.DataType
	writeBytes    int64
	pluginContext *indexcgopb.StoragePluginContext

	pks    []storage.PrimaryKey
	zeroTS []storage.Timestamp

	basePath     string
	deltaPath    string
	manifestPath string
	writer       storage.RecordWriter
	rows         int64
}

func newL0DeltaEmitter(
	ctx context.Context,
	cm storage.ChunkManager,
	req *datapb.ReduceTaskRequest,
	plan *importv3pb.ReduceTaskPlan,
	pkType schemapb.DataType,
	writeBytes int64,
	pluginContext *indexcgopb.StoragePluginContext,
) *l0DeltaEmitter {
	return &l0DeltaEmitter{
		ctx:           ctx,
		cm:            cm,
		req:           req,
		plan:          plan,
		pkType:        pkType,
		writeBytes:    writeBytes,
		pluginContext: pluginContext,
		basePath: storage.SegmentManifestBasePath(
			req.GetStorageConfig().GetRootPath(),
			plan.GetCollectionId(),
			plan.GetPartitionId(),
			req.GetSegmentId(),
		),
	}
}

func (e *l0DeltaEmitter) Add(key []byte) error {
	switch e.pkType {
	case schemapb.DataType_Int64:
		v, err := codec.DecodeInt64PK(key)
		if err != nil {
			return translatePKIndexErr(err)
		}
		e.pks = append(e.pks, storage.NewInt64PrimaryKey(v))
	case schemapb.DataType_VarChar:
		e.pks = append(e.pks, storage.NewVarCharPrimaryKey(codec.DecodeVarcharPK(key)))
	}
	if len(e.pks) >= reduceDeltaRows {
		return e.flush()
	}
	return nil
}

func (e *l0DeltaEmitter) flush() error {
	n := len(e.pks)
	if n == 0 {
		return nil
	}
	if len(e.zeroTS) < n {
		e.zeroTS = make([]storage.Timestamp, n)
	}
	if e.writer == nil {
		logID := e.req.GetLogRange().GetBegin()
		deltaPath := metautil.BuildDeltaLogPathV3(e.basePath, logID)
		writer, err := storage.NewDeltalogWriter(
			e.ctx,
			e.plan.GetCollectionId(),
			e.plan.GetPartitionId(),
			e.req.GetSegmentId(),
			logID,
			e.pkType,
			deltaPath,
			storage.WithVersion(storage.StorageV3),
			storage.WithStorageConfig(e.req.GetStorageConfig()),
			storage.WithBufferSize(e.writeBytes),
			storage.WithPluginContext(e.pluginContext),
		)
		if err != nil {
			return err
		}
		e.writer = writer
		e.deltaPath = deltaPath
	}
	record, _, _, err := storage.BuildDeleteRecord(e.pks, e.zeroTS[:n])
	if err != nil {
		return err
	}
	err = e.writer.Write(record)
	record.Release()
	e.pks = e.pks[:0]
	if err != nil {
		return err
	}
	e.rows += int64(n)
	return nil
}

func (e *l0DeltaEmitter) Finish() (*datapb.ImportTaskV3Result, error) {
	if err := e.flush(); err != nil {
		return nil, err
	}
	if e.rows == 0 || e.writer == nil {
		return &datapb.ImportTaskV3Result{Rows: 0}, nil
	}
	writer := e.writer
	e.writer = nil
	if err := writer.Close(); err != nil {
		return nil, err
	}
	uncompressed := int64(writer.GetWrittenUncompressed())
	manifestPath, err := packed.AddDeltaLogsToManifest(
		packed.MarshalManifestPath(e.basePath, packed.ManifestEarliest),
		e.req.GetStorageConfig(),
		[]packed.DeltaLogEntry{{Path: e.deltaPath, NumEntries: e.rows}},
	)
	if err != nil {
		return nil, err
	}
	e.manifestPath = manifestPath
	return &datapb.ImportTaskV3Result{
		Rows:         e.rows,
		ManifestPath: manifestPath,
		Statistics: &datapb.Statistics{
			DeltaBinlogSize:  uncompressed,
			DeltaBinlogCount: 1,
			DeleteNumRows:    e.rows,
		},
	}, nil
}

func (e *l0DeltaEmitter) Abort() {
	if e.writer != nil {
		_ = e.writer.Close()
		e.writer = nil
	}
	if e.cm == nil || e.deltaPath == "" || e.manifestPath != "" {
		return
	}
	deltaPath := e.deltaPath
	e.deltaPath = ""
	cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(e.ctx), 30*time.Second)
	defer cancel()
	if err := e.cm.Remove(cleanupCtx, deltaPath); err != nil {
		mlog.Warn(cleanupCtx, "failed to remove aborted L0 deltalog",
			mlog.Int64("segmentID", e.req.GetSegmentId()), mlog.Err(err))
	}
}
