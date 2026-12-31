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
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"syscall"
	"time"

	"github.com/apache/arrow/go/v17/arrow/array"
	"github.com/cockroachdb/errors"
	"github.com/cockroachdb/pebble/objstorage"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/pkindex"
	"github.com/milvus-io/milvus/internal/pkindex/codec"
	"github.com/milvus-io/milvus/internal/pkindex/sst"
	"github.com/milvus-io/milvus/internal/storage"
	importv3pb "github.com/milvus-io/milvus/pkg/v3/proto/importv3pb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metautil"
)

const (
	tempSSTBlockSize     = 32 * 1024
	sstSignFlipBit       = uint64(1) << 63
	reduceMergeFanIn     = 64
	reduceDeltaRows      = 64 * 1024
	sstTailCacheBytes    = 64 * 1024
	sstMinReadaheadBytes = 256 * 1024
	sstMaxReadaheadBytes = 4 * 1024 * 1024
	sstReadAtMaxRetries  = 3
	sstReadAtBaseBackoff = 100 * time.Millisecond
)

// translatePKIndexErr maps internal/pkindex and local filesystem errors into
// Milvus error categories so the import V3 scheduler retries transient IO/disk
// failures instead of treating unmarked errors as terminal job failures.
func translatePKIndexErr(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	if errors.Is(err, syscall.ENOSPC) {
		return merr.Wrapf(merr.ErrServiceResourceInsufficient, "local disk full during import PK SST operation: %v", err)
	}
	if merr.IsMilvusError(err) {
		return err
	}
	if errors.Is(err, pkindex.ErrCorrupted) {
		return merr.WrapErrDataIntegrity(err, "corrupted import PK SST")
	}
	if errors.Is(err, pkindex.ErrUnavailable) || errors.Is(err, pkindex.ErrIO) {
		return merr.WrapErrServiceUnavailableErr(err, "transient import PK SST IO failure")
	}
	return merr.WrapErrServiceInternalErr(err, "unexpected import PK SST error")
}

func isRetryableSSTReadErr(err error) bool {
	if err == nil || merr.IsCanceledOrTimeout(err) || merr.IsNonRetryableErr(err) {
		return false
	}
	return errors.Is(err, merr.ErrServiceUnavailable) ||
		errors.Is(err, merr.ErrIoTooManyRequests) ||
		errors.Is(err, merr.ErrIoUnexpectEOF)
}

// buildImportPKSSTPath returns the object-store key for one ImportTaskV3 PK SST
// under the job's temporary prefix so terminal job GC reclaims it automatically.
func buildImportPKSSTPath(rootPath string, jobID, taskID, runID int64) string {
	return path.Join(
		rootPath,
		metautil.BuildImportV3JobPath(jobID),
		"pk_sst",
		strconv.FormatInt(taskID, 10),
		fmt.Sprintf("%d.sst", runID),
	)
}

func importV3PKSSTLocalDir(jobID, taskID, runID int64) string {
	return filepath.Join(
		storage.OutputSpillRoot(),
		"pk_sst",
		strconv.FormatInt(jobID, 10),
		strconv.FormatInt(taskID, 10),
		strconv.FormatInt(runID, 10),
	)
}

func importV3ReduceLocalDir(jobID, taskID, runID int64) string {
	return filepath.Join(
		storage.OutputSpillRoot(),
		"reduce",
		strconv.FormatInt(jobID, 10),
		strconv.FormatInt(taskID, 10),
		strconv.FormatInt(runID, 10),
	)
}

// uploadTempSST streams localPath to key without loading large files into RAM
// when backed by RemoteChunkManager.
func uploadTempSST(ctx context.Context, cm storage.ChunkManager, key, localPath string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if remote, ok := cm.(*storage.RemoteChunkManager); ok {
		f, err := os.Open(localPath)
		if err != nil {
			return translatePKIndexErr(pkindex.MarkIO(err, "open temp sst %s", localPath))
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			return translatePKIndexErr(pkindex.MarkIO(err, "stat temp sst %s", localPath))
		}
		if err := remote.UnderlyingObjectStorage().PutObject(ctx, remote.BucketName(), key, f, st.Size()); err != nil {
			if merr.IsMilvusError(err) {
				return err
			}
			return storage.ToMilvusIoError(key, err)
		}
		return nil
	}
	data, err := os.ReadFile(localPath)
	if err != nil {
		return translatePKIndexErr(pkindex.MarkIO(err, "read temp sst %s", localPath))
	}
	if err := cm.Write(ctx, key, data); err != nil {
		if merr.IsMilvusError(err) {
			return err
		}
		return storage.ToMilvusIoError(key, err)
	}
	return nil
}

// chunkManagerReadable adapts storage.ChunkManager's byte-range ReadAt to
// Pebble's objstorage.Readable with a 64 KiB tail cache (covering footer,
// metaindex, and UserProperties anchors in a single range GET) and bounded
// sequential readahead per ReadHandle.
type chunkManagerReadable struct {
	ctx       context.Context
	cm        storage.ChunkManager
	path      string
	size      int64
	readahead int64
	tailOff   int64
	tailBuf   []byte
}

func openRemoteSSTReader(
	ctx context.Context,
	cm storage.ChunkManager,
	desc *importv3pb.SSTDescriptor,
	readaheadBytes int64,
) (*sst.Reader, error) {
	if cm == nil {
		return nil, merr.WrapErrImportSysFailedMsg("chunk manager is unavailable for reading PK SST")
	}
	size := desc.GetCompressedBytes()
	if size <= 0 {
		var err error
		size, err = cm.Size(ctx, desc.GetPath())
		if err != nil {
			if merr.IsMilvusError(err) {
				return nil, err
			}
			return nil, storage.ToMilvusIoError(desc.GetPath(), err)
		}
	}
	r := &chunkManagerReadable{
		ctx:       ctx,
		cm:        cm,
		path:      desc.GetPath(),
		size:      size,
		readahead: max(int64(0), readaheadBytes),
	}
	if size > 0 {
		tailLen := min(size, int64(sstTailCacheBytes))
		tailOff := size - tailLen
		tail, err := r.readAtWithRetry(ctx, tailOff, tailLen)
		if err != nil {
			return nil, err
		}
		r.tailOff = tailOff
		r.tailBuf = tail
	}
	reader, err := sst.OpenReaderFromReadable(desc.GetPath(), r, nil, sst.ExpectSize(size))
	if err != nil {
		return nil, translatePKIndexErr(err)
	}
	return reader, nil
}

func (r *chunkManagerReadable) readAtWithRetry(ctx context.Context, off, length int64) ([]byte, error) {
	if off < 0 || length < 0 || off+length > r.size {
		return nil, io.ErrUnexpectedEOF
	}
	if length == 0 {
		return nil, nil
	}
	readCtx := ctx
	if readCtx == nil {
		readCtx = r.ctx
	}
	var lastErr error
	for attempt := range sstReadAtMaxRetries {
		if err := readCtx.Err(); err != nil {
			return nil, err
		}
		data, err := r.cm.ReadAt(readCtx, r.path, off, length)
		if err == nil {
			if int64(len(data)) != length {
				err = io.ErrUnexpectedEOF
			} else {
				return data, nil
			}
		}
		if !merr.IsMilvusError(err) {
			err = storage.ToMilvusIoError(r.path, err)
		}
		lastErr = err
		if !isRetryableSSTReadErr(err) || attempt == sstReadAtMaxRetries-1 {
			return nil, err
		}
		timer := time.NewTimer(sstReadAtBaseBackoff << attempt)
		select {
		case <-readCtx.Done():
			timer.Stop()
			return nil, readCtx.Err()
		case <-timer.C:
		}
	}
	return nil, lastErr
}

func (r *chunkManagerReadable) readFromTail(p []byte, off int64) bool {
	if len(r.tailBuf) == 0 || off < r.tailOff || off+int64(len(p)) > r.size {
		return false
	}
	start := off - r.tailOff
	copy(p, r.tailBuf[start:start+int64(len(p))])
	return true
}

func (r *chunkManagerReadable) ReadAt(ctx context.Context, p []byte, off int64) error {
	if len(p) == 0 {
		return nil
	}
	if off < 0 || off+int64(len(p)) > r.size {
		return io.ErrUnexpectedEOF
	}
	if r.readFromTail(p, off) {
		return nil
	}
	data, err := r.readAtWithRetry(ctx, off, int64(len(p)))
	if err != nil {
		return err
	}
	copy(p, data)
	return nil
}

func (r *chunkManagerReadable) Close() error {
	r.tailBuf = nil
	return nil
}

func (r *chunkManagerReadable) Size() int64 { return r.size }

func (r *chunkManagerReadable) NewReadHandle(_ context.Context) objstorage.ReadHandle {
	if r.readahead <= 0 {
		h := objstorage.MakeNoopReadHandle(r)
		return &h
	}
	return &bufferedReadHandle{r: r, readahead: r.readahead}
}

type bufferedReadHandle struct {
	r         *chunkManagerReadable
	readahead int64
	bufOff    int64
	buf       []byte
}

func (h *bufferedReadHandle) ReadAt(ctx context.Context, p []byte, off int64) error {
	if len(p) == 0 {
		return nil
	}
	if off < 0 || off+int64(len(p)) > h.r.size {
		return io.ErrUnexpectedEOF
	}
	if h.r.readFromTail(p, off) {
		return nil
	}
	n := int64(len(p))
	if len(h.buf) > 0 && off >= h.bufOff && off+n <= h.bufOff+int64(len(h.buf)) {
		start := off - h.bufOff
		copy(p, h.buf[start:start+n])
		return nil
	}
	if n >= h.readahead {
		data, err := h.r.readAtWithRetry(ctx, off, n)
		if err != nil {
			return err
		}
		copy(p, data)
		return nil
	}
	fetchLen := min(h.readahead, h.r.size-off)
	data, err := h.r.readAtWithRetry(ctx, off, fetchLen)
	if err != nil {
		return err
	}
	h.bufOff = off
	h.buf = data
	copy(p, data[:n])
	return nil
}

func (h *bufferedReadHandle) Close() error {
	h.buf = nil
	return nil
}

func (h *bufferedReadHandle) SetupForCompaction() {}

func (h *bufferedReadHandle) RecordCacheHit(context.Context, int64, int64) {}

// SSTOverlapsRange reports whether desc can contain any key in [rangeStart, rangeEnd).
// Empty rangeStart means -inf; empty rangeEnd means +inf.
func SSTOverlapsRange(desc *importv3pb.SSTDescriptor, rangeStart, rangeEnd []byte) bool {
	if desc == nil || desc.GetPath() == "" || desc.GetRows() <= 0 {
		return false
	}
	if len(rangeStart) > 0 && len(desc.GetMaxKey()) > 0 && sst.Comparer.Compare(desc.GetMaxKey(), rangeStart) < 0 {
		return false
	}
	if len(rangeEnd) > 0 && len(desc.GetMinKey()) > 0 && sst.Comparer.Compare(desc.GetMinKey(), rangeEnd) >= 0 {
		return false
	}
	return true
}

func formatDecodedPK(pkType schemapb.DataType, encoded []byte) string {
	switch pkType {
	case schemapb.DataType_Int64:
		if v, err := codec.DecodeInt64PK(encoded); err == nil {
			return strconv.FormatInt(v, 10)
		}
	case schemapb.DataType_VarChar:
		return codec.DecodeVarcharPK(encoded)
	}
	return fmt.Sprintf("%x", encoded)
}

// pkSSTRecordWriter tees strictly increasing primary keys from ImportTaskV3's
// final sorted stream into one 0-byte-value Pebble SST and uploads it on Close.
// downstream may be nil when no L1 segment is written.
type pkSSTRecordWriter struct {
	ctx         context.Context
	cm          storage.ChunkManager
	downstream  storage.RecordWriter
	pkField     *schemapb.FieldSchema
	emitAnchors bool
	localDir    string
	remoteKey   string
	tableID     sst.ID

	writer         *sst.Writer
	rows           int64
	pkLogicalBytes int64
	keyBuf         []byte
	descriptor     *importv3pb.SSTDescriptor
	closed         bool
}

func newPKSSTRecordWriter(
	ctx context.Context,
	cm storage.ChunkManager,
	downstream storage.RecordWriter,
	pkField *schemapb.FieldSchema,
	emitAnchors bool,
	localDir, remoteKey string,
	tableID sst.ID,
) (*pkSSTRecordWriter, error) {
	if pkField == nil {
		return nil, merr.WrapErrServiceInternalMsg("PK SST writer requires primary key field schema")
	}
	return &pkSSTRecordWriter{
		ctx:         ctx,
		cm:          cm,
		downstream:  downstream,
		pkField:     pkField,
		emitAnchors: emitAnchors,
		localDir:    localDir,
		remoteKey:   remoteKey,
		tableID:     tableID,
	}, nil
}

func (w *pkSSTRecordWriter) ensureWriter() error {
	if w.writer != nil {
		return nil
	}
	if err := os.MkdirAll(w.localDir, 0o755); err != nil {
		return translatePKIndexErr(pkindex.MarkIO(err, "create local pk sst dir %s", w.localDir))
	}
	opts := []sst.WriterOption{
		sst.WithNoFilter(),
		sst.WithBlockSize(tempSSTBlockSize),
	}
	if w.emitAnchors {
		opts = append(opts, sst.WithAnchorCollector())
	}
	sw, err := sst.NewWriter(w.localDir, w.tableID, opts...)
	if err != nil {
		return translatePKIndexErr(err)
	}
	w.writer = sw
	return nil
}

func (w *pkSSTRecordWriter) Write(record storage.Record) error {
	if err := w.ctx.Err(); err != nil {
		return err
	}
	n := record.Len()
	if n > 0 {
		pkCol, ok := storage.TryRecordColumn(record, w.pkField.GetFieldID())
		if !ok || pkCol.Len() != n {
			return merr.WrapErrDataIntegrityMsg("missing or short primary key column %d for PK SST", w.pkField.GetFieldID())
		}
		if err := w.ensureWriter(); err != nil {
			return err
		}
		switch pk := pkCol.(type) {
		case *array.Int64:
			var keyBuf [codec.Int64PKSize]byte
			vals := pk.Int64Values()
			for i := range n {
				binary.BigEndian.PutUint64(keyBuf[:], uint64(vals[i])^sstSignFlipBit)
				if err := w.writer.Add(keyBuf[:], nil); err != nil {
					return translatePKIndexErr(err)
				}
			}
			w.pkLogicalBytes += int64(n) * 8
		case *array.String:
			for i := range n {
				s := pk.Value(i)
				w.keyBuf = append(w.keyBuf[:0], s...)
				if err := w.writer.Add(w.keyBuf, nil); err != nil {
					return translatePKIndexErr(err)
				}
				w.pkLogicalBytes += int64(len(s)) + 16
			}
		default:
			return merr.WrapErrParameterInvalidMsg("unsupported primary key column type for PK SST: %s", w.pkField.GetDataType())
		}
		w.rows += int64(n)
	}
	if w.downstream != nil {
		return w.downstream.Write(record)
	}
	return nil
}

func (w *pkSSTRecordWriter) GetWrittenUncompressed() uint64 {
	if w.downstream != nil {
		return w.downstream.GetWrittenUncompressed()
	}
	return uint64(max(int64(0), w.pkLogicalBytes))
}

func (w *pkSSTRecordWriter) Close() error {
	if w.closed {
		return nil
	}
	w.closed = true
	defer func() {
		_ = os.RemoveAll(w.localDir)
	}()
	if w.downstream != nil {
		if err := w.downstream.Close(); err != nil {
			if w.writer != nil {
				w.writer.Abort()
				w.writer = nil
			}
			return err
		}
	}
	if w.writer == nil {
		return nil
	}
	info, err := w.writer.Close()
	w.writer = nil
	if err != nil {
		return translatePKIndexErr(err)
	}
	localPath := filepath.Join(w.localDir, sst.FileName(w.tableID))
	if err := uploadTempSST(w.ctx, w.cm, w.remoteKey, localPath); err != nil {
		return err
	}
	w.descriptor = &importv3pb.SSTDescriptor{
		Path:            w.remoteKey,
		Rows:            w.rows,
		PkLogicalBytes:  w.pkLogicalBytes,
		CompressedBytes: info.Size,
		MinKey:          info.MinKey,
		MaxKey:          info.MaxKey,
	}
	return nil
}

func (w *pkSSTRecordWriter) Abort() {
	if w.closed {
		return
	}
	w.closed = true
	if w.writer != nil {
		w.writer.Abort()
		w.writer = nil
	}
	_ = os.RemoveAll(w.localDir)
	if w.downstream != nil {
		if aborter, ok := w.downstream.(interface{ Abort() }); ok {
			aborter.Abort()
		} else {
			_ = w.downstream.Close()
		}
	}
}

func (w *pkSSTRecordWriter) Descriptor() *importv3pb.SSTDescriptor {
	return w.descriptor
}
