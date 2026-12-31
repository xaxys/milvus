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

package compaction

import (
	"context"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func collectDeletes(data *storage.DeleteData) func(*storage.DeleteBatch) error {
	return func(batch *storage.DeleteBatch) error {
		batch.AppendBatchTo(data)
		return nil
	}
}

func mergeDeleteBatchIntoMap(pk2Ts map[any]typeutil.Timestamp, batch *storage.DeleteBatch) {
	for i, pk := range batch.Pks {
		ts := batch.Tss[i]
		switch v := pk.(type) {
		case *storage.Int64PrimaryKey:
			if existing, ok := pk2Ts[v.Value]; ok && existing >= ts {
				continue
			}
			pk2Ts[v.Value] = ts
		case *storage.VarCharPrimaryKey:
			// VisitDeltalog borrows the current Arrow batch buffer for v.Value,
			// and Go's map[any] NeedKeyUpdate overwrites the bucket key slot on
			// update as well as insert; always clone when writing to pk2Ts.
			if existing, ok := pk2Ts[v.Value]; ok && existing >= ts {
				continue
			}
			pk2Ts[strings.Clone(v.Value)] = ts
		}
	}
}

func visitLegacyDeletes(ctx context.Context, pkType schemapb.DataType, deltalogs []*datapb.FieldBinlog, visit func(*storage.DeleteBatch) error, option ...storage.RwOption) error {
	for _, field := range deltalogs {
		for _, binlog := range field.GetBinlogs() {
			if err := ctx.Err(); err != nil {
				return err
			}
			reader, err := storage.NewDeltalogReader(ctx, pkType, []string{binlog.GetLogPath()}, option...)
			if err != nil {
				return err
			}
			err = storage.VisitDeltalog(ctx, reader, pkType, visit)
			reader.Close()
			if err != nil {
				return err
			}
		}
	}

	return nil
}

// ComposeDeleteFromDeltalogs streams deltalogs from segment directly into a
// pk -> latest timestamp map without materializing an intermediate DeleteData slice.
// Auto-detects V1/V2/V3 based on segment.GetManifest().
func ComposeDeleteFromDeltalogs(
	ctx context.Context,
	pkType schemapb.DataType,
	segment *datapb.CompactionSegmentBinlogs,
	option ...storage.RwOption,
) (map[any]typeutil.Timestamp, error) {
	if segment.GetManifest() == "" {
		return ComposeDeleteFromDeltalogsV1(ctx, pkType, segment.GetDeltalogs(), option...)
	}
	paths, err := packed.GetDeltaLogPathsFromManifest(segment.GetManifest(), storage.GetStorageConfig(option...))
	if err != nil {
		return nil, err
	}
	pk2Ts := make(map[any]typeutil.Timestamp)
	if len(paths) == 0 {
		mlog.Info(ctx, "no delta log paths found in manifest")
		return pk2Ts, nil
	}
	reader, err := storage.NewDeltalogReader(ctx, pkType, paths,
		append(option, storage.WithVersion(storage.StorageV3))...)
	if err != nil {
		return nil, err
	}
	defer reader.Close()

	var entries int64
	if err := storage.VisitDeltalog(ctx, reader, pkType, func(batch *storage.DeleteBatch) error {
		entries += int64(len(batch.Pks))
		mergeDeleteBatchIntoMap(pk2Ts, batch)
		return nil
	}); err != nil {
		return nil, err
	}
	mlog.Info(ctx, "read V2 deltalogs", mlog.Int64("entries", entries), mlog.Int("uniqueKeys", len(pk2Ts)))
	return pk2Ts, nil
}

// VisitDeleteBatches shares a packed reader across manifests and opens one
// legacy log at a time. Each batch is borrowed only for the duration of visit.
func VisitDeleteBatches(
	ctx context.Context,
	pkType schemapb.DataType,
	segments []*datapb.CompactionSegmentBinlogs,
	visit func(*storage.DeleteBatch) error,
	option ...storage.RwOption,
) error {
	visitBinlogs := func(binlogs []*datapb.Binlog, commitTs uint64) error {
		if len(binlogs) == 0 {
			return nil
		}
		reader, err := storage.NewDeltalogReaderFromBinlogs(ctx, pkType, binlogs, append(option, storage.WithVersion(storage.StorageV3))...)
		if err != nil {
			return err
		}
		cb := visit
		if commitTs > 0 {
			cb = func(batch *storage.DeleteBatch) error {
				for i := range batch.Tss {
					batch.Tss[i] = commitTs
				}
				return visit(batch)
			}
		}
		err = storage.VisitDeltalog(ctx, reader, pkType, cb)
		reader.Close()
		return err
	}

	var files []*datapb.Binlog
	var legacy []*datapb.FieldBinlog
	for _, segment := range segments {
		if err := ctx.Err(); err != nil {
			return err
		}
		if segment.GetManifest() == "" {
			legacy = append(legacy, segment.GetDeltalogs()...)
			continue
		}
		fields, err := packed.GetDeltaLogsFromManifestWithExtfs(segment.GetManifest(), storage.GetStorageConfig(option...), packed.ExternalSpecContext{})
		if err != nil {
			return err
		}
		var segFiles []*datapb.Binlog
		for _, field := range fields {
			for _, file := range field.GetBinlogs() {
				if file.GetEntriesNum() > 0 {
					segFiles = append(segFiles, file)
				}
			}
		}
		if commitTs := segment.GetCommitTimestamp(); commitTs > 0 {
			if err := visitBinlogs(files, 0); err != nil {
				return err
			}
			files = files[:0]
			if err := visitBinlogs(segFiles, commitTs); err != nil {
				return err
			}
			continue
		}
		files = append(files, segFiles...)
	}
	if err := visitBinlogs(files, 0); err != nil {
		return err
	}
	return visitLegacyDeletes(ctx, pkType, legacy, visit, option...)
}

// ComposeDeleteFromDeltalogsV1 reads V1 deltalogs and returns a map of pk to timestamp.
// For legacy code without segment info.
func ComposeDeleteFromDeltalogsV1(
	ctx context.Context,
	pkType schemapb.DataType,
	deltalogs []*datapb.FieldBinlog,
	option ...storage.RwOption,
) (map[any]typeutil.Timestamp, error) {
	pk2Ts := make(map[any]typeutil.Timestamp)
	if err := visitLegacyDeletes(ctx, pkType, deltalogs, func(batch *storage.DeleteBatch) error {
		mergeDeleteBatchIntoMap(pk2Ts, batch)
		return nil
	}, option...); err != nil {
		return nil, err
	}
	return pk2Ts, nil
}
