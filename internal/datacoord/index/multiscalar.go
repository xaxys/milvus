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

package index

// The multi-index-per-field switch gates every path that can create a second scalar
// index on one field: the CreateIndex policy and the snapshot restore path.
import (
	"context"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// MaxScalarIndexNumPerField returns the configured upper bound on how many scalar
// indexes one field (or one JSON path on a JSON field) may carry.
func MaxScalarIndexNumPerField() int {
	if n := paramtable.Get().DataCoordCfg.MaxScalarIndexNumPerField.GetAsInt(); n > 0 {
		return n
	}
	return 10
}

// CheckMultiScalarIndex gates the creation of a second scalar index on one field
// (shared by Server.CreateIndex and snapshot restore):
//   - "true" (either operator override or once VersionGateSwitcher flips etcd after all
//     online components reach the gate version): allowed.
//   - "auto" while the gate is still pending (item.IsPendingVersionGate()): refused with
//     retriable ErrServiceNotReady so callers can retry once the rolling upgrade completes.
//   - explicit "false": refused with non-retriable ErrParameterInvalid, preserving the
//     pre-feature behavior.
func CheckMultiScalarIndex(fieldID int64) error {
	item := &paramtable.Get().DataCoordCfg.EnableMultiScalarIndex
	if item.GetAsBool() {
		return nil
	}
	if item.IsPendingVersionGate() {
		return merr.WrapErrServiceNotReadyMsg(
			"creating a second index on field %d is disabled by the cluster software upgrade gate "+
				"(a rolling upgrade may still be in progress)",
			fieldID)
	}
	errMsg := "creating multiple indexes on same field is not supported"
	mlog.Warn(context.TODO(), errMsg, mlog.FieldFieldID(fieldID))
	return merr.WrapErrParameterInvalidMsg("%s", errMsg)
}

// ValidateRestoredIndexesPolicy validates that restored snapshot indexes satisfy
// the single-vector-index invariant, per-(field, json_path) scalar cap, duplicate
// definition check, and multi-scalar-index software-upgrade gate against the
// target collection schema. Permanent input errors are evaluated deterministically
// across all fields before consulting the rolling-upgrade readiness gate.
func ValidateRestoredIndexesPolicy(
	schema *schemapb.CollectionSchema,
	indexes []*indexpb.IndexInfo,
) error {
	if len(indexes) == 0 {
		return nil
	}
	type indexIdentity struct {
		fieldID  int64
		jsonPath string
	}
	type scalarIdentityBuildKey struct {
		id       indexIdentity
		buildKey scalarBuildKey
	}

	maxScalarIndexes := MaxScalarIndexNumPerField()
	seenNames := make(map[string]struct{}, len(indexes))
	indexesPerIdentity := make(map[indexIdentity]int, len(indexes))
	seenBuildKeys := make(map[scalarIdentityBuildKey]string, len(indexes))
	var multiScalarFieldIDs []int64

	for _, indexInfo := range indexes {
		if name := indexInfo.GetIndexName(); name != "" {
			if _, dup := seenNames[name]; dup {
				return merr.WrapErrParameterInvalidMsg(
					"restore snapshot failed: duplicate index name %q", name)
			}
			seenNames[name] = struct{}{}
		}
		fid := indexInfo.GetFieldID()
		field := typeutil.GetField(schema, fid)
		var path string
		if field != nil && typeutil.IsJSONType(field.GetDataType()) {
			path, _ = funcutil.GetAttrByKeyFromRepeatedKV(common.JSONPathKey, indexInfo.GetIndexParams())
		}
		id := indexIdentity{fid, path}
		count := indexesPerIdentity[id] + 1
		indexesPerIdentity[id] = count

		if field != nil && typeutil.IsVectorType(field.GetDataType()) {
			if count > 1 {
				return merr.WrapErrParameterInvalidMsg(
					"restore snapshot failed: creating multiple indexes on vector field %d is not supported",
					fid)
			}
			continue
		}
		if count > maxScalarIndexes {
			return merr.WrapErrParameterInvalidMsg(
				"restore snapshot failed: field %d has %d indexes, the limit is %d",
				fid, count, maxScalarIndexes)
		}
		if buildKey, ok := canonicalScalarBuildKey(indexInfo.GetIndexParams()); ok {
			gk := scalarIdentityBuildKey{id: id, buildKey: buildKey}
			if prevName, dup := seenBuildKeys[gk]; dup {
				return merr.WrapErrParameterInvalidMsg(
					"restore snapshot failed: field %d has duplicate scalar index definition (%q and %q)",
					fid, prevName, indexInfo.GetIndexName())
			}
			seenBuildKeys[gk] = indexInfo.GetIndexName()
		}
		if count == 2 {
			multiScalarFieldIDs = append(multiScalarFieldIDs, fid)
		}
	}

	for _, fid := range multiScalarFieldIDs {
		if err := CheckMultiScalarIndex(fid); err != nil {
			return merr.Wrapf(err, "failed to validate indexes on field %d", fid)
		}
	}
	return nil
}
