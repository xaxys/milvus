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

package dql

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/tidwall/gjson"
	"go.opentelemetry.io/otel/trace"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2"
	"github.com/milvus-io/milvus/internal/proxy/taskmodel"
	"github.com/milvus-io/milvus/internal/types"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/conc"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

const (
	// IndexHintsKey names the scalar indexes a query asks for, in priority order,
	// encoded as a JSON string array (["idx_a", "idx_b"]).
	IndexHintsKey = "index_hints"
	// IndexHintStrictKey decides what happens when hinted indexes cannot be used:
	// false (default) falls back to automatic selection; true fails the query if a
	// hinted target is unknown, invisible, vector, unreferenced, or unconsumed on
	// any sealed segment that has loaded the hinted index (unloaded, growing, and
	// small unindexed segments pass through with normal selection).
	IndexHintStrictKey = "index_hint_strict"

	indexHintLookupTimeout = 10 * time.Second
)

type parsedIndexHint struct {
	names     []string
	strict    bool
	hasHint   bool
	hasStrict bool
}

type resolvedHintItem struct {
	name       string
	fieldID    int64
	indexID    int64
	jsonPath   string
	isJSON     bool
	isFlatJSON bool
}

type collectionIndexes struct {
	ByName map[string]*indexpb.IndexInfo
	ByID   map[int64]*indexpb.IndexInfo
}

type hintResolver struct {
	schema                     *schemapb.CollectionSchema
	fetched                    bool
	colIndexes                 *collectionIndexes
	fetchErr                   error
	outerInheritedCols         []planparserv2.ReferencedColumn
	anySubInheritedStrictOuter bool
}

var indexLookupGroup conc.Singleflight[*collectionIndexes]

func dedupHintNames(names []string) []string {
	if len(names) <= 1 {
		return names
	}
	seen := make(map[string]struct{}, len(names))
	out := make([]string, 0, len(names))
	for _, name := range names {
		if _, dup := seen[name]; !dup {
			seen[name] = struct{}{}
			out = append(out, name)
		}
	}
	return out
}

func parseHintNamesJSON(raw string) ([]string, error) {
	trimmed := strings.TrimSpace(raw)
	if !strings.HasPrefix(trimmed, "[") {
		return nil, merr.WrapErrParameterInvalidMsg(
			"%s must be a JSON array of strings", IndexHintsKey)
	}
	var items []any
	if err := json.Unmarshal([]byte(trimmed), &items); err != nil {
		return nil, merr.WrapErrParameterInvalidMsg(
			"invalid %s JSON array: %v", IndexHintsKey, err)
	}
	var names []string
	for _, item := range items {
		str, ok := item.(string)
		if !ok {
			return nil, merr.WrapErrParameterInvalidMsg(
				"%s elements must be strings", IndexHintsKey)
		}
		if str = strings.TrimSpace(str); str != "" {
			if names == nil {
				names = make([]string, 0, len(items))
			}
			names = append(names, str)
		}
	}
	return dedupHintNames(names), nil
}

func parseStrictBoolString(raw string) (bool, error) {
	s := strings.TrimSpace(raw)
	if s == "" || strings.EqualFold(s, "false") {
		return false, nil
	}
	if strings.EqualFold(s, "true") {
		return true, nil
	}
	return false, merr.WrapErrParameterInvalidMsg(
		"invalid %s %q: expected boolean true or false", IndexHintStrictKey, raw)
}

func parseIndexHintParams(params []*commonpb.KeyValuePair) (parsedIndexHint, error) {
	var out parsedIndexHint

	if topVal, err := funcutil.GetAttrByKeyFromRepeatedKV(IndexHintsKey, params); err == nil {
		names, parseErr := parseHintNamesJSON(topVal)
		if parseErr != nil {
			return parsedIndexHint{}, parseErr
		}
		out.names = names
		out.hasHint = true
	} else if rawParams, err := funcutil.GetAttrByKeyFromRepeatedKV(ParamsKey, params); err == nil && strings.TrimSpace(rawParams) != "" {
		res := gjson.Get(rawParams, IndexHintsKey)
		if res.Exists() && res.Type != gjson.Null {
			out.hasHint = true
			if !res.IsArray() {
				return parsedIndexHint{}, merr.WrapErrParameterInvalidMsg(
					"%s in %s must be an array of strings", IndexHintsKey, ParamsKey)
			}
			for _, elem := range res.Array() {
				if elem.Type != gjson.String {
					return parsedIndexHint{}, merr.WrapErrParameterInvalidMsg(
						"%s elements in %s must be strings", IndexHintsKey, ParamsKey)
				}
				if name := strings.TrimSpace(elem.String()); name != "" {
					out.names = append(out.names, name)
				}
			}
			out.names = dedupHintNames(out.names)
		}
	}

	if topStrict, err := funcutil.GetAttrByKeyFromRepeatedKV(IndexHintStrictKey, params); err == nil {
		strict, parseErr := parseStrictBoolString(topStrict)
		if parseErr != nil {
			return parsedIndexHint{}, parseErr
		}
		out.strict = strict
		out.hasStrict = true
	} else if rawParams, err := funcutil.GetAttrByKeyFromRepeatedKV(ParamsKey, params); err == nil && strings.TrimSpace(rawParams) != "" {
		res := gjson.Get(rawParams, IndexHintStrictKey)
		if res.Exists() && res.Type != gjson.Null {
			out.hasStrict = true
			switch res.Type {
			case gjson.True:
				out.strict = true
			case gjson.False:
				out.strict = false
			case gjson.String:
				strict, parseErr := parseStrictBoolString(res.String())
				if parseErr != nil {
					return parsedIndexHint{}, parseErr
				}
				out.strict = strict
			default:
				return parsedIndexHint{}, merr.WrapErrParameterInvalidMsg(
					"%s in %s must be a boolean", IndexHintStrictKey, ParamsKey)
			}
		}
	}

	return out, nil
}

func hasIterativeFilterHint(params []*commonpb.KeyValuePair) bool {
	if topHints, err := funcutil.GetAttrByKeyFromRepeatedKV(common.HintsKey, params); err == nil && strings.TrimSpace(topHints) != "" {
		return strings.Contains(topHints, iterativeFilterKey)
	}
	if rawParams, err := funcutil.GetAttrByKeyFromRepeatedKV(ParamsKey, params); err == nil && strings.TrimSpace(rawParams) != "" {
		res := gjson.Get(rawParams, common.HintsKey)
		if res.Exists() && res.Type == gjson.String {
			return strings.Contains(res.String(), iterativeFilterKey)
		}
	}
	return false
}

func validateIterativeFilterHintConflict(hintNames []string, paramsList ...[]*commonpb.KeyValuePair) error {
	if len(hintNames) == 0 {
		return nil
	}
	for _, params := range paramsList {
		if hasIterativeFilterHint(params) {
			return merr.WrapErrParameterInvalidMsg("index_hints cannot be combined with iterative_filter hint")
		}
	}
	return nil
}

// mergeIndexHint combines outer HybridSearch defaults with inner SubSearch
// overrides: inner sub-request settings take precedence when explicitly set.
func mergeIndexHint(outer, sub parsedIndexHint) ([]string, bool) {
	names := outer.names
	if sub.hasHint {
		names = sub.names
	}
	strict := outer.strict
	if sub.hasStrict {
		strict = sub.strict
	}
	return names, strict
}

// indexHintNames returns the deduplicated hinted index names in priority order
// and whether strict mode was asked for. An absent or empty hint yields no names.
func indexHintNames(params []*commonpb.KeyValuePair) ([]string, bool, error) {
	parsed, err := parseIndexHintParams(params)
	if err != nil {
		return nil, false, err
	}
	return parsed.names, parsed.strict, nil
}

func fetchCollectionIndexes(
	ctx context.Context,
	mixCoord types.MixCoordClient,
	collectionID int64,
) (*collectionIndexes, error) {
	resp, err := mixCoord.ListIndexes(ctx, &indexpb.ListIndexesRequest{
		CollectionID: collectionID,
	})
	if err == nil {
		err = merr.Error(resp.GetStatus())
	}
	if err != nil {
		return nil, err
	}
	infos := resp.GetIndexInfos()
	byName := make(map[string]*indexpb.IndexInfo, len(infos))
	byID := make(map[int64]*indexpb.IndexInfo, len(infos))
	for _, info := range infos {
		if info == nil {
			continue
		}
		if name := info.GetIndexName(); name != "" {
			byName[name] = info
		}
		if id := info.GetIndexID(); id != 0 {
			byID[id] = info
		}
	}
	return &collectionIndexes{
		ByName: byName,
		ByID:   byID,
	}, nil
}

// resolveCollectionIndexes queries mixCoord.ListIndexes directly (without caching),
// coalescing concurrent in-flight lookups for the same collection via singleflight
// under an isolated RPC context so one caller's cancellation or short deadline
// does not poison concurrent followers.
func resolveCollectionIndexes(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
) (*collectionIndexes, error) {
	if node == nil || node.MixCoord() == nil {
		return nil, merr.WrapErrServiceInternalMsg("mixCoord client is unavailable")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	mixCoord := node.MixCoord()
	key := fmt.Sprintf("%p:%d", mixCoord, collectionID)
	ch := indexLookupGroup.DoChan(key, func() (*collectionIndexes, error) {
		rpcCtx := trace.ContextWithSpan(context.Background(), trace.SpanFromContext(ctx))
		rpcCtx, cancel := context.WithTimeout(rpcCtx, indexHintLookupTimeout)
		defer cancel()
		return fetchCollectionIndexes(rpcCtx, mixCoord, collectionID)
	})
	select {
	case res := <-ch:
		return res.Val, res.Err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func lookupIndexParamValue(info *indexpb.IndexInfo, key string) (string, bool) {
	if val, err := funcutil.GetAttrByKeyFromRepeatedKV(key, info.GetIndexParams()); err == nil {
		return val, true
	}
	if val, err := funcutil.GetAttrByKeyFromRepeatedKV(key, info.GetUserIndexParams()); err == nil {
		return val, true
	}
	return "", false
}

func newHintResolver(schema *schemapb.CollectionSchema) *hintResolver {
	return &hintResolver{schema: schema}
}

func (r *hintResolver) resolveItems(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
	names []string,
	strict bool,
) ([]resolvedHintItem, error) {
	if len(names) == 0 {
		return nil, nil
	}
	if !r.fetched {
		r.colIndexes, r.fetchErr = resolveCollectionIndexes(ctx, node, collectionID)
		r.fetched = true
	}
	if r.fetchErr != nil {
		if strict {
			return nil, merr.Wrapf(r.fetchErr, "failed to resolve %s", IndexHintsKey)
		}
		mlog.RatedWarn(ctx, 10, "index hints ignored: cannot resolve index names",
			mlog.FieldCollectionID(collectionID),
			mlog.String("hint", IndexHintsKey),
			mlog.Err(r.fetchErr))
		return nil, nil
	}

	byName := r.colIndexes.ByName
	items := make([]resolvedHintItem, 0, len(names))
	for _, name := range names {
		info, ok := byName[name]
		if !ok {
			if strict {
				return nil, merr.WrapErrParameterInvalidMsg("%s names unknown index %q", IndexHintsKey, name)
			}
			mlog.RatedWarn(ctx, 10, "index hint ignored: unknown index name",
				mlog.FieldCollectionID(collectionID),
				mlog.String("index_name", name))
			continue
		}
		field := typeutil.GetField(r.schema, info.GetFieldID())
		if field != nil && typeutil.IsVectorType(field.GetDataType()) {
			if strict {
				return nil, merr.WrapErrParameterInvalidMsg("%s names vector index %q; only scalar indexes are supported", IndexHintsKey, name)
			}
			mlog.RatedWarn(ctx, 10, "index hint ignored: vector index is not supported",
				mlog.FieldCollectionID(collectionID),
				mlog.String("index_name", name))
			continue
		}
		if !common.IsIndexInfoVisible(info.GetIndexParams(), info.GetUserIndexParams()) {
			if strict {
				return nil, merr.WrapErrParameterInvalidMsg("%s names invisible index %q", IndexHintsKey, name)
			}
			mlog.RatedWarn(ctx, 10, "index hint ignored: index is not visible",
				mlog.FieldCollectionID(collectionID),
				mlog.String("index_name", name))
			continue
		}
		jsonPath, hasJSONPath := lookupIndexParamValue(info, common.JSONPathKey)
		castType, hasJSONCast := lookupIndexParamValue(info, common.JSONCastTypeKey)
		isJSON := (field != nil && field.GetDataType() == schemapb.DataType_JSON) || hasJSONPath || hasJSONCast
		isFlatJSON := isJSON && strings.EqualFold(strings.TrimSpace(castType), "JSON")
		items = append(items, resolvedHintItem{
			name:       name,
			fieldID:    info.GetFieldID(),
			indexID:    info.GetIndexID(),
			jsonPath:   jsonPath,
			isJSON:     isJSON,
			isFlatJSON: isFlatJSON,
		})
	}
	return items, nil
}

func (r *hintResolver) apply(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
	plan *planpb.PlanNode,
	names []string,
	strict bool,
	checkReferenced bool,
) error {
	if len(names) == 0 || plan == nil {
		return nil
	}
	items, err := r.resolveItems(ctx, node, collectionID, names, strict)
	if err != nil || len(items) == 0 {
		return err
	}
	if strict && checkReferenced {
		if err := checkStrictHintTargetsReferenced(items, planparserv2.CollectPlanFilterColumns(plan)); err != nil {
			return err
		}
	}

	hints := make([]*planpb.IndexHint, len(items))
	for i, item := range items {
		hints[i] = &planpb.IndexHint{
			FieldId: item.fieldID,
			IndexId: item.indexID,
		}
	}
	if plan.GetPlanOptions() == nil {
		plan.PlanOptions = &planpb.PlanOption{}
	}
	plan.PlanOptions.IndexHints = hints
	plan.PlanOptions.IndexHintStrict = strict
	return nil
}

func (r *hintResolver) applyHybridSubSearch(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
	plan *planpb.PlanNode,
	outer parsedIndexHint,
	sub parsedIndexHint,
	subParams []*commonpb.KeyValuePair,
	outerParams []*commonpb.KeyValuePair,
) error {
	hintNames, hintStrict := mergeIndexHint(outer, sub)
	if err := validateIterativeFilterHintConflict(hintNames, subParams, outerParams); err != nil {
		return err
	}
	// Sub-request hints must be referenced in that sub-request's own filter;
	// outer HybridSearch hints are checked across all inheriting sub-requests.
	if err := r.apply(ctx, node, collectionID, plan, hintNames, hintStrict, sub.hasHint); err != nil {
		return err
	}
	if !sub.hasHint && len(outer.names) > 0 {
		if hintStrict {
			r.anySubInheritedStrictOuter = true
		}
		r.outerInheritedCols = append(r.outerInheritedCols, planparserv2.CollectPlanFilterColumns(plan)...)
	}
	return nil
}

func (r *hintResolver) validateHybridOuterInherited(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
	outer parsedIndexHint,
) error {
	if !r.anySubInheritedStrictOuter {
		return nil
	}
	outerResolvedHints, err := r.resolveItems(ctx, node, collectionID, outer.names, true)
	if err != nil {
		return err
	}
	return checkStrictHintTargetsReferenced(outerResolvedHints, r.outerInheritedCols)
}

func isJSONPointerPrefix(prefix, path string) bool {
	if prefix == "" {
		return true
	}
	if !strings.HasPrefix(path, prefix) {
		return false
	}
	return len(path) == len(prefix) || path[len(prefix)] == '/'
}

func hintMatchesReferencedColumn(item resolvedHintItem, col planparserv2.ReferencedColumn) bool {
	if item.fieldID != col.FieldID {
		return false
	}
	if !item.isJSON {
		return true
	}
	if item.isFlatJSON {
		return isJSONPointerPrefix(item.jsonPath, col.JSONPath)
	}
	return item.jsonPath == col.JSONPath
}

func checkStrictHintTargetsReferenced(items []resolvedHintItem, cols []planparserv2.ReferencedColumn) error {
	for _, item := range items {
		matched := false
		for _, col := range cols {
			if hintMatchesReferencedColumn(item, col) {
				matched = true
				break
			}
		}
		if !matched {
			return merr.WrapErrParameterInvalidMsg(
				"%s index %q (strict mode) targets a field or JSON path not referenced in filter expression",
				IndexHintsKey, item.name)
		}
	}
	return nil
}

// applyIndexHint resolves the hinted index names to (field, index) entries and
// attaches them to the plan, preserving the user's priority order.
func applyIndexHint(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
	schema *schemapb.CollectionSchema,
	plan *planpb.PlanNode,
	params []*commonpb.KeyValuePair,
) error {
	names, strict, err := indexHintNames(params)
	if err != nil || len(names) == 0 || plan == nil {
		return err
	}
	return newHintResolver(schema).apply(ctx, node, collectionID, plan, names, strict, true)
}

func applySearchIndexHint(
	ctx context.Context,
	node taskmodel.TaskNode,
	collectionID int64,
	schema *schemapb.CollectionSchema,
	plan *planpb.PlanNode,
	params []*commonpb.KeyValuePair,
) error {
	names, strict, err := indexHintNames(params)
	if err != nil {
		return err
	}
	if err := validateIterativeFilterHintConflict(names, params); err != nil {
		return err
	}
	if len(names) == 0 || plan == nil {
		return nil
	}
	return newHintResolver(schema).apply(ctx, node, collectionID, plan, names, strict, true)
}
