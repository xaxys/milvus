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
	"encoding/binary"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/proxy/taskmodel"
	"github.com/milvus-io/milvus/internal/types"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metric"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/retry"
	"github.com/milvus-io/milvus/pkg/v3/util/timerecord"
)

func kv(k, v string) *commonpb.KeyValuePair {
	return &commonpb.KeyValuePair{Key: k, Value: v}
}

func planWithCols(cols ...*planpb.ColumnInfo) *planpb.PlanNode {
	var expr *planpb.Expr
	for _, col := range cols {
		leaf := &planpb.Expr{
			Expr: &planpb.Expr_UnaryRangeExpr{
				UnaryRangeExpr: &planpb.UnaryRangeExpr{
					ColumnInfo: col,
					Op:         planpb.OpType_Equal,
				},
			},
		}
		if expr == nil {
			expr = leaf
		} else {
			expr = &planpb.Expr{
				Expr: &planpb.Expr_BinaryExpr{
					BinaryExpr: &planpb.BinaryExpr{
						Op:    planpb.BinaryExpr_LogicalAnd,
						Left:  expr,
						Right: leaf,
					},
				},
			}
		}
	}
	return &planpb.PlanNode{
		Node: &planpb.PlanNode_Query{
			Query: &planpb.QueryPlanNode{Predicates: expr},
		},
	}
}

func TestIndexHintNames(t *testing.T) {
	t.Run("absent", func(t *testing.T) {
		names, strict, err := indexHintNames(nil)
		require.NoError(t, err)
		assert.Empty(t, names)
		assert.False(t, strict)
	})

	t.Run("empty JSON array", func(t *testing.T) {
		names, strict, err := indexHintNames([]*commonpb.KeyValuePair{kv(IndexHintsKey, "[]")})
		require.NoError(t, err)
		assert.Empty(t, names)
		assert.False(t, strict)

		names, strict, err = indexHintNames([]*commonpb.KeyValuePair{kv(IndexHintsKey, `["", "  "]`)})
		require.NoError(t, err)
		assert.Empty(t, names)
		assert.False(t, strict)
	})

	t.Run("JSON array preserves order and deduplicates", func(t *testing.T) {
		names, strict, err := indexHintNames([]*commonpb.KeyValuePair{
			kv(IndexHintsKey, `[" idx_a ", "idx_b", "idx_a"]`),
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"idx_a", "idx_b"}, names)
		assert.False(t, strict)
	})

	t.Run("boolean strict flag", func(t *testing.T) {
		names, strict, err := indexHintNames([]*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`), kv(IndexHintStrictKey, " TRUE "),
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"idx_a"}, names)
		assert.True(t, strict)

		_, strict, err = indexHintNames([]*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`), kv(IndexHintStrictKey, "false"),
		})
		require.NoError(t, err)
		assert.False(t, strict)
	})

	t.Run("non-array strings, CSV, JSON-in-string, objects, and non-string elements rejected", func(t *testing.T) {
		for _, bad := range []string{
			"",
			"   ",
			"idx_a",
			"idx_b,idx_a",
			`"[\"idx_a\"]"`,
			`{"field": "idx_a"}`,
			`[123]`,
			`["idx_a", true]`,
			`123`,
			`null`,
		} {
			_, _, err := indexHintNames([]*commonpb.KeyValuePair{kv(IndexHintsKey, bad)})
			assert.ErrorIs(t, err, merr.ErrParameterInvalid, "expected rejection for %q", bad)
		}

		_, _, err := indexHintNames([]*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`), kv(IndexHintStrictKey, "sometimes"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)
	})

	t.Run("nested params JSON fallback and validation", func(t *testing.T) {
		names, strict, err := indexHintNames([]*commonpb.KeyValuePair{
			kv(ParamsKey, `{"nprobe": 10, "index_hints": ["idx_a", "idx_b", "idx_a"], "index_hint_strict": true}`),
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"idx_a", "idx_b"}, names)
		assert.True(t, strict)

		// JSON null values in params are treated as absent.
		names, strict, err = indexHintNames([]*commonpb.KeyValuePair{
			kv(ParamsKey, `{"index_hints": null, "index_hint_strict": null}`),
		})
		require.NoError(t, err)
		assert.Empty(t, names)
		assert.False(t, strict)

		// Top-level KV takes precedence over nested params JSON.
		names, strict, err = indexHintNames([]*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`),
			kv(IndexHintStrictKey, "false"),
			kv(ParamsKey, `{"index_hints": ["idx_b"], "index_hint_strict": true}`),
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"idx_a"}, names)
		assert.False(t, strict)

		for _, badJSON := range []string{
			`{"index_hints": "idx_a"}`,
			`{"index_hints": "idx_a,idx_b"}`,
			`{"index_hints": "[\"idx_a\"]"}`,
			`{"index_hints": {"f": "idx_a"}}`,
			`{"index_hints": [1]}`,
			`{"index_hints": 123}`,
			`{"index_hints": ["idx_a"], "index_hint_strict": 123}`,
		} {
			_, _, err = indexHintNames([]*commonpb.KeyValuePair{kv(ParamsKey, badJSON)})
			assert.ErrorIs(t, err, merr.ErrParameterInvalid, "expected rejection for %s", badJSON)
		}
	})

	t.Run("hybrid search mergeIndexHint merges sub over outer default", func(t *testing.T) {
		outer, err := parseIndexHintParams([]*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_outer"]`),
			kv(IndexHintStrictKey, "true"),
		})
		require.NoError(t, err)
		subInherit, err := parseIndexHintParams(nil)
		require.NoError(t, err)
		names, strict := mergeIndexHint(outer, subInherit)
		assert.Equal(t, []string{"idx_outer"}, names)
		assert.True(t, strict)

		subOverride, err := parseIndexHintParams([]*commonpb.KeyValuePair{
			kv(ParamsKey, `{"index_hints": ["idx_sub"], "index_hint_strict": false}`),
		})
		require.NoError(t, err)
		names, strict = mergeIndexHint(outer, subOverride)
		assert.Equal(t, []string{"idx_sub"}, names)
		assert.False(t, strict)

		// Blank sub index_hints explicitly clears outer default on that sub-request.
		subBlank, err := parseIndexHintParams([]*commonpb.KeyValuePair{kv(IndexHintsKey, "[]")})
		require.NoError(t, err)
		names, strict = mergeIndexHint(outer, subBlank)
		assert.Empty(t, names)
		assert.True(t, strict)
	})
}

type fakeHintNode struct {
	taskmodel.TaskNode
	mix types.MixCoordClient
}

func (n *fakeHintNode) MixCoord() types.MixCoordClient { return n.mix }

func TestApplyIndexHint(t *testing.T) {
	const collID = int64(1)

	newNode := func(t *testing.T, infos ...*indexpb.IndexInfo) *fakeHintNode {
		t.Helper()
		mix := mocks.NewMockMixCoordClient(t)
		mix.EXPECT().ListIndexes(mock.Anything, mock.Anything).Return(&indexpb.ListIndexesResponse{
			Status:     merr.Success(),
			IndexInfos: infos,
		}, nil).Maybe()
		return &fakeHintNode{mix: mix}
	}

	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "scalar", DataType: schemapb.DataType_Int64},
			{FieldID: 101, Name: "json_f", DataType: schemapb.DataType_JSON},
			{FieldID: 102, Name: "vec", DataType: schemapb.DataType_FloatVector},
		},
	}

	infos := []*indexpb.IndexInfo{
		{CollectionID: collID, FieldID: 100, IndexID: 1001, IndexName: "idx_a"},
		{CollectionID: collID, FieldID: 100, IndexID: 1002, IndexName: "idx_b"},
		{
			CollectionID: collID,
			FieldID:      101,
			IndexID:      1003,
			IndexName:    "idx_json_path",
			IndexParams: []*commonpb.KeyValuePair{
				kv(common.JSONPathKey, "/a/b"),
				kv(common.JSONCastTypeKey, "DOUBLE"),
			},
		},
		{
			CollectionID: collID,
			FieldID:      101,
			IndexID:      1004,
			IndexName:    "idx_json_flat",
			IndexParams: []*commonpb.KeyValuePair{
				kv(common.JSONPathKey, "/a"),
				kv(common.JSONCastTypeKey, "JSON"),
			},
		},
		{
			CollectionID: collID,
			FieldID:      100,
			IndexID:      1005,
			IndexName:    "idx_invisible",
			UserIndexParams: []*commonpb.KeyValuePair{
				kv(common.IndexVisibleKey, "false"),
			},
		},
		{CollectionID: collID, FieldID: 102, IndexID: 1006, IndexName: "idx_vec"},
	}

	t.Run("names resolve to slim (field_id, index_id) hints in priority order", func(t *testing.T) {
		plan := &planpb.PlanNode{}
		params := []*commonpb.KeyValuePair{kv(IndexHintsKey, `["idx_b", "idx_json_path", "idx_json_flat", "idx_a", "idx_b"]`)}
		require.NoError(t, applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, plan, params))

		require.Len(t, plan.GetPlanOptions().GetIndexHints(), 4)
		assert.Equal(t, int64(100), plan.PlanOptions.IndexHints[0].GetFieldId())
		assert.Equal(t, int64(1002), plan.PlanOptions.IndexHints[0].GetIndexId())

		assert.Equal(t, int64(101), plan.PlanOptions.IndexHints[1].GetFieldId())
		assert.Equal(t, int64(1003), plan.PlanOptions.IndexHints[1].GetIndexId())

		assert.Equal(t, int64(101), plan.PlanOptions.IndexHints[2].GetFieldId())
		assert.Equal(t, int64(1004), plan.PlanOptions.IndexHints[2].GetIndexId())

		assert.Equal(t, int64(100), plan.PlanOptions.IndexHints[3].GetFieldId())
		assert.Equal(t, int64(1001), plan.PlanOptions.IndexHints[3].GetIndexId())
		assert.False(t, plan.PlanOptions.GetIndexHintStrict())
	})

	t.Run("fallback drops unknown, invisible, and vector index names", func(t *testing.T) {
		plan := &planpb.PlanNode{}
		params := []*commonpb.KeyValuePair{kv(IndexHintsKey, `["idx_missing", "idx_invisible", "idx_vec", "idx_a"]`)}
		require.NoError(t, applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, plan, params))
		require.Len(t, plan.GetPlanOptions().GetIndexHints(), 1)
		assert.Equal(t, int64(1001), plan.PlanOptions.IndexHints[0].GetIndexId())
	})

	t.Run("strict rejects unknown, invisible, vector, and unreferenced targets with ParameterInvalid", func(t *testing.T) {
		plan := planWithCols(&planpb.ColumnInfo{FieldId: 100})
		err := applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, plan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_missing"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)

		err = applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, plan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_invisible"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)

		err = applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, plan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_vec"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)

		// Unreferenced field/JSON path in strict mode must error.
		err = applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, plan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_json_path"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)

		// Empty filter in strict mode must error.
		err = applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, &planpb.PlanNode{}, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)

		// Flat JSON index on /a covers /a/c; non-flat path index on /a/b does not.
		subPathPlan := planWithCols(&planpb.ColumnInfo{FieldId: 101, DataType: schemapb.DataType_JSON, NestedPath: []string{"a", "c"}})
		require.NoError(t, applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, subPathPlan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_json_flat"]`), kv(IndexHintStrictKey, "true"),
		}))
		err = applyIndexHint(context.Background(), newNode(t, infos...), collID, schema, subPathPlan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_json_path"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)
	})

	t.Run("empty index list returns ParameterInvalid in strict mode", func(t *testing.T) {
		err := applyIndexHint(context.Background(), newNode(t), collID, schema, planWithCols(&planpb.ColumnInfo{FieldId: 100}), []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrParameterInvalid)
	})

	t.Run("nil node or mixCoord returns ErrServiceInternal in strict mode and falls back in non-strict", func(t *testing.T) {
		plan := planWithCols(&planpb.ColumnInfo{FieldId: 100})
		err := applyIndexHint(context.Background(), nil, collID, schema, plan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`), kv(IndexHintStrictKey, "true"),
		})
		assert.ErrorIs(t, err, merr.ErrServiceInternal)

		require.NoError(t, applyIndexHint(context.Background(), &fakeHintNode{}, collID, schema, plan, []*commonpb.KeyValuePair{
			kv(IndexHintsKey, `["idx_a"]`),
		}))
	})

	t.Run("no hint leaves the plan alone without calling ListIndexes", func(t *testing.T) {
		mix := mocks.NewMockMixCoordClient(t)
		plan := &planpb.PlanNode{}
		require.NoError(t, applyIndexHint(context.Background(), &fakeHintNode{mix: mix}, collID, schema, plan, nil))
		assert.Nil(t, plan.GetPlanOptions())
	})
}

func TestResolveCollectionIndexesSingleflightAndCancelIsolation(t *testing.T) {
	const collID = int64(77)
	mix := mocks.NewMockMixCoordClient(t)
	node := &fakeHintNode{mix: mix}

	// 1. Concurrent callers coalesce into a single ListIndexes RPC and retain
	//    both visible and invisible entries in ByID.
	entered := make(chan struct{})
	release := make(chan struct{})
	mix.EXPECT().ListIndexes(mock.Anything, &indexpb.ListIndexesRequest{CollectionID: collID}).
		RunAndReturn(func(ctx context.Context, _ *indexpb.ListIndexesRequest, _ ...grpc.CallOption) (*indexpb.ListIndexesResponse, error) {
			close(entered)
			<-release
			return &indexpb.ListIndexesResponse{
				Status: merr.Success(),
				IndexInfos: []*indexpb.IndexInfo{
					{CollectionID: collID, FieldID: 100, IndexID: 2001, IndexName: "idx_vis"},
					{
						CollectionID:    collID,
						FieldID:         100,
						IndexID:         2002,
						IndexName:       "idx_invis",
						UserIndexParams: []*commonpb.KeyValuePair{kv(common.IndexVisibleKey, "false")},
					},
				},
			}, nil
		}).Once()

	type res struct {
		col *collectionIndexes
		err error
	}
	ch1 := make(chan res, 1)
	ch2 := make(chan res, 1)
	go func() {
		col, err := resolveCollectionIndexes(context.Background(), node, collID)
		ch1 <- res{col: col, err: err}
	}()
	<-entered
	go func() {
		col, err := resolveCollectionIndexes(context.Background(), node, collID)
		ch2 <- res{col: col, err: err}
	}()
	time.Sleep(10 * time.Millisecond)
	close(release)

	r1 := <-ch1
	r2 := <-ch2
	require.NoError(t, r1.err)
	require.NoError(t, r2.err)
	require.NotNil(t, r1.col.ByID[2001])
	require.NotNil(t, r1.col.ByID[2002], "ByID retains invisible indexes for explain name lookup")
	assert.Same(t, r1.col, r2.col)

	// 2. Leader cancellation and caller-specific retry/deadline options must NOT
	//    cancel rpcCtx (*status.Error(codes.Canceled)) or poison a concurrent follower.
	const collID2 = int64(78)
	leaderEntered := make(chan struct{})
	releaseRPC := make(chan struct{})
	followerDone := make(chan res, 1)
	mix.EXPECT().ListIndexes(mock.Anything, &indexpb.ListIndexesRequest{CollectionID: collID2}).
		RunAndReturn(func(rpcCtx context.Context, _ *indexpb.ListIndexesRequest, _ ...grpc.CallOption) (*indexpb.ListIndexesResponse, error) {
			close(leaderEntered)
			<-releaseRPC
			if rpcCtx.Err() != nil {
				return nil, status.Error(codes.Canceled, "leader cancellation leaked into singleflight RPC")
			}
			return &indexpb.ListIndexesResponse{
				Status: merr.Success(),
				IndexInfos: []*indexpb.IndexInfo{
					{CollectionID: collID2, FieldID: 100, IndexID: 3001, IndexName: "idx_isolated"},
				},
			}, nil
		}).Once()

	leaderCtx, cancelLeader := context.WithCancel(retry.WithMaxAttemptsContext(context.Background(), 1))
	leaderErrCh := make(chan error, 1)
	go func() {
		_, err := resolveCollectionIndexes(leaderCtx, node, collID2)
		leaderErrCh <- err
	}()
	<-leaderEntered
	go func() {
		col, err := resolveCollectionIndexes(context.Background(), node, collID2)
		followerDone <- res{col: col, err: err}
	}()
	time.Sleep(10 * time.Millisecond)
	cancelLeader()
	require.ErrorIs(t, <-leaderErrCh, context.Canceled)

	close(releaseRPC)
	gotFollower := <-followerDone
	require.NoError(t, gotFollower.err)
	require.NotNil(t, gotFollower.col.ByID[3001])

	// 3. Short-deadline leader expiring also leaves concurrent follower unpoisoned.
	const collID3 = int64(79)
	shortEntered := make(chan struct{})
	shortRelease := make(chan struct{})
	followerDone2 := make(chan res, 1)
	mix.EXPECT().ListIndexes(mock.Anything, &indexpb.ListIndexesRequest{CollectionID: collID3}).
		RunAndReturn(func(rpcCtx context.Context, _ *indexpb.ListIndexesRequest, _ ...grpc.CallOption) (*indexpb.ListIndexesResponse, error) {
			close(shortEntered)
			<-shortRelease
			if rpcCtx.Err() != nil {
				return nil, status.Error(codes.DeadlineExceeded, "leader deadline leaked into singleflight RPC")
			}
			return &indexpb.ListIndexesResponse{
				Status: merr.Success(),
				IndexInfos: []*indexpb.IndexInfo{
					{CollectionID: collID3, FieldID: 100, IndexID: 3002, IndexName: "idx_short_isolated"},
				},
			}, nil
		}).Once()

	shortCtx, cancelShort := context.WithTimeout(context.Background(), 15*time.Millisecond)
	defer cancelShort()
	shortErrCh := make(chan error, 1)
	go func() {
		_, err := resolveCollectionIndexes(shortCtx, node, collID3)
		shortErrCh <- err
	}()
	<-shortEntered
	go func() {
		col, err := resolveCollectionIndexes(context.Background(), node, collID3)
		followerDone2 <- res{col: col, err: err}
	}()
	require.ErrorIs(t, <-shortErrCh, context.DeadlineExceeded)
	close(shortRelease)
	gotFollower2 := <-followerDone2
	require.NoError(t, gotFollower2.err)
	require.NotNil(t, gotFollower2.col.ByID[3002])
}

func TestHintResolverHybridOverrideAndSingleFetch(t *testing.T) {
	const collID = int64(99)
	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "f1", DataType: schemapb.DataType_Int64},
			{FieldID: 101, Name: "f2", DataType: schemapb.DataType_Int64},
		},
	}
	mix := mocks.NewMockMixCoordClient(t)
	// ListIndexes must be called only ONCE across all sub-requests of one HybridSearch.
	mix.EXPECT().ListIndexes(mock.Anything, &indexpb.ListIndexesRequest{CollectionID: collID}).
		Return(&indexpb.ListIndexesResponse{
			Status: merr.Success(),
			IndexInfos: []*indexpb.IndexInfo{
				{CollectionID: collID, FieldID: 100, IndexID: 5001, IndexName: "idx_f1"},
				{CollectionID: collID, FieldID: 101, IndexID: 5002, IndexName: "idx_f2"},
			},
		}, nil).Once()
	node := &fakeHintNode{mix: mix}

	outer, err := parseIndexHintParams([]*commonpb.KeyValuePair{
		kv(IndexHintsKey, `["idx_unused_outer"]`),
		kv(IndexHintStrictKey, "true"),
	})
	require.NoError(t, err)

	// Both sub-requests override index_hints, so the unreferenced/unknown outer
	// strict default is never enforced, and both sub-requests share 1 ListIndexes RPC.
	res := newHintResolver(schema)
	for i, hintJSON := range []string{`["idx_f1"]`, `["idx_f2"]`} {
		subParams := []*commonpb.KeyValuePair{kv(IndexHintsKey, hintJSON)}
		sub, subErr := parseIndexHintParams(subParams)
		require.NoError(t, subErr)
		plan := planWithCols(&planpb.ColumnInfo{FieldId: int64(100 + i)})
		require.NoError(t, res.applyHybridSubSearch(context.Background(), node, collID, plan, outer, sub, subParams, nil))
		require.Len(t, plan.GetPlanOptions().GetIndexHints(), 1)
	}
	require.NoError(t, res.validateHybridOuterInherited(context.Background(), node, collID, outer))

	// B.8(c): Outer index_hints=["idx_f2"], index_hint_strict=false;
	// SubReq 0 sets index_hint_strict=true on f1 == 1; SubReq 1 inherits outer
	// (strict=false) on f2 == 1. outerInheritedCols must include SubReq 1's f2
	// so validateHybridOuterInherited succeeds!
	outerNonStrict, err := parseIndexHintParams([]*commonpb.KeyValuePair{
		kv(IndexHintsKey, `["idx_f2"]`),
		kv(IndexHintStrictKey, "false"),
	})
	require.NoError(t, err)
	sub0Strict, err := parseIndexHintParams([]*commonpb.KeyValuePair{
		kv(IndexHintStrictKey, "true"),
	})
	require.NoError(t, err)
	sub1Inherit, err := parseIndexHintParams(nil)
	require.NoError(t, err)

	resMixed := &hintResolver{
		schema:     schema,
		fetched:    true,
		colIndexes: res.colIndexes,
	}
	plan0 := planWithCols(&planpb.ColumnInfo{FieldId: 100})
	plan1 := planWithCols(&planpb.ColumnInfo{FieldId: 101})
	require.NoError(t, resMixed.applyHybridSubSearch(context.Background(), node, collID, plan0, outerNonStrict, sub0Strict, nil, nil))
	require.NoError(t, resMixed.applyHybridSubSearch(context.Background(), node, collID, plan1, outerNonStrict, sub1Inherit, nil, nil))
	require.NoError(t, resMixed.validateHybridOuterInherited(context.Background(), node, collID, outerNonStrict))

	// When neither inheriting sub-request references f2, strict outer check fails.
	resUnref := &hintResolver{
		schema:     schema,
		fetched:    true,
		colIndexes: res.colIndexes,
	}
	require.NoError(t, resUnref.applyHybridSubSearch(context.Background(), node, collID, plan0, outerNonStrict, sub0Strict, nil, nil))
	require.NoError(t, resUnref.applyHybridSubSearch(context.Background(), node, collID, plan0, outerNonStrict, sub1Inherit, nil, nil))
	err = resUnref.validateHybridOuterInherited(context.Background(), node, collID, outerNonStrict)
	assert.ErrorIs(t, err, merr.ErrParameterInvalid)
}

func TestIterativeFilterAndIndexHintsConflict(t *testing.T) {
	paramtable.Init()
	const collID = int64(123)
	schema := &schemapb.CollectionSchema{
		Name: "test_hint_conflict_collection",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "scalar", DataType: schemapb.DataType_Int64},
			{FieldID: 102, Name: "vec", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "2"}}},
		},
	}
	schemaInfo := mustNewSchemaInfo(schema)

	phBytes := func() []byte {
		vec := make([]byte, 8)
		binary.LittleEndian.PutUint32(vec[0:4], math.Float32bits(0.1))
		binary.LittleEndian.PutUint32(vec[4:8], math.Float32bits(0.2))
		phg := &commonpb.PlaceholderGroup{
			Placeholders: []*commonpb.PlaceholderValue{{
				Tag:    "$0",
				Type:   commonpb.PlaceholderType_FloatVector,
				Values: [][]byte{vec},
			}},
		}
		raw, err := proto.Marshal(phg)
		require.NoError(t, err)
		return raw
	}()

	mix := mocks.NewMockMixCoordClient(t)
	mix.EXPECT().ListIndexes(mock.Anything, mock.Anything).Return(&indexpb.ListIndexesResponse{
		Status: merr.Success(),
		IndexInfos: []*indexpb.IndexInfo{
			{CollectionID: collID, FieldID: 101, IndexID: 9001, IndexName: "idx_scalar"},
			{CollectionID: collID, FieldID: 101, IndexID: 9002, IndexName: "idx_iterative_filter"},
		},
	}, nil).Maybe()
	node := &fakeHintNode{mix: mix}

	newPlainSearchTask := func(searchParams []*commonpb.KeyValuePair) *SearchTask {
		return &SearchTask{
			ctx: context.Background(),
			SearchRequest: &internalpb.SearchRequest{
				Base:         &commonpb.MsgBase{MsgType: commonpb.MsgType_Search},
				CollectionID: collID,
				Nq:           1,
			},
			request: &milvuspb.SearchRequest{
				CollectionName: schema.Name,
				Dsl:            "scalar == 1",
				DslType:        commonpb.DslType_BoolExprV1,
				Nq:             1,
				SearchParams:   searchParams,
				SearchInput:    &milvuspb.SearchRequest_PlaceholderGroup{PlaceholderGroup: phBytes},
			},
			schema: schemaInfo,
			node:   node,
			tr:     timerecord.NewTimeRecorder("test"),
		}
	}

	// 1. Plain search: top-level hints="iterative_filter" + index_hints -> rejected.
	err := newPlainSearchTask([]*commonpb.KeyValuePair{
		kv(AnnsFieldKey, "vec"),
		kv(TopKKey, "5"),
		kv(common.MetricTypeKey, metric.L2),
		kv(common.HintsKey, iterativeFilterKey),
		kv(IndexHintsKey, `["idx_scalar"]`),
	}).initSearchRequest(context.Background())
	require.ErrorIs(t, err, merr.ErrParameterInvalid)
	assert.Contains(t, err.Error(), "index_hints cannot be combined with iterative_filter hint")

	// 2. Plain search: nested params hints="iterative_filter" + index_hints -> rejected.
	err = newPlainSearchTask([]*commonpb.KeyValuePair{
		kv(AnnsFieldKey, "vec"),
		kv(TopKKey, "5"),
		kv(common.MetricTypeKey, metric.L2),
		kv(ParamsKey, `{"nprobe": 8, "hints": "iterative_filter", "index_hints": ["idx_scalar"]}`),
	}).initSearchRequest(context.Background())
	require.ErrorIs(t, err, merr.ErrParameterInvalid)
	assert.Contains(t, err.Error(), "index_hints cannot be combined with iterative_filter hint")

	// 3. Index named "idx_iterative_filter" without hints="iterative_filter" must succeed!
	require.NoError(t, newPlainSearchTask([]*commonpb.KeyValuePair{
		kv(AnnsFieldKey, "vec"),
		kv(TopKKey, "5"),
		kv(common.MetricTypeKey, metric.L2),
		kv(ParamsKey, `{"nprobe": 8, "index_hints": ["idx_iterative_filter"]}`),
	}).initSearchRequest(context.Background()))

	// 4. HybridSearch: inherited outer index_hints + sub-request hints="iterative_filter" -> rejected;
	//    sub-request clearing index_hints=[] + hints="iterative_filter" -> succeeds.
	newHybridTask := func(subHintKV *commonpb.KeyValuePair) *SearchTask {
		subParams := []*commonpb.KeyValuePair{
			kv(AnnsFieldKey, "vec"),
			kv(TopKKey, "5"),
			kv(common.MetricTypeKey, metric.L2),
			kv(ParamsKey, `{"nprobe": 8}`),
			kv(common.HintsKey, iterativeFilterKey),
		}
		if subHintKV != nil {
			subParams = append(subParams, subHintKV)
		}
		return &SearchTask{
			ctx: context.Background(),
			SearchRequest: &internalpb.SearchRequest{
				Base:         &commonpb.MsgBase{MsgType: commonpb.MsgType_Search},
				CollectionID: collID,
				IsAdvanced:   true,
				Nq:           1,
			},
			request: &milvuspb.SearchRequest{
				CollectionName: schema.Name,
				Nq:             1,
				SearchParams: []*commonpb.KeyValuePair{
					kv(RankTypeKey, "rrf"),
					kv(ParamsKey, `{"k": 10}`),
					kv(LimitKey, "5"),
					kv(RoundDecimalKey, "-1"),
					kv(IndexHintsKey, `["idx_scalar"]`),
				},
				SubReqs: []*milvuspb.SubSearchRequest{{
					Dsl:              "scalar == 1",
					DslType:          commonpb.DslType_BoolExprV1,
					Nq:               1,
					PlaceholderGroup: phBytes,
					SearchParams:     subParams,
				}},
			},
			schema: schemaInfo,
			node:   node,
			tr:     timerecord.NewTimeRecorder("test"),
		}
	}

	err = newHybridTask(nil).initAdvancedSearchRequest(context.Background())
	require.ErrorIs(t, err, merr.ErrParameterInvalid)
	assert.Contains(t, err.Error(), "index_hints cannot be combined with iterative_filter hint")

	require.NoError(t, newHybridTask(kv(IndexHintsKey, "[]")).initAdvancedSearchRequest(context.Background()))
}

func TestApplyIndexHintCoordinatorFailure(t *testing.T) {
	plan := planWithCols(&planpb.ColumnInfo{FieldId: 100})
	params := []*commonpb.KeyValuePair{
		{Key: IndexHintsKey, Value: `["idx_a"]`},
		{Key: IndexHintStrictKey, Value: "true"},
	}
	mix := mocks.NewMockMixCoordClient(t)
	mix.EXPECT().ListIndexes(mock.Anything, mock.Anything).
		Return(nil, merr.ErrServiceNotReady).Once()
	node := &fakeHintNode{mix: mix}

	err := applyIndexHint(context.Background(), node, 1, nil, plan, params)
	require.Error(t, err)
	assert.True(t, errors.Is(err, merr.ErrServiceNotReady),
		"the coordinator's retriable code must survive")

	fallback := []*commonpb.KeyValuePair{{Key: IndexHintsKey, Value: `["idx_a"]`}}
	mix.EXPECT().ListIndexes(mock.Anything, mock.Anything).
		Return(nil, merr.ErrServiceNotReady).Once()
	assert.NoError(t, applyIndexHint(context.Background(), node, 1, nil, plan, fallback))
}
