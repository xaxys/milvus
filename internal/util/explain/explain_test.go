// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied. See the License for the
// specific language governing permissions and limitations
// under the License.

package explain

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
)

func TestMergeAlignsOperatorsByKindAcrossHeterogeneousShards(t *testing.T) {
	// Shard A runs pre-filter: filter -> mvcc -> vector_search
	shardA := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:       2,
			SealedSegments: 2,
			RowsTotal:      1000,
			Operators: []*internalpb.ExplainOperatorStats{
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
					Segments: 2,
					RowsIn:   1000,
					RowsOut:  80,
					Conditions: []*internalpb.ExplainConditionStats{{
						ExprId:   1,
						FieldId:  101,
						Segments: 2,
						RowsIn:   1000,
						IdxScan:  1000,
						RowsOut:  80,
						Used: []*internalpb.ExplainIndexUseStats{{
							IndexId:  501,
							Family:   "sort",
							Segments: 2,
							RowsIn:   1000,
							IdxScan:  1000,
							RowsOut:  80,
						}},
					}},
				},
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC,
					Segments: 2,
					RowsIn:   80,
					RowsOut:  80,
				},
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
					Segments: 2,
					RowsIn:   80,
					RowsOut:  20,
				},
			},
		},
	}

	// Shard B runs post-filter on 1 growing segment: mvcc -> vector_search -> iterative_filter
	shardB := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:        1,
			GrowingSegments: 1,
			RowsTotal:       500,
			Operators: []*internalpb.ExplainOperatorStats{
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC,
					Segments: 1,
					RowsIn:   500,
					RowsOut:  490,
				},
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
					Segments: 1,
					RowsIn:   490,
					RowsOut:  50,
				},
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_ITERATIVE_FILTER,
					Segments: 1,
					RowsIn:   50,
					RowsOut:  10,
					Conditions: []*internalpb.ExplainConditionStats{{
						ExprId:          1,
						FieldId:         101,
						Segments:        1,
						RawScanSegments: 1,
						RowsIn:          50,
						RawScan:         50,
						RowsOut:         10,
						Reasons: []*internalpb.ExplainDeclineStats{{
							Reason:   "growing",
							Segments: 1,
							RowsIn:   50,
							RawScan:  50,
							RowsOut:  10,
						}},
					}},
				},
			},
		},
	}

	merged := Merge(shardA, nil, shardB)
	require.NotNil(t, merged)
	g := merged.GetGroup()
	assert.Equal(t, int64(3), g.GetSegments())
	assert.Equal(t, int64(2), g.GetSealedSegments())
	assert.Equal(t, int64(1), g.GetGrowingSegments())
	assert.Equal(t, int64(1500), g.GetRowsTotal())

	// Global topological DAG order: filter(1) -> mvcc(3) -> vector_search(5) -> iterative_filter(7)
	// No duplicate mvcc or vector_search rows!
	require.Len(t, g.GetOperators(), 4)
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER, g.GetOperators()[0].GetKind())
	assert.Equal(t, int64(2), g.GetOperators()[0].GetSegments())
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC, g.GetOperators()[1].GetKind())
	assert.Equal(t, int64(3), g.GetOperators()[1].GetSegments())
	assert.Equal(t, int64(580), g.GetOperators()[1].GetRowsIn())
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH, g.GetOperators()[2].GetKind())
	assert.Equal(t, int64(3), g.GetOperators()[2].GetSegments())
	assert.Equal(t, int64(570), g.GetOperators()[2].GetRowsIn())
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_ITERATIVE_FILTER, g.GetOperators()[3].GetKind())
	assert.Equal(t, int64(1), g.GetOperators()[3].GetSegments())
}

func TestWrapSubSearchAndAssembleHybridExplainDeduplicatesAndStripsRefs(t *testing.T) {
	// Worker 1 is homogeneous (untracked: 2 sealed segments, 200 rows)
	w1 := &internalpb.ExecutionExplain{
		Version: 1,
		Group:   &internalpb.ExplainSegmentGroup{Segments: 2, SealedSegments: 2, RowsTotal: 200},
	}
	// Worker 2 has divergent sub-selections (tracked via SegmentRefs)
	w2Sub0 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:       1,
			SealedSegments: 1,
			RowsTotal:      100,
			SegmentRefs: []*internalpb.ExplainSegmentRef{
				{SegmentId: 10, RowsTotal: 100, IsGrowing: false},
			},
		},
	}
	w2Sub1 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:        2,
			SealedSegments:  1,
			GrowingSegments: 1,
			RowsTotal:       150,
			SegmentRefs: []*internalpb.ExplainSegmentRef{
				{SegmentId: 10, RowsTotal: 100, IsGrowing: false},
				{SegmentId: 11, RowsTotal: 50, IsGrowing: true},
			},
		},
	}

	sub0 := WrapSubSearch(0, []*internalpb.ExecutionExplain{w1, w2Sub0})
	sub1 := WrapSubSearch(1, []*internalpb.ExecutionExplain{w1, w2Sub1})
	assembled := AssembleHybridExplain(sub0, sub1)
	require.NotNil(t, assembled)
	// Exact union: 2 untracked sealed (200) + {seg10 sealed (100), seg11 growing (50)} = 4 segs (3 sealed, 1 growing, 350 rows)
	assert.Equal(t, int64(4), assembled.GetGroup().GetSegments())
	assert.Equal(t, int64(3), assembled.GetGroup().GetSealedSegments())
	assert.Equal(t, int64(1), assembled.GetGroup().GetGrowingSegments())
	assert.Equal(t, int64(350), assembled.GetGroup().GetRowsTotal())
	assert.Empty(t, assembled.GetGroup().GetSegmentRefs())
	for _, sub := range assembled.GetSubSearches() {
		assert.Empty(t, sub.GetGroup().GetSegmentRefs())
	}

	// Divergent untracked sub-searches (e.g., ignoreGrowing=true on sub0 vs false on sub1)
	// preserve Segments >= SealedSegments + GrowingSegments.
	uSub0 := WrapSubSearch(0, []*internalpb.ExecutionExplain{{
		Version: 1,
		Group:   &internalpb.ExplainSegmentGroup{Segments: 2, SealedSegments: 2, RowsTotal: 200},
	}})
	uSub1 := WrapSubSearch(1, []*internalpb.ExecutionExplain{{
		Version: 1,
		Group:   &internalpb.ExplainSegmentGroup{Segments: 2, SealedSegments: 1, GrowingSegments: 1, RowsTotal: 150},
	}})
	uAssembled := AssembleHybridExplain(uSub0, uSub1)
	assert.Equal(t, int64(3), uAssembled.GetGroup().GetSegments())
	assert.Equal(t, int64(2), uAssembled.GetGroup().GetSealedSegments())
	assert.Equal(t, int64(1), uAssembled.GetGroup().GetGrowingSegments())

	// Mixed pre-assembled node (Group != nil) + ungrouped WrapSubSearch nodes (Group == nil)
	// sums both shards into the top-level Group without dropping the ungrouped shard.
	mixed := AssembleHybridExplain(assembled, uSub0, uSub1)
	require.NotNil(t, mixed)
	assert.Equal(t, int64(7), mixed.GetGroup().GetSegments())
	assert.Equal(t, int64(5), mixed.GetGroup().GetSealedSegments())
	assert.Equal(t, int64(2), mixed.GetGroup().GetGrowingSegments())
	assert.Equal(t, int64(550), mixed.GetGroup().GetRowsTotal())
}

func TestTwoStageStage1FilterMergeAndTopologicalOrder(t *testing.T) {
	stage1Cold := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Operators: []*internalpb.ExplainOperatorStats{{
				Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER,
				Segments: 2,
				RowsIn:   1000,
				RowsOut:  80,
				Conditions: []*internalpb.ExplainConditionStats{{
					ExprId:   1,
					FieldId:  101,
					Segments: 2,
					RowsIn:   1000,
					IdxScan:  1000,
					RowsOut:  80,
					Used: []*internalpb.ExplainIndexUseStats{{
						IndexId:  5001,
						Family:   "sort",
						Segments: 2,
						RowsIn:   1000,
						IdxScan:  1000,
						RowsOut:  80,
					}},
				}},
			}},
		},
	}

	t.Run("pre-filter Stage 2 with intra-query sealed cache + cold growing segment", func(t *testing.T) {
		stage2Sealed := &internalpb.ExecutionExplain{
			Version: 1,
			Group: &internalpb.ExplainSegmentGroup{
				Segments:       2,
				SealedSegments: 2,
				RowsTotal:      1000,
				Operators: []*internalpb.ExplainOperatorStats{
					{
						Kind:           internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
						Segments:       2,
						CachedSegments: 2,
						RowsIn:         1000,
						RowsOut:        80,
					},
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC,
						Segments: 2,
						RowsIn:   80,
						RowsOut:  80,
					},
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
						Segments: 2,
						RowsIn:   80,
						RowsOut:  8,
					},
				},
			},
		}
		growingStage2 := &internalpb.ExecutionExplain{
			Version: 1,
			Group: &internalpb.ExplainSegmentGroup{
				Segments:        1,
				GrowingSegments: 1,
				RowsTotal:       200,
				Operators: []*internalpb.ExplainOperatorStats{
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
						Segments: 1,
						RowsIn:   200,
						RowsOut:  15,
						Conditions: []*internalpb.ExplainConditionStats{{
							ExprId:          1,
							FieldId:         101,
							Segments:        1,
							RawScanSegments: 1,
							RowsIn:          200,
							RawScan:         200,
							RowsOut:         15,
							Reasons: []*internalpb.ExplainDeclineStats{{
								Reason:   "growing",
								Segments: 1,
								RowsIn:   200,
								RawScan:  200,
								RowsOut:  15,
							}},
						}},
					},
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC,
						Segments: 1,
						RowsIn:   15,
						RowsOut:  15,
					},
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
						Segments: 1,
						RowsIn:   15,
						RowsOut:  2,
					},
				},
			},
		}

		merged := Merge(stage1Cold, stage2Sealed, growingStage2)
		assert.Equal(t, int64(3), merged.GetGroup().GetSegments())
		assert.Equal(t, int64(2), merged.GetGroup().GetSealedSegments())
		assert.Equal(t, int64(1), merged.GetGroup().GetGrowingSegments())
		assert.Equal(t, int64(1200), merged.GetGroup().GetRowsTotal())

		ops := merged.GetGroup().GetOperators()
		require.Len(t, ops, 4)
		assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER, ops[0].GetKind())
		assert.Equal(t, int64(2), ops[0].GetSegments())
		require.Len(t, ops[0].GetConditions(), 1)
		assert.Equal(t, int64(1000), ops[0].GetConditions()[0].GetIdxScan())

		assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER, ops[1].GetKind())
		assert.Equal(t, int64(3), ops[1].GetSegments())
		assert.Equal(t, int64(2), ops[1].GetCachedSegments())
		assert.Equal(t, int64(1200), ops[1].GetRowsIn())
		assert.Equal(t, int64(95), ops[1].GetRowsOut())
	})

	t.Run("post-filter Stage 2 switched to iterative_filter orders stage1_filter ahead of mvcc", func(t *testing.T) {
		stage2Iter := &internalpb.ExecutionExplain{
			Version: 1,
			Group: &internalpb.ExplainSegmentGroup{
				Segments:       2,
				SealedSegments: 2,
				RowsTotal:      1000,
				Operators: []*internalpb.ExplainOperatorStats{
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC,
						Segments: 2,
						RowsIn:   1000,
						RowsOut:  1000,
					},
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
						Segments: 2,
						RowsIn:   1000,
						RowsOut:  40,
					},
					{
						Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_ITERATIVE_FILTER,
						Segments: 2,
						RowsIn:   40,
						RowsOut:  10,
					},
				},
			},
		}

		merged := Merge(stage2Iter, stage1Cold)
		assert.Equal(t, int64(2), merged.GetGroup().GetSegments())
		assert.Equal(t, int64(1000), merged.GetGroup().GetRowsTotal())
		ops := merged.GetGroup().GetOperators()
		require.Len(t, ops, 4)
		assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER, ops[0].GetKind())
		assert.Equal(t, "stage1_filter", OperatorKindName(ops[0].GetKind()))
		assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_MVCC, ops[1].GetKind())
		assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH, ops[2].GetKind())
		assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_ITERATIVE_FILTER, ops[3].GetKind())
	})

	t.Run("stage1_filter + cached empty stage2 filter does not duplicate zero-segment AST tree", func(t *testing.T) {
		leaves := map[int64]LeafInfo{
			1: {Condition: "a == 1", Type: "equal", FieldID: 101, Field: "a"},
		}
		asts := map[int]PlanAST{
			-1: {DocAST: &ExprAST{ExprID: 1}},
		}
		stage2Cached := &internalpb.ExecutionExplain{
			Version: 1,
			Group: &internalpb.ExplainSegmentGroup{
				Segments:       2,
				SealedSegments: 2,
				RowsTotal:      1000,
				Operators: []*internalpb.ExplainOperatorStats{{
					Kind:           internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
					Segments:       2,
					CachedSegments: 2,
					RowsIn:         1000,
					RowsOut:        80,
				}},
			},
		}
		summary := SummarizeWithSubSearches([]*internalpb.ExecutionExplain{Merge(stage1Cold, stage2Cached)}, leaves, nil, asts)
		require.Len(t, summary.Operators, 2)
		assert.Equal(t, "stage1_filter", summary.Operators[0].Operator)
		require.Len(t, summary.Operators[0].Conditions, 1)
		assert.Equal(t, "filter", summary.Operators[1].Operator)
		assert.Equal(t, 2, summary.Operators[1].CachedSegments)
		assert.Empty(t, summary.Operators[1].Conditions)
	})
}
