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

func TestTwoStageExplainTimingAndPrefetchWait(t *testing.T) {
	stage1 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Operators: []*internalpb.ExplainOperatorStats{{
				Kind:             internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER,
				Segments:         2,
				RowsIn:           1000,
				RowsOut:          80,
				Time:             &internalpb.ExplainTimeAccum{Count: 2, SumUs: 3000, MinUs: 1000, MaxUs: 2000},
				PrefetchWaitTime: &internalpb.ExplainTimeAccum{Count: 2, SumUs: 1200, MinUs: 400, MaxUs: 800},
				Conditions: []*internalpb.ExplainConditionStats{{
					ExprId:       1,
					FieldId:      101,
					Segments:     2,
					RowsIn:       1000,
					IdxScan:      1000,
					RowsOut:      80,
					EvalTime:     &internalpb.ExplainTimeAccum{Count: 2, SumUs: 1600, MinUs: 600, MaxUs: 1000},
					PrefetchTime: &internalpb.ExplainTimeAccum{Count: 2, SumUs: 5000, MinUs: 2000, MaxUs: 3000},
					Used: []*internalpb.ExplainIndexUseStats{{
						IndexId:      5001,
						Family:       "sort",
						Segments:     2,
						RowsIn:       1000,
						IdxScan:      1000,
						RowsOut:      80,
						EvalTime:     &internalpb.ExplainTimeAccum{Count: 2, SumUs: 1600, MinUs: 600, MaxUs: 1000},
						PrefetchTime: &internalpb.ExplainTimeAccum{Count: 2, SumUs: 5000, MinUs: 2000, MaxUs: 3000},
					}},
				}},
			}},
		},
	}

	// Stage 2 ran pre-filter on 2 sealed segments (reused Stage 1 whole-filter cache)
	// plus 1 cold growing segment merged associatively alongside stage1_filter.
	stage2SealedPre := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:       2,
			SealedSegments: 2,
			RowsTotal:      1000,
			Operators: []*internalpb.ExplainOperatorStats{
				{
					Kind:             internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
					Segments:         2,
					CachedSegments:   2,
					RowsIn:           1000,
					RowsOut:          80,
					Time:             &internalpb.ExplainTimeAccum{Count: 2, SumUs: 22, MinUs: 10, MaxUs: 12},
					PrefetchWaitTime: &internalpb.ExplainTimeAccum{Count: 2, SumUs: 0, MinUs: 0, MaxUs: 0},
				},
				{
					Kind:             internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
					Segments:         2,
					RowsIn:           80,
					RowsOut:          10,
					Time:             &internalpb.ExplainTimeAccum{Count: 2, SumUs: 3000, MinUs: 1200, MaxUs: 1800},
					PrefetchWaitTime: &internalpb.ExplainTimeAccum{Count: 2, SumUs: 300, MinUs: 0, MaxUs: 300},
				},
			},
		},
	}
	stage2Growing := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:        1,
			GrowingSegments: 1,
			RowsTotal:       500,
			Operators: []*internalpb.ExplainOperatorStats{
				{
					Kind:             internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
					Segments:         1,
					RowsIn:           500,
					RowsOut:          40,
					Time:             &internalpb.ExplainTimeAccum{Count: 1, SumUs: 600, MinUs: 600, MaxUs: 600},
					PrefetchWaitTime: &internalpb.ExplainTimeAccum{Count: 1, SumUs: 0, MinUs: 0, MaxUs: 0},
					Conditions: []*internalpb.ExplainConditionStats{{
						ExprId:          1,
						FieldId:         101,
						Segments:        1,
						RawScanSegments: 1,
						RowsIn:          500,
						RawScan:         500,
						RowsOut:         40,
						EvalTime:        &internalpb.ExplainTimeAccum{Count: 1, SumUs: 500, MinUs: 500, MaxUs: 500},
						PrefetchTime:    &internalpb.ExplainTimeAccum{Count: 1, SumUs: 0, MinUs: 0, MaxUs: 0},
						Reasons: []*internalpb.ExplainDeclineStats{{
							Reason:       "growing",
							Segments:     1,
							RowsIn:       500,
							RawScan:      500,
							RowsOut:      40,
							EvalTime:     &internalpb.ExplainTimeAccum{Count: 1, SumUs: 500, MinUs: 500, MaxUs: 500},
							PrefetchTime: &internalpb.ExplainTimeAccum{Count: 1, SumUs: 0, MinUs: 0, MaxUs: 0},
						}},
					}},
				},
				{
					Kind:             internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
					Segments:         1,
					RowsIn:           40,
					RowsOut:          10,
					Time:             &internalpb.ExplainTimeAccum{Count: 1, SumUs: 1500, MinUs: 1500, MaxUs: 1500},
					PrefetchWaitTime: &internalpb.ExplainTimeAccum{Count: 1, SumUs: 0, MinUs: 0, MaxUs: 0},
				},
			},
		},
	}

	merged := Merge(Merge(stage2SealedPre, stage1), stage2Growing)

	summary := Summarize([]*internalpb.ExecutionExplain{merged}, map[int64]LeafInfo{
		1: {Condition: "price > 10", Type: "range", FieldID: 101, Field: "price"},
	})
	require.Len(t, summary.Operators, 3)
	s1Op := summary.Operators[0]
	assert.Equal(t, "stage1_filter", s1Op.Operator)
	assert.Equal(t, &TimeStats{SumUs: 3000, MinUs: 1000, AvgUs: 1500, MaxUs: 2000}, s1Op.TimeUs)
	assert.Equal(t, &TimeStats{SumUs: 1200, MinUs: 400, AvgUs: 600, MaxUs: 800}, s1Op.PrefetchWaitTimeUs)
	require.Len(t, s1Op.Conditions, 1)
	assert.Equal(t, &TimeStats{SumUs: 1600, MinUs: 600, AvgUs: 800, MaxUs: 1000}, s1Op.Conditions[0].EvalTimeUs)
	assert.Equal(t, &TimeStats{SumUs: 5000, MinUs: 2000, AvgUs: 2500, MaxUs: 3000}, s1Op.Conditions[0].PrefetchTimeUs)

	fOp := summary.Operators[1]
	assert.Equal(t, "filter", fOp.Operator)
	assert.Equal(t, 2, fOp.CachedSegments)
	assert.Equal(t, &TimeStats{SumUs: 622, MinUs: 10, AvgUs: 207, MaxUs: 600}, fOp.TimeUs)
	assert.Nil(t, fOp.PrefetchWaitTimeUs)
	require.Len(t, fOp.Conditions, 1)
	assert.Equal(t, &TimeStats{SumUs: 500, MinUs: 500, AvgUs: 500, MaxUs: 500}, fOp.Conditions[0].EvalTimeUs)

	// Over-counted accumulator (Count > expectedDenom) is suppressed rather than emitted
	// with a mismatched denominator.
	assert.Nil(t, primaryTimeStats(&internalpb.ExplainTimeAccum{Count: 3, SumUs: 300, MinUs: 10, MaxUs: 250}, 2))

	// Zero-row sealed segments keep Stage 1 and Stage 2 as distinct operators via Merge.
	s1WithZeroRow := &internalpb.ExecutionExplain{
		Group: &internalpb.ExplainSegmentGroup{
			Operators: []*internalpb.ExplainOperatorStats{
				{
					Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER,
					Segments: 2,
					RowsIn:   100,
					RowsOut:  20,
					Time:     &internalpb.ExplainTimeAccum{Count: 2, SumUs: 502, MinUs: 2, MaxUs: 500},
					Conditions: []*internalpb.ExplainConditionStats{
						{
							ExprId:   1,
							FieldId:  101,
							Segments: 1,
							RowsIn:   100,
							RowsOut:  20,
							IdxScan:  100,
							EvalTime: &internalpb.ExplainTimeAccum{Count: 1, SumUs: 480, MinUs: 480, MaxUs: 480},
						},
					},
				},
			},
		},
	}
	s2WithZeroRow := &internalpb.ExecutionExplain{
		Group: &internalpb.ExplainSegmentGroup{
			Segments:       2,
			SealedSegments: 2,
			RowsTotal:      100,
			Operators: []*internalpb.ExplainOperatorStats{
				{
					Kind:           internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
					Segments:       2,
					CachedSegments: 1,
					RowsIn:         100,
					RowsOut:        20,
					Time:           &internalpb.ExplainTimeAccum{Count: 2, SumUs: 6, MinUs: 1, MaxUs: 5},
				},
			},
		},
	}
	mergedZeroRow := Merge(s2WithZeroRow, s1WithZeroRow)
	zeroRowSummary := Summarize([]*internalpb.ExecutionExplain{mergedZeroRow}, map[int64]LeafInfo{
		1: {Condition: "price > 10", Type: "range", FieldID: 101, Field: "price"},
	})
	require.Len(t, zeroRowSummary.Operators, 2)
	assert.Equal(t, "stage1_filter", zeroRowSummary.Operators[0].Operator)
	assert.Equal(t, &TimeStats{SumUs: 502, MinUs: 2, AvgUs: 251, MaxUs: 500}, zeroRowSummary.Operators[0].TimeUs)
	assert.Equal(t, "filter", zeroRowSummary.Operators[1].Operator)
	assert.Empty(t, zeroRowSummary.Operators[1].Conditions)
	assert.Equal(t, &TimeStats{SumUs: 6, MinUs: 1, AvgUs: 3, MaxUs: 5}, zeroRowSummary.Operators[1].TimeUs)
}

func TestAttachSegmentDetailMergeAndStage1Pairing(t *testing.T) {
	seg200 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:              1,
			SealedSegments:        1,
			RowsTotal:             400,
			OmittedSegmentDetails: 5,
			SegmentRefs: []*internalpb.ExplainSegmentRef{
				{SegmentId: 200, RowsTotal: 400},
			},
		},
	}
	AttachSegmentDetail(seg200, 200, false)
	// Child snapshot must not carry recursive refs/details/omitted counters; outer group resets omitted on single-seg attach only on child.
	seg200.Group.OmittedSegmentDetails = 2
	require.Len(t, seg200.GetGroup().GetSegmentDetails(), 1)
	assert.Empty(t, seg200.GetGroup().GetSegmentDetails()[0].GetGroup().GetSegmentRefs())
	assert.Empty(t, seg200.GetGroup().GetSegmentDetails()[0].GetGroup().GetSegmentDetails())
	assert.Zero(t, seg200.GetGroup().GetSegmentDetails()[0].GetGroup().GetOmittedSegmentDetails())

	seg100 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Segments:        1,
			GrowingSegments: 1,
			RowsTotal:       150,
		},
	}
	AttachSegmentDetail(seg100, 100, true)

	// Merge is commutative on SegmentDetails even when Operators is empty.
	ab := Merge(seg200, seg100)
	ba := Merge(seg100, seg200)
	require.Len(t, ab.GetGroup().GetSegmentDetails(), 2)
	require.Len(t, ba.GetGroup().GetSegmentDetails(), 2)
	assert.Equal(t, int64(100), ab.GetGroup().GetSegmentDetails()[0].GetSegmentId())
	assert.True(t, ab.GetGroup().GetSegmentDetails()[0].GetIsGrowing())
	assert.Equal(t, int64(200), ab.GetGroup().GetSegmentDetails()[1].GetSegmentId())
	assert.Equal(t, ab.GetGroup().GetSegmentDetails()[0].GetSegmentId(), ba.GetGroup().GetSegmentDetails()[0].GetSegmentId())
	assert.Equal(t, int64(2), ab.GetGroup().GetOmittedSegmentDetails())

	// AssembleHybridExplain derives exact top-level union from SegmentDetails even when SegmentRefs is absent.
	hSub0 := WrapSubSearch(0, []*internalpb.ExecutionExplain{seg200})
	hSub1 := WrapSubSearch(1, []*internalpb.ExecutionExplain{seg200, seg100})
	hSub0.SubSearches[0].Group.SegmentRefs = nil
	hSub1.SubSearches[0].Group.SegmentRefs = nil
	hAssembled := AssembleHybridExplain(hSub0, hSub1)
	require.NotNil(t, hAssembled)
	assert.Equal(t, int64(2), hAssembled.GetGroup().GetSegments())
	assert.Equal(t, int64(1), hAssembled.GetGroup().GetSealedSegments())
	assert.Equal(t, int64(1), hAssembled.GetGroup().GetGrowingSegments())
	assert.Equal(t, int64(550), hAssembled.GetGroup().GetRowsTotal())
	assert.Len(t, hAssembled.GetSubSearches()[0].GetGroup().GetSegmentDetails(), 1)
	assert.Len(t, hAssembled.GetSubSearches()[1].GetGroup().GetSegmentDetails(), 2)

	// Two-Stage Search per-segment pairing merges Stage 1 stage1_filter into matching sealed SegmentDetails via Merge.
	s1Seg1 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Operators: []*internalpb.ExplainOperatorStats{{
				Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER,
				Segments: 1,
				RowsIn:   1000,
				RowsOut:  50,
				Time:     &internalpb.ExplainTimeAccum{Count: 1, SumUs: 900, MinUs: 900, MaxUs: 900},
				Conditions: []*internalpb.ExplainConditionStats{{
					ExprId:   1,
					FieldId:  101,
					Segments: 1,
					RowsIn:   1000,
					IdxScan:  1000,
					RowsOut:  50,
					EvalTime: &internalpb.ExplainTimeAccum{Count: 1, SumUs: 850, MinUs: 850, MaxUs: 850},
					Used: []*internalpb.ExplainIndexUseStats{{
						IndexId:  501,
						Family:   "ngram",
						Segments: 1,
						RowsIn:   1000,
						IdxScan:  1000,
						RowsOut:  50,
						EvalTime: &internalpb.ExplainTimeAccum{Count: 1, SumUs: 850, MinUs: 850, MaxUs: 850},
					}},
				}},
			}},
		},
	}
	AttachSegmentDetail(s1Seg1, 301, false)
	s1Seg2 := &internalpb.ExecutionExplain{
		Version: 1,
		Group: &internalpb.ExplainSegmentGroup{
			Operators: []*internalpb.ExplainOperatorStats{{
				Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER,
				Segments: 1,
				RowsIn:   2000,
				RowsOut:  10,
				Time:     &internalpb.ExplainTimeAccum{Count: 1, SumUs: 4000, MinUs: 4000, MaxUs: 4000},
			}},
		},
	}
	AttachSegmentDetail(s1Seg2, 302, false)
	stage1Worker := Merge(s1Seg1, s1Seg2)

	// Stage 2 seg 301 kept pre-filter (cached), seg 302 switched to iterative_filter (no EXPLAIN_OP_FILTER).
	s2Seg1 := singleSegmentExplain(false, 1000,
		&internalpb.ExplainOperatorStats{
			Kind:           internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER,
			Segments:       1,
			CachedSegments: 1,
			RowsIn:         1000,
			RowsOut:        50,
			Time:           &internalpb.ExplainTimeAccum{Count: 1, SumUs: 5, MinUs: 5, MaxUs: 5},
		},
		&internalpb.ExplainOperatorStats{
			Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
			Segments: 1,
			RowsIn:   50,
			RowsOut:  10,
			Time:     &internalpb.ExplainTimeAccum{Count: 1, SumUs: 300, MinUs: 300, MaxUs: 300},
		},
	)
	AttachSegmentDetail(s2Seg1, 301, false)
	s2Seg2 := singleSegmentExplain(false, 2000,
		&internalpb.ExplainOperatorStats{
			Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH,
			Segments: 1,
			RowsIn:   2000,
			RowsOut:  20,
			Time:     &internalpb.ExplainTimeAccum{Count: 1, SumUs: 600, MinUs: 600, MaxUs: 600},
		},
		&internalpb.ExplainOperatorStats{
			Kind:     internalpb.ExplainOperatorKind_EXPLAIN_OP_ITERATIVE_FILTER,
			Segments: 1,
			RowsIn:   20,
			RowsOut:  5,
			Time:     &internalpb.ExplainTimeAccum{Count: 1, SumUs: 100, MinUs: 100, MaxUs: 100},
		},
	)
	AttachSegmentDetail(s2Seg2, 302, false)
	stage2Worker := Merge(s2Seg1, s2Seg2)

	paired := Merge(stage2Worker, stage1Worker)
	require.NotNil(t, paired)
	require.Len(t, paired.GetGroup().GetSegmentDetails(), 2)

	d301 := paired.GetGroup().GetSegmentDetails()[0].GetGroup()
	assert.Equal(t, int64(1), d301.GetSegments())
	assert.Equal(t, int64(1000), d301.GetRowsTotal())
	require.Len(t, d301.GetOperators(), 3)
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER, d301.GetOperators()[0].GetKind())
	assert.Equal(t, int64(900), d301.GetOperators()[0].GetTime().GetSumUs())
	require.Len(t, d301.GetOperators()[0].GetConditions(), 1)
	assert.Equal(t, int64(501), d301.GetOperators()[0].GetConditions()[0].GetUsed()[0].GetIndexId())
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_FILTER, d301.GetOperators()[1].GetKind())
	assert.Equal(t, int64(1), d301.GetOperators()[1].GetCachedSegments())

	d302 := paired.GetGroup().GetSegmentDetails()[1].GetGroup()
	assert.Equal(t, int64(1), d302.GetSegments())
	assert.Equal(t, int64(2000), d302.GetRowsTotal())
	require.Len(t, d302.GetOperators(), 3)
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_STAGE1_FILTER, d302.GetOperators()[0].GetKind())
	assert.Equal(t, int64(4000), d302.GetOperators()[0].GetTime().GetSumUs())
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_VECTOR_SEARCH, d302.GetOperators()[1].GetKind())
	assert.Equal(t, internalpb.ExplainOperatorKind_EXPLAIN_OP_ITERATIVE_FILTER, d302.GetOperators()[2].GetKind())
}
