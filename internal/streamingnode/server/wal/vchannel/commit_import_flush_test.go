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

package vchannel

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/messageack"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/moduleapi"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/utility"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/vchannel/segment"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/walsummary"
	"github.com/milvus-io/milvus/pkg/v3/proto/streamingpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/streaming/walimpls/impls/walimplstest"
)

func TestCommitImportFlushesEarlierGrowingSegmentsWhenRequested(t *testing.T) {
	for _, flush := range []bool{false, true} {
		name := "flush_false"
		if flush {
			name = "flush_true"
		}
		t.Run(name, func(t *testing.T) {
			ctx := context.Background()
			scheduler := &recordingVChannelScheduler{}
			lifecycle := segment.NewSegmentLifecycleWriter(nil, 1)
			var committed []int64
			patch := mockey.Mock(mockey.GetMethod(lifecycle, "CommitL1SegmentWithTransformStart")).To(func(_ context.Context, meta *streamingpb.SegmentAssignmentMeta, _ uint64) (*viewpb.DataVersion, error) {
				committed = append(committed, meta.GetSegmentId())
				return &viewpb.DataVersion{StreamingVersion: 1}, nil
			}).Build()
			defer patch.UnPatch()

			metas := map[int64]*streamingpb.SegmentAssignmentMeta{
				10: newMaterializationBlockerMeta(10, 40, false),
				20: newMaterializationBlockerMeta(20, 150, false),
			}
			for _, meta := range metas {
				meta.State = streamingpb.SegmentAssignmentState_SEGMENT_ASSIGNMENT_STATE_GROWING
			}
			summary := walsummary.NewManager(walsummary.ManagerConfig{})
			module, err := NewModule(ModuleConfig{
				PChannel: "p1", VChannel: "v1",
				VChannelMeta: &streamingpb.VChannelMeta{
					Vchannel: "v1", State: streamingpb.VChannelState_VCHANNEL_STATE_NORMAL,
					CollectionInfo: &streamingpb.CollectionInfoOfVChannel{CollectionId: 1, Partitions: []*streamingpb.PartitionInfoOfVChannel{
						{PartitionId: 1, State: streamingpb.PartitionState_PARTITION_STATE_NORMAL},
					}},
				},
				Segments: metas, SegmentLifecycle: lifecycle,
				Runtime: moduleapi.Runtime{Scheduler: scheduler},
			})
			require.NoError(t, err)

			b := message.NewCommitImportMessageBuilderV2().
				WithHeader(&message.CommitImportMessageHeader{
					JobId:               88,
					CollectionId:        1,
					CommitByCoordinator: true,
					Flush:               flush,
				}).
				WithBody(&message.CommitImportMessageBody{}).
				WithBroadcast([]string{"v1"}, message.OptBuildBroadcastAckSyncUp()).
				MustBuildBroadcast().
				WithBroadcastID(88)
			raw := b.SplitIntoMutableMessage()[0].WithTimeTick(100).
				WithLastConfirmed(walimplstest.NewTestMessageID(100)).
				IntoImmutableMessage(walimplstest.NewTestMessageID(101))

			tracker := messageack.NewTracker(utility.WALCheckpoint{}, nil, nil)
			owner := tracker.Track(raw)
			retained := owner.Clone()
			summary.ObserveMessage(ctx, raw)
			observed, observeErr := module.ObserveMessage(ctx, retained)
			require.NoError(t, observeErr)
			require.True(t, observed)
			retained.Release()
			owner.Release()

			if !flush {
				require.Empty(t, scheduler.tasks)
				require.Empty(t, committed)
				require.Equal(t, streamingpb.SegmentAssignmentState_SEGMENT_ASSIGNMENT_STATE_GROWING, module.segments[10].AssignmentMeta().GetState())
				return
			}
			for len(scheduler.tasks) > 0 {
				next := scheduler.tasks[0]
				scheduler.tasks = scheduler.tasks[1:]
				require.NoError(t, next.Execute(ctx))
			}
			require.Equal(t, []int64{10}, committed)
			require.Equal(t, streamingpb.SegmentAssignmentState_SEGMENT_ASSIGNMENT_STATE_GROWING, module.segments[20].AssignmentMeta().GetState())
		})
	}
}
