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

package shard

import (
	"context"
	"testing"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/mocks/streamingnode/server/wal/interceptors/shard/mock_shards"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/shard/shards"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/streaming/walimpls/impls/rmq"
)

func TestShardInterceptorCommitImportFlush(t *testing.T) {
	buildCommitImportMsg := func(flush bool, tt uint64) message.MutableMessage {
		b := message.NewCommitImportMessageBuilderV2().
			WithHeader(&message.CommitImportMessageHeader{
				JobId:               77,
				CollectionId:        100,
				CommitByCoordinator: true,
				Flush:               flush,
			}).
			WithBody(&message.CommitImportMessageBody{}).
			WithBroadcast([]string{"by-dev-rootcoord-dml_0_100v0"}).
			MustBuildBroadcast().
			WithBroadcastID(1)
		return b.SplitIntoMutableMessage()[0].WithTimeTick(tt)
	}

	t.Run("append_does_not_flush", func(t *testing.T) {
		shardManager := mock_shards.NewMockShardManager(t)
		shardManager.EXPECT().Logger().Return(mlog.With()).Maybe()
		impl := &shardInterceptor{shardManager: shardManager}
		impl.initOpTable()

		msgID, err := impl.DoAppend(context.Background(), buildCommitImportMsg(false, 500), func(_ context.Context, _ message.MutableMessage) (message.MessageID, error) {
			return rmq.NewRmqID(10), nil
		})
		require.NoError(t, err)
		require.Equal(t, rmq.NewRmqID(10), msgID)
	})

	t.Run("delete_or_upsert_seals_growing_and_ignores_dropped_collection", func(t *testing.T) {
		shardManager := mock_shards.NewMockShardManager(t)
		shardManager.EXPECT().Logger().Return(mlog.With()).Maybe()
		shardManager.EXPECT().FlushAndFenceSegmentAllocUntil(int64(100), uint64(600)).Return(nil, nil).Once()
		impl := &shardInterceptor{shardManager: shardManager}
		impl.initOpTable()

		msgID, err := impl.DoAppend(context.Background(), buildCommitImportMsg(true, 600), func(_ context.Context, _ message.MutableMessage) (message.MessageID, error) {
			return rmq.NewRmqID(11), nil
		})
		require.NoError(t, err)
		require.Equal(t, rmq.NewRmqID(11), msgID)

		shardManager.EXPECT().FlushAndFenceSegmentAllocUntil(int64(100), mock.Anything).Return(nil, shards.ErrCollectionNotFound).Twice()
		msgID, err = impl.DoAppend(context.Background(), buildCommitImportMsg(true, 700), func(_ context.Context, _ message.MutableMessage) (message.MessageID, error) {
			return rmq.NewRmqID(12), nil
		})
		require.NoError(t, err)
		require.Equal(t, rmq.NewRmqID(12), msgID)

		// CDC secondary replay after DropCollection must also ignore ErrCollectionNotFound
		// instead of stalling pchannel replication with an unrecoverable error.
		primaryImm := buildCommitImportMsg(true, 700).WithLastConfirmed(rmq.NewRmqID(11)).IntoImmutableMessage(rmq.NewRmqID(12))
		replicated, err := message.NewReplicateMessage("primary-cluster", primaryImm.IntoImmutableMessageProto())
		require.NoError(t, err)
		wire := replicated.IntoMessageProto()
		replayMutable := message.NewMutableMessageBeforeAppend(wire.GetPayload(), wire.GetProperties()).WithTimeTick(701)
		msgID, err = impl.DoAppend(context.Background(), replayMutable, func(_ context.Context, _ message.MutableMessage) (message.MessageID, error) {
			return rmq.NewRmqID(13), nil
		})
		require.NoError(t, err)
		require.Equal(t, rmq.NewRmqID(13), msgID)
	})
}
