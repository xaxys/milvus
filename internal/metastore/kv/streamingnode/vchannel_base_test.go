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

package streamingnode

import (
	"context"
	"testing"

	"github.com/bytedance/mockey"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	etcdkv "github.com/milvus-io/milvus/internal/kv/etcd"
	kvfactory "github.com/milvus-io/milvus/internal/util/dependency/kv"
	"github.com/milvus-io/milvus/pkg/v3/kv"
	"github.com/milvus-io/milvus/pkg/v3/proto/streamingpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

type channelLookupKV struct {
	kv.MetaKv
	prefix string
}

func (k *channelLookupKV) LoadWithPrefix(ctx context.Context, prefix string) ([]string, []string, error) {
	k.prefix = prefix
	return k.MetaKv.LoadWithPrefix(ctx, prefix)
}

func TestGetVChannelScopesRecoveryRead(t *testing.T) {
	ctx := t.Context()
	client, _ := kvfactory.GetEtcdAndPath()
	store := &channelLookupKV{MetaKv: etcdkv.NewEtcdKV(client, "qv-lookup-"+uuid.NewString())}
	t.Cleanup(func() { require.NoError(t, store.RemoveWithPrefix(context.Background(), "")) })
	catalog := NewCataLog(store)
	// v10 shares the byte prefix of v1. Neither its metadata nor its
	// schema should affect the lookup, even when corrupted.
	require.NoError(t, store.Save(ctx, buildVChannelKey("p1", "v10"), "bad base"))
	require.NoError(t, store.Save(ctx, buildVChannelSchemaKey("p1", "v10", 1), "bad schema"))
	missing, err := catalog.GetVChannel(ctx, "p1", "v1")
	require.NoError(t, err)
	require.Nil(t, missing)
	require.Equal(t, buildVChannelKey("p1", "v1"), store.prefix)

	base, err := proto.Marshal(&streamingpb.VChannelMeta{
		Vchannel: "v1", CheckpointTimeTick: 100, CollectionInfo: &streamingpb.CollectionInfoOfVChannel{CollectionId: 1},
	})
	require.NoError(t, err)
	require.NoError(t, store.Save(ctx, buildVChannelKey("p1", "v1"), string(base)))
	for _, tick := range []uint64{100, 20, 101} {
		body, err := proto.Marshal(&streamingpb.CollectionSchemaOfVChannel{CheckpointTimeTick: tick})
		require.NoError(t, err)
		require.NoError(t, store.Save(ctx, buildVChannelSchemaKey("p1", "v1", tick), string(body)))
	}
	got, err := catalog.GetVChannel(ctx, "p1", "v1")
	require.NoError(t, err)
	require.Equal(t, "v1", got.GetVchannel())
	schemas := got.GetCollectionInfo().GetSchemas()
	require.Len(t, schemas, 2)
	require.EqualValues(t, 20, schemas[0].CheckpointTimeTick)
	require.EqualValues(t, 100, schemas[1].CheckpointTimeTick)
	require.NoError(t, store.Save(ctx, buildVChannelSchemaKey("p1", "v1", 20), "bad schema"))
	_, err = catalog.GetVChannel(ctx, "p1", "v1")
	require.Error(t, err)
}

func TestGetVChannelBase(t *testing.T) {
	ctx := t.Context()
	client, _ := kvfactory.GetEtcdAndPath()
	kv := etcdkv.NewEtcdKV(client, "qv-l0-base-"+uuid.NewString())
	t.Cleanup(func() { require.NoError(t, kv.RemoveWithPrefix(context.Background(), "")) })
	catalog := NewCataLog(kv)
	base, err := catalog.GetVChannelBase(ctx, "p1", "v1")
	require.NoError(t, err)
	require.Nil(t, base)
	data, err := proto.Marshal(&streamingpb.VChannelMeta{Vchannel: "v1", TransformMaterializedTimeTick: 300})
	require.NoError(t, err)
	require.NoError(t, kv.Save(ctx, buildVChannelKey("p1", "v1"), string(data)))
	// The single-key read must neither list nor parse historical schemas.
	require.NoError(t, kv.Save(ctx, buildVChannelSchemaKey("p1", "v1", 1), "corrupt schema"))
	base, err = catalog.GetVChannelBase(ctx, "p1", "v1")
	require.NoError(t, err)
	require.EqualValues(t, 300, base.GetTransformMaterializedTimeTick())
	require.Empty(t, base.GetCollectionInfo().GetSchemas())
	require.NoError(t, kv.Save(ctx, buildVChannelKey("p1", "v1"), "corrupt base"))
	_, err = catalog.GetVChannelBase(ctx, "p1", "v1")
	require.ErrorIs(t, err, merr.ErrDataIntegrity)
	require.NoError(t, kv.Save(ctx, buildVChannelKey("p1", "other"), string(data)))
	_, err = catalog.GetVChannelBase(ctx, "p1", "other")
	require.ErrorIs(t, err, merr.ErrDataIntegrity)
	failure := merr.WrapErrServiceUnavailableMsg("injected read failure")
	read := mockey.Mock(mockey.GetMethod(kv, "Load")).Return("", failure).Build()
	defer read.UnPatch()
	_, err = catalog.GetVChannelBase(ctx, "p1", "v1")
	require.ErrorIs(t, err, failure)
}
