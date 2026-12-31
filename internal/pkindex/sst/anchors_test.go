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

package sst

import (
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/pkindex"
	"github.com/milvus-io/milvus/internal/pkindex/codec"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func TestWriterOptionsAnchorsAndSeekGE(t *testing.T) {
	dir := t.TempDir()
	w, err := NewWriter(dir, ID(42), WithNoFilter(), WithBlockSize(32*1024), WithAnchorCollector())
	require.NoError(t, err)

	// 200,100 Int64 keys * 24 B = ~4.8 MiB > 4 * 1 MiB default anchor stride.
	for i := int64(-100); i < 200000; i++ {
		require.NoError(t, w.Add(codec.EncodeInt64PK(i), nil))
	}
	info, err := w.Close()
	require.NoError(t, err)
	require.Equal(t, int64(200100), info.NumEntries)

	path := filepath.Join(dir, FileName(42))
	r, err := OpenReader(path, nil, ExpectSize(info.Size))
	require.NoError(t, err)
	defer r.Close()

	anchors, err := r.Anchors()
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(anchors), 4)
	for i := 1; i < len(anchors); i++ {
		require.Less(t, Comparer.Compare(anchors[i-1].Key, anchors[i].Key), 0)
	}

	splits := PlanRangeSplits(anchors, 4)
	require.Len(t, splits, 3)
	for i := 1; i < len(splits); i++ {
		require.Less(t, Comparer.Compare(splits[i-1], splits[i]), 0)
	}

	// Verify SeekGE partitions the entire table with zero gaps and zero overlaps.
	ranges := make([][2][]byte, len(splits)+1)
	for i := range ranges {
		if i > 0 {
			ranges[i][0] = splits[i-1]
		}
		if i < len(splits) {
			ranges[i][1] = splits[i]
		}
	}
	var total int64
	for _, rg := range ranges {
		it, err := r.NewIter()
		require.NoError(t, err)
		var ok bool
		if len(rg[0]) == 0 {
			ok = it.First()
		} else {
			ok = it.SeekGE(rg[0])
		}
		for ; ok; ok = it.Next() {
			if len(rg[1]) > 0 && Comparer.Compare(it.Key(), rg[1]) >= 0 {
				break
			}
			total++
		}
		require.NoError(t, it.Error())
		require.NoError(t, it.Close())
	}
	require.Equal(t, info.NumEntries, total)
}

func TestAnchorCollectorRelaxesClusteredLongPrefixAndCapsSize(t *testing.T) {
	dir := t.TempDir()
	w, err := NewWriter(dir, ID(7), WithNoFilter(), WithBlockSize(32*1024), WithAnchorCollector())
	require.NoError(t, err)

	// 15,000 keys (~3 MiB) sharing an identical 180-byte prefix (exceeding 128 B
	// default truncation and absorbing >= 25% of table weight), followed by keys
	// with a distinct 180-byte prefix so truncation returns to 128 B afterwards.
	prefixA := strings.Repeat("a", 180)
	for i := range 15000 {
		require.NoError(t, w.Add(codec.EncodeVarcharPK(fmt.Sprintf("%s_%06d", prefixA, i)), nil))
	}
	prefixB := strings.Repeat("b", 180)
	for i := range 6000 {
		require.NoError(t, w.Add(codec.EncodeVarcharPK(fmt.Sprintf("%s_%06d", prefixB, i)), nil))
	}
	info, err := w.Close()
	require.NoError(t, err)

	r, err := OpenReader(filepath.Join(dir, FileName(7)), nil, ExpectSize(info.Size))
	require.NoError(t, err)
	defer r.Close()

	anchors, err := r.Anchors()
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(anchors), 3)
	require.LessOrEqual(t, len(encodeAnchors(anchors)), maxSerializedAnchorsBytes)

	hasRelaxedA := false
	hasCompactB := false
	for i, a := range anchors {
		if i > 0 {
			require.Less(t, Comparer.Compare(anchors[i-1].Key, a.Key), 0)
		}
		if len(a.Key) > maxAnchorKeyBytes && bytesHasPrefix(a.Key, prefixA[:maxAnchorKeyBytes]) {
			hasRelaxedA = true
		}
		if len(a.Key) == maxAnchorKeyBytes && string(a.Key) == prefixB[:maxAnchorKeyBytes] {
			hasCompactB = true
		}
	}
	require.True(t, hasRelaxedA, "clustered >128B prefix must relax anchor key past 128B")
	require.True(t, hasCompactB, "distinct prefix after clustered region must return to compact 128B truncation")
}

func bytesHasPrefix(b []byte, prefix string) bool {
	return len(b) >= len(prefix) && string(b[:len(prefix)]) == prefix
}

func TestPlanRangeSplitsExactIntegerArithmetic(t *testing.T) {
	// Near-MaxInt64 weights verify bits.Mul64 128-bit comparison avoids both
	// int64 multiplication overflow and float64 mantissa rounding drift.
	w := int64(math.MaxInt64 / 8)
	anchors := []Anchor{
		{Key: []byte(""), WeightBytes: w},
		{Key: []byte("a"), WeightBytes: w},
		{Key: []byte("b"), WeightBytes: w},
		{Key: []byte("c"), WeightBytes: w},
	}
	splits := PlanRangeSplits(anchors, 4)
	require.Equal(t, [][]byte{[]byte("a"), []byte("b"), []byte("c")}, splits)
	for _, s := range splits {
		require.NotEmpty(t, s)
	}
	require.Nil(t, PlanRangeSplits(anchors, 1))
	require.Nil(t, PlanRangeSplits([]Anchor{{Key: []byte("only"), WeightBytes: 100}}, 4))

	// Skewed weight: first anchor holds 60%, remaining split cleanly across slots.
	skewed := []Anchor{
		{Key: []byte("k0"), WeightBytes: 60},
		{Key: []byte("k1"), WeightBytes: 20},
		{Key: []byte("k2"), WeightBytes: 10},
		{Key: []byte("k3"), WeightBytes: 10},
	}
	require.Equal(t, [][]byte{[]byte("k1"), []byte("k2")}, PlanRangeSplits(skewed, 4))

	// Two near-equal anchors (49/51) must split at the second anchor instead of
	// collapsing into a single 100% range.
	twoAnchors := []Anchor{
		{Key: []byte(""), WeightBytes: 49},
		{Key: []byte("b"), WeightBytes: 51},
	}
	require.Equal(t, [][]byte{[]byte("b")}, PlanRangeSplits(twoAnchors, 2))
}

func TestMarkPebbleErrPreservesExistingCategories(t *testing.T) {
	unavail := errors.Mark(errors.New("s3 timeout"), pkindex.ErrUnavailable)
	require.True(t, errors.Is(MarkPebbleErr(unavail), pkindex.ErrUnavailable))
	require.False(t, errors.Is(MarkPebbleErr(unavail), pkindex.ErrIO))

	corrupt := errors.Mark(errors.New("bad crc"), pkindex.ErrCorrupted)
	require.True(t, errors.Is(MarkPebbleErr(corrupt), pkindex.ErrCorrupted))

	milvusErr := merr.WrapErrServiceUnavailable("retryable")
	require.True(t, errors.Is(MarkPebbleErr(milvusErr), merr.ErrServiceUnavailable))

	plain := fmt.Errorf("plain disk error")
	require.True(t, errors.Is(MarkPebbleErr(plain), pkindex.ErrIO))
}
