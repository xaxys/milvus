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
	"bytes"
	"encoding/binary"
	"math/bits"
	"sort"

	"github.com/cockroachdb/errors"
	"github.com/cockroachdb/pebble/sstable"

	"github.com/milvus-io/milvus/internal/pkindex"
)

const (
	// AnchorUserPropertyKey stores bounded range-split anchors inside Pebble's
	// Properties.UserProperties so callers can plan balanced key-range splits
	// without writing a separate sidecar stat file.
	AnchorUserPropertyKey = "pkindex.anchors.v1"

	anchorFormatVersion       = 1
	defaultAnchorStrideBytes  = int64(1 << 20) // 1 MiB (auto-doubles above maxAnchorsPerTable)
	maxAnchorsPerTable        = 512
	maxAnchorKeyBytes         = 128
	relaxedAnchorKeyBytes     = 4 * 1024
	maxSerializedAnchorsBytes = 64 * 1024
)

// Anchor records one sampled interval start key and the approximate byte weight
// of entries belonging to [Key, nextAnchor.Key).
type Anchor struct {
	Key         []byte
	WeightBytes int64
}

type anchorCollector struct {
	stride         int64
	intervalWeight int64
	totalWeight    int64
	anchors        []Anchor
}

func newAnchorCollector() *anchorCollector {
	return &anchorCollector{stride: defaultAnchorStrideBytes}
}

func (c *anchorCollector) Name() string { return AnchorUserPropertyKey }

func truncateAnchorKey(key []byte, limit int) []byte {
	if len(key) > limit {
		return key[:limit]
	}
	return key
}

func (c *anchorCollector) Add(key sstable.InternalKey, value []byte) error {
	entryWeight := int64(len(key.UserKey) + len(value) + 16)
	c.totalWeight += entryWeight
	if len(c.anchors) > 0 && c.intervalWeight < c.stride {
		c.anchors[len(c.anchors)-1].WeightBytes += entryWeight
		c.intervalWeight += entryWeight
		return nil
	}
	sampled := truncateAnchorKey(key.UserKey, maxAnchorKeyBytes)
	if n := len(c.anchors); n > 0 {
		last := &c.anchors[n-1]
		cmp := Comparer.Compare(sampled, last.Key)
		// Locally relax truncation from 128 B to 4 KiB when a clustered long
		// prefix absorbs >= 25% of table weight, or while remaining inside an
		// already-relaxed 128 B prefix (preserving strict anchor monotonicity).
		if len(key.UserKey) > maxAnchorKeyBytes &&
			(cmp < 0 || (cmp == 0 && last.WeightBytes*4 >= c.totalWeight)) {
			sampled = truncateAnchorKey(key.UserKey, relaxedAnchorKeyBytes)
			cmp = Comparer.Compare(sampled, last.Key)
		}
		if cmp <= 0 {
			last.WeightBytes += entryWeight
			c.intervalWeight = entryWeight
			return nil
		}
	}
	c.anchors = append(c.anchors, Anchor{
		Key:         append([]byte(nil), sampled...),
		WeightBytes: entryWeight,
	})
	c.intervalWeight = entryWeight
	if len(c.anchors) > maxAnchorsPerTable {
		c.anchors = foldAnchorsInHalf(c.anchors)
		c.stride *= 2
	}
	return nil
}

func (c *anchorCollector) Finish(userProps map[string]string) error {
	if len(c.anchors) == 0 {
		return nil
	}
	anchors := c.anchors
	encoded := encodeAnchors(anchors)
	for len(encoded) > maxSerializedAnchorsBytes && len(anchors) > 1 {
		anchors = foldAnchorsInHalf(anchors)
		encoded = encodeAnchors(anchors)
	}
	userProps[AnchorUserPropertyKey] = string(encoded)
	return nil
}

func foldAnchorsInHalf(anchors []Anchor) []Anchor {
	if len(anchors) <= 1 {
		return anchors
	}
	folded := make([]Anchor, 0, (len(anchors)+1)/2)
	for i := 0; i < len(anchors); i += 2 {
		a := anchors[i]
		if i+1 < len(anchors) {
			a.WeightBytes += anchors[i+1].WeightBytes
		}
		folded = append(folded, a)
	}
	return folded
}

func encodeAnchors(anchors []Anchor) []byte {
	var buf []byte
	buf = append(buf, anchorFormatVersion)
	buf = binary.AppendUvarint(buf, uint64(len(anchors)))
	for _, a := range anchors {
		buf = binary.AppendUvarint(buf, uint64(len(a.Key)))
		buf = append(buf, a.Key...)
		w := max(int64(0), a.WeightBytes)
		buf = binary.AppendUvarint(buf, uint64(w))
	}
	return buf
}

func decodeAnchors(raw []byte) ([]Anchor, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	if raw[0] != anchorFormatVersion {
		return nil, errors.Mark(
			errors.Newf("unsupported sst anchor format version %d", raw[0]),
			pkindex.ErrCorrupted)
	}
	pos := 1
	count, n := binary.Uvarint(raw[pos:])
	if n <= 0 || count > maxAnchorsPerTable*4 {
		return nil, errors.Mark(errors.New("invalid sst anchor count"), pkindex.ErrCorrupted)
	}
	pos += n
	anchors := make([]Anchor, 0, count)
	for range count {
		keyLen, kn := binary.Uvarint(raw[pos:])
		if kn <= 0 || pos+kn > len(raw) || keyLen > uint64(len(raw)-(pos+kn)) {
			return nil, errors.Mark(errors.New("truncated sst anchor key"), pkindex.ErrCorrupted)
		}
		pos += kn
		key := append([]byte(nil), raw[pos:pos+int(keyLen)]...)
		pos += int(keyLen)
		weight, wn := binary.Uvarint(raw[pos:])
		if wn <= 0 {
			return nil, errors.Mark(errors.New("truncated sst anchor weight"), pkindex.ErrCorrupted)
		}
		pos += wn
		anchors = append(anchors, Anchor{Key: key, WeightBytes: int64(weight)})
	}
	if pos != len(raw) {
		return nil, errors.Mark(errors.New("trailing bytes in sst anchor property"), pkindex.ErrCorrupted)
	}
	return anchors, nil
}

// Anchors decodes the embedded range-split anchors from the table's
// UserProperties. Returns nil, nil when the table was written without
// WithAnchorCollector.
func (r *Reader) Anchors() ([]Anchor, error) {
	raw, ok := r.r.Properties.UserProperties[AnchorUserPropertyKey]
	if !ok || len(raw) == 0 {
		return nil, nil
	}
	return decodeAnchors([]byte(raw))
}

// geScaledWeight reports whether cumWeight * numRanges >= slot * totalWeight
// using exact 128-bit integer arithmetic so split selection is 100%
// deterministic across architectures without floating-point drift or overflow.
func geScaledWeight(cumWeight, numRanges, slot, totalWeight uint64) bool {
	lHi, lLo := bits.Mul64(cumWeight, numRanges)
	rHi, rLo := bits.Mul64(slot, totalWeight)
	if lHi != rHi {
		return lHi > rHi
	}
	return lLo >= rLo
}

// geMidpointWeight reports whether (2*cumWeight + anchorWeight) * numRanges >= 2 * slot * totalWeight,
// i.e. whether splitting at this anchor is at least as close to slot/numRanges
// as deferring to the next anchor, using exact multi-word integer arithmetic.
func geMidpointWeight(cumWeight, anchorWeight, numRanges, slot, totalWeight uint64) bool {
	hi1, lo1 := bits.Mul64(cumWeight, numRanges)
	hi2, lo2 := bits.Mul64(cumWeight+anchorWeight, numRanges)
	lLo, c1 := bits.Add64(lo1, lo2, 0)
	lHi, lTop := bits.Add64(hi1, hi2, c1)

	rHi1, rLo1 := bits.Mul64(slot, totalWeight)
	rLo, c2 := bits.Add64(rLo1, rLo1, 0)
	rHi, rTop := bits.Add64(rHi1, rHi1, c2)

	if lTop != rTop {
		return lTop > rTop
	}
	if lHi != rHi {
		return lHi > rHi
	}
	return lLo >= rLo
}

// PlanRangeSplits merges anchors from one or more SSTs and deterministically
// chooses up to numRanges-1 strictly increasing non-empty split boundary keys
// partitioning the total weight into balanced [start, end) ranges.
func PlanRangeSplits(anchors []Anchor, numRanges int) [][]byte {
	if numRanges <= 1 || len(anchors) == 0 {
		return nil
	}
	sorted := make([]Anchor, len(anchors))
	copy(sorted, anchors)
	sort.Slice(sorted, func(i, j int) bool {
		return Comparer.Compare(sorted[i].Key, sorted[j].Key) < 0
	})
	merged := make([]Anchor, 0, len(sorted))
	var totalWeight uint64
	for _, a := range sorted {
		w := max(int64(1), a.WeightBytes)
		totalWeight += uint64(w)
		if n := len(merged); n > 0 && bytes.Equal(merged[n-1].Key, a.Key) {
			merged[n-1].WeightBytes += w
		} else {
			merged = append(merged, Anchor{Key: a.Key, WeightBytes: w})
		}
	}
	if len(merged) <= 1 || totalWeight == 0 {
		return nil
	}
	ranges := uint64(numRanges)
	splits := make([][]byte, 0, numRanges-1)
	var cumWeight uint64
	slot := uint64(1)
	for i, a := range merged {
		w := uint64(a.WeightBytes)
		// Split boundaries must be strictly greater than the first key (and
		// never empty, since empty range_end denotes +inf).
		if i > 0 && len(a.Key) > 0 && geMidpointWeight(cumWeight, w, ranges, slot, totalWeight) {
			if len(splits) == 0 || Comparer.Compare(a.Key, splits[len(splits)-1]) > 0 {
				splits = append(splits, append([]byte(nil), a.Key...))
				if len(splits) >= numRanges-1 {
					break
				}
				slot = uint64(len(splits) + 1)
				for slot < ranges && geScaledWeight(cumWeight, ranges, slot, totalWeight) {
					slot++
				}
				if slot >= ranges {
					break
				}
			}
		}
		cumWeight += w
	}
	return splits
}
