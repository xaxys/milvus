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

#pragma once

#include <cstdint>

namespace milvus::exec {

// Why a candidate index was not usable for one leaf (or why evaluation
// bypassed storage scan). Gate rejection reasons are ordered by gate
// specificity so later-gate declines compare higher directly. Shared directly
// by IndexPathSelection, expression nodes, and ExecutionExplainRecorder.
enum class DeclineReason : uint8_t {
    None = 0,
    // Nothing to choose from: the field carries no index entry on this segment.
    NoIndexOnField,
    IndexUnusable,
    Cached,
    SchemaNotNullable,
    ConstantFolded,
    Growing,
    FlatJsonRequired,
    // The index covers a different JSON path than the leaf asks for.
    JsonPathNotCovered,
    // The index cannot serve this kind of predicate at all (family capability).
    CapabilityMismatch,
    // The index serves predicates of another value type.
    ValueTypeMismatch,
    // The index returns a superset and the leaf cannot refine it.
    CandidatesNeedRefine,
    // The index refused this literal (for example NGRAM shorter than min_gram).
    LiteralNotSupported,
    // A hinted index for this field/path was not loaded on the segment.
    HintedIndexNotSelected,
};

inline const char*
ToString(DeclineReason reason) {
    switch (reason) {
        case DeclineReason::NoIndexOnField:
            return "no_index_on_field";
        case DeclineReason::JsonPathNotCovered:
            return "json_path_not_covered";
        case DeclineReason::CapabilityMismatch:
            return "capability_mismatch";
        case DeclineReason::ValueTypeMismatch:
            return "value_type_mismatch";
        case DeclineReason::CandidatesNeedRefine:
            return "candidate_needs_refine";
        case DeclineReason::LiteralNotSupported:
            return "literal_not_supported";
        case DeclineReason::HintedIndexNotSelected:
            return "hinted_index_not_selected";
        case DeclineReason::FlatJsonRequired:
            return "flat_json_required";
        case DeclineReason::IndexUnusable:
            return "index_unusable";
        case DeclineReason::Cached:
            return "cached";
        case DeclineReason::SchemaNotNullable:
            return "schema_not_nullable";
        case DeclineReason::ConstantFolded:
            return "constant_folded";
        case DeclineReason::Growing:
            return "growing";
        case DeclineReason::None:
        default:
            return "none";
    }
}

}  // namespace milvus::exec
