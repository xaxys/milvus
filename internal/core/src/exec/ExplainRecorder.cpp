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
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include "exec/ExplainRecorder.h"

#include <algorithm>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "pb/explain.pb.h"

namespace milvus::exec {

namespace {

std::string_view
DeclineReasonName(DeclineReason reason, bool is_growing) noexcept {
    switch (reason) {
        case DeclineReason::ConstantFolded:
            return "constant_folded";
        case DeclineReason::NoIndexOnField:
            return is_growing ? "growing" : "no_index";
        case DeclineReason::IndexUnusable:
        case DeclineReason::CandidatesNeedRefine:
        case DeclineReason::FlatJsonRequired:
            return "unusable";
        case DeclineReason::SchemaNotNullable:
            return "not_nullable";
        case DeclineReason::Cached:
            return "cached";
        case DeclineReason::ValueTypeMismatch:
            return "type_mismatch";
        case DeclineReason::JsonPathNotCovered:
            return "path_uncovered";
        case DeclineReason::CapabilityMismatch:
            return "unsupported_op";
        case DeclineReason::LiteralNotSupported:
            return "unsupported_literal";
        case DeclineReason::HintedIndexNotSelected:
            return "hint_mismatch";
        case DeclineReason::None:
            return "unknown";
    }
    return "unknown";
}

struct UsedKey {
    int64_t index_id{0};
    std::string family;
    std::string path;

    bool
    operator<(const UsedKey& other) const {
        if (index_id != other.index_id) {
            return index_id < other.index_id;
        }
        if (family != other.family) {
            return family < other.family;
        }
        return path < other.path;
    }
};

struct UsedAccum {
    int64_t idx_scan{0};
    int64_t raw_scan{0};
    int64_t element_hits{0};
};

void
SetTimeAccum(proto::explain::ExplainTimeAccum* dst, int64_t ns) {
    const int64_t clamped = std::max<int64_t>(0, ns);
    dst->set_count(1);
    dst->set_sum_ns(clamped);
    dst->set_min_ns(clamped);
    dst->set_max_ns(clamped);
}

}  // namespace

bool
ExplainRecorder::IsLeafSkipped(const LeafRecord& leaf) const noexcept {
    if (leaf.slot.expr_id == 0 || rows_total_ <= 0 || !leaf.eval_entered ||
        leaf.domain_state == DomainState::Empty) {
        return false;
    }
    return !leaf.slot.evaluated.load(std::memory_order_relaxed);
}

std::vector<proto::explain::ExplainOpStats*>
ExplainRecorder::PopulateOps(
    proto::explain::ExplainSegmentGroup* seg_group) const {
    std::vector<proto::explain::ExplainOpStats*> op_nodes;
    if (ops_.empty()) {
        return op_nodes;
    }
    op_nodes.resize(ops_.size(), nullptr);
    std::map<ExplainOp, int32_t> kind_ordinals;
    for (size_t i = 0; i < ops_.size(); ++i) {
        const auto& op = ops_[i];
        if (op.kind == proto::explain::EXPLAIN_OP_UNKNOWN) {
            continue;
        }
        auto* op_pb = seg_group->add_operators();
        op_pb->set_kind(op.kind);
        const int32_t ordinal = kind_ordinals[op.kind]++;
        if (ordinal > 0) {
            op_pb->set_ordinal(ordinal);
        }
        if (!op.domain.empty()) {
            op_pb->set_domain(op.domain);
        }
        op_pb->set_segments(1);
        if (op.cached.load(std::memory_order_relaxed)) {
            op_pb->set_cached_segments(1);
        }
        op_pb->set_rows_in(op.rows_in);
        op_pb->set_rows_out(op.rows_out);
        const int64_t raw_time_ns = std::max<int64_t>(
            0,
            op.time_ns.load(std::memory_order_relaxed) -
                op.delegated_out_ns.load(std::memory_order_relaxed));
        const int64_t raw_pw_ns = std::max<int64_t>(
            0, op.prefetch_wait_ns.load(std::memory_order_relaxed));
        const int64_t clamped_pw_ns = std::min(raw_time_ns, raw_pw_ns);
        SetTimeAccum(op_pb->mutable_time(), raw_time_ns);
        SetTimeAccum(op_pb->mutable_prefetch_wait_time(), clamped_pw_ns);
        op_nodes[i] = op_pb;
    }
    return op_nodes;
}

proto::explain::ExplainOpStats*
ExplainRecorder::ResolveParentOp(
    const LeafRecord& leaf,
    const std::vector<proto::explain::ExplainOpStats*>& op_nodes,
    proto::explain::ExplainSegmentGroup* seg_group,
    proto::explain::ExplainOpStats*& standalone_filter) const {
    if (!op_nodes.empty()) {
        int32_t step =
            leaf.op_step >= 0
                ? leaf.op_step
                : default_filter_step_.load(std::memory_order_relaxed);
        if (step >= 0 && static_cast<size_t>(step) < op_nodes.size() &&
            op_nodes[step] != nullptr) {
            return op_nodes[step];
        }
        for (auto* candidate : op_nodes) {
            if (candidate != nullptr &&
                candidate->kind() == proto::explain::EXPLAIN_OP_FILTER) {
                return candidate;
            }
        }
    }
    if (standalone_filter == nullptr) {
        standalone_filter = seg_group->add_operators();
        standalone_filter->set_kind(proto::explain::EXPLAIN_OP_FILTER);
        standalone_filter->set_segments(1);
        standalone_filter->set_rows_in(rows_total_);
    }
    return standalone_filter;
}

void
ExplainRecorder::PopulateCondition(int64_t expr_id,
                                   const LeafRecord& leaf,
                                   proto::explain::ExplainConditionStats* c_pb,
                                   int64_t& standalone_out) const {
    c_pb->set_expr_id(expr_id);
    c_pb->set_field_id(leaf.field_id);
    c_pb->set_segments(1);

    const int64_t rows_in = leaf.slot.rows_in.load(std::memory_order_relaxed);
    const int64_t rows_raw = leaf.slot.raw_scan.load(std::memory_order_relaxed);
    const int64_t rows_out = leaf.slot.rows_out.load(std::memory_order_relaxed);
    const int64_t phase1_idx =
        leaf.slot.phase1_idx_scan.load(std::memory_order_relaxed);

    int64_t cond_idx_scan = 0;
    int64_t cond_raw_scan = 0;
    int64_t cond_element_hits = 0;
    std::map<UsedKey, UsedAccum> used_map;
    std::map<std::string_view, int64_t> reason_raw_map;

    for (const auto& ap : leaf.paths) {
        const int64_t raw_scan =
            ap.has_operand_scan ? ap.operand_raw : rows_raw;
        const bool effective_used_index =
            ap.used_index &&
            !(ap.has_operand_scan && rows_in > 0 && ap.operand_idx == 0);
        const int64_t idx_scan =
            effective_used_index
                ? (ap.has_operand_scan
                       ? ap.operand_idx
                       : (phase1_idx > 0 ? phase1_idx : rows_in))
                : 0;

        cond_idx_scan = std::max(cond_idx_scan, idx_scan);
        cond_raw_scan = std::max(cond_raw_scan, raw_scan);
        cond_element_hits += ap.element_hits;

        if (effective_used_index) {
            UsedKey uk{ap.index_id, ap.family, ap.path};
            auto& u = used_map[uk];
            u.idx_scan = std::max(u.idx_scan, idx_scan);
            u.raw_scan = std::max(u.raw_scan, raw_scan);
            u.element_hits += ap.element_hits;
        } else {
            DeclineReason raw_reason = ap.decline_reason;
            if (raw_reason == DeclineReason::None && ap.used_index &&
                !effective_used_index) {
                raw_reason = DeclineReason::IndexUnusable;
            }
            if (auto reason_name = DeclineReasonName(raw_reason, is_growing_);
                !reason_name.empty()) {
                auto& r_raw = reason_raw_map[reason_name];
                r_raw = std::max(r_raw, raw_scan);
            }
        }
    }

    c_pb->set_rows_in(rows_in);
    c_pb->set_rows_out(rows_out);
    c_pb->set_idx_scan(cond_idx_scan);
    c_pb->set_raw_scan(cond_raw_scan);
    c_pb->set_element_hits(cond_element_hits);
    standalone_out = std::max(standalone_out, rows_out);

    const int64_t eval_ns = leaf.slot.eval_ns.load(std::memory_order_relaxed);
    const int64_t pf_ns = leaf.slot.prefetch_ns.load(std::memory_order_relaxed);
    const bool single_access_path =
        (used_map.size() + reason_raw_map.size()) == 1;
    const bool rows_recorded =
        leaf.slot.rows_recorded.load(std::memory_order_relaxed);
    const bool unmeasured_whole_filter_cache =
        !rows_recorded && rows_total_ > 0 &&
        leaf.domain_state != DomainState::Empty && used_map.empty() &&
        reason_raw_map.count("cached") == 1;
    const bool populate_sub_rows =
        single_access_path && !unmeasured_whole_filter_cache;

    if (expr_id != 0) {
        SetTimeAccum(c_pb->mutable_prefetch_time(), pf_ns);
        if (!unmeasured_whole_filter_cache) {
            SetTimeAccum(c_pb->mutable_eval_time(), eval_ns);
        }
    }

    for (const auto& [uk, u] : used_map) {
        auto* u_pb = c_pb->add_used();
        u_pb->set_index_id(uk.index_id);
        if (!uk.family.empty()) {
            u_pb->set_family(uk.family);
        }
        if (!uk.path.empty()) {
            u_pb->set_path(uk.path);
        }
        u_pb->set_segments(1);
        u_pb->set_idx_scan(u.idx_scan);
        u_pb->set_raw_scan(u.raw_scan);
        u_pb->set_element_hits(u.element_hits);
        if (populate_sub_rows) {
            u_pb->set_rows_segments(1);
            u_pb->set_rows_in(rows_in);
            u_pb->set_rows_out(rows_out);
            if (expr_id != 0) {
                SetTimeAccum(u_pb->mutable_eval_time(), eval_ns);
                SetTimeAccum(u_pb->mutable_prefetch_time(), pf_ns);
            }
        }
    }

    bool has_raw_fallback = false;
    for (const auto& [reason, r_raw] : reason_raw_map) {
        if (reason != "not_nullable" && reason != "constant_folded" &&
            (reason != "cached" || r_raw > 0)) {
            has_raw_fallback = true;
        }
        auto* r_pb = c_pb->add_reasons();
        r_pb->set_reason(reason.data(), reason.size());
        r_pb->set_segments(1);
        r_pb->set_raw_scan(r_raw);
        if (populate_sub_rows) {
            r_pb->set_rows_segments(1);
            r_pb->set_rows_in(rows_in);
            r_pb->set_rows_out(rows_out);
            if (expr_id != 0) {
                SetTimeAccum(r_pb->mutable_eval_time(), eval_ns);
                SetTimeAccum(r_pb->mutable_prefetch_time(), pf_ns);
            }
        }
    }
    if (has_raw_fallback) {
        c_pb->set_raw_scan_segments(1);
    }
}

std::string
ExplainRecorder::Finish() const {
    std::lock_guard lock(mu_);
    proto::explain::ExecutionExplain explain_pb;
    auto* seg_group = explain_pb.mutable_group();
    seg_group->set_segments(1);
    seg_group->set_sealed_segments(is_growing_ ? 0 : 1);
    seg_group->set_growing_segments(is_growing_ ? 1 : 0);
    seg_group->set_rows_total(rows_total_);

    auto op_nodes = PopulateOps(seg_group);
    proto::explain::ExplainOpStats* standalone_filter = nullptr;
    int64_t standalone_out = 0;

    for (const auto& [key, leaf_ptr] : leaf_map_) {
        const auto& leaf = *leaf_ptr;
        const bool skipped = IsLeafSkipped(leaf);
        if (leaf.paths.empty() && !skipped) {
            continue;
        }
        auto* parent_op =
            ResolveParentOp(leaf, op_nodes, seg_group, standalone_filter);
        auto* c_pb = parent_op->add_conditions();
        if (skipped) {
            c_pb->set_expr_id(key.expr_id);
            c_pb->set_field_id(leaf.field_id);
            c_pb->set_segments(1);
            c_pb->set_skipped_segments(1);
            if (key.expr_id != 0) {
                SetTimeAccum(
                    c_pb->mutable_prefetch_time(),
                    leaf.slot.prefetch_ns.load(std::memory_order_relaxed));
            }
            continue;
        }
        PopulateCondition(key.expr_id, leaf, c_pb, standalone_out);
    }

    if (standalone_filter != nullptr) {
        standalone_filter->set_rows_out(standalone_out);
    }

    return explain_pb.SerializeAsString();
}

}  // namespace milvus::exec
