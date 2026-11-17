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

#include "Expr.h"

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <ratio>

#include "common/Common.h"
#include "common/EasyAssert.h"
#include "common/Tracer.h"
#include "exec/expression/AlwaysTrueExpr.h"
#include "exec/expression/BinaryArithOpEvalRangeExpr.h"
#include "exec/expression/BinaryRangeExpr.h"
#include "exec/expression/CallExpr.h"
#include "exec/expression/ColumnExpr.h"
#include "exec/expression/CompareExpr.h"
#include "exec/expression/ConjunctExpr.h"
#include "exec/expression/ExistsExpr.h"
#include "exec/expression/GISConjunctExpr.h"
#include "exec/expression/GISFunctionFilterExpr.h"
#include "exec/expression/JsonContainsExpr.h"
#include "exec/expression/LikeConjunctExpr.h"
#include "exec/expression/LogicalBinaryExpr.h"
#include "exec/expression/LogicalUnaryExpr.h"
#include "exec/expression/MatchExpr.h"
#include "exec/expression/MembershipFilterExpr.h"
#include "exec/expression/NullExpr.h"
#include "exec/expression/RawExprCacheAdapter.h"
#include "exec/expression/TermExpr.h"
#include "exec/expression/TimestamptzArithCompareExpr.h"
#include "exec/expression/UnaryExpr.h"
#include "exec/expression/ValueExpr.h"
#include "expr/ITypeExpr.h"
#include "log/Log.h"
#include "monitor/Monitor.h"
#include "pb/plan.pb.h"
#include "prometheus/histogram.h"
#include "segcore/SegcoreConfig.h"
#include "segcore/Utils.h"

namespace milvus {
namespace exec {

SegmentExpr::~SegmentExpr() {
    // record accumulated json filter latencies as segment-level metrics.
    // latencies are accumulated in microseconds and converted to milliseconds for Observe.
    // this avoids per-batch metric overhead and provides more meaningful
    // segment-level measurements.
    if (json_filter_bruteforce_latency_us_ > 0) {
        milvus::monitor::internal_json_filter_latency_bruteforce.Observe(
            json_filter_bruteforce_latency_us_ / 1000.0);
    }
    if (json_filter_stats_latency_us_ > 0) {
        milvus::monitor::internal_json_filter_latency_json_stats.Observe(
            json_filter_stats_latency_us_ / 1000.0);
    }
    if (json_stats_shredding_latency_us_ > 0) {
        milvus::monitor::internal_json_stats_latency_shredding.Observe(
            json_stats_shredding_latency_us_ / 1000.0);
    }
    if (json_stats_shared_latency_us_ > 0) {
        milvus::monitor::internal_json_stats_latency_shared.Observe(
            json_stats_shared_latency_us_ / 1000.0);
    }
}

void
ExprSet::ValidateStrictIndexHints(bool has_offset_input) {
    if (!NeedsStrictIndexHintValidation()) {
        return;
    }
    strict_hints_validated_ = true;
    if (query_context_ == nullptr || query_context_->get_active_count() <= 0 ||
        query_context_->get_segment() == nullptr) {
        return;
    }
    const auto& hints = query_context_->get_plan_options().index_hints;
    if (hints.empty()) {
        return;
    }

    std::vector<IndexAccess> accesses;
    for (const auto& root : exprs_) {
        if (root != nullptr) {
            root->CollectIndexAccesses(has_offset_input, accesses);
        }
    }
    if (accesses.empty()) {
        return;
    }

    auto matches_registration =
        [](const IndexAccess& access,
           const segcore::IndexRegistration& reg) -> bool {
        if (reg.key.field_id != access.field_id) {
            return false;
        }
        const bool reg_is_json =
            !reg.json_path.empty() ||
            reg.json_cast_type.data_type() != JsonCastType::DataType::UNKNOWN;
        if (!access.is_json) {
            return !reg_is_json;
        }
        if (!reg_is_json) {
            return true;
        }
        if (reg.json_cast_type.data_type() == JsonCastType::DataType::JSON) {
            return index_path_detail::IsPathPrefix(reg.json_path,
                                                   access.json_path);
        }
        return reg.json_path == access.json_path;
    };

    auto is_hinted_id =
        [&](const segcore::IndexRegistration& target_reg,
            const std::vector<segcore::IndexRegistration>& field_regs,
            const std::optional<int64_t>& id) -> bool {
        if (!id.has_value()) {
            return false;
        }
        const FieldId field_id = target_reg.key.field_id;
        const bool in_hints =
            std::any_of(hints.begin(), hints.end(), [&](const IndexHintOption& h) {
                return h.field_id == field_id.get() && h.index_id == *id;
            });
        if (!in_hints) {
            return false;
        }
        const bool target_is_json =
            !target_reg.json_path.empty() ||
            target_reg.json_cast_type.data_type() !=
                JsonCastType::DataType::UNKNOWN;
        if (!target_is_json) {
            return true;
        }
        const auto consumed_target =
            segcore::IndexIdentity::PreBuiltIndex(*id);
        const auto consumed_it = std::find_if(
            field_regs.begin(),
            field_regs.end(),
            [&](const segcore::IndexRegistration& r) {
                return r.key.identity == consumed_target;
            });
        if (consumed_it == field_regs.end()) {
            return false;
        }
        if (consumed_it->json_cast_type.data_type() ==
            JsonCastType::DataType::JSON) {
            return index_path_detail::IsPathPrefix(consumed_it->json_path,
                                                   target_reg.json_path);
        }
        return consumed_it->json_path == target_reg.json_path;
    };

    // Strict mode enforces hint consumption on sealed segments that have loaded
    // the hinted index; unloaded, growing, or small unindexed segments carry no
    // matching PreBuiltIndex registration and pass through with normal selection.
    const auto* segment = query_context_->get_segment();
    for (const auto& hint : hints) {
        const auto regs = segment->IndexRegistrations(FieldId(hint.field_id));
        const auto target =
            segcore::IndexIdentity::PreBuiltIndex(hint.index_id);
        const auto reg_it =
            std::find_if(regs.begin(), regs.end(), [&](const auto& reg) {
                return reg.key.identity == target;
            });
        if (reg_it == regs.end()) {
            continue;
        }

        bool any_matching_access = false;
        bool consumed_hint = false;
        bool saw_offset_bypass = false;
        bool saw_ngram_offset_bypass = false;
        bool saw_unindexed_raw_expr = false;
        DeclineReason best_reason = DeclineReason::kNone;

        for (const auto& access : accesses) {
            if (!matches_registration(access, *reg_it)) {
                continue;
            }
            any_matching_access = true;
            if (is_hinted_id(*reg_it, regs, access.consumed_index_id)) {
                consumed_hint = true;
                break;
            }
            if (access.offset_bypassed) {
                saw_offset_bypass = true;
                saw_ngram_offset_bypass =
                    saw_ngram_offset_bypass || access.is_ngram;
            }
            if (!access.ran_selector) {
                saw_unindexed_raw_expr = true;
            }
            if (index_path_detail::DeclineSpecificity(
                    access.hint_reject_reason) >
                index_path_detail::DeclineSpecificity(best_reason)) {
                best_reason = access.hint_reject_reason;
            }
        }

        if (!any_matching_access || consumed_hint) {
            continue;
        }

        std::string_view reason_text;
        if (saw_offset_bypass) {
            reason_text = saw_ngram_offset_bypass
                              ? ToString(DeclineReason::kOffsetInputWithNgram)
                              : std::string_view{"offset_input_bypasses_index"};
        } else if (best_reason != DeclineReason::kNone) {
            reason_text = ToString(best_reason);
        } else if (saw_unindexed_raw_expr) {
            reason_text = "expression requires raw data scan";
        } else {
            reason_text = ToString(DeclineReason::kCapabilityMismatch);
        }
        ThrowInfo(InvalidParameter,
                  "index_hints cannot be satisfied on field {} (strict mode): "
                  "{}",
                  hint.field_id,
                  reason_text);
    }
}

void
ExprSet::Eval(int32_t begin,
              int32_t end,
              bool initialize,
              EvalCtx& context,
              std::vector<VectorPtr>& results) {
    tracer::AutoSpan span("ExprSet::Eval", tracer::GetRootSpan(), true);
    if (NeedsStrictIndexHintValidation()) {
        ValidateStrictIndexHints(context.get_offset_input() != nullptr);
    }

    results.resize(exprs_.size());
    auto* exec_ctx = context.get_exec_context();
    auto* query_ctx =
        exec_ctx != nullptr ? exec_ctx->get_query_context() : nullptr;
    auto* explain = exec_ctx != nullptr ? exec_ctx->explain() : nullptr;
    if (explain != nullptr && !explain_eval_marked_) {
        explain_eval_marked_ = true;
        for (size_t i = begin; i < end; ++i) {
            MarkExplainEvalEntered({exprs_[i]}, explain);
        }
    }
    for (size_t i = begin; i < end; ++i) {
        milvus::exec::checkCancellation(query_ctx);
        exprs_[i]->Eval(context, results[i]);
        // The set is where a top-level leaf is evaluated, so report the rows it
        // was handed and matched here. A logical top-level expression carries no
        // expr_id; the conjunction that owns the nested leaves reports them.
        if (explain != nullptr && exprs_[i]->expr_id() != 0 &&
            results[i] != nullptr) {
            if (auto col = std::dynamic_pointer_cast<ColumnVector>(results[i]);
                col != nullptr && col->IsBitmap()) {
                const auto& mask = context.get_bitmap_input();
                const auto rows_in = mask.empty()
                                         ? static_cast<int64_t>(col->size())
                                         : static_cast<int64_t>(mask.count());
                const auto rows_out =
                    CountExplainBitmapMatches(col.get(), mask);
                ExecutionExplainRecorder::AddSlotRows(
                    exprs_[i]->explain_slot(), rows_in, rows_out);
            }
        }
    }
}

// Create TTL field filtering expression if schema has TTL field configured
// Returns a single OR expression: ttl_field is null OR ttl_field > physical_us
// This means: keep entities with null TTL (never expire) OR entities with TTL > current time (not expired)
expr::TypedExprPtr
CreateTTLFieldFilterExpression(QueryContext* query_context) {
    auto schema = query_context->get_read_schema();
    if (!schema->get_ttl_field_id().has_value()) {
        return nullptr;
    }

    auto ttl_field_id = schema->get_ttl_field_id().value();
    auto& ttl_field_meta = (*schema)[ttl_field_id];

    // Use entity_ttl_physical_time_us (already converted to physical microseconds in Go layer)
    // instead of query_timestamp (MVCC time) to ensure correct expiration judgment
    // See issue #47413 - Strong consistency uses MVCC timestamp which doesn't advance
    // without new writes, causing entity-level TTL to fail
    int64_t physical_us = query_context->get_entity_ttl_physical_time_us();

    expr::ColumnInfo ttl_column_info(ttl_field_id,
                                     ttl_field_meta.get_data_type(),
                                     {},
                                     ttl_field_meta.is_nullable());

    auto ttl_is_null_expr = std::make_shared<expr::NullExpr>(
        ttl_column_info, proto::plan::NullExpr_NullOp_IsNull);

    proto::plan::GenericValue ttl_threshold;
    ttl_threshold.set_int64_val(physical_us);
    auto ttl_greater_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        ttl_column_info, proto::plan::OpType::GreaterThan, ttl_threshold);

    auto ttl_or_expr = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::Or,
        ttl_is_null_expr,
        ttl_greater_expr);

    return ttl_or_expr;
}

std::vector<ExprPtr>
CompileExpressions(const std::vector<expr::TypedExprPtr>& sources,
                   ExecContext* context,
                   const std::unordered_set<std::string>& flatten_candidate,
                   bool enable_constant_folding,
                   bool apply_index_hints) {
    std::vector<std::shared_ptr<Expr>> exprs;
    exprs.reserve(sources.size());

    auto* query_context = context->get_query_context();
    auto* explain = context != nullptr ? context->explain() : nullptr;

    // Create TTL filter expression if schema has TTL field. Internal TTL
    // predicates never inherit user index_hints / index_hint_strict or explain.
    auto ttl_expr = CreateTTLFieldFilterExpression(query_context);

    for (size_t i = 0; i < sources.size(); ++i) {
        auto compiled = CompileExpression(sources[i],
                                          query_context,
                                          flatten_candidate,
                                          enable_constant_folding,
                                          apply_index_hints,
                                          explain);
        if (i == 0 && ttl_expr != nullptr) {
            auto compiled_ttl =
                CompileExpression(ttl_expr,
                                  query_context,
                                  flatten_candidate,
                                  /*enable_constant_folding=*/false,
                                  /*apply_index_hints=*/false,
                                  /*explain=*/nullptr);
            if (auto conjunct =
                    std::dynamic_pointer_cast<PhyConjunctFilterExpr>(compiled);
                conjunct != nullptr && conjunct->IsAnd()) {
                conjunct->AddInput(std::move(compiled_ttl));
            } else {
                std::vector<ExprPtr> and_inputs;
                and_inputs.reserve(2);
                and_inputs.push_back(std::move(compiled));
                and_inputs.push_back(std::move(compiled_ttl));
                compiled = std::make_shared<PhyConjunctFilterExpr>(
                    std::move(and_inputs),
                    /*is_and=*/true,
                    query_context->get_op_context());
                compiled->SetSnapshot(query_context->get_read_snapshot().get());
            }
        }
        exprs.emplace_back(std::move(compiled));
    }

    if (OPTIMIZE_EXPR_ENABLED.load()) {
        OptimizeCompiledExprs(context, exprs);
    }

    if (ExprResCacheManager::IsEnabled()) {
        DecorateRawExprCache(exprs,
                             query_context->get_op_context(),
                             query_context->get_enable_sub_expr_cache_write());
    }

    if (auto* explain = context != nullptr ? context->explain() : nullptr;
        explain != nullptr) {
        int32_t next_order = explain->CurrentEvalOrder();
        AssignExplainEvalOrders(exprs, explain, next_order);
        explain->AdvanceNextEvalOrder(next_order);
    }

    return exprs;
}

static std::optional<std::string>
ShouldFlatten(const expr::TypedExprPtr& expr,
              const std::unordered_set<std::string>& flat_candidates = {}) {
    if (auto call =
            std::dynamic_pointer_cast<const expr::LogicalBinaryExpr>(expr)) {
        if (call->op_type_ == expr::LogicalBinaryExpr::OpType::And ||
            call->op_type_ == expr::LogicalBinaryExpr::OpType::Or) {
            return call->name();
        }
    }
    return std::nullopt;
}

static bool
IsCall(const expr::TypedExprPtr& expr, const std::string& name) {
    if (auto call =
            std::dynamic_pointer_cast<const expr::LogicalBinaryExpr>(expr)) {
        return call->name() == name;
    }
    return false;
}

static bool
AllInputTypeEqual(const expr::TypedExprPtr& expr) {
    const auto& inputs = expr->inputs();
    for (int i = 1; i < inputs.size(); i++) {
        if (inputs[0]->type() != inputs[i]->type()) {
            return false;
        }
    }
    return true;
}

static void
FlattenInput(const expr::TypedExprPtr& input,
             const std::string& flatten_call,
             std::vector<expr::TypedExprPtr>& flat) {
    if (IsCall(input, flatten_call) && AllInputTypeEqual(input)) {
        for (auto& child : input->inputs()) {
            FlattenInput(child, flatten_call, flat);
        }
    } else {
        flat.emplace_back(input);
    }
}

std::vector<ExprPtr>
CompileInputs(const expr::TypedExprPtr& expr,
              QueryContext* context,
              const std::unordered_set<std::string>& flatten_cadidates,
              bool apply_index_hints,
              ExecutionExplainRecorder* explain) {
    std::vector<ExprPtr> compiled_inputs;
    auto flatten = ShouldFlatten(expr);
    for (auto& input : expr->inputs()) {
        if (dynamic_cast<const expr::InputTypeExpr*>(input.get())) {
            AssertInfo(
                dynamic_cast<const expr::FieldAccessTypeExpr*>(expr.get()),
                "An InputReference can only occur under a FieldReference");
        } else {
            if (flatten.has_value()) {
                std::vector<expr::TypedExprPtr> flat_exprs;
                FlattenInput(input, flatten.value(), flat_exprs);
                for (auto& flat_input : flat_exprs) {
                    compiled_inputs.push_back(CompileExpression(
                        flat_input,
                        context,
                        flatten_cadidates,
                        false,
                        apply_index_hints,
                        explain));
                }
            } else {
                compiled_inputs.push_back(CompileExpression(input,
                                                            context,
                                                            flatten_cadidates,
                                                            false,
                                                            apply_index_hints,
                                                            explain));
            }
        }
    }
    return compiled_inputs;
}

ExprPtr
CompileExpression(const expr::TypedExprPtr& expr,
                  QueryContext* context,
                  const std::unordered_set<std::string>& flatten_candidates,
                  bool enable_constant_folding,
                  bool apply_index_hints,
                  ExecutionExplainRecorder* explain) {
    ExprPtr result;
    auto compiled_inputs = CompileInputs(
        expr, context, flatten_candidates, apply_index_hints, explain);

    auto GetTypes = [](const std::vector<ExprPtr>& exprs) {
        std::vector<DataType> types;
        types.reserve(exprs.size());
        for (auto& expr : exprs) {
            types.push_back(expr->type());
        }
        return types;
    };
    auto input_types = GetTypes(compiled_inputs);
    auto op_ctx = context->get_op_context();
    static const query::PlanOptions kEmptyPlanOptions{};
    const auto& plan_options = context->get_plan_options();
    const auto& hint_plan_options =
        apply_index_hints ? plan_options : kEmptyPlanOptions;

    if (auto call = std::dynamic_pointer_cast<const expr::CallExpr>(expr)) {
        result = std::make_shared<PhyCallExpr>(
            std::move(compiled_inputs),
            call,
            "PhyCallExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size());
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::UnaryRangeFilterExpr>(expr)) {
        result = std::make_shared<PhyUnaryRangeFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyUnaryRangeFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level(),
            plan_options,
            context->get_enable_sub_expr_cache_write());
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::LogicalUnaryExpr>(expr)) {
        result =
            std::make_shared<PhyLogicalUnaryExpr>(std::move(compiled_inputs),
                                                  casted_expr,
                                                  "PhyLogicalUnaryExpr",
                                                  op_ctx);
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::TermFilterExpr>(expr)) {
        result = std::make_shared<PhyTermFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyTermFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->get_query_timestamp(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level(),
            plan_options);
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::LogicalBinaryExpr>(expr)) {
        if (casted_expr->op_type_ ==
                milvus::expr::LogicalBinaryExpr::OpType::And ||
            casted_expr->op_type_ ==
                milvus::expr::LogicalBinaryExpr::OpType::Or) {
            result = std::make_shared<PhyConjunctFilterExpr>(
                std::move(compiled_inputs),
                casted_expr->op_type_ ==
                    milvus::expr::LogicalBinaryExpr::OpType::And,
                op_ctx);
        } else {
            result = std::make_shared<PhyLogicalBinaryExpr>(
                std::move(compiled_inputs),
                casted_expr,
                "PhyLogicalBinaryExpr",
                op_ctx);
        }
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::BinaryRangeFilterExpr>(expr)) {
        result = std::make_shared<PhyBinaryRangeFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyBinaryRangeFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level(),
            plan_options);
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::AlwaysTrueExpr>(expr)) {
        result = std::make_shared<PhyAlwaysTrueExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyAlwaysTrueExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size());
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::BinaryArithOpEvalRangeExpr>(expr)) {
        result = std::make_shared<PhyBinaryArithOpEvalRangeExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyBinaryArithOpEvalRangeExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level());
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::TimestamptzArithCompareExpr>(expr)) {
        result = std::make_shared<PhyTimestamptzArithCompareExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyTimestamptzArithCompareExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level());
    } else if (auto casted_expr =
                   std::dynamic_pointer_cast<const milvus::expr::CompareExpr>(
                       expr)) {
        result = std::make_shared<PhyCompareFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyCompareFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            hint_plan_options);
    } else if (auto casted_expr =
                   std::dynamic_pointer_cast<const milvus::expr::ExistsExpr>(
                       expr)) {
        result = std::make_shared<PhyExistsFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyExistsFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level(),
            plan_options);
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::JsonContainsExpr>(expr)) {
        result = std::make_shared<PhyJsonContainsFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyJsonContainsFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level(),
            plan_options);
    } else if (auto value_expr =
                   std::dynamic_pointer_cast<const milvus::expr::ValueExpr>(
                       expr)) {
        // used for function call arguments, may emit any type
        result = std::make_shared<PhyValueExpr>(
            std::move(compiled_inputs),
            value_expr,
            "PhyValueExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size());
    } else if (auto column_expr =
                   std::dynamic_pointer_cast<const milvus::expr::ColumnExpr>(
                       expr)) {
        result = std::make_shared<PhyColumnExpr>(
            std::move(compiled_inputs),
            column_expr,
            "PhyColumnExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            hint_plan_options);
    } else if (auto column_expr =
                   std::dynamic_pointer_cast<const milvus::expr::NullExpr>(
                       expr)) {
        result = std::make_shared<PhyNullExpr>(
            std::move(compiled_inputs),
            column_expr,
            "PhyNullExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level());
    } else if (auto casted_expr = std::dynamic_pointer_cast<
                   const milvus::expr::GISFunctionFilterExpr>(expr)) {
        result = std::make_shared<PhyGISFunctionFilterExpr>(
            std::move(compiled_inputs),
            casted_expr,
            "PhyGISFunctionFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level());
    } else if (auto match_expr =
                   std::dynamic_pointer_cast<const milvus::expr::MatchExpr>(
                       expr)) {
        result = std::make_shared<PhyMatchFilterExpr>(
            std::move(compiled_inputs),
            match_expr,
            "PhyMatchFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size());
    } else if (auto bloom_filter_expr = std::dynamic_pointer_cast<
                   const milvus::expr::BloomFilterExpr>(expr)) {
        result = std::make_shared<PhyBloomFilterExpr>(
            std::move(compiled_inputs),
            bloom_filter_expr,
            "PhyBloomFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level());
    } else if (auto roaring_filter_expr = std::dynamic_pointer_cast<
                   const milvus::expr::RoaringFilterExpr>(expr)) {
        result = std::make_shared<PhyRoaringFilterExpr>(
            std::move(compiled_inputs),
            roaring_filter_expr,
            "PhyRoaringFilterExpr",
            op_ctx,
            context->get_segment(),
            context->get_active_count(),
            context->query_config()->get_expr_batch_size(),
            context->get_consistency_level());
    } else {
        ThrowInfo(UnexpectedError, "unsupport expr: {}", expr->ToString());
    }
    // Bind the request-scoped sealed read snapshot (nullptr for growing /
    // non-pinned paths) and query context to this expression. Runs for the
    // whole compiled tree because CompileExpression is recursive over inputs.
    result->SetSnapshot(context->get_read_snapshot().get());
    result->BindQueryContext(context, apply_index_hints);
    // The plan node id travels with the logical expression; the explain records
    // it so the proxy can group decisions by leaf across segments.
    result->SetExprId(expr->expr_id());
    if (explain != nullptr) {
        bool is_internal_filter = false;
        if (expr->expr_id() == 0) {
            if (const auto* seg_expr =
                    dynamic_cast<const SegmentExpr*>(result.get());
                seg_expr != nullptr) {
                auto schema = context->get_read_schema();
                is_internal_filter =
                    schema != nullptr &&
                    ((schema->get_ttl_field_id().has_value() &&
                      *schema->get_ttl_field_id() == seg_expr->field_id()) ||
                     (schema->get_namespace_field_id().has_value() &&
                      *schema->get_namespace_field_id() ==
                          seg_expr->field_id()));
            }
        }
        if (!is_internal_filter) {
            result->SetExplainRecorder(explain);
        }
    }
    if (plan_options.feature_recorder) {
        result->SetFeatureRecorder(plan_options.feature_recorder.get(),
                                   *context->get_read_schema());
    }
    return result;
}
bool
IsLikeExpr(std::shared_ptr<Expr> input) {
    if (input->name() == "PhyUnaryRangeFilterExpr") {
        auto optype = std::static_pointer_cast<PhyUnaryRangeFilterExpr>(input)
                          ->GetLogicalExpr()
                          ->op_type_;
        switch (optype) {
            case proto::plan::PrefixMatch:
            case proto::plan::PostfixMatch:
            case proto::plan::InnerMatch:
            case proto::plan::Match:
            case proto::plan::RegexMatch:
                return true;
            default:
                return false;
        }
    }
    // Also check NOT(like/regex) — e.g. !~ expands to NOT(RegexMatch)
    if (input->name() == "PhyUnaryExpr") {
        auto& children = input->GetInputsRef();
        if (!children.empty()) {
            return IsLikeExpr(children[0]);
        }
    }
    return false;
}

// Split same-column geometry predicates of an AND conjunction into a cheap
// Coarse(R-Tree) node (bucketed early, prunes others) and an expensive Refine
// node (bucketed last, consumes bitmap_input + fuses per-row construction).
// Gated by queryNode.segcore.enableGISSplitFusion. See
// docs/design-docs/design_docs/20260727-gis-filter-coarse-refine-split-fusion.md.
static void
SplitFuseGISConjunct(std::shared_ptr<milvus::exec::PhyConjunctFilterExpr>& expr,
                     ExecContext* context) {
    if (!milvus::segcore::SegcoreConfig::default_config()
             .get_enable_gis_split_fusion()) {
        return;
    }
    // Algebra requires an AND parent to hoist B_coarse / B_refine.
    if (!expr->IsAnd()) {
        return;
    }
    auto* qc = context->get_query_context();
    auto* segment = qc->get_segment();
    if (!segment) {
        return;
    }
    auto active = qc->get_active_count();
    auto bs = qc->query_config()->get_expr_batch_size();
    auto cl = qc->get_consistency_level();
    auto* op_ctx = qc->get_op_context();

    auto as_groupable_gis = [](const std::shared_ptr<Expr>& e)
        -> std::shared_ptr<PhyGISFunctionFilterExpr> {
        auto g = std::dynamic_pointer_cast<PhyGISFunctionFilterExpr>(e);
        if (!g) {
            return nullptr;
        }
        // Whitelist only the binary topological predicates the coarse/refine
        // split + fusion path actually supports: they carry a non-empty query
        // WKT and have a case in EvaluateGISPreparedOp. Everything else is left
        // on the baseline per-predicate path. In particular:
        //   - DWithin carries a distance (not handled by the prepared fusion);
        //   - STIsValid is a UNARY op with an EMPTY query WKT and is routed to
        //     RawData by DetermineExecPath -- grouping it would construct a
        //     Geometry from "" (GEOS returns null -> AssertInfo throws) and has
        //     no EvaluateGISPreparedOp case, crashing valid queries.
        switch (g->GetGISExpr()->op_) {
            case proto::plan::GISFunctionFilterExpr_GISOp_Equals:
            case proto::plan::GISFunctionFilterExpr_GISOp_Touches:
            case proto::plan::GISFunctionFilterExpr_GISOp_Overlaps:
            case proto::plan::GISFunctionFilterExpr_GISOp_Crosses:
            case proto::plan::GISFunctionFilterExpr_GISOp_Contains:
            case proto::plan::GISFunctionFilterExpr_GISOp_Intersects:
            case proto::plan::GISFunctionFilterExpr_GISOp_Within:
                return g;
            default:
                // DWithin, STIsValid, Invalid, and any future op: not grouped.
                return nullptr;
        }
    };

    auto emit_split_nodes = [&](int64_t field,
                                bool is_and,
                                const std::vector<
                                    std::shared_ptr<PhyGISFunctionFilterExpr>>&
                                    leaves,
                                std::vector<std::shared_ptr<Expr>>& out) {
        auto state = std::make_shared<GISGroupState>();
        state->field_id = FieldId(field);
        state->is_and = is_and;
        // Denominator for the pruning ratios reported when the state dies;
        // set here so it is valid even if neither node ever executes.
        state->active_count = active;
        for (auto& g : leaves) {
            auto le = g->GetGISExpr();
            // Guard at the point of use, independent of the
            // as_groupable_gis whitelist above: the split path drops
            // DWithin's distance (Pred carries no distance,
            // EvalPrepared hardcodes 0.0) and RunRTreeQuery performs no
            // bbox expansion, so a grouped DWithin would silently
            // under-match. Fail loudly if a future whitelist edit ever
            // lets it through.
            AssertInfo(
                le->op_ != proto::plan::GISFunctionFilterExpr_GISOp_DWithin,
                "DWithin must not enter the GIS split/fusion group: the "
                "grouped path drops its distance and skips the coarse "
                "bbox expansion");
            GISGroupState::Pred p;
            p.op = le->op_;
            p.query_wkt = le->geometry_wkt_;
            p.has_index = segment->HasIndex(FieldId(field));
            p.expr_id = g->expr_id();
            state->preds.push_back(std::move(p));
        }
        auto coarse = std::make_shared<PhyGISCoarseConjunctExpr>(
            state, "PhyGISCoarseConjunctExpr", op_ctx, segment, active, bs, cl);
        coarse->SetSnapshot(qc->get_read_snapshot().get());
        coarse->BindQueryContext(qc, leaves.front()->AppliesIndexHints());
        // The coarse pass is where the R-Tree serves the group. The refine
        // pass always re-checks its candidates on raw data by design, so
        // it records no exec path feature bits.
        if (qc->get_plan_options().feature_recorder) {
            coarse->SetFeatureRecorder(
                qc->get_plan_options().feature_recorder.get(),
                *qc->get_read_schema());
        }
        auto refine = std::make_shared<PhyGISRefineConjunctExpr>(
            state, "PhyGISRefineConjunctExpr", op_ctx, segment, active, bs, cl);
        refine->SetSnapshot(qc->get_read_snapshot().get());
        if (auto* explain = context->explain(); explain != nullptr) {
            coarse->SetExplainRecorder(explain);
            refine->SetExplainRecorder(explain);
        }
        out.push_back(std::move(coarse));
        out.push_back(std::move(refine));
    };

    const auto& inputs = expr->GetInputsRef();
    std::vector<std::shared_ptr<Expr>> kept;
    std::vector<std::shared_ptr<Expr>> new_nodes;
    std::map<int64_t, std::vector<std::shared_ptr<PhyGISFunctionFilterExpr>>>
        direct;
    bool changed = false;

    for (const auto& child : inputs) {
        if (auto g = as_groupable_gis(child)) {
            direct[g->GetGISExpr()->column_.field_id_.get()].push_back(g);
            changed = true;
            continue;
        }
        // Shape B: a child sub-conjunction made entirely of same-field GIS
        // predicates (e.g. the "ST OR ST OR ..." group after query rewrite).
        if (auto sub =
                std::dynamic_pointer_cast<PhyConjunctFilterExpr>(child)) {
            const auto& sc = sub->GetInputsRef();
            bool pure = !sc.empty();
            int64_t field = -1;
            std::vector<std::shared_ptr<PhyGISFunctionFilterExpr>> leaves;
            for (const auto& c2 : sc) {
                auto g = as_groupable_gis(c2);
                if (!g) {
                    pure = false;
                    break;
                }
                int64_t f = g->GetGISExpr()->column_.field_id_.get();
                if (field == -1) {
                    field = f;
                } else if (field != f) {
                    pure = false;
                    break;
                }
                leaves.push_back(g);
            }
            if (pure && field != -1) {
                emit_split_nodes(field, sub->IsAnd(), leaves, new_nodes);
                changed = true;
                continue;
            }
        }
        kept.push_back(child);
    }

    if (!changed) {
        return;
    }
    // Trivial case: a single same-field GIS predicate with no R-Tree index and
    // no other prunable sibling (no scalar leaf kept, no Shape-B group). The
    // split would add a Coarse node that allocates a full-set bitmap for zero
    // pruning benefit and gains nothing from fusion (only one predicate), so
    // leave the original leaf untouched.
    if (kept.empty() && new_nodes.empty() && direct.size() == 1) {
        auto it = direct.begin();
        if (it->second.size() == 1 && !segment->HasIndex(FieldId(it->first))) {
            return;
        }
    }
    // NOTE: when a field appears BOTH as a direct AND-leaf here and inside a
    // Shape-B subgroup (e.g. `ST_A(geo) AND (ST_B(geo) OR ST_C(geo))`), this
    // emits two independent coarse/refine pairs for that field, so the row
    // geometry is constructed twice and the R-Tree runs twice — the result is
    // still correct but part of the K->1 fusion win is lost. Merging them would
    // require GISGroupState to carry a top-level-AND of {is_and, preds}
    // sub-blocks; tracked as a follow-up (kept out of this PR to stay focused).
    for (auto& kv : direct) {
        // Direct leaves are children of THIS AND conjunction -> combine = AND.
        emit_split_nodes(kv.first, /*is_and=*/true, kv.second, new_nodes);
    }

    std::vector<std::shared_ptr<Expr>> rebuilt;
    rebuilt.reserve(kept.size() + new_nodes.size());
    for (auto& e : kept) {
        rebuilt.push_back(e);
    }
    for (auto& e : new_nodes) {
        rebuilt.push_back(e);
    }
    expr->RebuildInputs(std::move(rebuilt));
}

using LikeBatchTargetKey = std::pair<int64_t, std::string>;

static LikeBatchTargetKey
MakeLikeBatchTargetKey(const expr::ColumnInfo& column) {
    return {column.field_id_.get(),
            IsJsonDataType(column.data_type_)
                ? milvus::Json::pointer(column.nested_path_)
                : std::string{}};
}

static std::vector<segcore::IndexRegistration>
FilterEligibleRegistrations(const expr::ColumnInfo& column,
                            const std::shared_ptr<Expr>& input,
                            std::vector<segcore::IndexRegistration> regs) {
    if (regs.empty()) {
        return regs;
    }
    if (!IsJsonDataType(column.data_type_)) {
        regs.erase(
            std::remove_if(regs.begin(),
                           regs.end(),
                           [](const segcore::IndexRegistration& reg) {
                               return !reg.json_path.empty() ||
                                      reg.json_cast_type.data_type() !=
                                          JsonCastType::DataType::UNKNOWN;
                           }),
            regs.end());
        return regs;
    }
    if (input->name() == "PhyNullExpr" ||
        input->name() == "PhyBinaryArithOpEvalRangeExpr") {
        return {};
    }
    const auto* seg_expr = dynamic_cast<const SegmentExpr*>(input.get());
    const auto json_path = milvus::Json::pointer(column.nested_path_);
    const DataType req_value_type =
        seg_expr != nullptr ? seg_expr->GetValueType() : DataType::NONE;
    const bool json_array_cast =
        seg_expr != nullptr && seg_expr->IsJsonContains();

    regs.erase(
        std::remove_if(
            regs.begin(),
            regs.end(),
            [&](const segcore::IndexRegistration& reg) {
                return !index_path_detail::RegistrationMatchesJsonPath(
                           json_path, reg) ||
                       !index_path_detail::RegistrationMatchesJsonValueType(
                           req_value_type, json_array_cast, reg);
            }),
        regs.end());
    return regs;
}

static bool
NgramRegAcceptsPattern(const segcore::IndexRegistration& reg,
                       bool has_raw_field_data,
                       index::PatternOp pattern_op,
                       bool has_string_literal,
                       std::string_view pattern) {
    const bool is_ngram =
        reg.kind == segcore::IndexKind::Ngram ||
        (reg.static_capability.has_value() &&
         reg.static_capability->caps.ngram_candidates);
    if (!is_ngram || !has_raw_field_data) {
        return false;
    }
    return !has_string_literal ||
           index_path_detail::AcceptsNgramMinGram(
               pattern, pattern_op, reg.params.ngram.min_gram);
}

static bool
ScalarRegAcceptsPattern(const segcore::IndexRegistration& reg,
                        bool has_raw_field_data,
                        index::PatternOp pattern_op,
                        bool& fast_exact) {
    fast_exact = false;
    if (reg.kind != segcore::IndexKind::Scalar) {
        return false;
    }
    if (index_path_detail::IsFlatJsonRegistration(reg)) {
        if (!index_path_detail::InvertedSupportsPatternOp(pattern_op)) {
            return false;
        }
        fast_exact = pattern_op == index::PatternOp::PrefixMatch;
        return true;
    }
    if (!reg.static_capability.has_value()) {
        if (pattern_op == index::PatternOp::PrefixMatch &&
            (reg.json_cast_type.data_type() ==
                 JsonCastType::DataType::VARCHAR ||
             reg.json_cast_type.data_type() ==
                 JsonCastType::DataType::UNKNOWN)) {
            fast_exact = true;
            return true;
        }
        return false;
    }
    const auto& sc = *reg.static_capability;
    if (!index_path_detail::SupportsPatternOp(sc.family, sc.caps, pattern_op)) {
        return false;
    }
    if (!has_raw_field_data &&
        index_path_detail::PatternOpNeedsCandidateRefine(
            sc.family, sc.caps, pattern_op)) {
        return false;
    }
    fast_exact = index_path_detail::SupportsFastExactPatternLookup(
        sc.family, sc.caps, pattern_op);
    return true;
}

static bool
IsNgramFusibleLikeLeaf(const segcore::SegmentInternalInterface* segment,
                       const expr::ColumnInfo& column,
                       const std::shared_ptr<Expr>& input) {
    if (!IsLikeExpr(input) || input->name() != "PhyUnaryRangeFilterExpr") {
        return false;
    }
    if (column.element_level_ || IsArrayDataType(column.data_type_)) {
        return false;
    }
    if (segment->type() != SegmentType::Sealed ||
        !segment->HasFieldData(column.field_id_)) {
        return false;
    }
    const auto logical =
        std::static_pointer_cast<PhyUnaryRangeFilterExpr>(input)
            ->GetLogicalExpr();
    if (logical->val_.val_case() !=
        proto::plan::GenericValue::ValCase::kStringVal) {
        return false;
    }
    const auto regs = FilterEligibleRegistrations(
        column, input, segment->IndexRegistrations(column.field_id_));
    if (regs.empty()) {
        return false;
    }
    const auto pattern_op = ToIndexPatternOp(logical->op_type_);
    const std::string_view pattern(logical->val_.string_val());
    const auto& index_hints = input->GetPlanOptions().index_hints;
    for (const auto& hint : index_hints) {
        if (hint.field_id != column.field_id_.get()) {
            continue;
        }
        const auto target =
            segcore::IndexIdentity::PreBuiltIndex(hint.index_id);
        const auto reg_it = std::find_if(
            regs.begin(),
            regs.end(),
            [&](const segcore::IndexRegistration& reg) {
                return reg.key.identity == target;
            });
        if (reg_it == regs.end()) {
            continue;
        }
        if (NgramRegAcceptsPattern(
                *reg_it, /*has_raw_field_data=*/true, pattern_op, true, pattern)) {
            return true;
        }
        bool fast_exact = false;
        if (ScalarRegAcceptsPattern(
                *reg_it, /*has_raw_field_data=*/true, pattern_op, fast_exact)) {
            return false;
        }
    }
    const bool has_usable_ngram = std::any_of(
        regs.begin(), regs.end(), [&](const segcore::IndexRegistration& reg) {
            return NgramRegAcceptsPattern(
                reg, /*has_raw_field_data=*/true, pattern_op, true, pattern);
        });
    if (!has_usable_ngram) {
        return false;
    }
    if (pattern_op == index::PatternOp::PrefixMatch) {
        const bool has_exact_prefix = std::any_of(
            regs.begin(),
            regs.end(),
            [&](const segcore::IndexRegistration& reg) {
                return index_path_detail::
                    RegistrationSupportsFastExactPatternLookup(reg, pattern_op);
            });
        if (has_exact_prefix) {
            return false;
        }
    }
    return true;
}

static bool
CanPromoteToIndexedExpr(const segcore::SegmentInternalInterface* segment,
                        const expr::ColumnInfo& column,
                        const std::shared_ptr<Expr>& input,
                        bool keep_for_ngram_batch_fusion = false) {
    const bool has_index = IsJsonDataType(column.data_type_)
                               ? segment->HasJsonIndex(column.field_id_)
                               : segment->HasIndex(column.field_id_);
    if (!has_index) {
        return false;
    }
    auto all_regs = segment->IndexRegistrations(column.field_id_);
    if (all_regs.empty()) {
        // Growing segment interim / growing index (not in sealed registrations):
        // preserve existing non-LIKE promotion.
        return !IsLikeExpr(input);
    }
    const auto regs =
        FilterEligibleRegistrations(column, input, std::move(all_regs));
    if (regs.empty()) {
        return false;
    }
    if (IsLikeExpr(input)) {
        // Keep NOT(LIKE) and >=2-leaf same-target NGRAM LIKE groups in the LIKE
        // tier so PhyLikeConjunctExpr fuses Phase-1 NGRAM candidates + Phase-2
        // raw refine. Promote single-leaf (or non-NGRAM) fast exact pattern
        // lookups (PrefixMatch, or InnerMatch/PostfixMatch on FMINDEX).
        if (input->name() != "PhyUnaryRangeFilterExpr" ||
            keep_for_ngram_batch_fusion) {
            return false;
        }
        const auto logical =
            std::static_pointer_cast<PhyUnaryRangeFilterExpr>(input)
                ->GetLogicalExpr();
        const auto pattern_op = ToIndexPatternOp(logical->op_type_);
        const bool has_raw_field_data =
            segment->type() == SegmentType::Sealed &&
            segment->HasFieldData(column.field_id_);
        const bool has_string_literal =
            logical->val_.val_case() ==
            proto::plan::GenericValue::ValCase::kStringVal;
        const std::string_view pattern =
            has_string_literal ? std::string_view(logical->val_.string_val())
                               : std::string_view{};

        const auto& index_hints = input->GetPlanOptions().index_hints;
        for (const auto& hint : index_hints) {
            if (hint.field_id != column.field_id_.get()) {
                continue;
            }
            const auto target =
                segcore::IndexIdentity::PreBuiltIndex(hint.index_id);
            const auto reg_it = std::find_if(
                regs.begin(),
                regs.end(),
                [&](const segcore::IndexRegistration& reg) {
                    return reg.key.identity == target;
                });
            if (reg_it == regs.end()) {
                continue;
            }
            if (NgramRegAcceptsPattern(*reg_it,
                                       has_raw_field_data,
                                       pattern_op,
                                       has_string_literal,
                                       pattern)) {
                return false;
            }
            bool fast_exact = false;
            if (ScalarRegAcceptsPattern(
                    *reg_it, has_raw_field_data, pattern_op, fast_exact)) {
                return fast_exact;
            }
        }
        return std::any_of(
            regs.begin(),
            regs.end(),
            [&](const segcore::IndexRegistration& reg) {
                return index_path_detail::
                    RegistrationSupportsFastExactPatternLookup(reg, pattern_op);
            });
    }
    if (input->name() == "PhyExistsFilterExpr") {
        return std::any_of(
            regs.begin(),
            regs.end(),
            [](const segcore::IndexRegistration& reg) {
                return reg.kind == segcore::IndexKind::Scalar &&
                       (!reg.static_capability.has_value() ||
                        reg.static_capability->caps.json_paths);
            });
    }
    bool is_whole_array = false;
    if (input->name() == "PhyUnaryRangeFilterExpr") {
        const auto logical =
            std::static_pointer_cast<PhyUnaryRangeFilterExpr>(input)
                ->GetLogicalExpr();
        const auto optype = logical->op_type_;
        if (optype == proto::plan::TextMatch ||
            optype == proto::plan::PhraseMatch ||
            optype == proto::plan::TextMatchFuzzy) {
            return std::any_of(regs.begin(),
                               regs.end(),
                               [](const segcore::IndexRegistration& r) {
                                   return r.kind == segcore::IndexKind::Text;
                               });
        }
        is_whole_array = !column.element_level_ &&
                         IsArrayDataType(column.data_type_) &&
                         logical->val_.val_case() ==
                             proto::plan::GenericValue::ValCase::kArrayVal;
    }
    // Non-LIKE scalar predicate: NGRAM-only or FMINDEX-only columns have no
    // predicate reader and must fall into their native data-type tier instead
    // of jumping ahead as indexed_expr.
    return std::any_of(
        regs.begin(), regs.end(), [&](const segcore::IndexRegistration& reg) {
            return index_path_detail::RegistrationSupportsScalarPredicate(
                reg, is_whole_array);
        });
}

void
ReorderConjunctExpr(std::shared_ptr<milvus::exec::PhyConjunctFilterExpr>& expr,
                    ExecContext* context,
                    bool& has_heavy_operation) {
    auto* segment = context->get_query_context()->get_segment();
    if (!segment || !expr) {
        return;
    }
    // Rewrite same-column geometry predicates into Coarse + Refine nodes before
    // bucketing, so the buckets below schedule coarse early / refine last.
    SplitFuseGISConjunct(expr, context);
    auto schema = segment->type() == SegmentType::Growing
                      ? segment->get_schema_snapshot()
                      : context->get_query_context()->get_read_schema();
    auto namespace_field_id = schema->get_namespace_field_id();
    std::vector<size_t> reorder;
    std::vector<size_t> numeric_expr;
    std::vector<size_t> indexed_expr;
    std::vector<size_t> string_expr;
    std::vector<size_t> str_like_expr;
    std::vector<size_t> json_expr;
    std::vector<size_t> json_like_expr;
    std::vector<size_t> array_expr;
    std::vector<size_t> array_like_expr;
    std::vector<size_t> compare_expr;
    std::vector<size_t> other_expr;
    // Index-less membership probes (bloom_match, roaring_match).
    std::vector<size_t> membership_expr;
    std::vector<size_t> heavy_conjunct_expr;
    std::vector<size_t> light_conjunct_expr;
    // Record all LIKE expression indices for potential batch ngram optimization
    std::vector<size_t> like_indices;

    const auto& inputs = expr->GetInputsRef();
    bool and_conjunction = expr->IsAnd();
    std::map<LikeBatchTargetKey, size_t> fusible_ngram_like_counts;
    std::vector<uint8_t> is_fusible_ngram_like(inputs.size(), 0);
    if (and_conjunction) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            if (input->name() != "PhyUnaryRangeFilterExpr" ||
                !input->IsSource() || !input->GetColumnInfo().has_value()) {
                continue;
            }
            const auto column = input->GetColumnInfo().value();
            if (namespace_field_id.has_value() &&
                input->name() == "PhyUnaryRangeFilterExpr" &&
                column.field_id_ == namespace_field_id.value()) {
                continue;
            }
            if (IsNgramFusibleLikeLeaf(segment, column, input)) {
                is_fusible_ngram_like[i] = 1;
                ++fusible_ngram_like_counts[MakeLikeBatchTargetKey(column)];
            }
        }
    }
    std::optional<size_t> namespace_expr_idx;
    for (int i = 0; i < inputs.size(); i++) {
        const auto& input = inputs[i];

        // GIS split-fusion nodes: coarse runs early (indexed bucket) so its
        // R-Tree bitmap prunes others; refine runs last (heavy bucket) so it
        // consumes the full bitmap_input and only refines surviving rows.
        if (input->name() == "PhyGISCoarseConjunctExpr") {
            indexed_expr.push_back(i);
            continue;
        }
        if (input->name() == "PhyGISRefineConjunctExpr") {
            heavy_conjunct_expr.push_back(i);
            has_heavy_operation = true;
            continue;
        }

        if (namespace_field_id.has_value() &&
            input->name() == "PhyUnaryRangeFilterExpr") {
            auto unary =
                std::dynamic_pointer_cast<PhyUnaryRangeFilterExpr>(input);
            if (unary && unary->GetColumnInfo().has_value() &&
                unary->GetColumnInfo()->field_id_ ==
                    namespace_field_id.value()) {
                namespace_expr_idx = i;
                continue;
            }
        }

        // bloom_match's per-row cost is ~one hash + one 256-bit block probe —
        // about a normal string compare, NOT a heavy LIKE/regex/JSON op. But it
        // never uses an index (the index-only fallback still reverse-looks-up per
        // row), so it must not be bucketed as a cheap numeric_expr (INT) or an
        // index-accelerated indexed_expr (indexed VARCHAR) and run FIRST. Place it
        // in the string-compare tier so it runs after numeric + indexed
        // predicates, whose result already prunes the rows it has to probe.
        //
        // roaring_match sits in the same tier for the same reasons: its per-row
        // cost is a binary search over the bitmap's containers rather than a
        // hash, but it is likewise index-less (its index-only fallback also
        // reverse-looks-up per row), so it must run after the numeric and
        // indexed predicates that can prune what it has to probe.
        if (input->name() == "PhyBloomFilterExpr" ||
            input->name() == "PhyRoaringFilterExpr") {
            // A JSON-path membership probe parses JSON and resolves a pointer
            // per evaluated row, which is a heavy operation; bucket it with
            // the other JSON predicates instead of the string-compare tier so
            // it runs after cheaper predicates that can prune its rows.
            if (input->IsSource() && input->GetColumnInfo().has_value() &&
                IsJsonDataType(input->GetColumnInfo()->data_type_)) {
                json_expr.push_back(i);
                has_heavy_operation = true;
            } else {
                membership_expr.push_back(i);
            }
            continue;
        }

        if (input->IsSource() && input->GetColumnInfo().has_value()) {
            auto column = input->GetColumnInfo().value();
            if (IsNumericDataType(column.data_type_)) {
                numeric_expr.push_back(i);
                continue;
            }
            const bool keep_for_ngram_batch_fusion =
                is_fusible_ngram_like[i] != 0 &&
                fusible_ngram_like_counts[MakeLikeBatchTargetKey(column)] >= 2;
            if (keep_for_ngram_batch_fusion) {
                if (auto unary =
                        std::dynamic_pointer_cast<PhyUnaryRangeFilterExpr>(
                            input)) {
                    unary->SetPreferNgramBatch(true);
                }
            }
            if (CanPromoteToIndexedExpr(
                    segment, column, input, keep_for_ngram_batch_fusion)) {
                indexed_expr.push_back(i);
                continue;
            }

            if (IsStringDataType(column.data_type_)) {
                if (IsLikeExpr(input)) {
                    has_heavy_operation = true;
                    str_like_expr.push_back(i);
                    if (and_conjunction) {
                        like_indices.push_back(i);
                    }
                } else {
                    string_expr.push_back(i);
                }
                continue;
            }

            if (IsArrayDataType(column.data_type_)) {
                if (IsLikeExpr(input)) {
                    has_heavy_operation = true;
                    array_like_expr.push_back(i);
                    if (and_conjunction) {
                        like_indices.push_back(i);
                    }
                } else {
                    array_expr.push_back(i);
                }
                continue;
            }

            if (IsJsonDataType(column.data_type_)) {
                if (IsLikeExpr(input)) {
                    json_like_expr.push_back(i);
                    if (and_conjunction) {
                        like_indices.push_back(i);
                    }
                } else {
                    json_expr.push_back(i);
                }
                has_heavy_operation = true;
                continue;
            }
        }

        // NOTE: do NOT extend this recursion through PhyLogicalUnaryExpr (NOT).
        // The GIS split nodes' all-ones `valid` is only sound because a split
        // group can never sit under a negation -- see the PRECONDITION in
        // GISConjunctExpr.cpp. Reordering (and thus splitting) a conjunction
        // under a NOT would negate that all-ones `valid` into selecting
        // null-geometry rows.
        if (input->name() == "PhyConjunctFilterExpr") {
            bool sub_expr_heavy = false;
            auto sub_expr =
                std::static_pointer_cast<PhyConjunctFilterExpr>(input);
            ReorderConjunctExpr(sub_expr, context, sub_expr_heavy);
            has_heavy_operation |= sub_expr_heavy;
            if (sub_expr_heavy) {
                heavy_conjunct_expr.push_back(i);
            } else {
                light_conjunct_expr.push_back(i);
            }
            continue;
        }

        if (input->name() == "PhyCompareFilterExpr") {
            compare_expr.push_back(i);
            has_heavy_operation = true;
            continue;
        }

        other_expr.push_back(i);
    }

    reorder.reserve(inputs.size());
    if (namespace_expr_idx.has_value()) {
        reorder.push_back(*namespace_expr_idx);
    }
    // Final reorder sequence:
    // 1. Namespace column expression (if exists)
    // 2. Numeric column expressions (fastest to evaluate)
    // 3. Indexed column expressions (can use index for efficient filtering)
    // 4. String column expressions
    // 5. Membership probe expressions, bloom_match and roaring_match
    //    (index-less; ~string-compare cost, run after numeric + indexed so
    //    their result already prunes the probe)
    // 6. Light conjunct expressions (conjunctions without heavy operations)
    // 7. Other expressions
    // 8. Array column expression
    // 9. String like expression
    // 10. Array like expression
    // 11. JSON column expressions (expensive to evaluate)
    // 12. JSON like expression (more expensive than common json compare)
    // 13. Heavy conjunct expressions (conjunctions with heavy operations)
    // 14. Compare filter expressions (most expensive, comparing two columns)
    reorder.insert(reorder.end(), numeric_expr.begin(), numeric_expr.end());
    reorder.insert(reorder.end(), indexed_expr.begin(), indexed_expr.end());
    reorder.insert(reorder.end(), string_expr.begin(), string_expr.end());
    reorder.insert(
        reorder.end(), membership_expr.begin(), membership_expr.end());
    reorder.insert(
        reorder.end(), light_conjunct_expr.begin(), light_conjunct_expr.end());
    reorder.insert(reorder.end(), other_expr.begin(), other_expr.end());
    reorder.insert(reorder.end(), array_expr.begin(), array_expr.end());
    reorder.insert(reorder.end(), str_like_expr.begin(), str_like_expr.end());
    reorder.insert(
        reorder.end(), array_like_expr.begin(), array_like_expr.end());
    reorder.insert(reorder.end(), json_expr.begin(), json_expr.end());
    reorder.insert(reorder.end(), json_like_expr.begin(), json_like_expr.end());

    // Reserve position for like_conjunct (will be added to inputs_ at runtime)
    bool has_batch_like = like_indices.size() > 1;
    if (has_batch_like) {
        reorder.push_back(
            inputs.size());  // inputs.size() will be like_conjunct's index
        expr->SetLikeIndices(std::move(like_indices));
    }
    reorder.insert(
        reorder.end(), heavy_conjunct_expr.begin(), heavy_conjunct_expr.end());
    reorder.insert(reorder.end(), compare_expr.begin(), compare_expr.end());

    size_t expected_size = inputs.size() + (has_batch_like ? 1 : 0);
    AssertInfo(reorder.size() == expected_size,
               "reorder size:{} but expected size:{}",
               reorder.size(),
               expected_size);

    expr->Reorder(reorder);
}

inline void
OptimizeCompiledExprs(ExecContext* context, const std::vector<ExprPtr>& exprs) {
    std::chrono::high_resolution_clock::time_point start =
        std::chrono::high_resolution_clock::now();
    for (const auto& expr : exprs) {
        if (expr->name() == "PhyConjunctFilterExpr") {
            LOG_DEBUG("before reoder filter expression: {}", expr->ToString());
            auto conjunct_expr =
                std::static_pointer_cast<PhyConjunctFilterExpr>(expr);
            bool has_heavy_operation = false;
            ReorderConjunctExpr(conjunct_expr, context, has_heavy_operation);
            LOG_DEBUG("after reorder filter expression: {}", expr->ToString());
        }
    }
    std::chrono::high_resolution_clock::time_point end =
        std::chrono::high_resolution_clock::now();
    double cost =
        std::chrono::duration<double, std::micro>(end - start).count();
    milvus::monitor::internal_core_optimize_expr_latency.Observe(cost / 1000);
}

static void
AssignEvalOrderForExpr(const ExprPtr& expr,
                       ExecutionExplainRecorder* explain,
                       int32_t& next_order) {
    if (!expr || explain == nullptr) {
        return;
    }
    if (auto cached = std::dynamic_pointer_cast<RawExprCacheAdapter>(expr)) {
        AssignEvalOrderForExpr(cached->wrapped_expr(), explain, next_order);
        return;
    }
    if (auto conjunct =
            std::dynamic_pointer_cast<PhyConjunctFilterExpr>(expr)) {
        conjunct->SetEvalOrderBase(next_order);
        const auto& inputs = conjunct->GetInputsRef();
        const auto order = conjunct->GetReorder();
        if (!order.empty()) {
            for (size_t idx : order) {
                if (idx >= inputs.size() || conjunct->IsBatchNgramIndex(idx)) {
                    continue;
                }
                AssignEvalOrderForExpr(inputs[idx], explain, next_order);
            }
        } else {
            for (const auto& child : inputs) {
                AssignEvalOrderForExpr(child, explain, next_order);
            }
        }
        return;
    }
    if (auto like_conjunct =
            std::dynamic_pointer_cast<PhyLikeConjunctExpr>(expr)) {
        for (const auto& leaf : like_conjunct->ngram_exprs()) {
            if (leaf && leaf->expr_id() != 0) {
                FieldId fid(0);
                if (auto col = leaf->GetColumnInfo(); col.has_value()) {
                    fid = col->field_id_;
                }
                explain->SetEvalOrder(leaf->expr_id(), next_order++, fid);
            }
        }
        return;
    }
    if (auto gis_coarse =
            std::dynamic_pointer_cast<PhyGISCoarseConjunctExpr>(expr)) {
        const auto& st = gis_coarse->group_state();
        const bool has_index = !st.preds.empty() && st.preds.front().has_index;
        if (has_index) {
            for (const auto& p : st.preds) {
                if (p.expr_id != 0) {
                    explain->SetEvalOrder(p.expr_id, next_order++, st.field_id);
                }
            }
        }
        return;
    }
    if (auto gis_refine =
            std::dynamic_pointer_cast<PhyGISRefineConjunctExpr>(expr)) {
        const auto& st = gis_refine->group_state();
        const bool has_index = !st.preds.empty() && st.preds.front().has_index;
        if (!has_index) {
            for (const auto& p : st.preds) {
                if (p.expr_id != 0) {
                    explain->SetEvalOrder(p.expr_id, next_order++, st.field_id);
                }
            }
        }
        return;
    }
    for (const auto& child : expr->GetInputsRef()) {
        AssignEvalOrderForExpr(child, explain, next_order);
    }
    if (expr->expr_id() != 0) {
        FieldId fid(0);
        if (auto col = expr->GetColumnInfo(); col.has_value()) {
            fid = col->field_id_;
        }
        explain->SetEvalOrder(expr->expr_id(), next_order++, fid);
    }
}

void
AssignExplainEvalOrders(const std::vector<ExprPtr>& exprs,
                        ExecutionExplainRecorder* explain,
                        int32_t& next_order) {
    if (explain == nullptr) {
        return;
    }
    for (const auto& expr : exprs) {
        AssignEvalOrderForExpr(expr, explain, next_order);
    }
}

namespace {

template <typename Fn>
void
ForEachCompiledExplainLeaf(const ExprPtr& expr, Fn&& fn) {
    if (!expr) {
        return;
    }
    if (auto cached = std::dynamic_pointer_cast<RawExprCacheAdapter>(expr)) {
        ForEachCompiledExplainLeaf(cached->wrapped_expr(), fn);
        return;
    }
    if (auto like_conjunct =
            std::dynamic_pointer_cast<PhyLikeConjunctExpr>(expr)) {
        for (const auto& leaf : like_conjunct->ngram_exprs()) {
            if (leaf && leaf->expr_id() != 0) {
                FieldId fid(0);
                if (auto col = leaf->GetColumnInfo(); col.has_value()) {
                    fid = col->field_id_;
                }
                fn(leaf->expr_id(), fid);
            }
        }
        return;
    }
    if (auto gis_coarse =
            std::dynamic_pointer_cast<PhyGISCoarseConjunctExpr>(expr)) {
        const auto& st = gis_coarse->group_state();
        for (const auto& p : st.preds) {
            if (p.expr_id != 0) {
                fn(p.expr_id, st.field_id);
            }
        }
        return;
    }
    if (auto gis_refine =
            std::dynamic_pointer_cast<PhyGISRefineConjunctExpr>(expr)) {
        const auto& st = gis_refine->group_state();
        for (const auto& p : st.preds) {
            if (p.expr_id != 0) {
                fn(p.expr_id, st.field_id);
            }
        }
        return;
    }
    for (const auto& child : expr->GetInputsRef()) {
        ForEachCompiledExplainLeaf(child, fn);
    }
    if (expr->expr_id() != 0) {
        FieldId fid(0);
        if (auto col = expr->GetColumnInfo(); col.has_value()) {
            fid = col->field_id_;
        }
        fn(expr->expr_id(), fid);
    }
}

template <typename Fn>
void
ForEachCompiledExplainExprId(const ExprPtr& expr, Fn&& fn) {
    ForEachCompiledExplainLeaf(expr,
                               [&](int64_t expr_id, FieldId) { fn(expr_id); });
}

}  // namespace

void
MarkExplainEvalEntered(const std::vector<ExprPtr>& exprs,
                       ExecutionExplainRecorder* explain) {
    if (explain == nullptr) {
        return;
    }
    for (const auto& expr : exprs) {
        ForEachCompiledExplainExprId(
            expr, [&](int64_t expr_id) { explain->MarkEvalEntered(expr_id); });
    }
}

void
RecordWholeFilterCacheHitExplain(const std::vector<ExprPtr>& exprs,
                                 ExecutionExplainRecorder* explain,
                                 int64_t rows_in,
                                 int64_t rows_out) {
    if (explain == nullptr) {
        return;
    }
    const bool bare_single_leaf =
        exprs.size() == 1 && exprs[0] != nullptr && exprs[0]->expr_id() != 0;
    std::set<int64_t> seen;
    for (const auto& expr : exprs) {
        ForEachCompiledExplainLeaf(
            expr, [&](int64_t expr_id, FieldId field_id) {
                if (!seen.insert(expr_id).second) {
                    return;
                }
                explain->RecordDecision(field_id,
                                        expr_id,
                                        /*used_index=*/false,
                                        /*index_id=*/0,
                                        /*family=*/"",
                                        /*nested=*/false,
                                        /*path=*/"",
                                        DeclineReason::kCached);
                explain->MarkLeafEvaluated(expr_id);
                if (bare_single_leaf) {
                    explain->AddRows(expr_id, rows_in, rows_out);
                }
            });
    }
}

void
MarkExplainDomainEmpty(const ExprPtr& expr, ExecutionExplainRecorder* explain) {
    if (explain == nullptr || !expr) {
        return;
    }
    ForEachCompiledExplainExprId(
        expr, [&](int64_t expr_id) { explain->MarkDomainEmpty(expr_id); });
}

void
MarkExplainDomainNonEmpty(const ExprPtr& expr,
                          ExecutionExplainRecorder* explain) {
    if (explain == nullptr || !expr) {
        return;
    }
    ForEachCompiledExplainExprId(
        expr, [&](int64_t expr_id) { explain->MarkDomainNonEmpty(expr_id); });
}

namespace {

void
BindExprNodeToOperator(
    const ExprPtr& expr,
    const std::shared_ptr<ExecutionExplainRecorder>& explain_shared) {
    if (!expr) {
        return;
    }
    expr->SetOperatorExplain(explain_shared);
    if (auto cached = std::dynamic_pointer_cast<RawExprCacheAdapter>(expr)) {
        BindExprNodeToOperator(cached->wrapped_expr(), explain_shared);
        return;
    }
    if (auto like_conjunct =
            std::dynamic_pointer_cast<PhyLikeConjunctExpr>(expr)) {
        for (const auto& leaf : like_conjunct->ngram_exprs()) {
            BindExprNodeToOperator(leaf, explain_shared);
        }
    }
    for (const auto& child : expr->GetInputsRef()) {
        BindExprNodeToOperator(child, explain_shared);
    }
}

}  // namespace

void
BindExplainExprsToOperator(
    const std::vector<ExprPtr>& exprs,
    const std::shared_ptr<ExecutionExplainRecorder>& explain_shared,
    ExecutionExplainRecorder* explain,
    int32_t operator_step) {
    if (explain_shared == nullptr && explain == nullptr) {
        return;
    }
    if (explain != nullptr && operator_step >= 0) {
        explain->SetDefaultFilterStep(operator_step);
    }
    for (const auto& expr : exprs) {
        if (explain_shared != nullptr) {
            BindExprNodeToOperator(expr, explain_shared);
        }
        if (explain != nullptr && operator_step >= 0) {
            ForEachCompiledExplainExprId(expr, [&](int64_t expr_id) {
                explain->BindExprToOperator(expr_id, operator_step);
            });
        }
    }
}

TargetBitmap
EvalExprSetOverAllBatches(ExprSet& expr_set,
                          EvalCtx& eval_ctx,
                          int64_t total_rows,
                          const char* what) {
    std::vector<VectorPtr> results;
    TargetBitmap bitset;
    TargetBitmap valid_bitset;
    while (static_cast<int64_t>(bitset.size()) < total_rows) {
        expr_set.Eval(0, 1, true, eval_ctx, results);

        AssertInfo(results.size() == 1 && results[0] != nullptr,
                   "{}: filter expr returned null result",
                   what);
        auto col_vec = std::dynamic_pointer_cast<ColumnVector>(results[0]);
        if (col_vec == nullptr) {
            ThrowInfo(
                UnexpectedError, "{}: result should be ColumnVector", what);
        }
        if (!col_vec->IsBitmap()) {
            ThrowInfo(UnexpectedError, "{}: result should be bitmap", what);
        }
        auto col_vec_size = col_vec->size();
        AssertInfo(col_vec_size > 0,
                   "{}: filter expr returned empty batch after {} of {} rows",
                   what,
                   bitset.size(),
                   total_rows);
        TargetBitmapView view(col_vec->GetRawData(), col_vec_size);
        bitset.append(view);
        TargetBitmapView valid_view(col_vec->GetValidRawData(), col_vec_size);
        valid_bitset.append(valid_view);
    }
    AssertInfo(static_cast<int64_t>(bitset.size()) == total_rows,
               "{}: filter bitset size {} must match total rows {}",
               what,
               bitset.size(),
               total_rows);
    // Fold UNKNOWN (NULL) into FALSE explicitly (data &= valid) instead of
    // relying on the convention that UNKNOWN rows carry data=0.
    bitset.inplace_and(valid_bitset, bitset.size());
    return bitset;
}

}  // namespace exec
}  // namespace milvus
