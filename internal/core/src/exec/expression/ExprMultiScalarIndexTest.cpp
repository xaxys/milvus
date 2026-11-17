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

// One field, several scalar indexes, end to end with real index objects: a
// sealed segment carries the raw column plus two real indexes of different
// types, both are loaded through LoadIndex(), and every filter is compared
// against the same filter evaluated over the raw column only.
//
// What this pins:
//   * a second scalar index on a field that already has one loads instead of
//     tripping the old AssertInfo(!has_index),
//   * both stay visible as separate capability entries of the field
//     (IndexCapability(field).entries().size() == 2), keyed by their own
//     indexID,
//   * the leaf selects an entry from that metadata alone (exec::DetermineExecPath
//     over index::ReaderCaps) and pins exactly one: Equal with INVERTED+NGRAM,
//     ranges and IN with STL_SORT+INVERTED, and the rows it returns are the rows
//     the raw-data evaluation returns.

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ExprBatchTestUtils.h"
#include "ExprIndexIntegrationTestUtils.h"
#include "common/FeatureBits.h"
#include "common/FieldData.h"
#include "common/Types.h"
#include "exec/expression/ConjunctExpr.h"
#include "exec/expression/LikeConjunctExpr.h"
#include "exec/expression/ValueLookupSource.h"
#include "gtest/gtest.h"
#include "index/Meta.h"
#include "index/contracts/query/IIndexReaderBase.h"
#include "index/contracts/query/INgramReader.h"
#include "pb/plan.pb.h"
#include "query/PlanNode.h"
#include "segcore/SegmentSealed.h"
#include "segcore/indexing/FieldIndexCapability.h"
#include "test_utils/GenExprProto.h"

using namespace milvus;
using namespace milvus::query;
using namespace milvus::segcore;

namespace {

using milvus::test::expr_index::BuildIndex;
using milvus::test::expr_index::InstallIndex;
using milvus::test::expr_index::OpenedIndex;
using milvus::test::expr_index::RawFieldFiles;

// Row i of the column holds value i, so a filter result reads as "which rows
// matched". The duplicate in each column keeps a row-identity-only
// implementation from agreeing with the raw scan by accident.
const std::vector<std::string> kVarCharValues = {
    /* 0 */ "prefix_alpha",
    /* 1 */ "other_alpha",
    /* 2 */ "prefix_beta",
    /* 3 */ "other_beta",
    /* 4 */ "prefix_gamma",
    /* 5 */ "other_gamma",
    /* 6 */ "prefix_beta",
    /* 7 */ "other_delta",
    /* 8 */ "prefix_epsilon",
    /* 9 */ "other_epsilon",
};

const std::vector<int64_t> kInt64Values = {
    10, 20, 30, 40, 40, 50, 60, 70, 80, 90};

// The rows the raw column must match. Checked explicitly as well, so a broken
// raw evaluation cannot make both sides of a comparison agree on a wrong answer.
void
ExpectHitRows(const ColumnVectorPtr& result,
              const std::vector<size_t>& expected_rows,
              const std::string& what) {
    ASSERT_NE(result, nullptr) << what;
    TargetBitmapView values(result->GetRawData(), result->size());
    for (size_t i = 0; i < result->size(); ++i) {
        const bool expected =
            std::find(expected_rows.begin(), expected_rows.end(), i) !=
            expected_rows.end();
        EXPECT_EQ(values[i], expected) << what << ": row " << i;
    }
}

// Row-by-row equality of a result over the indexed segment with the same result
// over the raw-data segment: matched row ids, hit count and validity bits.
void
ExpectSameFilterResult(const ColumnVectorPtr& raw,
                       const ColumnVectorPtr& indexed,
                       const std::string& what) {
    ASSERT_NE(raw, nullptr) << what;
    ASSERT_NE(indexed, nullptr) << what;
    ASSERT_EQ(raw->size(), indexed->size()) << what;
    TargetBitmapView raw_values(raw->GetRawData(), raw->size());
    TargetBitmapView raw_valid(raw->GetValidRawData(), raw->size());
    TargetBitmapView index_values(indexed->GetRawData(), indexed->size());
    TargetBitmapView index_valid(indexed->GetValidRawData(), indexed->size());
    int64_t raw_hits = 0;
    int64_t index_hits = 0;
    for (size_t i = 0; i < raw->size(); ++i) {
        EXPECT_EQ(index_valid[i], raw_valid[i]) << what << ": row " << i;
        EXPECT_EQ(index_values[i], raw_values[i]) << what << ": row " << i;
        raw_hits += raw_valid[i] && raw_values[i];
        index_hits += index_valid[i] && index_values[i];
    }
    EXPECT_EQ(index_hits, raw_hits) << what;
}

ColumnVectorPtr
EvaluateFilter(const expr::TypedExprPtr& filter_expr,
               const segcore::SegmentInternalInterface* segment,
               int64_t row_count) {
    auto plan = std::make_shared<plan::FilterBitsNode>(DEFAULT_PLANNODE_ID,
                                                       filter_expr);
    return milvus::test::gen_filter_res(
        plan.get(), segment, row_count, MAX_TIMESTAMP);
}

// Installs one already-opened reader under an explicit indexID, so a test can
// decide which index is the field's smallest and which one is loaded second.
void
InstallIndexWithId(segcore::SegmentSealed& segment,
                   FieldId field_id,
                   DataType field_type,
                   int64_t index_id,
                   OpenedIndex opened,
                   std::map<std::string, std::string> extra_params = {}) {
    segcore::LoadIndexInfo info{};
    info.field_id = field_id.get();
    info.field_type = field_type;
    info.index_id = index_id;
    info.index_engine_version = 3;
    info.index_family = opened.family;
    info.index_value_type = opened.reader->ValueType();
    info.index_caps = opened.caps;
    info.num_rows = opened.reader->Count();
    for (const auto& [key, value] : opened.params.items()) {
        info.index_params.emplace(
            key, value.is_string() ? value.get<std::string>() : value.dump());
    }
    for (auto& [key, value] : extra_params) {
        info.index_params.emplace(std::move(key), std::move(value));
    }
    info.index = std::move(opened.index);
    // The raw column stays loaded in these fixtures, exactly as it does for a
    // field whose index reports no raw data.
    info.load_resource_request = LoadResourceRequest{};
    segment.LoadIndex(info);
}

proto::plan::GenericValue
Int64Literal(int64_t value) {
    proto::plan::GenericValue val;
    val.set_int64_val(value);
    return val;
}

}  // namespace

// Case 1: INVERTED + NGRAM on one VARCHAR field. Equal must return the raw-data
// rows (it is served by INVERTED: an ngram index answers pattern operators and
// nothing else), LIKE 'prefix%' must return the raw-data rows (it is served by
// the NGRAM channel -- PrefixMatch + the literal "prefix" is exactly what the
// planner makes of LIKE 'prefix%').
TEST(MultiScalarIndexExprTest,
     VarCharInvertedAndNgramOnOneFieldBothServeQueries) {
    constexpr int64_t kInvertedIndexId = 3101;
    constexpr int64_t kNgramIndexId = 3102;

    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

    // Oracle: the same column with no index at all.
    RawFieldFiles raw_files;
    auto raw_segment = CreateSealedSegment(schema);
    raw_segment->LoadFieldData(raw_files.Prepare(varchar_fid, {field_data}));

    // Feature under test: one field, two real scalar indexes, both loaded.
    RawFieldFiles indexed_files;
    auto indexed_segment = CreateSealedSegment(schema);
    indexed_segment->LoadFieldData(
        indexed_files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*indexed_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kInvertedIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::INVERTED_INDEX_TYPE,
                                  {field_data}));
    InstallIndexWithId(*indexed_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kNgramIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {field_data},
                                  {{milvus::index::MIN_GRAM, 2},
                                   {milvus::index::MAX_GRAM, 4}}));

    // Silently dropping either load has to fail right here: both entries have to
    // be visible as field capability metadata, keyed by their own indexID.
    const auto capability =
        indexed_segment->ResolveIndexCapability(nullptr, varchar_fid);
    ASSERT_EQ(capability.entries().size(), 2u)
        << "INVERTED and NGRAM must both stay loaded on one field";
    EXPECT_EQ(
        capability.entries()[0].key,
        (milvus::segcore::IndexKey{
            varchar_fid,
            milvus::segcore::IndexIdentity::PreBuiltIndex(kInvertedIndexId)}));
    EXPECT_TRUE(capability.entries()[0].caps.predicate);
    EXPECT_FALSE(capability.entries()[0].caps.ngram_candidates);
    EXPECT_EQ(
        capability.entries()[1].key,
        (milvus::segcore::IndexKey{
            varchar_fid,
            milvus::segcore::IndexIdentity::PreBuiltIndex(kNgramIndexId)}));
    EXPECT_FALSE(capability.entries()[1].caps.predicate)
        << "an ngram entry is a candidate family: it never serves an exact op";
    EXPECT_TRUE(capability.entries()[1].caps.ngram_candidates);
    EXPECT_FALSE(capability.entries()[1].caps.exact);

    proto::plan::GenericValue equal_value;
    equal_value.set_string_val("prefix_beta");
    auto equal_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::Equal,
        equal_value,
        std::vector<proto::plan::GenericValue>());

    auto raw_equal =
        EvaluateFilter(equal_expr, raw_segment.get(), kVarCharValues.size());
    ExpectHitRows(raw_equal, {2, 6}, "Equal \"prefix_beta\"");
    ExpectSameFilterResult(
        raw_equal,
        EvaluateFilter(
            equal_expr, indexed_segment.get(), kVarCharValues.size()),
        "Equal \"prefix_beta\" over INVERTED+NGRAM");
    // The leaf committed to the scalar-index path rather than the raw column.
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        equal_expr, indexed_segment.get(), kVarCharValues.size()));

    proto::plan::GenericValue prefix_value;
    prefix_value.set_string_val("prefix");
    auto like_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::PrefixMatch,  // LIKE 'prefix%'
        prefix_value,
        std::vector<proto::plan::GenericValue>());

    auto raw_like =
        EvaluateFilter(like_expr, raw_segment.get(), kVarCharValues.size());
    ExpectHitRows(raw_like, {0, 2, 4, 6, 8}, "LIKE 'prefix%'");
    ExpectSameFilterResult(
        raw_like,
        EvaluateFilter(like_expr, indexed_segment.get(), kVarCharValues.size()),
        "LIKE 'prefix%' over INVERTED+NGRAM");

    proto::plan::GenericValue inner_value;
    inner_value.set_string_val("beta");
    auto inner_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,  // LIKE '%beta%'
        inner_value,
        std::vector<proto::plan::GenericValue>());
    auto raw_inner =
        EvaluateFilter(inner_expr, raw_segment.get(), kVarCharValues.size());
    ExpectSameFilterResult(
        raw_inner,
        EvaluateFilter(
            inner_expr, indexed_segment.get(), kVarCharValues.size()),
        "LIKE '%beta%' over INVERTED+NGRAM");
}

// Case 1b: I4 regression. A field with only an NGRAM index and an Equal leaf: an
// NGRAM index serves pattern leaves only, so the leaf must fall back to the raw
// column rather than borrow it -- a term lookup over n-gram tokens silently
// returns wrong rows.
TEST(MultiScalarIndexExprTest, FamilyPriorityBeatsIndexIdForEquality) {
    // The design doc's priority table prefers BITMAP over INVERTED for an equality
    // predicate. BITMAP is given the LARGER indexID here, so the lowest-indexID
    // tie-break cannot be what produces the choice: only the family rank can.
    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       30,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::INVERTED_INDEX_TYPE,
                                  {field_data}));
    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       31,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::BITMAP_INDEX_TYPE,
                                  {field_data}));

    const auto capability =
        segment->ResolveIndexCapability(nullptr, varchar_fid);
    ASSERT_EQ(capability.entries().size(), 2u);

    exec::ExprIndexRequirement eq{
        .field_id = varchar_fid,
        .reader = exec::RequiredReader::Predicate,
        .value_type = DataType::VARCHAR,
    };
    const auto decision = exec::DetermineExecPath(eq, capability);
    ASSERT_TRUE(decision.key.has_value());
    const auto* chosen = capability.Find(*decision.key);
    ASSERT_NE(chosen, nullptr);
    EXPECT_EQ(chosen->family, "bitmap")
        << "equality must prefer BITMAP over INVERTED even when BITMAP has the "
           "larger indexID";
}

TEST(MultiScalarIndexExprTest, RangePrefersSortOverBitmap) {
    // The design doc's table asks for SORT first on ordered comparisons and BITMAP
    // first on equality. Both arrive as RequiredReader::Predicate; only the leaf's
    // is_range flag separates them. SORT gets the LARGER indexID so the lowest-id
    // tie-break cannot be what produces the range choice.
    auto schema = std::make_shared<Schema>();
    auto int_fid = schema->AddDebugField("int64_field", DataType::INT64);
    auto field_data =
        std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
    field_data->FillFieldData(kInt64Values.data(), kInt64Values.size());

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(int_fid, {field_data}));
    InstallIndexWithId(*segment,
                       int_fid,
                       DataType::INT64,
                       40,
                       BuildIndex(int_fid,
                                  DataType::INT64,
                                  milvus::index::BITMAP_INDEX_TYPE,
                                  {field_data}));
    InstallIndexWithId(*segment,
                       int_fid,
                       DataType::INT64,
                       41,
                       BuildIndex(int_fid,
                                  DataType::INT64,
                                  milvus::index::ASCENDING_SORT,
                                  {field_data}));

    const auto capability = segment->ResolveIndexCapability(nullptr, int_fid);
    ASSERT_EQ(capability.entries().size(), 2u);

    auto family_for = [&](bool is_range) {
        exec::ExprIndexRequirement req{
            .field_id = int_fid,
            .reader = exec::RequiredReader::Predicate,
            .value_type = DataType::INT64,
            .is_range = is_range,
        };
        const auto decision = exec::DetermineExecPath(req, capability);
        EXPECT_TRUE(decision.key.has_value());
        const auto* chosen = capability.Find(*decision.key);
        EXPECT_NE(chosen, nullptr);
        return chosen == nullptr ? std::string{} : chosen->family;
    };

    EXPECT_EQ(family_for(true), "sort")
        << "an ordered comparison must prefer SORT over BITMAP";
    EXPECT_EQ(family_for(false), "bitmap")
        << "equality must still prefer BITMAP over SORT";
}

TEST(MultiScalarIndexExprTest, EqualNeverUsesAnNgramOnlyField) {
    constexpr int64_t kNgramIndexId = 3111;

    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

    RawFieldFiles raw_files;
    auto raw_segment = CreateSealedSegment(schema);
    raw_segment->LoadFieldData(raw_files.Prepare(varchar_fid, {field_data}));

    RawFieldFiles indexed_files;
    auto indexed_segment = CreateSealedSegment(schema);
    indexed_segment->LoadFieldData(
        indexed_files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*indexed_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kNgramIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {field_data},
                                  {{milvus::index::MIN_GRAM, 2},
                                   {milvus::index::MAX_GRAM, 4}}));

    const auto capability =
        indexed_segment->ResolveIndexCapability(nullptr, varchar_fid);
    ASSERT_EQ(capability.entries().size(), 1u);
    EXPECT_TRUE(capability.entries()[0].caps.ngram_candidates);

    proto::plan::GenericValue equal_value;
    equal_value.set_string_val("prefix_beta");
    auto equal_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::Equal,
        equal_value,
        std::vector<proto::plan::GenericValue>());

    auto raw_equal =
        EvaluateFilter(equal_expr, raw_segment.get(), kVarCharValues.size());
    ExpectSameFilterResult(
        raw_equal,
        EvaluateFilter(
            equal_expr, indexed_segment.get(), kVarCharValues.size()),
        "Equal \"prefix_beta\" over an NGRAM-only field");
    EXPECT_FALSE(milvus::test::CanExprExecuteAllAtOnce(
        equal_expr, indexed_segment.get(), kVarCharValues.size()))
        << "NGRAM cannot serve Equal => fall back to the raw column";
}

// Case 2: STL_SORT + INVERTED on one INT64 field. Open-ended ranges and `in`
// must return the raw-data rows. Capability metadata is ordered by index
// identity, so both indexID orders are run: whichever of the two the leaf lands
// on has to be able to serve the operator (neither may be handed a lookup shape
// it cannot answer instead of falling back to the raw column).
TEST(MultiScalarIndexExprTest,
     Int64StlSortAndInvertedOnOneFieldBothServeQueries) {
    auto schema = std::make_shared<Schema>();
    auto int64_fid = schema->AddDebugField("int64_field", DataType::INT64);
    auto field_data =
        std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
    field_data->FillFieldData(kInt64Values.data(), kInt64Values.size());

    // Oracle: the same column with no index at all.
    RawFieldFiles raw_files;
    auto raw_segment = CreateSealedSegment(schema);
    raw_segment->LoadFieldData(raw_files.Prepare(int64_fid, {field_data}));

    auto greater_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(int64_fid, DataType::INT64),
        proto::plan::OpType::GreaterThan,
        Int64Literal(45),
        std::vector<proto::plan::GenericValue>());
    auto less_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(int64_fid, DataType::INT64),
        proto::plan::OpType::LessThan,
        Int64Literal(35),
        std::vector<proto::plan::GenericValue>());
    auto in_expr = std::make_shared<expr::TermFilterExpr>(
        expr::ColumnInfo(int64_fid, DataType::INT64),
        std::vector<proto::plan::GenericValue>{
            Int64Literal(30), Int64Literal(90), Int64Literal(15)},
        false);

    auto raw_greater =
        EvaluateFilter(greater_expr, raw_segment.get(), kInt64Values.size());
    ExpectHitRows(raw_greater, {5, 6, 7, 8, 9}, "> 45");
    auto raw_less =
        EvaluateFilter(less_expr, raw_segment.get(), kInt64Values.size());
    ExpectHitRows(raw_less, {0, 1, 2}, "< 35");
    auto raw_in =
        EvaluateFilter(in_expr, raw_segment.get(), kInt64Values.size());
    ExpectHitRows(raw_in, {2, 9}, "in [30, 90, 15]");

    struct IndexIdOrder {
        int64_t stl_sort_id;
        int64_t inverted_id;
    };
    const std::vector<IndexIdOrder> orderings = {
        {3301, 3302},  // STL_SORT is the first capability entry
        {3312, 3311},  // INVERTED is the first capability entry
    };

    for (const auto& ordering : orderings) {
        RawFieldFiles indexed_files;
        auto indexed_segment = CreateSealedSegment(schema);
        indexed_segment->LoadFieldData(
            indexed_files.Prepare(int64_fid, {field_data}));
        InstallIndexWithId(*indexed_segment,
                           int64_fid,
                           DataType::INT64,
                           ordering.stl_sort_id,
                           BuildIndex(int64_fid,
                                      DataType::INT64,
                                      milvus::index::ASCENDING_SORT,
                                      {field_data}));
        InstallIndexWithId(*indexed_segment,
                           int64_fid,
                           DataType::INT64,
                           ordering.inverted_id,
                           BuildIndex(int64_fid,
                                      DataType::INT64,
                                      milvus::index::INVERTED_INDEX_TYPE,
                                      {field_data}));

        // Silently dropping either load has to fail right here.
        const auto capability =
            indexed_segment->ResolveIndexCapability(nullptr, int64_fid);
        ASSERT_EQ(capability.entries().size(), 2u)
            << "STL_SORT and INVERTED must both stay loaded";
        EXPECT_EQ(capability.entries()[0].key.identity.ToString(),
                  std::to_string(
                      std::min(ordering.stl_sort_id, ordering.inverted_id)));
        EXPECT_EQ(capability.entries()[1].key.identity.ToString(),
                  std::to_string(
                      std::max(ordering.stl_sort_id, ordering.inverted_id)));
        // Both are exact predicate readers, so either may serve any of the three
        // operators below.
        for (const auto& entry : capability.entries()) {
            EXPECT_TRUE(entry.caps.predicate);
            EXPECT_TRUE(entry.caps.exact);
        }

        ExpectSameFilterResult(
            raw_greater,
            EvaluateFilter(
                greater_expr, indexed_segment.get(), kInt64Values.size()),
            "> 45 over STL_SORT+INVERTED");
        ExpectSameFilterResult(
            raw_less,
            EvaluateFilter(
                less_expr, indexed_segment.get(), kInt64Values.size()),
            "< 35 over STL_SORT+INVERTED");
        ExpectSameFilterResult(
            raw_in,
            EvaluateFilter(in_expr, indexed_segment.get(), kInt64Values.size()),
            "in [30, 90, 15] over STL_SORT+INVERTED");

        // None of the three may have fallen back to the raw column.
        EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
            greater_expr, indexed_segment.get(), kInt64Values.size()));
        EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
            less_expr, indexed_segment.get(), kInt64Values.size()));
        EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
            in_expr, indexed_segment.get(), kInt64Values.size()));
    }
}

// Case 3: two casts on one JSON path are two different entries (the identity is
// the indexID, not the path), so both load, and the typed selection keeps its
// rule: an exact path plus a compatible cast, never an NGRAM sibling.
TEST(MultiScalarIndexExprTest,
     JsonSamePathTwoCastTypesBothLoadAndBothServeQueries) {
    constexpr int64_t kDoubleCastIndexId = 3401;
    constexpr int64_t kVarcharCastIndexId = 3402;

    auto schema = std::make_shared<Schema>();
    auto json_fid = schema->AddDebugField("json_field", DataType::JSON);
    const std::vector<std::string> json_rows = {
        R"({"s": "alpha", "n": 1})",
        R"({"s": "beta", "n": 2})",
        R"({"s": "alpha", "n": 3})",
        R"({"s": "gamma", "n": 4})",
    };
    auto json_field = milvus::test::expr_index::JsonField(json_rows);

    RawFieldFiles indexed_files;
    auto indexed_segment = CreateSealedSegment(schema);
    indexed_segment->LoadFieldData(
        indexed_files.Prepare(json_fid, {json_field}));
    InstallIndexWithId(
        *indexed_segment,
        json_fid,
        DataType::JSON,
        kDoubleCastIndexId,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/n"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/n"}, {JSON_CAST_TYPE, "DOUBLE"}});
    InstallIndexWithId(
        *indexed_segment,
        json_fid,
        DataType::JSON,
        kVarcharCastIndexId,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/s"}, {JSON_CAST_TYPE, "VARCHAR"}}),
        {{JSON_PATH, "/s"}, {JSON_CAST_TYPE, "VARCHAR"}});

    const auto capability =
        indexed_segment->ResolveIndexCapability(nullptr, json_fid);
    ASSERT_EQ(capability.entries().size(), 2u)
        << "two casts on one field are two identities (different indexIDs)";
    EXPECT_EQ(capability.entries()[0].json_path, "/n");
    EXPECT_EQ(capability.entries()[1].json_path, "/s");

    proto::plan::GenericValue equal_value;
    equal_value.set_string_val("alpha");
    auto equal_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"s"}),
        proto::plan::OpType::Equal,
        equal_value);
    auto plan =
        std::make_shared<plan::FilterBitsNode>(DEFAULT_PLANNODE_ID, equal_expr);
    auto result = milvus::test::gen_filter_res(
        plan.get(), indexed_segment.get(), json_rows.size(), MAX_TIMESTAMP);
    ExpectHitRows(result, {0, 2}, "JSON /s == \"alpha\"");
    // The VARCHAR cast at path /s served it; the DOUBLE cast at /n cannot.
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        equal_expr, indexed_segment.get(), json_rows.size()));
}

// Case 4: a flat JSON index over the whole document and a typed index on one
// path both cover the same query. The typed index on the exact path wins for its
// own path; a path only the flat one covers still executes on an index. Neither
// selection may fall back to the raw column, and neither may borrow an NGRAM
// entry, which is why this case also loads one on the same field.
TEST(MultiScalarIndexExprTest, JsonTypedPathBeatsFlatRouterOnTheSamePath) {
    constexpr int64_t kFlatIndexId = 3501;
    constexpr int64_t kTypedIndexId = 3502;
    constexpr int64_t kNgramIndexId = 3503;

    auto schema = std::make_shared<Schema>();
    auto json_fid = schema->AddDebugField("json_field", DataType::JSON);
    const std::vector<std::string> json_rows = {
        R"({"a": {"b": 1, "c": 3}})",
        R"({"a": {"b": 2, "c": 4}})",
        R"({"a": {"c": 3}})",
        R"({"a": {"b": 1, "c": 5}})",
    };
    auto json_field = milvus::test::expr_index::JsonField(json_rows);

    RawFieldFiles raw_files;
    auto raw_segment = CreateSealedSegment(schema);
    raw_segment->LoadFieldData(raw_files.Prepare(json_fid, {json_field}));

    RawFieldFiles indexed_files;
    auto indexed_segment = CreateSealedSegment(schema);
    indexed_segment->LoadFieldData(
        indexed_files.Prepare(json_fid, {json_field}));
    // The flat index routes every path of the document.
    InstallIndexWithId(*indexed_segment,
                       json_fid,
                       DataType::JSON,
                       kFlatIndexId,
                       BuildIndex(json_fid,
                                  DataType::JSON,
                                  milvus::index::INVERTED_INDEX_TYPE,
                                  {json_field},
                                  {{JSON_PATH, ""}, {JSON_CAST_TYPE, "JSON"}}),
                       {{JSON_PATH, ""}, {JSON_CAST_TYPE, "JSON"}});
    // The typed index answers exactly one leaf of it.
    InstallIndexWithId(
        *indexed_segment,
        json_fid,
        DataType::JSON,
        kTypedIndexId,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/a/b"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/a/b"}, {JSON_CAST_TYPE, "DOUBLE"}});
    // Candidate-only sibling: it must never be selected for an exact operator,
    // even though its indexID is the largest of the three.
    InstallIndexWithId(*indexed_segment,
                       json_fid,
                       DataType::JSON,
                       kNgramIndexId,
                       BuildIndex(json_fid,
                                  DataType::JSON,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {json_field},
                                  {{JSON_PATH, "/a/b"},
                                   {JSON_CAST_TYPE, "VARCHAR"},
                                   {milvus::index::MIN_GRAM, 2},
                                   {milvus::index::MAX_GRAM, 4}}),
                       {{JSON_PATH, "/a/b"}, {JSON_CAST_TYPE, "VARCHAR"}});

    const auto capability =
        indexed_segment->ResolveIndexCapability(nullptr, json_fid);
    ASSERT_EQ(capability.entries().size(), 3u);
    // Capability metadata is ordered by index identity, not by load order.
    EXPECT_EQ(capability.entries()[0].key.identity.ToString(),
              std::to_string(kFlatIndexId));
    EXPECT_EQ(capability.entries()[1].key.identity.ToString(),
              std::to_string(kTypedIndexId));
    EXPECT_EQ(capability.entries()[2].key.identity.ToString(),
              std::to_string(kNgramIndexId));
    EXPECT_TRUE(capability.entries()[0].caps.json_paths);
    EXPECT_EQ(capability.entries()[0].json_path, "");
    EXPECT_EQ(capability.entries()[1].json_path, "/a/b");
    EXPECT_TRUE(capability.entries()[2].caps.ngram_candidates);
    EXPECT_FALSE(capability.entries()[2].caps.predicate);

    auto make_equal = [&](std::vector<std::string> path, int64_t value) {
        return std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(json_fid, DataType::JSON, std::move(path)),
            proto::plan::OpType::Equal,
            Int64Literal(value));
    };

    // /a/b is covered by the typed index and by the flat router; the exact path
    // wins, and the NGRAM entry is never a candidate for equality.
    auto typed_expr = make_equal({"a", "b"}, 1);
    auto typed_plan =
        std::make_shared<plan::FilterBitsNode>(DEFAULT_PLANNODE_ID, typed_expr);
    auto typed_result = milvus::test::gen_filter_res(typed_plan.get(),
                                                     indexed_segment.get(),
                                                     json_rows.size(),
                                                     MAX_TIMESTAMP);
    ExpectHitRows(typed_result, {0, 3}, "JSON /a/b == 1");
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        typed_expr, indexed_segment.get(), json_rows.size()));

    // /a/c is only covered by the flat router, so that is the one that serves it.
    auto flat_expr = make_equal({"a", "c"}, 3);
    auto flat_plan =
        std::make_shared<plan::FilterBitsNode>(DEFAULT_PLANNODE_ID, flat_expr);
    auto flat_result = milvus::test::gen_filter_res(flat_plan.get(),
                                                    indexed_segment.get(),
                                                    json_rows.size(),
                                                    MAX_TIMESTAMP);
    ExpectHitRows(flat_result, {0, 2}, "JSON /a/c == 3");
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        flat_expr, indexed_segment.get(), json_rows.size()));

    // The same predicates over the raw column must agree: selection changes the
    // path, never the answer.
    auto raw_typed_expr = make_equal({"a", "b"}, 1);
    auto raw_typed_plan = std::make_shared<plan::FilterBitsNode>(
        DEFAULT_PLANNODE_ID, raw_typed_expr);
    ExpectSameFilterResult(milvus::test::gen_filter_res(raw_typed_plan.get(),
                                                        raw_segment.get(),
                                                        json_rows.size(),
                                                        MAX_TIMESTAMP),
                           typed_result,
                           "JSON /a/b == 1 against the raw column");
}

// Selection rejects an index that cannot serve this literal BEFORE pinning, so a
// pattern query with a literal shorter than the index's min_gram never pins at all.
TEST(MultiScalarIndexExprTest, NgramTooShortLiteralRejectedBeforePin) {
    constexpr FieldId kField(100);

    milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
        kField, milvus::segcore::IndexIdentity::PreBuiltIndex(5001)}};
    entry.family = "ngram";
    entry.value_type = DataType::VARCHAR;
    entry.caps.ngram_candidates = true;
    entry.caps.exact = false;
    entry.params.ngram.min_gram = 3;

    milvus::exec::ExprIndexRequirement req;
    req.field_id = kField;
    req.reader = milvus::exec::RequiredReader::PatternMatch;
    req.has_pattern = true;
    req.pattern = "%ab%";
    req.pattern_op = milvus::index::PatternOp::Match;

    const milvus::segcore::FieldIndexCapability one_field(kField, {entry});
    const auto short_literal = milvus::exec::DetermineExecPath(req, one_field);
    EXPECT_EQ(short_literal.path, milvus::exec::ExprExecPath::RawData)
        << "min_gram 3 cannot answer a 2-character literal; selection must say "
           "so";
    ASSERT_NE(short_literal.fallback_reason,
              milvus::exec::DeclineReason::kNone);
    EXPECT_STREQ(milvus::exec::ToString(short_literal.fallback_reason),
                 "literal_not_supported");

    req.pattern = "%abcd%";
    const auto long_literal = milvus::exec::DetermineExecPath(req, one_field);
    EXPECT_EQ(long_literal.path, milvus::exec::ExprExecPath::ScalarIndex);
    ASSERT_TRUE(long_literal.key.has_value());
    EXPECT_EQ(long_literal.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(5001));
}

TEST(MultiScalarIndexExprTest,
     PatternMatchInvertedDoesNotStarveSiblingFmIndexOrBitmap) {
    constexpr FieldId kField(100);
    auto make_pattern_entry = [](int64_t id, const char* family) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(id)}};
        entry.family = family;
        entry.value_type = DataType::VARCHAR;
        entry.caps.pattern_match = true;
        entry.caps.exact = true;
        return entry;
    };
    auto make_ngram_entry = [](int64_t id) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(id)}};
        entry.family = "ngram";
        entry.value_type = DataType::VARCHAR;
        entry.caps.ngram_candidates = true;
        entry.caps.exact = false;
        entry.params.ngram.min_gram = 3;
        return entry;
    };

    // INVERTED is created first (lowest index_id), followed by BITMAP and FMINDEX.
    milvus::segcore::FieldIndexCapability caps(
        kField,
        {make_pattern_entry(7001, "inverted"),
         make_pattern_entry(7002, "bitmap"),
         make_pattern_entry(7003, "fmindex")});

    for (const auto op : {milvus::index::PatternOp::InnerMatch,
                          milvus::index::PatternOp::PostfixMatch,
                          milvus::index::PatternOp::RegexMatch}) {
        milvus::exec::ExprIndexRequirement req;
        req.field_id = kField;
        req.reader = milvus::exec::RequiredReader::PatternMatch;
        req.value_type = DataType::VARCHAR;
        req.has_pattern = true;
        req.pattern_op = op;
        req.pattern = "abc";
        req.accepts_candidates = true;

        const auto decision = milvus::exec::DetermineExecPath(req, caps);
        EXPECT_EQ(decision.path, milvus::exec::ExprExecPath::ScalarIndex);
        ASSERT_TRUE(decision.key.has_value());
        EXPECT_EQ(decision.key->identity,
                  milvus::segcore::IndexIdentity::PreBuiltIndex(7003));
    }

    // With NGRAM also present: single-leaf InnerMatch / PostfixMatch rank
    // single-phase exact FMINDEX ahead of NGRAM (which still outranks
    // dictionary scans via exact_rank == 0), while two-phase Match / RegexMatch
    // and >=2-leaf batch-fusion requests rank NGRAM ahead of FMINDEX.
    milvus::segcore::FieldIndexCapability with_ngram_caps(
        kField,
        {make_pattern_entry(7001, "inverted"),
         make_pattern_entry(7002, "bitmap"),
         make_pattern_entry(7003, "fmindex"),
         make_ngram_entry(7004)});
    for (const auto op : {milvus::index::PatternOp::InnerMatch,
                          milvus::index::PatternOp::PostfixMatch}) {
        milvus::exec::ExprIndexRequirement req;
        req.field_id = kField;
        req.reader = milvus::exec::RequiredReader::PatternMatch;
        req.value_type = DataType::VARCHAR;
        req.has_pattern = true;
        req.pattern_op = op;
        req.pattern = "abc";
        req.accepts_candidates = true;
        const auto decision =
            milvus::exec::DetermineExecPath(req, with_ngram_caps);
        ASSERT_EQ(decision.candidates.size(), 3u);
        EXPECT_EQ(decision.key->identity,
                  milvus::segcore::IndexIdentity::PreBuiltIndex(7003));
        EXPECT_EQ(decision.candidates[1].identity,
                  milvus::segcore::IndexIdentity::PreBuiltIndex(7004));
        EXPECT_EQ(decision.candidates[2].identity,
                  milvus::segcore::IndexIdentity::PreBuiltIndex(7002));

        req.prefer_ngram_batch = true;
        const auto batch_decision =
            milvus::exec::DetermineExecPath(req, with_ngram_caps);
        ASSERT_TRUE(batch_decision.key.has_value());
        EXPECT_EQ(batch_decision.key->identity,
                  milvus::segcore::IndexIdentity::PreBuiltIndex(7004));
    }
    for (const auto op : {milvus::index::PatternOp::Match,
                          milvus::index::PatternOp::RegexMatch}) {
        milvus::exec::ExprIndexRequirement req;
        req.field_id = kField;
        req.reader = milvus::exec::RequiredReader::PatternMatch;
        req.value_type = DataType::VARCHAR;
        req.has_pattern = true;
        req.pattern_op = op;
        req.pattern = (op == milvus::index::PatternOp::Match) ? "%abc%" : "abc";
        req.accepts_candidates = true;
        const auto decision =
            milvus::exec::DetermineExecPath(req, with_ngram_caps);
        ASSERT_TRUE(decision.key.has_value());
        EXPECT_EQ(decision.key->identity,
                  milvus::segcore::IndexIdentity::PreBuiltIndex(7004));
    }

    // PrefixMatch prefers marisa / sort > inverted > fmindex > bitmap > ngram.
    milvus::segcore::FieldIndexCapability prefix_caps(
        kField,
        {make_ngram_entry(7010),
         make_pattern_entry(7011, "fmindex"),
         make_pattern_entry(7012, "inverted"),
         make_pattern_entry(7013, "marisa")});
    milvus::exec::ExprIndexRequirement prefix_req;
    prefix_req.field_id = kField;
    prefix_req.reader = milvus::exec::RequiredReader::PatternMatch;
    prefix_req.value_type = DataType::VARCHAR;
    prefix_req.has_pattern = true;
    prefix_req.pattern_op = milvus::index::PatternOp::PrefixMatch;
    prefix_req.pattern = "abc";
    const auto prefix_decision =
        milvus::exec::DetermineExecPath(prefix_req, prefix_caps);
    ASSERT_TRUE(prefix_decision.key.has_value());
    EXPECT_EQ(prefix_decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7013));
}

TEST(MultiScalarIndexExprTest,
     WholeArrayEqualityExcludesBitmapAndSelectsSiblingInverted) {
    constexpr FieldId kField(100);
    auto make_entry = [](int64_t id, const char* family) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(id)}};
        entry.family = family;
        entry.value_type = DataType::INT64;
        entry.caps.predicate = true;
        entry.caps.exact = true;
        return entry;
    };

    milvus::segcore::FieldIndexCapability caps(
        kField, {make_entry(7101, "bitmap"), make_entry(7102, "inverted")});

    milvus::exec::ExprIndexRequirement elem_req;
    elem_req.field_id = kField;
    elem_req.reader = milvus::exec::RequiredReader::Predicate;
    elem_req.value_type = DataType::INT64;
    EXPECT_EQ(milvus::exec::DetermineExecPath(elem_req, caps).key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7101));

    milvus::exec::ExprIndexRequirement whole_array_req = elem_req;
    whole_array_req.is_whole_array = true;
    const auto decision =
        milvus::exec::DetermineExecPath(whole_array_req, caps);
    EXPECT_EQ(decision.path, milvus::exec::ExprExecPath::ScalarIndex);
    ASSERT_TRUE(decision.key.has_value());
    EXPECT_EQ(decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7102));
}

TEST(MultiScalarIndexExprTest,
     NgramNullReaderServesOffsetInputWhilePatternMatchDeclines) {
    constexpr FieldId kField(100);
    milvus::segcore::IndexCapabilityEntry ngram_entry{milvus::segcore::IndexKey{
        kField, milvus::segcore::IndexIdentity::PreBuiltIndex(7201)}};
    ngram_entry.family = "ngram";
    ngram_entry.value_type = DataType::VARCHAR;
    ngram_entry.caps.ngram_candidates = true;
    ngram_entry.caps.exact = false;
    ngram_entry.params.ngram.min_gram = 2;

    milvus::segcore::FieldIndexCapability caps(kField, {ngram_entry});

    milvus::exec::ExprIndexRequirement pattern_req;
    pattern_req.field_id = kField;
    pattern_req.reader = milvus::exec::RequiredReader::PatternMatch;
    pattern_req.value_type = DataType::VARCHAR;
    pattern_req.has_pattern = true;
    pattern_req.pattern_op = milvus::index::PatternOp::InnerMatch;
    pattern_req.pattern = "ab";
    pattern_req.accepts_candidates = true;
    pattern_req.has_offset_input = true;
    const auto pattern_decision =
        milvus::exec::DetermineExecPath(pattern_req, caps);
    EXPECT_EQ(pattern_decision.path, milvus::exec::ExprExecPath::RawData);
    EXPECT_EQ(pattern_decision.fallback_reason,
              milvus::exec::DeclineReason::kOffsetInputWithNgram);

    milvus::exec::ExprIndexRequirement null_req;
    null_req.field_id = kField;
    null_req.reader = milvus::exec::RequiredReader::Null;
    null_req.value_type = DataType::VARCHAR;
    null_req.has_offset_input = true;
    const auto null_decision = milvus::exec::DetermineExecPath(null_req, caps);
    EXPECT_EQ(null_decision.path, milvus::exec::ExprExecPath::ScalarIndex);
    EXPECT_EQ(null_decision.fallback_reason,
              milvus::exec::DeclineReason::kNone);
    ASSERT_TRUE(null_decision.key.has_value());
    EXPECT_EQ(null_decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7201));

    // End-to-end execution with an OffsetVector on an index-only NGRAM segment:
    // proves PhyNullExpr reads NgramIndexReader's row-domain INullReader rather
    // than falling back to unloaded raw field data.
    auto schema = std::make_shared<Schema>();
    auto varchar_fid = schema->AddDebugField(
        "varchar_nullable", DataType::VARCHAR, /*nullable=*/true);
    const std::vector<std::string> rows = {"alpha", "", "beta", "", "gamma"};
    // Rows 0, 2, 4 are non-null (0b10101 = 0x15); rows 1, 3 are NULL.
    const uint8_t validity = 0x15;
    auto field_data = milvus::test::expr_index::StringField(
        rows, /*nullable=*/true, &validity);

    RawFieldFiles raw_files;
    auto raw_segment = CreateSealedSegment(schema);
    raw_segment->LoadFieldData(raw_files.Prepare(varchar_fid, {field_data}));

    auto ngram_only_segment = CreateSealedSegment(schema);
    InstallIndexWithId(*ngram_only_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7202,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {field_data},
                                  {{milvus::index::MIN_GRAM, 2},
                                   {milvus::index::MAX_GRAM, 4}}));
    ASSERT_FALSE(ngram_only_segment->HasFieldData(varchar_fid));

    auto eval_null_with_offsets =
        [&](const segcore::SegmentInternalInterface* seg,
            proto::plan::NullExpr_NullOp op,
            exec::OffsetVector& offsets) {
            expr::ColumnInfo col_info(varchar_fid,
                                      DataType::VARCHAR,
                                      std::vector<std::string>{},
                                      /*nullable=*/true);
            auto null_expr = std::make_shared<expr::NullExpr>(col_info, op);
            auto qc = std::make_shared<exec::QueryContext>(
                DEAFULT_QUERY_ID, seg, rows.size(), MAX_TIMESTAMP);
            qc->set_read_schema(schema);
            qc->set_read_snapshot(seg->CaptureReadSnapshot());
            exec::ExecContext ec(qc.get());
            auto compiled =
                exec::CompileExpressions({null_expr}, &ec, {}, false);
            EXPECT_EQ(compiled.size(), 1u);
            exec::EvalCtx eval_ctx(&ec, &offsets);
            VectorPtr out;
            compiled[0]->Eval(eval_ctx, out);
            return std::dynamic_pointer_cast<ColumnVector>(out);
        };

    exec::OffsetVector offsets = {0, 1, 3, 4};
    auto raw_is_null = eval_null_with_offsets(
        raw_segment.get(), proto::plan::NullExpr_NullOp_IsNull, offsets);
    auto idx_is_null = eval_null_with_offsets(
        ngram_only_segment.get(), proto::plan::NullExpr_NullOp_IsNull, offsets);
    ExpectHitRows(idx_is_null, {1, 2}, "VARCHAR IS NULL with offsets on NGRAM");
    ExpectSameFilterResult(
        raw_is_null, idx_is_null, "VARCHAR IS NULL with offsets");

    auto raw_is_not_null = eval_null_with_offsets(
        raw_segment.get(), proto::plan::NullExpr_NullOp_IsNotNull, offsets);
    auto idx_is_not_null =
        eval_null_with_offsets(ngram_only_segment.get(),
                               proto::plan::NullExpr_NullOp_IsNotNull,
                               offsets);
    ExpectHitRows(
        idx_is_not_null, {0, 3}, "VARCHAR IS NOT NULL with offsets on NGRAM");
    ExpectSameFilterResult(
        raw_is_not_null, idx_is_not_null, "VARCHAR IS NOT NULL with offsets");
}

TEST(MultiScalarIndexExprTest, JsonPromotionChecksTargetPathAndValueType) {
    auto schema = std::make_shared<Schema>();
    auto json_fid = schema->AddDebugField("json_field", DataType::JSON);
    auto plain_fid = schema->AddDebugField("plain_str", DataType::VARCHAR);

    const std::vector<std::string> json_rows = {
        R"({"a": "alpha_one", "b": "beta_one", "n": 1})",
        R"({"a": "alpha_two", "b": "beta_two", "n": 2})",
        R"({"a": "gamma", "b": "delta", "n": 3})",
        R"({"a": "omega", "b": "sigma", "n": 4})",
    };
    const std::vector<std::string> plain_rows = {"x", "y", "x", "z"};
    auto json_data = milvus::test::expr_index::JsonField(json_rows);
    auto plain_data = milvus::test::expr_index::StringField(plain_rows);

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(json_fid, {json_data}));
    segment->LoadFieldData(files.Prepare(plain_fid, {plain_data}));

    // Index /a as VARCHAR and /n as DOUBLE; /b remains completely unindexed.
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        7211,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_data},
                   {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "VARCHAR"}}),
        {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "VARCHAR"}});
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        7212,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_data},
                   {{JSON_PATH, "/n"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/n"}, {JSON_CAST_TYPE, "DOUBLE"}});

    proto::plan::GenericValue plain_val;
    plain_val.set_string_val("x");
    auto plain_eq = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(plain_fid, DataType::VARCHAR),
        proto::plan::OpType::Equal,
        plain_val);

    auto render_and = [&](const expr::TypedExprPtr& lhs,
                          const expr::TypedExprPtr& rhs) {
        auto conj = std::make_shared<expr::LogicalBinaryExpr>(
            expr::LogicalBinaryExpr::OpType::And, lhs, rhs);
        auto qc = std::make_shared<exec::QueryContext>(
            DEAFULT_QUERY_ID, segment.get(), json_rows.size(), MAX_TIMESTAMP);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled = exec::CompileExpressions({conj}, &ec, {}, false);
        EXPECT_EQ(compiled.size(), 1u);
        return compiled[0]->ToString();
    };
    const auto json_tag = "FieldId:" + std::to_string(json_fid.get());
    const auto plain_tag = "FieldId:" + std::to_string(plain_fid.get());

    // 1. Indexed JSON paths with matching value types promote ahead of plain_str.
    proto::plan::GenericValue prefix_val;
    prefix_val.set_string_val("alpha");
    auto indexed_json_prefix = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"a"}),
        proto::plan::OpType::PrefixMatch,
        prefix_val);
    {
        const auto rendered = render_and(plain_eq, indexed_json_prefix);
        EXPECT_LT(rendered.find(json_tag), rendered.find(plain_tag))
            << "indexed /a VARCHAR PrefixMatch must promote ahead of "
               "plain_str: "
            << rendered;
    }
    auto indexed_json_num_eq = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"n"}),
        proto::plan::OpType::Equal,
        Int64Literal(1));
    {
        const auto rendered = render_and(plain_eq, indexed_json_num_eq);
        EXPECT_LT(rendered.find(json_tag), rendered.find(plain_tag))
            << "indexed /n DOUBLE Equal must promote ahead of plain_str: "
            << rendered;
    }

    // 2. Unindexed sibling path /b must NOT promote on PrefixMatch or Equal.
    auto unindexed_json_prefix = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"b"}),
        proto::plan::OpType::PrefixMatch,
        prefix_val);
    {
        const auto rendered = render_and(unindexed_json_prefix, plain_eq);
        EXPECT_LT(rendered.find(plain_tag), rendered.find(json_tag))
            << "unindexed /b PrefixMatch must stay behind plain_str: "
            << rendered;
    }
    auto unindexed_json_eq = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"b"}),
        proto::plan::OpType::Equal,
        prefix_val);
    {
        const auto rendered = render_and(unindexed_json_eq, plain_eq);
        EXPECT_LT(rendered.find(plain_tag), rendered.find(json_tag))
            << "unindexed /b Equal must stay behind plain_str: " << rendered;
    }

    // 3. Mismatched value types on indexed paths (/n is DOUBLE, /a is VARCHAR)
    //    must NOT promote.
    auto wrong_type_prefix_on_n = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"n"}),
        proto::plan::OpType::PrefixMatch,
        prefix_val);
    {
        const auto rendered = render_and(wrong_type_prefix_on_n, plain_eq);
        EXPECT_LT(rendered.find(plain_tag), rendered.find(json_tag))
            << "PrefixMatch on DOUBLE-indexed /n must stay behind plain_str: "
            << rendered;
    }
    auto wrong_type_str_eq_on_n = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"n"}),
        proto::plan::OpType::Equal,
        prefix_val);
    {
        const auto rendered = render_and(wrong_type_str_eq_on_n, plain_eq);
        EXPECT_LT(rendered.find(plain_tag), rendered.find(json_tag))
            << "string Equal on DOUBLE-indexed /n must stay behind plain_str: "
            << rendered;
    }
    auto wrong_type_num_eq_on_a = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(
            json_fid, DataType::JSON, std::vector<std::string>{"a"}),
        proto::plan::OpType::Equal,
        Int64Literal(1));
    {
        const auto rendered = render_and(wrong_type_num_eq_on_a, plain_eq);
        EXPECT_LT(rendered.find(plain_tag), rendered.find(json_tag))
            << "numeric Equal on VARCHAR-indexed /a must stay behind "
               "plain_str: "
            << rendered;
    }
}

TEST(MultiScalarIndexExprTest,
     NullReaderSkipsNestedEntryToSelectRowDomainSibling) {
    constexpr FieldId kField(100);
    milvus::segcore::IndexCapabilityEntry nested_entry{
        milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(7251)}};
    nested_entry.family = "inverted";
    nested_entry.value_type = DataType::INT64;
    nested_entry.caps.predicate = true;
    nested_entry.caps.nested = true;
    nested_entry.caps.exact = false;

    milvus::segcore::IndexCapabilityEntry row_entry{milvus::segcore::IndexKey{
        kField, milvus::segcore::IndexIdentity::PreBuiltIndex(7252)}};
    row_entry.family = "inverted";
    row_entry.value_type = DataType::INT64;
    row_entry.caps.predicate = true;
    row_entry.caps.nested = false;
    row_entry.caps.exact = true;

    milvus::segcore::FieldIndexCapability caps(kField,
                                               {nested_entry, row_entry});
    milvus::exec::ExprIndexRequirement req;
    req.field_id = kField;
    req.reader = milvus::exec::RequiredReader::Null;
    req.value_type = DataType::INT64;

    const auto decision = milvus::exec::DetermineExecPath(req, caps);
    ASSERT_TRUE(decision.key.has_value());
    EXPECT_EQ(decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7252));
}

TEST(MultiScalarIndexExprTest, NullableArrayNullExprSelectsScalarIndex) {
    auto schema = std::make_shared<Schema>();
    auto arr_fid = schema->AddDebugArrayField(
        "arr_int", DataType::INT64, /*nullable=*/true);

    std::vector<Array> values;
    for (const auto& row :
         std::vector<std::vector<int64_t>>{{1, 2}, {}, {3}, {}, {4, 5}}) {
        proto::schema::ScalarField data;
        auto* out = data.mutable_long_data();
        for (int64_t v : row) {
            out->add_data(v);
        }
        values.emplace_back(data);
    }
    // Rows 0, 2, 4 are non-null (0b10101 = 0x15); rows 1, 3 are NULL.
    const uint8_t validity = 0x15;
    auto field_data = std::make_shared<FieldData<Array>>(DataType::ARRAY, true);
    field_data->FillFieldData(values.data(), &validity, values.size(), 0);

    RawFieldFiles raw_files;
    auto raw_segment = CreateSealedSegment(schema);
    raw_segment->LoadFieldData(raw_files.Prepare(arr_fid, {field_data}));

    // Indexed segment WITHOUT loading raw field data: proves PhyNullExpr uses
    // the scalar index (element_type=INT64) rather than falling back to raw scan!
    auto indexed_segment = CreateSealedSegment(schema);
    auto opened = BuildIndex(arr_fid,
                             DataType::ARRAY,
                             milvus::index::INVERTED_INDEX_TYPE,
                             {field_data},
                             Config::object(),
                             DataType::INT64);
    InstallIndex(*indexed_segment,
                 arr_fid,
                 DataType::ARRAY,
                 std::move(opened),
                 DataType::INT64);

    expr::ColumnInfo col_info(arr_fid,
                              DataType::ARRAY,
                              DataType::INT64,
                              std::vector<std::string>{},
                              /*nullable=*/true);
    auto is_null_expr = std::make_shared<expr::NullExpr>(
        col_info, proto::plan::NullExpr_NullOp_IsNull);
    auto is_not_null_expr = std::make_shared<expr::NullExpr>(
        col_info, proto::plan::NullExpr_NullOp_IsNotNull);

    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        is_null_expr, indexed_segment.get(), values.size()));
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        is_not_null_expr, indexed_segment.get(), values.size()));

    auto raw_is_null =
        EvaluateFilter(is_null_expr, raw_segment.get(), values.size());
    auto idx_is_null =
        EvaluateFilter(is_null_expr, indexed_segment.get(), values.size());
    ExpectHitRows(idx_is_null, {1, 3}, "ARRAY<INT64> IS NULL via index");
    ExpectSameFilterResult(raw_is_null, idx_is_null, "ARRAY<INT64> IS NULL");

    auto raw_is_not_null =
        EvaluateFilter(is_not_null_expr, raw_segment.get(), values.size());
    auto idx_is_not_null =
        EvaluateFilter(is_not_null_expr, indexed_segment.get(), values.size());
    ExpectHitRows(
        idx_is_not_null, {0, 2, 4}, "ARRAY<INT64> IS NOT NULL via index");
    ExpectSameFilterResult(
        raw_is_not_null, idx_is_not_null, "ARRAY<INT64> IS NOT NULL");
}

TEST(MultiScalarIndexExprTest, MultiNgramSelectsUsableMinGram) {
    constexpr FieldId kField(100);
    auto make_ngram = [](int64_t id, size_t min_gram, size_t /*max_gram*/) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(id)}};
        entry.family = "ngram";
        entry.value_type = DataType::VARCHAR;
        entry.caps.ngram_candidates = true;
        entry.caps.exact = false;
        entry.params.ngram.min_gram = min_gram;
        return entry;
    };

    milvus::segcore::FieldIndexCapability caps(
        kField, {make_ngram(7301, 4, 6), make_ngram(7302, 2, 4)});

    milvus::exec::ExprIndexRequirement req;
    req.field_id = kField;
    req.reader = milvus::exec::RequiredReader::PatternMatch;
    req.has_pattern = true;
    req.pattern = "abc";
    req.pattern_op = milvus::index::PatternOp::InnerMatch;

    const auto decision = milvus::exec::DetermineExecPath(req, caps);
    EXPECT_EQ(decision.path, milvus::exec::ExprExecPath::ScalarIndex);
    ASSERT_TRUE(decision.key.has_value());
    EXPECT_EQ(decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7302));
}

TEST(MultiScalarIndexExprTest,
     ExactTypedJsonPathOutranksSamePathJsonFlatIndex) {
    constexpr FieldId kJsonField(102);

    milvus::segcore::IndexCapabilityEntry flat_entry{milvus::segcore::IndexKey{
        kJsonField, milvus::segcore::IndexIdentity::PreBuiltIndex(7401)}};
    flat_entry.json_path = "/a";
    flat_entry.json_cast_type = JsonCastType::FromString("JSON");
    flat_entry.family = "json_flat";
    flat_entry.value_type = DataType::JSON;
    flat_entry.caps = {.predicate = true, .json_paths = true, .exact = true};

    milvus::segcore::IndexCapabilityEntry sort_entry{milvus::segcore::IndexKey{
        kJsonField, milvus::segcore::IndexIdentity::PreBuiltIndex(7402)}};
    sort_entry.json_path = "/a";
    sort_entry.json_cast_type = JsonCastType::FromString("VARCHAR");
    sort_entry.family = "sort";
    sort_entry.value_type = DataType::VARCHAR;
    sort_entry.caps = {.predicate = true,
                       .value_lookup = true,
                       .cheap_value_lookup = true,
                       .exact = true};

    milvus::segcore::FieldIndexCapability caps(kJsonField,
                                               {flat_entry, sort_entry});

    milvus::exec::ExprIndexRequirement req;
    req.field_id = kJsonField;
    req.reader = milvus::exec::RequiredReader::Predicate;
    req.value_type = DataType::VARCHAR;
    req.is_json_field = true;
    req.json_path = "/a";

    const auto decision = milvus::exec::DetermineExecPath(req, caps);
    EXPECT_EQ(decision.path, milvus::exec::ExprExecPath::ScalarIndex);
    ASSERT_TRUE(decision.key.has_value());
    EXPECT_EQ(decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7402));
}

TEST(MultiScalarIndexExprTest,
     DetermineExecPathOrdersCandidatesAndFallsThroughPostPinGuard) {
    constexpr FieldId kField(103);
    auto make_pattern_entry = [](int64_t id, const char* family) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(id)}};
        entry.family = family;
        entry.value_type = DataType::VARCHAR;
        entry.caps.pattern_match = true;
        entry.caps.exact = true;
        return entry;
    };
    milvus::segcore::IndexCapabilityEntry ngram_entry{milvus::segcore::IndexKey{
        kField, milvus::segcore::IndexIdentity::PreBuiltIndex(7506)}};
    ngram_entry.family = "ngram";
    ngram_entry.value_type = DataType::VARCHAR;
    ngram_entry.caps.ngram_candidates = true;
    ngram_entry.caps.exact = false;
    ngram_entry.params.ngram.min_gram = 3;

    milvus::segcore::FieldIndexCapability caps(
        kField,
        {make_pattern_entry(7501, "inverted"),
         make_pattern_entry(7502, "sort"),
         make_pattern_entry(7503, "bitmap"),
         make_pattern_entry(7504, "marisa"),
         make_pattern_entry(7505, "fmindex"),
         ngram_entry});

    milvus::exec::ExprIndexRequirement req;
    req.field_id = kField;
    req.reader = milvus::exec::RequiredReader::PatternMatch;
    req.value_type = DataType::VARCHAR;
    req.has_pattern = true;
    req.pattern_op = milvus::index::PatternOp::InnerMatch;
    req.pattern = "abc";
    req.accepts_candidates = true;

    const auto decision = milvus::exec::DetermineExecPath(req, caps);
    EXPECT_EQ(decision.path, milvus::exec::ExprExecPath::ScalarIndex);
    ASSERT_EQ(decision.candidates.size(), 5u);
    EXPECT_EQ(decision.key, decision.candidates.front());
    EXPECT_EQ(decision.candidates[0].identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7505));
    EXPECT_EQ(decision.candidates[1].identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7506));
    EXPECT_EQ(decision.candidates[2].identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7503));
    EXPECT_EQ(decision.candidates[3].identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7504));
    EXPECT_EQ(decision.candidates[4].identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(7502));

    // Post-pin fallthrough: FMINDEX outranks NGRAM and MARISA for single-leaf
    // InnerMatch in metadata. When FMINDEX's count-first cost guard declines a
    // high-hit pattern on this small segment, SelectAndCreateIndexReader falls
    // through candidates to NGRAM (when present) or MARISA; when the literal is
    // selective (0 hits), FMINDEX serves it directly without raw column reads.
    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

    RawFieldFiles fm_only_files;
    auto fm_only_segment = CreateSealedSegment(schema);
    fm_only_segment->LoadFieldData(
        fm_only_files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*fm_only_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7511,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::FMINDEX_INDEX_TYPE,
                                  {field_data}));

    RawFieldFiles fm_ngram_files;
    auto fm_ngram_segment = CreateSealedSegment(schema);
    fm_ngram_segment->LoadFieldData(
        fm_ngram_files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*fm_ngram_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7511,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::FMINDEX_INDEX_TYPE,
                                  {field_data}));
    InstallIndexWithId(*fm_ngram_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7513,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {field_data},
                                  {{milvus::index::MIN_GRAM, 3},
                                   {milvus::index::MAX_GRAM, 4}}));

    RawFieldFiles both_files;
    auto both_segment = CreateSealedSegment(schema);
    both_segment->LoadFieldData(both_files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*both_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7511,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::FMINDEX_INDEX_TYPE,
                                  {field_data}));
    InstallIndexWithId(*both_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7512,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::MARISA_TRIE,
                                  {field_data}));

    auto eval_with_features = [&](const expr::TypedExprPtr& filter_expr,
                                  const segcore::SegmentInternalInterface* seg,
                                  uint64_t& out_bits) {
        query::PlanOptions opts;
        opts.feature_recorder = std::make_shared<FeatureRecorder>();
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       seg,
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP,
                                                       0,
                                                       0,
                                                       opts);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(seg->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled = exec::CompileExpressions({filter_expr}, &ec, {}, false);
        EXPECT_EQ(compiled.size(), 1u);
        exec::EvalCtx eval_ctx(&ec);
        VectorPtr out;
        compiled[0]->Eval(eval_ctx, out);
        out_bits = opts.feature_recorder->Bits();
        return std::dynamic_pointer_cast<ColumnVector>(out);
    };
    const auto has_bit = [](uint64_t bits, FeatureBit bit) {
        return (bits & (uint64_t{1} << static_cast<uint32_t>(bit))) != 0;
    };

    proto::plan::GenericValue inner_val;
    inner_val.set_string_val("beta");
    auto inner_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        inner_val);

    EXPECT_FALSE(milvus::test::CanExprExecuteAllAtOnce(
        inner_expr, fm_only_segment.get(), kVarCharValues.size()));
    uint64_t high_hit_bits = 0;
    ExpectHitRows(
        eval_with_features(inner_expr, fm_ngram_segment.get(), high_hit_bits),
        {2, 3, 6},
        "InnerMatch high-hit literal falls through FMINDEX cost guard to "
        "NGRAM");
    EXPECT_TRUE(has_bit(high_hit_bits, FeatureBit::FilterPathNgramIndex));
    EXPECT_TRUE(has_bit(high_hit_bits, FeatureBit::ScalarIndexNgram));
    EXPECT_FALSE(has_bit(high_hit_bits, FeatureBit::ScalarIndexFmindex));

    proto::plan::GenericValue rare_val;
    rare_val.set_string_val("absent");
    auto rare_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        rare_val);
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        rare_expr, fm_ngram_segment.get(), kVarCharValues.size()));
    uint64_t rare_bits = 0;
    ExpectHitRows(
        eval_with_features(rare_expr, fm_ngram_segment.get(), rare_bits),
        {},
        "InnerMatch selective literal runs FMINDEX directly ahead of NGRAM");
    EXPECT_TRUE(has_bit(rare_bits, FeatureBit::FilterPathScalarIndex));
    EXPECT_TRUE(has_bit(rare_bits, FeatureBit::ScalarIndexFmindex));
    EXPECT_FALSE(has_bit(rare_bits, FeatureBit::FilterPathNgramIndex));

    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        inner_expr, both_segment.get(), kVarCharValues.size()));
    ExpectHitRows(
        EvaluateFilter(inner_expr, both_segment.get(), kVarCharValues.size()),
        {2, 3, 6},
        "InnerMatch falls through FMINDEX cost guard to MARISA");
}

TEST(MultiScalarIndexExprTest,
     ValueLookupAndArithRequireCheapLookupAndPreferLoadedRawData) {
    auto schema = std::make_shared<Schema>();
    auto int_fid = schema->AddDebugField("int64_field", DataType::INT64);
    auto field_data =
        std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
    field_data->FillFieldData(kInt64Values.data(), kInt64Values.size());

    // 1. BITMAP without offset cache must be rejected by ValueLookupSource;
    //    BITMAP with offset cache enabled exposes cheap O(1) lookup.
    RawFieldFiles bitmap_files;
    auto uncached_bitmap_seg = CreateSealedSegment(schema);
    uncached_bitmap_seg->LoadFieldData(
        bitmap_files.Prepare(int_fid, {field_data}));
    InstallIndexWithId(*uncached_bitmap_seg,
                       int_fid,
                       DataType::INT64,
                       7601,
                       BuildIndex(int_fid,
                                  DataType::INT64,
                                  milvus::index::BITMAP_INDEX_TYPE,
                                  {field_data}));
    {
        milvus::exec::ValueLookupSource source(uncached_bitmap_seg.get(),
                                               nullptr,
                                               int_fid,
                                               DataType::INT64,
                                               kInt64Values.size());
        EXPECT_FALSE(source.HasReader());
    }

    RawFieldFiles cached_bitmap_files;
    auto cached_bitmap_seg = CreateSealedSegment(schema);
    cached_bitmap_seg->LoadFieldData(
        cached_bitmap_files.Prepare(int_fid, {field_data}));
    InstallIndexWithId(
        *cached_bitmap_seg,
        int_fid,
        DataType::INT64,
        7602,
        BuildIndex(int_fid,
                   DataType::INT64,
                   milvus::index::BITMAP_INDEX_TYPE,
                   {field_data},
                   {{milvus::index::ENABLE_OFFSET_CACHE, true}}));
    {
        milvus::exec::ValueLookupSource source(cached_bitmap_seg.get(),
                                               nullptr,
                                               int_fid,
                                               DataType::INT64,
                                               kInt64Values.size());
        EXPECT_TRUE(source.HasReader());
    }

    // 2. PhyBinaryArithOpEvalRangeExpr rejects uncached BITMAP (falls back to
    //    raw data) while accepting offset-cached BITMAP and STL_SORT.
    RawFieldFiles sort_files;
    auto sort_seg = CreateSealedSegment(schema);
    sort_seg->LoadFieldData(sort_files.Prepare(int_fid, {field_data}));
    InstallIndexWithId(*sort_seg,
                       int_fid,
                       DataType::INT64,
                       7603,
                       BuildIndex(int_fid,
                                  DataType::INT64,
                                  milvus::index::ASCENDING_SORT,
                                  {field_data}));

    auto arith_expr = std::make_shared<expr::BinaryArithOpEvalRangeExpr>(
        expr::ColumnInfo(int_fid, DataType::INT64),
        proto::plan::OpType::Equal,
        proto::plan::ArithOpType::Add,
        Int64Literal(50),
        Int64Literal(10));

    EXPECT_FALSE(milvus::test::CanExprExecuteAllAtOnce(
        arith_expr, uncached_bitmap_seg.get(), kInt64Values.size()));
    ExpectHitRows(
        EvaluateFilter(
            arith_expr, uncached_bitmap_seg.get(), kInt64Values.size()),
        {3, 4},
        "int64 + 10 == 50 falls back to raw data on uncached BITMAP");

    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        arith_expr, cached_bitmap_seg.get(), kInt64Values.size()));
    ExpectHitRows(EvaluateFilter(
                      arith_expr, cached_bitmap_seg.get(), kInt64Values.size()),
                  {3, 4},
                  "int64 + 10 == 50 via offset-cached BITMAP");

    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        arith_expr, sort_seg.get(), kInt64Values.size()));
    ExpectHitRows(
        EvaluateFilter(arith_expr, sort_seg.get(), kInt64Values.size()),
        {3, 4},
        "int64 + 10 == 50 with STL_SORT");

    sort_seg->DropFieldData(int_fid);
    ASSERT_FALSE(sort_seg->HasFieldData(int_fid));
    EXPECT_TRUE(milvus::test::CanExprExecuteAllAtOnce(
        arith_expr, sort_seg.get(), kInt64Values.size()));
    ExpectHitRows(
        EvaluateFilter(arith_expr, sort_seg.get(), kInt64Values.size()),
        {3, 4},
        "int64 + 10 == 50 via index-only STL_SORT");
}

TEST(MultiScalarIndexExprTest,
     NgramAndFmIndexPreserveBatchLikeFusionWhenNgramAcceptsLiteral) {
    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto plain_fid = schema->AddDebugField("plain_str", DataType::VARCHAR);
    auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(varchar_fid, {field_data}));
    segment->LoadFieldData(files.Prepare(plain_fid, {field_data}));
    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7701,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::FMINDEX_INDEX_TYPE,
                                  {field_data}));
    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       7702,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {field_data},
                                  {{milvus::index::MIN_GRAM, 3},
                                   {milvus::index::MAX_GRAM, 4}}));

    // >= 2 fusible LIKE leaves targeting the same (field_id, json_path) stay
    // unpromoted in like_indices_ and prefer NGRAM so PhyLikeConjunctExpr fuses
    // them into a single NGRAM Phase-1 intersection + Phase-2 refine pass —
    // even when one literal ("absent") has 0 hits and would otherwise pass
    // FMINDEX's ShouldUseForOp cost guard.
    proto::plan::GenericValue lit_prefix;
    lit_prefix.set_string_val("prefix");
    auto like_a = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        lit_prefix);
    proto::plan::GenericValue lit_beta;
    lit_beta.set_string_val("beta");
    auto like_b = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        lit_beta);
    auto conjunction_logical = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, like_a, like_b);

    {
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled =
            exec::CompileExpressions({conjunction_logical}, &ec, {}, false);
        ASSERT_EQ(compiled.size(), 1u);
        auto conjunct =
            std::dynamic_pointer_cast<exec::PhyConjunctFilterExpr>(compiled[0]);
        ASSERT_NE(conjunct, nullptr);
        exec::EvalCtx eval_ctx(&ec);
        VectorPtr out;
        conjunct->Eval(eval_ctx, out);
        ExpectHitRows(std::dynamic_pointer_cast<ColumnVector>(out),
                      {2, 6},
                      "fused NGRAM LIKE over NGRAM+FMINDEX");
        ASSERT_EQ(conjunct->GetInputsRef().size(), 3u);
        EXPECT_NE(std::dynamic_pointer_cast<exec::PhyLikeConjunctExpr>(
                      conjunct->GetInputsRef().back()),
                  nullptr);
    }

    proto::plan::GenericValue lit_absent;
    lit_absent.set_string_val("absent");
    auto like_absent = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        lit_absent);
    auto selective_conjunction = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, like_absent, like_b);
    {
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled =
            exec::CompileExpressions({selective_conjunction}, &ec, {}, false);
        ASSERT_EQ(compiled.size(), 1u);
        auto conjunct =
            std::dynamic_pointer_cast<exec::PhyConjunctFilterExpr>(compiled[0]);
        ASSERT_NE(conjunct, nullptr);
        exec::EvalCtx eval_ctx(&ec);
        VectorPtr out;
        conjunct->Eval(eval_ctx, out);
        ExpectHitRows(std::dynamic_pointer_cast<ColumnVector>(out),
                      {},
                      "fused NGRAM LIKE with 0-hit literal over NGRAM+FMINDEX");
        ASSERT_EQ(conjunct->GetInputsRef().size(), 3u);
        EXPECT_NE(std::dynamic_pointer_cast<exec::PhyLikeConjunctExpr>(
                      conjunct->GetInputsRef().back()),
                  nullptr);
    }

    // Conversely, a single LIKE leaf on varchar_fid (both >= min_gram and
    // < min_gram) is promoted into indexed_expr ahead of unindexed string
    // comparisons so FMINDEX can serve it directly.
    proto::plan::GenericValue plain_eq_val;
    plain_eq_val.set_string_val("prefix_beta");
    auto plain_eq = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(plain_fid, DataType::VARCHAR),
        proto::plan::OpType::Equal,
        plain_eq_val);
    auto single_long_and_plain = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, plain_eq, like_a);
    {
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled =
            exec::CompileExpressions({single_long_and_plain}, &ec, {}, false);
        ASSERT_EQ(compiled.size(), 1u);
        const auto rendered = compiled[0]->ToString();
        const auto single_pos =
            rendered.find("FieldId:" + std::to_string(varchar_fid.get()));
        const auto plain_pos =
            rendered.find("FieldId:" + std::to_string(plain_fid.get()));
        ASSERT_NE(single_pos, std::string::npos);
        ASSERT_NE(plain_pos, std::string::npos);
        EXPECT_LT(single_pos, plain_pos)
            << "single-leaf InnerMatch on FMINDEX+NGRAM must reorder ahead of "
               "unindexed string comparison: "
            << rendered;
    }

    proto::plan::GenericValue lit_short;
    lit_short.set_string_val("be");
    auto short_like = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        lit_short);
    auto short_and_plain = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, plain_eq, short_like);
    {
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled =
            exec::CompileExpressions({short_and_plain}, &ec, {}, false);
        ASSERT_EQ(compiled.size(), 1u);
        const auto rendered = compiled[0]->ToString();
        const auto short_pos =
            rendered.find("FieldId:" + std::to_string(varchar_fid.get()));
        const auto plain_pos =
            rendered.find("FieldId:" + std::to_string(plain_fid.get()));
        ASSERT_NE(short_pos, std::string::npos);
        ASSERT_NE(plain_pos, std::string::npos);
        EXPECT_LT(short_pos, plain_pos) << "FMINDEX-backed short InnerMatch "
                                           "must reorder ahead of unindexed "
                                           "string comparison: "
                                        << rendered;
    }
}

// A query hint outranks the rule-based score: the named index is used even when
// another one scores better, and the hint's own order decides among several.
TEST(MultiScalarIndexExprTest, HintOutranksScore) {
    constexpr FieldId kField(100);
    const auto make_entry = [](int64_t id, const char* family) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(id)}};
        entry.family = family;
        entry.value_type = DataType::INT64;
        entry.caps.predicate = true;
        entry.caps.exact = true;
        return entry;
    };
    milvus::segcore::FieldIndexCapability caps(
        kField, {make_entry(6001, "inverted"), make_entry(6002, "bitmap")});

    milvus::exec::ExprIndexRequirement req;
    req.field_id = kField;
    req.reader = milvus::exec::RequiredReader::Predicate;
    req.value_type = DataType::INT64;
    EXPECT_EQ(milvus::exec::DetermineExecPath(req, caps).key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(6002));

    const std::vector<milvus::IndexHintOption> hint{
        {.field_id = kField.get(), .index_id = 6001}};
    req.index_hints = &hint;
    EXPECT_EQ(milvus::exec::DetermineExecPath(req, caps).key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(6001));

    const std::vector<milvus::IndexHintOption> other_field{
        {.field_id = 999, .index_id = 6001}};
    req.index_hints = &other_field;
    EXPECT_EQ(milvus::exec::DetermineExecPath(req, caps).key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(6002));
}

TEST(MultiScalarIndexExprTest,
     StrictHintRejectsLoadedIncompatibleAndAllowsAbsentIndex) {
    constexpr int64_t kNgramIndexId = 6101;
    constexpr int64_t kInvertedIndexId = 6102;
    constexpr int64_t kUnloadedIndexId = 6199;

    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto varchar_data = milvus::test::expr_index::StringField(kVarCharValues);

    auto run_strict_eq = [&](const segcore::SegmentInternalInterface* seg,
                             int64_t hinted_index_id,
                             bool strict) {
        proto::plan::GenericValue eq_val;
        eq_val.set_string_val("prefix_alpha");
        auto eq_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::Equal,
            eq_val);
        query::PlanOptions opts;
        opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = hinted_index_id}};
        opts.index_hint_strict = strict;

        std::vector<expr::TypedExprPtr> filters{eq_expr};
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       seg,
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP,
                                                       0,
                                                       0,
                                                       opts);
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
        std::vector<VectorPtr> results;
        exec::EvalCtx eval_ctx(ec.get());
        exprs->Eval(0, 1, true, eval_ctx, results);
        return milvus::test::GetColumnVectorForTest(results[0]);
    };

    RawFieldFiles ngram_files;
    auto ngram_segment = CreateSealedSegment(schema);
    ngram_segment->LoadFieldData(
        ngram_files.Prepare(varchar_fid, {varchar_data}));
    InstallIndexWithId(*ngram_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kNgramIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {varchar_data},
                                  {{milvus::index::MIN_GRAM, 3},
                                   {milvus::index::MAX_GRAM, 4}}));

    // Non-strict falls back to raw scan; strict fails with capability_mismatch.
    ExpectHitRows(run_strict_eq(ngram_segment.get(), kNgramIndexId, false),
                  {0},
                  "non-strict fallback over loaded incompatible NGRAM");
    try {
        (void)run_strict_eq(ngram_segment.get(), kNgramIndexId, true);
        FAIL() << "expected SegcoreError when loaded NGRAM cannot serve Equal";
    } catch (const SegcoreError& err) {
        EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
        EXPECT_NE(std::string(err.what()).find("capability_mismatch"),
                  std::string::npos)
            << err.what();
    }

    // When a segment does NOT carry the hinted index (6199) at all (for example
    // a newly flushed, low-cardinality, or <1024-row segment), strict mode lets
    // the segment proceed with normal selection instead of failing the query.
    RawFieldFiles inv_files;
    auto inv_segment = CreateSealedSegment(schema);
    inv_segment->LoadFieldData(inv_files.Prepare(varchar_fid, {varchar_data}));
    InstallIndexWithId(*inv_segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kInvertedIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::INVERTED_INDEX_TYPE,
                                  {varchar_data}));
    ExpectHitRows(run_strict_eq(inv_segment.get(), kUnloadedIndexId, true),
                  {0},
                  "strict hint on unloaded index passes through to INVERTED");
}

TEST(MultiScalarIndexExprTest, HintOrderOutranksFamilyPriority) {
    constexpr FieldId kField(100);
    auto make_entry = [&](int64_t index_id, const char* family) {
        milvus::segcore::IndexCapabilityEntry entry{milvus::segcore::IndexKey{
            kField, milvus::segcore::IndexIdentity::PreBuiltIndex(index_id)}};
        entry.family = family;
        entry.value_type = DataType::INT64;
        entry.caps.predicate = true;
        entry.caps.exact = true;
        return entry;
    };
    milvus::segcore::FieldIndexCapability caps(
        kField, {make_entry(6101, "bitmap"), make_entry(6102, "inverted")});

    milvus::exec::ExprIndexRequirement req;
    req.field_id = kField;
    req.reader = milvus::exec::RequiredReader::Predicate;
    req.value_type = DataType::INT64;
    const std::vector<milvus::IndexHintOption> hint{
        {.field_id = kField.get(), .index_id = 6102},
        {.field_id = kField.get(), .index_id = 6101},
    };
    req.index_hints = &hint;

    auto decision = milvus::exec::DetermineExecPath(req, caps);
    ASSERT_TRUE(decision.key.has_value());
    EXPECT_EQ(decision.key->identity,
              milvus::segcore::IndexIdentity::PreBuiltIndex(6102));
}

TEST(MultiScalarIndexExprTest, StrictHintAllowsRawWhenFieldHasNoEntry) {
    auto schema = std::make_shared<Schema>();
    auto int_fid = schema->AddDebugField("int_field", DataType::INT64);
    auto int_data =
        std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
    int_data->FillFieldData(kInt64Values.data(), kInt64Values.size());

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(int_fid, {int_data}));

    auto eq_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(int_fid, DataType::INT64),
        proto::plan::OpType::Equal,
        Int64Literal(40));
    query::PlanOptions opts;
    opts.index_hints = {{.field_id = int_fid.get(), .index_id = 6101}};
    opts.index_hint_strict = true;

    std::vector<expr::TypedExprPtr> filters{eq_expr};
    auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                   segment.get(),
                                                   kInt64Values.size(),
                                                   MAX_TIMESTAMP,
                                                   0,
                                                   0,
                                                   opts);
    auto ec = std::make_unique<exec::ExecContext>(qc.get());
    auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
    std::vector<VectorPtr> results;
    exec::EvalCtx eval_ctx(ec.get());
    ASSERT_NO_THROW(exprs->Eval(0, 1, true, eval_ctx, results));
    ExpectHitRows(milvus::test::GetColumnVectorForTest(results[0]),
                  {3, 4},
                  "unindexed segment passes strict hint via raw scan");
}

TEST(MultiScalarIndexExprTest, StrictHintIsScopedToItsJsonPath) {
    constexpr int64_t kIndexA = 6101;
    constexpr int64_t kIndexB = 6102;
    constexpr int64_t kUnloadedB = 6199;

    auto schema = std::make_shared<Schema>();
    auto json_fid = schema->AddDebugField("json_field", DataType::JSON);
    const std::vector<std::string> json_rows = {
        R"({"a": 1, "b": 10})",
        R"({"a": 2, "b": 20})",
        R"({"a": 1, "b": 30})",
    };
    auto json_field = milvus::test::expr_index::JsonField(json_rows);

    RawFieldFiles both_files;
    auto both_segment = CreateSealedSegment(schema);
    both_segment->LoadFieldData(both_files.Prepare(json_fid, {json_field}));
    InstallIndexWithId(
        *both_segment,
        json_fid,
        DataType::JSON,
        kIndexA,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "DOUBLE"}});
    InstallIndexWithId(
        *both_segment,
        json_fid,
        DataType::JSON,
        kIndexB,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/b"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/b"}, {JSON_CAST_TYPE, "DOUBLE"}});

    auto eq_a = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"a"}),
        proto::plan::OpType::Equal,
        Int64Literal(1));
    auto eq_b = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"b"}),
        proto::plan::OpType::Equal,
        Int64Literal(20));
    auto both_expr = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::Or, eq_a, eq_b);

    auto eval_expr = [&](const segcore::SegmentInternalInterface* seg,
                         const expr::TypedExprPtr& expr,
                         int64_t hinted_id) {
        query::PlanOptions opts;
        opts.index_hints = {
            {.field_id = json_fid.get(), .index_id = hinted_id}};
        opts.index_hint_strict = true;
        std::vector<expr::TypedExprPtr> filters{expr};
        auto qc = std::make_shared<exec::QueryContext>(
            DEAFULT_QUERY_ID, seg, json_rows.size(), MAX_TIMESTAMP, 0, 0, opts);
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
        std::vector<VectorPtr> results;
        exec::EvalCtx eval_ctx(ec.get());
        exprs->Eval(0, 1, true, eval_ctx, results);
        return milvus::test::GetColumnVectorForTest(results[0]);
    };

    // Strict hint on /a succeeds while sibling /b uses its own /b index.
    ExpectHitRows(eval_expr(both_segment.get(), both_expr, kIndexA),
                  {0, 1, 2},
                  "strict /a hint does not block /b index");

    // Hinting an unloaded index on /b lets the segment fall back to raw data
    // on /b without failing strict mode even when /a is loaded on the segment.
    RawFieldFiles only_a_files;
    auto only_a_segment = CreateSealedSegment(schema);
    only_a_segment->LoadFieldData(only_a_files.Prepare(json_fid, {json_field}));
    InstallIndexWithId(
        *only_a_segment,
        json_fid,
        DataType::JSON,
        kIndexA,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "DOUBLE"}});
    ExpectHitRows(eval_expr(only_a_segment.get(), eq_b, kUnloadedB),
                  {1},
                  "unloaded /b hint passes strict mode via raw scan");
}

TEST(MultiScalarIndexExprTest,
     StrictHintExemptsConstantFoldAndHonorsValueLookupAndNonInvalidErrors) {
    constexpr int64_t kNgramIndexId = 7451;
    constexpr int64_t kSortIndexId = 7452;

    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto left_int_fid = schema->AddDebugField("left_int", DataType::INT64);
    auto right_int_fid = schema->AddDebugField("right_int", DataType::INT64);

    auto varchar_data = milvus::test::expr_index::StringField(kVarCharValues);
    auto int_data =
        std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
    int_data->FillFieldData(kInt64Values.data(), kInt64Values.size());

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(varchar_fid, {varchar_data}));
    segment->LoadFieldData(files.Prepare(left_int_fid, {int_data}));
    segment->LoadFieldData(files.Prepare(right_int_fid, {int_data}));

    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kNgramIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {varchar_data},
                                  {{milvus::index::MIN_GRAM, 3},
                                   {milvus::index::MAX_GRAM, 4}}));
    InstallIndexWithId(*segment,
                       left_int_fid,
                       DataType::INT64,
                       kSortIndexId,
                       BuildIndex(left_int_fid,
                                  DataType::INT64,
                                  milvus::index::ASCENDING_SORT,
                                  {int_data}));

    // 1. Non-nullable IS NOT NULL is constant-folded from schema and must not
    //    fail strict mode even when the loaded NGRAM index cannot serve Null
    //    or when strict raw-fallback check runs.
    {
        auto is_not_null = std::make_shared<expr::NullExpr>(
            expr::ColumnInfo(
                varchar_fid, DataType::VARCHAR, {}, /*nullable=*/false),
            proto::plan::NullExpr_NullOp_IsNotNull);
        query::PlanOptions opts;
        opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kNgramIndexId}};
        opts.index_hint_strict = true;

        std::vector<expr::TypedExprPtr> filters{is_not_null};
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP,
                                                       0,
                                                       0,
                                                       opts);
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
        std::vector<VectorPtr> results;
        exec::EvalCtx eval_ctx(ec.get());
        ASSERT_NO_THROW(exprs->Eval(0, 1, true, eval_ctx, results));
        auto col = milvus::test::GetColumnVectorForTest(results[0]);
        ASSERT_NE(col, nullptr);
        EXPECT_EQ(col->size(), kVarCharValues.size());
    }

    // 2. PhyCompareFilterExpr forwards PlanOptions into ValueLookupSource:
    //    strict hint on an index without value_lookup (NGRAM on varchar_fid)
    //    throws InvalidParameter, while strict hint on STL_SORT succeeds.
    {
        auto str_cmp =
            std::make_shared<expr::CompareExpr>(varchar_fid,
                                                varchar_fid,
                                                DataType::VARCHAR,
                                                DataType::VARCHAR,
                                                proto::plan::OpType::Equal);
        query::PlanOptions bad_opts;
        bad_opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kNgramIndexId}};
        bad_opts.index_hint_strict = true;

        std::vector<expr::TypedExprPtr> bad_filters{str_cmp};
        auto bad_qc =
            std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                 segment.get(),
                                                 kVarCharValues.size(),
                                                 MAX_TIMESTAMP,
                                                 0,
                                                 0,
                                                 bad_opts);
        auto bad_ec = std::make_unique<exec::ExecContext>(bad_qc.get());
        auto fallback_exprs =
            std::make_unique<exec::ExprSet>(bad_filters, bad_ec.get());
        std::vector<VectorPtr> fallback_results;
        exec::EvalCtx fallback_eval_ctx(bad_ec.get());
        EXPECT_THROW(fallback_exprs->Eval(
                         0, 1, true, fallback_eval_ctx, fallback_results),
                     SegcoreError);

        // Multi-predicate tree-level consumption: when another leaf on the same
        // field consumes the hinted NGRAM index, an incompatible sibling leaf
        // (v == 'prefix_alpha' or CompareExpr) falls back cleanly under strict.
        proto::plan::GenericValue eq_lit;
        eq_lit.set_string_val("prefix_alpha");
        auto str_eq = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::Equal,
            eq_lit);
        proto::plan::GenericValue like_lit;
        like_lit.set_string_val("alpha");
        auto str_like = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::InnerMatch,
            like_lit);
        auto mixed_and = std::make_shared<expr::LogicalBinaryExpr>(
            expr::LogicalBinaryExpr::OpType::And, str_eq, str_like);
        std::vector<expr::TypedExprPtr> mixed_filters{mixed_and};
        auto mixed_ec = std::make_unique<exec::ExecContext>(bad_qc.get());
        auto mixed_exprs =
            std::make_unique<exec::ExprSet>(mixed_filters, mixed_ec.get());
        std::vector<VectorPtr> mixed_results;
        exec::EvalCtx mixed_eval_ctx(mixed_ec.get());
        ASSERT_NO_THROW(
            mixed_exprs->Eval(0, 1, true, mixed_eval_ctx, mixed_results));
        ExpectHitRows(
            milvus::test::GetColumnVectorForTest(mixed_results[0]),
            {0},
            "v == prefix_alpha AND v LIKE %alpha% under strict ngram");

        auto int_cmp =
            std::make_shared<expr::CompareExpr>(left_int_fid,
                                                right_int_fid,
                                                DataType::INT64,
                                                DataType::INT64,
                                                proto::plan::OpType::Equal);
        query::PlanOptions ok_opts;
        ok_opts.index_hints = {
            {.field_id = left_int_fid.get(), .index_id = kSortIndexId}};
        ok_opts.index_hint_strict = true;

        std::vector<expr::TypedExprPtr> ok_filters{int_cmp};
        auto ok_qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                          segment.get(),
                                                          kInt64Values.size(),
                                                          MAX_TIMESTAMP,
                                                          0,
                                                          0,
                                                          ok_opts);
        auto ok_ec = std::make_unique<exec::ExecContext>(ok_qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(ok_filters, ok_ec.get());
        std::vector<VectorPtr> results;
        exec::EvalCtx eval_ctx(ok_ec.get());
        ASSERT_NO_THROW(exprs->Eval(0, 1, true, eval_ctx, results));
    }

    // 3. Offset-input evaluation that bypasses a hinted ScalarIndex / Ngram
    //    when raw column chunks are present must fail in strict mode.
    {
        auto eq_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(left_int_fid, DataType::INT64),
            proto::plan::OpType::Equal,
            Int64Literal(kInt64Values[0]));
        query::PlanOptions strict_opts;
        strict_opts.index_hints = {
            {.field_id = left_int_fid.get(), .index_id = kSortIndexId}};
        strict_opts.index_hint_strict = true;

        std::vector<expr::TypedExprPtr> filters{eq_expr};
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kInt64Values.size(),
                                                       MAX_TIMESTAMP,
                                                       0,
                                                       0,
                                                       strict_opts);
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
        // SupportOffsetInput() returns false so IterativeFilterNode and
        // BoostScoreRunner switch to full-segment index evaluation instead of
        // bypassing the hinted index; if a direct caller still forces an
        // OffsetVector into Eval, strict validation rejects the bypass.
        EXPECT_FALSE(exprs->expr(0)->SupportOffsetInput());
        EXPECT_TRUE(exprs->expr(0)->CanExecuteAllAtOnce());
        exec::OffsetVector offsets{0, 2};
        exec::EvalCtx eval_ctx(ec.get(), &offsets);
        std::vector<VectorPtr> results;
        EXPECT_THROW(exprs->Eval(0, 1, true, eval_ctx, results), SegcoreError);
    }
}

TEST(MultiScalarIndexExprTest, PatternMatchHintOrderAndStrictNgramReason) {
    constexpr int64_t kTrieIndexId = 7401;
    constexpr int64_t kNgramIndexId = 7402;

    auto schema = std::make_shared<Schema>();
    auto varchar_fid =
        schema->AddDebugField("varchar_field", DataType::VARCHAR);
    auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(varchar_fid, {field_data}));
    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kTrieIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::MARISA_TRIE,
                                  {field_data}));
    InstallIndexWithId(*segment,
                       varchar_fid,
                       DataType::VARCHAR,
                       kNgramIndexId,
                       BuildIndex(varchar_fid,
                                  DataType::VARCHAR,
                                  milvus::index::NGRAM_INDEX_TYPE,
                                  {field_data},
                                  {{milvus::index::MIN_GRAM, 3},
                                   {milvus::index::MAX_GRAM, 4}}));

    auto eval_with_options = [&](const expr::TypedExprPtr& expr,
                                 const query::PlanOptions& opts) {
        std::vector<expr::TypedExprPtr> filters{expr};
        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP,
                                                       0,
                                                       0,
                                                       opts);
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
        std::vector<VectorPtr> results;
        exec::EvalCtx eval_ctx(ec.get());
        exprs->Eval(0, 1, true, eval_ctx, results);
        return milvus::test::GetColumnVectorForTest(results[0]);
    };

    proto::plan::GenericValue alpha_pat;
    alpha_pat.set_string_val("alpha");
    auto inner_alpha = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
        proto::plan::OpType::InnerMatch,
        alpha_pat,
        std::vector<proto::plan::GenericValue>{});

    // 1. Hint [Trie, Ngram] must pick Marisa Trie (index 0 in hint order)
    //    rather than letting Ngram preempt it.
    {
        query::PlanOptions opts;
        opts.feature_recorder = std::make_shared<FeatureRecorder>();
        opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kTrieIndexId},
            {.field_id = varchar_fid.get(), .index_id = kNgramIndexId},
        };
        auto res = eval_with_options(inner_alpha, opts);
        ExpectHitRows(res, {0, 1}, "InnerMatch alpha via hinted Trie");
        const uint64_t bits = opts.feature_recorder->Bits();
        const auto has_bit = [bits](FeatureBit b) {
            return (bits & (uint64_t{1} << static_cast<uint32_t>(b))) != 0;
        };
        EXPECT_TRUE(has_bit(FeatureBit::ScalarIndexTrie));
        EXPECT_FALSE(has_bit(FeatureBit::ScalarIndexNgram));
    }

    // 2. Reversing the hint [Ngram, Trie] must pick Ngram.
    {
        query::PlanOptions opts;
        opts.feature_recorder = std::make_shared<FeatureRecorder>();
        opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kNgramIndexId},
            {.field_id = varchar_fid.get(), .index_id = kTrieIndexId},
        };
        auto res = eval_with_options(inner_alpha, opts);
        ExpectHitRows(res, {0, 1}, "InnerMatch alpha via hinted Ngram");
        const uint64_t bits = opts.feature_recorder->Bits();
        const auto has_bit = [bits](FeatureBit b) {
            return (bits & (uint64_t{1} << static_cast<uint32_t>(b))) != 0;
        };
        EXPECT_TRUE(has_bit(FeatureBit::ScalarIndexNgram));
        EXPECT_FALSE(has_bit(FeatureBit::ScalarIndexTrie));
    }

    // 3. Single NGRAM strict hint on a too-short literal ("al", min_gram=3)
    //    must preserve "literal_not_supported" instead of "capability_mismatch".
    {
        proto::plan::GenericValue short_pat;
        short_pat.set_string_val("al");
        auto inner_short = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::InnerMatch,
            short_pat,
            std::vector<proto::plan::GenericValue>{});

        query::PlanOptions opts;
        opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kNgramIndexId}};
        opts.index_hint_strict = true;
        try {
            eval_with_options(inner_short, opts);
            FAIL() << "expected SegcoreError for strict too-short ngram hint";
        } catch (const SegcoreError& err) {
            EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
            EXPECT_NE(std::string(err.what()).find("literal_not_supported"),
                      std::string::npos)
                << err.what();
        }
    }

    // 4. Conjunction of >=2 LIKE predicates (batch PhyLikeConjunctExpr fusion)
    //    satisfies strict NGRAM hint when literals >= min_gram, and fails with
    //    literal_not_supported when literals < min_gram.
    {
        proto::plan::GenericValue prefix_pat;
        prefix_pat.set_string_val("prefix");
        auto inner_prefix = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::InnerMatch,
            prefix_pat,
            std::vector<proto::plan::GenericValue>{});
        auto like_and_ok = std::make_shared<expr::LogicalBinaryExpr>(
            expr::LogicalBinaryExpr::OpType::And, inner_prefix, inner_alpha);

        query::PlanOptions strict_ngram_opts;
        strict_ngram_opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kNgramIndexId}};
        strict_ngram_opts.index_hint_strict = true;
        ExpectHitRows(eval_with_options(like_and_ok, strict_ngram_opts),
                      {0},
                      "fused LIKE conjunction under strict NGRAM hint");

        proto::plan::GenericValue short_a;
        short_a.set_string_val("al");
        auto like_short_a = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::InnerMatch,
            short_a,
            std::vector<proto::plan::GenericValue>{});
        proto::plan::GenericValue short_b;
        short_b.set_string_val("be");
        auto like_short_b = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::InnerMatch,
            short_b,
            std::vector<proto::plan::GenericValue>{});
        auto like_and_short = std::make_shared<expr::LogicalBinaryExpr>(
            expr::LogicalBinaryExpr::OpType::And, like_short_a, like_short_b);
        try {
            eval_with_options(like_and_short, strict_ngram_opts);
            FAIL() << "expected SegcoreError for strict short LIKE conjunction";
        } catch (const SegcoreError& err) {
            EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
            EXPECT_NE(std::string(err.what()).find("literal_not_supported"),
                      std::string::npos)
                << err.what();
        }
    }
}

TEST(MultiScalarIndexExprTest, StrictHintParentJsonFlatRejectsIntegerSubpath) {
    constexpr int64_t kFlatIndexId = 7501;

    auto schema = std::make_shared<Schema>();
    auto json_fid = schema->AddDebugField("json_field", DataType::JSON);
    const std::vector<std::string> json_rows = {
        R"({"a": [{"x": "foo"}]})",
        R"({"a": [{"x": "bar"}]})",
    };
    auto json_field = milvus::test::expr_index::JsonField(json_rows);

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(json_fid, {json_field}));
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        kFlatIndexId,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "JSON"}}),
        {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "JSON"}});

    proto::plan::GenericValue foo_val;
    foo_val.set_string_val("foo");
    auto subpath_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"a", "0", "x"}),
        proto::plan::OpType::Equal,
        foo_val);

    query::PlanOptions opts;
    opts.index_hints = {{.field_id = json_fid.get(), .index_id = kFlatIndexId}};
    opts.index_hint_strict = true;

    std::vector<expr::TypedExprPtr> filters{subpath_expr};
    auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                   segment.get(),
                                                   json_rows.size(),
                                                   MAX_TIMESTAMP,
                                                   0,
                                                   0,
                                                   opts);
    auto ec = std::make_unique<exec::ExecContext>(qc.get());
    auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
    std::vector<VectorPtr> results;
    exec::EvalCtx eval_ctx(ec.get());
    try {
        exprs->Eval(0, 1, true, eval_ctx, results);
        FAIL() << "expected strict hint failure on integer array subpath";
    } catch (const SegcoreError& err) {
        EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
        EXPECT_NE(std::string(err.what()).find("json_path_not_covered"),
                  std::string::npos)
            << err.what();
    }
}

TEST(MultiScalarIndexExprTest,
     TextMatchAndEntityTTLIgnoreStrictScalarIndexHints) {
    // 1. TEXT_MATCH always binds its dedicated full-text index rather than
    //    routing through scalar index_hints: non-strict scalar hints let
    //    TEXT_MATCH succeed via the text index, whereas strict scalar hints on
    //    the same field fail with capability_mismatch when unconsumed.
    {
        constexpr FieldId kTextField(101);
        constexpr int64_t kNgramIndexId = 7601;

        auto schema = std::make_shared<Schema>();
        schema->AddField(FieldMeta(FieldName("pk"),
                                   FieldId(100),
                                   DataType::INT64,
                                   /*nullable=*/false,
                                   std::nullopt));
        schema->set_primary_field_id(FieldId(100));
        std::map<std::string, std::string> analyzer_params;
        schema->AddField(FieldMeta(FieldName("str"),
                                   kTextField,
                                   DataType::VARCHAR,
                                   65536,
                                   /*nullable=*/false,
                                   /*enable_match=*/true,
                                   /*enable_analyzer=*/true,
                                   analyzer_params,
                                   std::nullopt));

        const std::vector<std::string> docs = {"football basketball",
                                               "swimming tennis"};
        auto str_data = milvus::test::expr_index::StringField(docs);

        RawFieldFiles files;
        auto segment = CreateSealedSegment(schema);
        segment->LoadFieldData(files.Prepare(kTextField, {str_data}));
        segment->CreateTextIndex(kTextField);
        InstallIndexWithId(*segment,
                           kTextField,
                           DataType::VARCHAR,
                           kNgramIndexId,
                           BuildIndex(kTextField,
                                      DataType::VARCHAR,
                                      milvus::index::NGRAM_INDEX_TYPE,
                                      {str_data},
                                      {{milvus::index::MIN_GRAM, 3},
                                       {milvus::index::MAX_GRAM, 4}}));

        proto::plan::GenericValue query_val;
        query_val.set_string_val("football");
        auto text_match_expr = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(kTextField, DataType::VARCHAR),
            proto::plan::OpType::TextMatch,
            query_val,
            std::vector<proto::plan::GenericValue>{Int64Literal(0)});

        auto eval_text_match = [&](bool strict) {
            query::PlanOptions opts;
            opts.index_hints = {
                {.field_id = kTextField.get(), .index_id = kNgramIndexId}};
            opts.index_hint_strict = strict;
            std::vector<expr::TypedExprPtr> filters{text_match_expr};
            auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                           segment.get(),
                                                           docs.size(),
                                                           MAX_TIMESTAMP,
                                                           0,
                                                           0,
                                                           opts);
            auto ec = std::make_unique<exec::ExecContext>(qc.get());
            auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
            std::vector<VectorPtr> results;
            exec::EvalCtx eval_ctx(ec.get());
            exprs->Eval(0, 1, true, eval_ctx, results);
            return milvus::test::GetColumnVectorForTest(results[0]);
        };

        ExpectHitRows(eval_text_match(/*strict=*/false),
                      {0},
                      "non-strict scalar hint lets TEXT_MATCH use text index");
        try {
            (void)eval_text_match(/*strict=*/true);
            FAIL() << "expected strict scalar hint to reject unconsumed NGRAM "
                      "under TEXT_MATCH";
        } catch (const SegcoreError& err) {
            EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
            EXPECT_NE(std::string(err.what()).find("capability_mismatch"),
                      std::string::npos)
                << err.what();
        }
    }

    // 2. Internal Entity-TTL expression compiled alongside a user filter must
    //    not inherit user index_hints / index_hint_strict when evaluated with
    //    OffsetVector input (IterativeFilterNode).
    {
        auto schema = std::make_shared<Schema>();
        auto pk_fid = schema->AddDebugField("pk", DataType::INT64);
        schema->set_primary_field_id(pk_fid);
        auto ttl_fid =
            schema->AddDebugField("ttl_ts", DataType::TIMESTAMPTZ, true);
        schema->set_ttl_field_id(ttl_fid);

        const std::vector<int64_t> pks = {1, 2, 3, 4};
        const std::vector<int64_t> ttls = {1000, 2000, 3000, 4000};
        const uint8_t valid = 0x0F;
        auto pk_data =
            std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
        pk_data->FillFieldData(pks.data(), pks.size());
        auto ttl_data =
            std::make_shared<FieldData<int64_t>>(DataType::TIMESTAMPTZ, true);
        ttl_data->FillFieldData(ttls.data(), &valid, ttls.size(), 0);

        RawFieldFiles files;
        auto segment = CreateSealedSegment(schema);
        segment->LoadFieldData(files.Prepare(pk_fid, {pk_data}));
        segment->LoadFieldData(files.Prepare(ttl_fid, {ttl_data}));
        InstallIndexWithId(*segment,
                           ttl_fid,
                           DataType::TIMESTAMPTZ,
                           7603,
                           BuildIndex(ttl_fid,
                                      DataType::TIMESTAMPTZ,
                                      milvus::index::ASCENDING_SORT,
                                      {ttl_data}));

        auto pk_gt = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(pk_fid, DataType::INT64),
            proto::plan::OpType::GreaterThan,
            Int64Literal(1));
        query::PlanOptions opts;
        opts.index_hints = {{.field_id = ttl_fid.get(), .index_id = 7603}};
        opts.index_hint_strict = true;

        std::vector<expr::TypedExprPtr> filters{pk_gt};
        auto qc = std::make_shared<exec::QueryContext>(
            DEAFULT_QUERY_ID,
            segment.get(),
            pks.size(),
            MAX_TIMESTAMP,
            0,
            0,
            opts,
            std::make_shared<exec::QueryConfig>(),
            nullptr,
            std::unordered_map<std::string,
                               std::shared_ptr<exec::BaseConfig>>{},
            /*entity_ttl_physical_time_us=*/2500);
        qc->set_read_schema(schema);
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(
            filters, ec.get(), /*null_rejecting=*/true);

        exec::OffsetVector offsets{0, 1, 2, 3};
        exec::EvalCtx eval_ctx(ec.get(), &offsets);
        std::vector<VectorPtr> results;
        ASSERT_NO_THROW(exprs->Eval(0, 1, true, eval_ctx, results));
        auto col = milvus::test::GetColumnVectorForTest(results[0]);
        ExpectHitRows(
            col, {2, 3}, "pk > 1 AND ttl > 2500 with strict hint on ttl");
    }
}

TEST(MultiScalarIndexExprTest,
     StrictHintJsonSiblingPathsDoNotCrossMaskWhileSamePathFallbackPasses) {
    constexpr int64_t kIndexA = 7701;
    constexpr int64_t kIndexBNgram = 7702;
    constexpr int64_t kIndexBShortNgram = 7703;
    constexpr int64_t kIndexRootFlat = 7704;

    auto schema = std::make_shared<Schema>();
    auto json_fid = schema->AddDebugField("json_field", DataType::JSON);
    const std::vector<std::string> json_rows = {
        R"({"a": 1, "b": "axb"})",
        R"({"a": 1, "b": "axyb"})",
        R"({"a": 2, "b": "axb"})",
    };
    auto json_field = milvus::test::expr_index::JsonField(json_rows);

    RawFieldFiles files;
    auto segment = CreateSealedSegment(schema);
    segment->LoadFieldData(files.Prepare(json_fid, {json_field}));
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        kIndexA,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "DOUBLE"}}),
        {{JSON_PATH, "/a"}, {JSON_CAST_TYPE, "DOUBLE"}});
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        kIndexBNgram,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::NGRAM_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/b"},
                    {JSON_CAST_TYPE, "VARCHAR"},
                    {milvus::index::MIN_GRAM, 3},
                    {milvus::index::MAX_GRAM, 4}}),
        {{JSON_PATH, "/b"}, {JSON_CAST_TYPE, "VARCHAR"}});
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        kIndexBShortNgram,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::NGRAM_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, "/b"},
                    {JSON_CAST_TYPE, "VARCHAR"},
                    {milvus::index::MIN_GRAM, 2},
                    {milvus::index::MAX_GRAM, 4}}),
        {{JSON_PATH, "/b"}, {JSON_CAST_TYPE, "VARCHAR"}});
    InstallIndexWithId(
        *segment,
        json_fid,
        DataType::JSON,
        kIndexRootFlat,
        BuildIndex(json_fid,
                   DataType::JSON,
                   milvus::index::INVERTED_INDEX_TYPE,
                   {json_field},
                   {{JSON_PATH, ""}, {JSON_CAST_TYPE, "JSON"}}),
        {{JSON_PATH, ""}, {JSON_CAST_TYPE, "JSON"}});

    auto eval_json = [&](const expr::TypedExprPtr& expr,
                         const std::vector<IndexHintOption>& hints,
                         bool strict) {
        query::PlanOptions opts;
        opts.index_hints = hints;
        opts.index_hint_strict = strict;
        std::vector<expr::TypedExprPtr> filters{expr};
        auto qc = std::make_shared<exec::QueryContext>(
            DEAFULT_QUERY_ID,
            segment.get(),
            json_rows.size(),
            MAX_TIMESTAMP,
            0,
            0,
            opts);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        auto ec = std::make_unique<exec::ExecContext>(qc.get());
        auto exprs = std::make_unique<exec::ExprSet>(filters, ec.get());
        std::vector<VectorPtr> results;
        exec::EvalCtx eval_ctx(ec.get());
        exprs->Eval(0, 1, true, eval_ctx, results);
        return milvus::test::GetColumnVectorForTest(results[0]);
    };

    auto eq_a = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"a"}),
        proto::plan::OpType::Equal,
        Int64Literal(1));

    // 1. j["a"] == 1 AND j["b"] LIKE "%x%" with index_hints=[idx_a, idx_b_ngram]
    //    where j["b"] literal "x" < min_gram(3) (or capability mismatch) must
    //    fail strict validation rather than letting idx_a on /a mask /b.
    proto::plan::GenericValue x_pat;
    x_pat.set_string_val("x");
    auto like_b_short = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"b"}),
        proto::plan::OpType::InnerMatch,
        x_pat);
    auto a_and_short_b = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, eq_a, like_b_short);

    const std::vector<IndexHintOption> sibling_hints = {
        {.field_id = json_fid.get(), .index_id = kIndexA},
        {.field_id = json_fid.get(), .index_id = kIndexBNgram},
    };
    ExpectHitRows(eval_json(a_and_short_b, sibling_hints, /*strict=*/false),
                  {0, 1},
                  "advisory [idx_a, idx_b_ngram] falls back on /b");
    try {
        (void)eval_json(a_and_short_b, sibling_hints, /*strict=*/true);
        FAIL() << "expected strict failure when j[\"b\"] cannot consume "
                  "idx_b_ngram";
    } catch (const SegcoreError& err) {
        EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
        EXPECT_NE(std::string(err.what()).find("literal_not_supported"),
                  std::string::npos)
            << err.what();
    }

    proto::plan::GenericValue axb_val;
    axb_val.set_string_val("axb");
    auto eq_b_str = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"b"}),
        proto::plan::OpType::Equal,
        axb_val);
    auto a_and_eq_b = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, eq_a, eq_b_str);
    try {
        (void)eval_json(a_and_eq_b, sibling_hints, /*strict=*/true);
        FAIL() << "expected strict failure when j[\"b\"] == 'axb' fails NGRAM "
                  "capability";
    } catch (const SegcoreError& err) {
        EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
        EXPECT_NE(std::string(err.what()).find("capability_mismatch"),
                  std::string::npos)
            << err.what();
    }

    // 2. Consuming path-scoped idx_a on /a must NOT mask an unconsumed root flat
    //    JSON hint on "" when j["b"] LIKE "%b" fails capability on flat JSON.
    proto::plan::GenericValue suffix_b;
    suffix_b.set_string_val("b");
    auto postfix_b = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"b"}),
        proto::plan::OpType::PostfixMatch,
        suffix_b);
    auto a_and_postfix_b = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, eq_a, postfix_b);
    const std::vector<IndexHintOption> path_and_root_flat = {
        {.field_id = json_fid.get(), .index_id = kIndexA},
        {.field_id = json_fid.get(), .index_id = kIndexRootFlat},
    };
    try {
        (void)eval_json(a_and_postfix_b, path_and_root_flat, /*strict=*/true);
        FAIL() << "expected strict failure when root flat JSON hint is not "
                  "consumed";
    } catch (const SegcoreError& err) {
        EXPECT_EQ(err.get_error_code(), ErrorCode::InvalidParameter);
    }

    // 3. Target-level OR fallback on the SAME JSON path /b remains valid:
    //    [kIndexBNgram(min=3), kIndexBShortNgram(min=2)] on "%xy%" uses rank-1
    //    kIndexBShortNgram and passes strict mode!
    proto::plan::GenericValue xy_pat;
    xy_pat.set_string_val("xy");
    auto like_b_xy = std::make_shared<expr::UnaryRangeFilterExpr>(
        expr::ColumnInfo(json_fid, DataType::JSON, {"b"}),
        proto::plan::OpType::InnerMatch,
        xy_pat);
    auto a_and_xy_b = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, eq_a, like_b_xy);
    const std::vector<IndexHintOption> same_path_fallback = {
        {.field_id = json_fid.get(), .index_id = kIndexA},
        {.field_id = json_fid.get(), .index_id = kIndexBNgram},
        {.field_id = json_fid.get(), .index_id = kIndexBShortNgram},
    };
    ExpectHitRows(eval_json(a_and_xy_b, same_path_fallback, /*strict=*/true),
                  {1},
                  "same-path JSON NGRAM fallback list passes strict mode");
}

TEST(MultiScalarIndexExprTest,
     CanPromoteToIndexedExprHonorsIndexHintsForNgramFusionAndFmIndex) {
    // (a) Hinted NGRAM on PrefixMatch (s LIKE 'prefix%' AND s LIKE 'pre%') stays
    //     in like_indices for PhyLikeConjunctExpr batch fusion even when
    //     unhinted MARISA and INVERTED indexes exist on the field.
    {
        constexpr int64_t kTrieId = 7801;
        constexpr int64_t kInvId = 7802;
        constexpr int64_t kNgramId = 7803;

        auto schema = std::make_shared<Schema>();
        auto varchar_fid =
            schema->AddDebugField("varchar_field", DataType::VARCHAR);
        auto field_data = milvus::test::expr_index::StringField(kVarCharValues);

        RawFieldFiles files;
        auto segment = CreateSealedSegment(schema);
        segment->LoadFieldData(files.Prepare(varchar_fid, {field_data}));
        InstallIndexWithId(*segment,
                           varchar_fid,
                           DataType::VARCHAR,
                           kTrieId,
                           BuildIndex(varchar_fid,
                                      DataType::VARCHAR,
                                      milvus::index::MARISA_TRIE,
                                      {field_data}));
        InstallIndexWithId(*segment,
                           varchar_fid,
                           DataType::VARCHAR,
                           kInvId,
                           BuildIndex(varchar_fid,
                                      DataType::VARCHAR,
                                      milvus::index::INVERTED_INDEX_TYPE,
                                      {field_data}));
        InstallIndexWithId(*segment,
                           varchar_fid,
                           DataType::VARCHAR,
                           kNgramId,
                           BuildIndex(varchar_fid,
                                      DataType::VARCHAR,
                                      milvus::index::NGRAM_INDEX_TYPE,
                                      {field_data},
                                      {{milvus::index::MIN_GRAM, 3},
                                       {milvus::index::MAX_GRAM, 4}}));

        proto::plan::GenericValue p1;
        p1.set_string_val("prefix");
        auto prefix_a = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::PrefixMatch,
            p1);
        proto::plan::GenericValue p2;
        p2.set_string_val("pre");
        auto prefix_b = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::PrefixMatch,
            p2);
        auto prefix_and = std::make_shared<expr::LogicalBinaryExpr>(
            expr::LogicalBinaryExpr::OpType::And, prefix_a, prefix_b);

        query::PlanOptions opts;
        opts.feature_recorder = std::make_shared<FeatureRecorder>();
        opts.index_hints = {
            {.field_id = varchar_fid.get(), .index_id = kNgramId}};

        auto qc = std::make_shared<exec::QueryContext>(DEAFULT_QUERY_ID,
                                                       segment.get(),
                                                       kVarCharValues.size(),
                                                       MAX_TIMESTAMP,
                                                       0,
                                                       0,
                                                       opts);
        qc->set_read_schema(schema);
        qc->set_read_snapshot(segment->CaptureReadSnapshot());
        exec::ExecContext ec(qc.get());
        auto compiled =
            exec::CompileExpressions({prefix_and}, &ec, {}, false);
        ASSERT_EQ(compiled.size(), 1u);
        auto conjunct =
            std::dynamic_pointer_cast<exec::PhyConjunctFilterExpr>(compiled[0]);
        ASSERT_NE(conjunct, nullptr);
        exec::EvalCtx eval_ctx(&ec);
        VectorPtr out;
        conjunct->Eval(eval_ctx, out);
        ExpectHitRows(std::dynamic_pointer_cast<ColumnVector>(out),
                      {0, 2, 4, 6, 8},
                      "hinted NGRAM fuses PrefixMatch conjunction");
        ASSERT_EQ(conjunct->GetInputsRef().size(), 3u);
        EXPECT_NE(std::dynamic_pointer_cast<exec::PhyLikeConjunctExpr>(
                      conjunct->GetInputsRef().back()),
                  nullptr);
        const uint64_t bits = opts.feature_recorder->Bits();
        const auto has_bit = [bits](FeatureBit b) {
            return (bits & (uint64_t{1} << static_cast<uint32_t>(b))) != 0;
        };
        EXPECT_TRUE(has_bit(FeatureBit::ScalarIndexNgram));
        EXPECT_FALSE(has_bit(FeatureBit::ScalarIndexTrie));
        EXPECT_FALSE(has_bit(FeatureBit::ScalarIndexInverted));
    }

    // (b) Hinted FMINDEX on InnerMatch / PostfixMatch promotes to indexed_expr
    //     ahead of unindexed predicates (and skips PhyLikeConjunctExpr on
    //     multi-LIKE) even when unhinted NGRAM exists on the field.
    {
        constexpr int64_t kFmId = 7811;
        constexpr int64_t kNgramId = 7812;

        std::vector<std::string> rows(200, std::string(400, 'x'));
        rows[3] = "hdr_needle_one_sfx";
        rows[7] = "hdr_needle_one_tail";

        auto schema = std::make_shared<Schema>();
        auto varchar_fid =
            schema->AddDebugField("varchar_field", DataType::VARCHAR);
        auto plain_fid =
            schema->AddDebugField("plain_field", DataType::VARCHAR);
        auto field_data = milvus::test::expr_index::StringField(rows);

        RawFieldFiles files;
        auto segment = CreateSealedSegment(schema);
        segment->LoadFieldData(files.Prepare(varchar_fid, {field_data}));
        segment->LoadFieldData(files.Prepare(plain_fid, {field_data}));
        InstallIndexWithId(*segment,
                           varchar_fid,
                           DataType::VARCHAR,
                           kFmId,
                           BuildIndex(varchar_fid,
                                      DataType::VARCHAR,
                                      milvus::index::FMINDEX_INDEX_TYPE,
                                      {field_data}));
        InstallIndexWithId(*segment,
                           varchar_fid,
                           DataType::VARCHAR,
                           kNgramId,
                           BuildIndex(varchar_fid,
                                      DataType::VARCHAR,
                                      milvus::index::NGRAM_INDEX_TYPE,
                                      {field_data},
                                      {{milvus::index::MIN_GRAM, 3},
                                       {milvus::index::MAX_GRAM, 4}}));

        proto::plan::GenericValue plain_lit;
        plain_lit.set_string_val("hdr_needle_one_sfx");
        auto plain_eq = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(plain_fid, DataType::VARCHAR),
            proto::plan::OpType::Equal,
            plain_lit);

        proto::plan::GenericValue inner_lit;
        inner_lit.set_string_val("needle_one");
        auto inner_like = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::InnerMatch,
            inner_lit);

        proto::plan::GenericValue suffix_lit;
        suffix_lit.set_string_val("_sfx");
        auto postfix_like = std::make_shared<expr::UnaryRangeFilterExpr>(
            expr::ColumnInfo(varchar_fid, DataType::VARCHAR),
            proto::plan::OpType::PostfixMatch,
            suffix_lit);

        // Single-LIKE InnerMatch promoted ahead of unindexed plain_eq.
        {
            auto single_and = std::make_shared<expr::LogicalBinaryExpr>(
                expr::LogicalBinaryExpr::OpType::And, plain_eq, inner_like);
            query::PlanOptions opts;
            opts.feature_recorder = std::make_shared<FeatureRecorder>();
            opts.index_hints = {
                {.field_id = varchar_fid.get(), .index_id = kFmId}};
            auto qc = std::make_shared<exec::QueryContext>(
                DEAFULT_QUERY_ID,
                segment.get(),
                rows.size(),
                MAX_TIMESTAMP,
                0,
                0,
                opts);
            qc->set_read_schema(schema);
            qc->set_read_snapshot(segment->CaptureReadSnapshot());
            exec::ExecContext ec(qc.get());
            auto compiled =
                exec::CompileExpressions({single_and}, &ec, {}, false);
            ASSERT_EQ(compiled.size(), 1u);
            const auto rendered = compiled[0]->ToString();
            const auto fm_pos =
                rendered.find("FieldId:" + std::to_string(varchar_fid.get()));
            const auto plain_pos =
                rendered.find("FieldId:" + std::to_string(plain_fid.get()));
            ASSERT_NE(fm_pos, std::string::npos);
            ASSERT_NE(plain_pos, std::string::npos);
            EXPECT_LT(fm_pos, plain_pos) << rendered;

            exec::EvalCtx eval_ctx(&ec);
            VectorPtr out;
            compiled[0]->Eval(eval_ctx, out);
            ExpectHitRows(std::dynamic_pointer_cast<ColumnVector>(out),
                          {3},
                          "single InnerMatch via hinted FMINDEX");
            const uint64_t bits = opts.feature_recorder->Bits();
            const auto has_bit = [bits](FeatureBit b) {
                return (bits & (uint64_t{1} << static_cast<uint32_t>(b))) != 0;
            };
            EXPECT_TRUE(has_bit(FeatureBit::ScalarIndexFmindex));
            EXPECT_FALSE(has_bit(FeatureBit::ScalarIndexNgram));
        }

        // Multi-LIKE (InnerMatch + PostfixMatch) promoted to indexed_expr
        // without PhyLikeConjunctExpr when FMINDEX is hinted.
        {
            auto inner_and_postfix = std::make_shared<expr::LogicalBinaryExpr>(
                expr::LogicalBinaryExpr::OpType::And, inner_like, postfix_like);
            auto multi_and = std::make_shared<expr::LogicalBinaryExpr>(
                expr::LogicalBinaryExpr::OpType::And,
                plain_eq,
                inner_and_postfix);
            query::PlanOptions opts;
            opts.feature_recorder = std::make_shared<FeatureRecorder>();
            opts.index_hints = {
                {.field_id = varchar_fid.get(), .index_id = kFmId}};
            auto qc = std::make_shared<exec::QueryContext>(
                DEAFULT_QUERY_ID,
                segment.get(),
                rows.size(),
                MAX_TIMESTAMP,
                0,
                0,
                opts);
            qc->set_read_schema(schema);
            qc->set_read_snapshot(segment->CaptureReadSnapshot());
            exec::ExecContext ec(qc.get());
            auto compiled =
                exec::CompileExpressions({multi_and}, &ec, {}, false);
            ASSERT_EQ(compiled.size(), 1u);
            auto conjunct =
                std::dynamic_pointer_cast<exec::PhyConjunctFilterExpr>(
                    compiled[0]);
            ASSERT_NE(conjunct, nullptr);
            const auto rendered = conjunct->ToString();
            const auto fm_pos =
                rendered.find("FieldId:" + std::to_string(varchar_fid.get()));
            const auto plain_pos =
                rendered.find("FieldId:" + std::to_string(plain_fid.get()));
            ASSERT_NE(fm_pos, std::string::npos);
            ASSERT_NE(plain_pos, std::string::npos);
            EXPECT_LT(fm_pos, plain_pos) << rendered;

            exec::EvalCtx eval_ctx(&ec);
            VectorPtr out;
            conjunct->Eval(eval_ctx, out);
            ExpectHitRows(std::dynamic_pointer_cast<ColumnVector>(out),
                          {3},
                          "multi-LIKE InnerMatch+PostfixMatch via hinted FMINDEX");
            ASSERT_EQ(conjunct->GetInputsRef().size(), 3u);
            EXPECT_EQ(std::dynamic_pointer_cast<exec::PhyLikeConjunctExpr>(
                          conjunct->GetInputsRef().back()),
                      nullptr);
            const uint64_t bits = opts.feature_recorder->Bits();
            const auto has_bit = [bits](FeatureBit b) {
                return (bits & (uint64_t{1} << static_cast<uint32_t>(b))) != 0;
            };
            EXPECT_TRUE(has_bit(FeatureBit::ScalarIndexFmindex));
            EXPECT_FALSE(has_bit(FeatureBit::ScalarIndexNgram));
        }
    }
}
