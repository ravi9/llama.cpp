#include "qsa.h"

#include "../op_table.h"
#include "../utils.h"

#include <algorithm>
#include <limits>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/gather_elements.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/greater_eq.hpp>
#include <openvino/op/less.hpp>
#include <openvino/op/logical_and.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scatter_elements_update.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/topk.hpp>
#include <openvino/op/unsqueeze.hpp>

namespace ov::frontend::ggml::op {
namespace {

using Output = ov::Output<ov::Node>;
using Constant = ov::op::v0::Constant;

constexpr char qsa_selection_key[] = "ggml_qsa_selection";
constexpr float negative_infinity = -std::numeric_limits<float>::infinity();

std::shared_ptr<Constant> scalar(int32_t value) {
    return Constant::create(ov::element::i32, {}, {value});
}

std::shared_ptr<Constant> axis(int32_t value) {
    return Constant::create(ov::element::i32, {1}, {value});
}

Output reshape(const Output & input, const std::vector<int64_t> & dims) {
    return std::make_shared<ov::op::v1::Reshape>(input, Constant::create(ov::element::i64, {dims.size()}, dims), false);
}

Output dense_mask(const Output & rows, const Output & valid, int32_t n_kv, int32_t n_rows) {
    auto shape = std::make_shared<ov::op::v3::ShapeOf>(rows, ov::element::i32);
    auto tokens = std::make_shared<ov::op::v8::Gather>(shape, axis(0), scalar(0));
    auto extended = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{tokens, axis(n_kv + n_rows)}, 0);
    auto base = std::make_shared<ov::op::v3::Broadcast>(
        Constant::create(ov::element::f16, {}, {ov::float16(negative_infinity)}), extended);
    std::vector<int32_t> rejected(n_rows);
    for (int32_t i = 0; i < n_rows; ++i) {
        rejected[i] = n_kv + i;
    }
    auto slots = std::make_shared<ov::op::v1::Select>(valid, rows, Constant::create(ov::element::i32, {rejected.size()}, rejected));
    auto keep = std::make_shared<ov::op::v3::Broadcast>(Constant::create(ov::element::f16, {}, {0}), shape);
    auto updated = std::make_shared<ov::op::v3::ScatterElementsUpdate>(base, slots, keep, scalar(1));
    return std::make_shared<ov::op::v8::Slice>(updated, axis(0), axis(n_kv), axis(1), axis(1));
}

}  // namespace

QsaSelection get_qsa_selection(const Output & mask) {
    auto node = mask.get_node_shared_ptr();
    while (ov::is_type<ov::op::v1::Reshape>(node)) {
        node = node->get_input_node_shared_ptr(0);
    }
    const auto & info = node->get_rt_info();
    auto it = info.find(qsa_selection_key);
    return it == info.end() ? QsaSelection{} : it->second.as<QsaSelection>();
}

OutputVector translate_qsa_top_k_mask(const NodeContext & context) {
    num_inputs_check(context, 5, 5);
    const auto n_kv = static_cast<int32_t>(context.get_output_shape()[3].get_length());
    const auto n_picks = context.get_input_shape(1)[3].get_length();
    const auto block_shape = context.get_input_shape(3);
    const auto n_pools = block_shape[2].get_length();
    const auto block_size = block_shape[3].get_length();
    const auto n_tail = context.get_input_shape(4)[3].get_length();
    const auto n_rows = static_cast<int32_t>(n_picks * block_size + n_tail);
    auto blocks = reshape(process_view_input_new(context, 3), {n_pools, block_size});
    auto score = process_view_input_new(context, 2);

    Output picked_rows;
    Output picked_scores;
    auto score_add = ov::as_type_ptr<ov::op::v1::Add>(score.get_node_shared_ptr());
    if (n_picks == n_pools && score_add) {
        // The budget keeps every visible pool. Use the indexer's visibility mask without scoring the query.
        picked_rows = blocks;
        picked_scores = reshape(score_add->input_value(1), {-1, n_pools});
    } else {
        auto picks = reshape(process_view_input_new(context, 1), {-1, n_picks});
        picked_rows = std::make_shared<ov::op::v8::Gather>(blocks, picks, scalar(0));
        picked_scores = std::make_shared<ov::op::v6::GatherElements>(reshape(score, {-1, n_pools}), picks, 1);
    }
    auto visible = std::make_shared<ov::op::v1::Greater>(picked_scores,
        Constant::create(picked_scores.get_element_type(), {}, {negative_infinity}));
    auto visible_rows = std::make_shared<ov::op::v0::Unsqueeze>(visible, axis(-1));
    auto selected = std::make_shared<ov::op::v1::Select>(visible_rows, picked_rows, scalar(-1));
    ov::OutputVector parts{reshape(selected, {-1, n_picks * block_size})};
    if (n_tail != 0) {
        parts.push_back(reshape(process_view_input_new(context, 4), {-1, n_tail}));
    }
    Output rows = parts.size() == 1 ? parts.front() : Output{std::make_shared<ov::op::v0::Concat>(parts, 1)};
    auto valid = std::make_shared<ov::op::v1::LogicalAnd>(
        std::make_shared<ov::op::v1::GreaterEqual>(rows, scalar(0)),
        std::make_shared<ov::op::v1::Less>(rows, scalar(n_kv)));

    // SparseSDPA merges ascending row lists for tiled prefill. Sort only the candidates, with padding after the valid prefix.
    auto candidates = std::make_shared<ov::op::v1::Select>(valid, rows, scalar(std::numeric_limits<int32_t>::max()));
    const int32_t capacity = std::min(n_rows, n_kv);
    auto sorted = std::make_shared<ov::op::v11::TopK>(candidates, scalar(capacity), -1,
        ov::op::TopKMode::MIN, ov::op::TopKSortType::SORT_VALUES, ov::element::i32);
    auto count = std::make_shared<ov::op::v1::ReduceSum>(
        std::make_shared<ov::op::v0::Convert>(valid, ov::element::i32), axis(-1), false);

    auto mask = dense_mask(rows, valid, n_kv, n_rows);
    mask.get_node()->get_rt_info()[qsa_selection_key] =
        QsaSelection{reshape(sorted->output(0), {1, 1, -1, capacity}), reshape(count, {1, 1, -1})};
    auto result = reshape(mask, {1, 1, -1, n_kv});
    return rename_outputs_with_suffix({result}, context.get_name());
}

}  // namespace ov::frontend::ggml::op
