#include "qsa.h"

#include "../op_table.h"
#include "../utils.h"

#include <limits>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/gather_elements.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/greater_eq.hpp>
#include <openvino/op/less.hpp>
#include <openvino/op/logical_and.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scatter_elements_update.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/squeeze.hpp>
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

Output physical_rows(const Output & blocks, const Output & tail) {
    auto flat = std::make_shared<ov::op::v1::Reshape>(
        blocks, Constant::create(ov::element::i64, {2}, {0, -1}), true);
    return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{flat, tail}, 1);
}

Output valid_rows(const Output & rows, const Output & n_kv) {
    return std::make_shared<ov::op::v1::LogicalAnd>(
        std::make_shared<ov::op::v1::GreaterEqual>(rows, scalar(0)),
        std::make_shared<ov::op::v1::Less>(rows, n_kv));
}

Output row_width(const Output & rows) {
    return std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(rows, ov::element::i32), scalar(1), scalar(0));
}

QsaRows sort_qsa_rows(const Output & rows, const Output & valid, const Output & n_rows) {
    // SparseSDPA merges ascending row lists for tiled prefill.
    auto candidates = std::make_shared<ov::op::v1::Select>(valid, rows, scalar(std::numeric_limits<int32_t>::max()));
    auto sorted = std::make_shared<ov::op::v11::TopK>(candidates, n_rows, -1,
        ov::op::TopKMode::MIN, ov::op::TopKSortType::SORT_VALUES, ov::element::i32);
    auto count = std::make_shared<ov::op::v1::ReduceSum>(
        std::make_shared<ov::op::v0::Convert>(valid, ov::element::i32), axis(-1), false);
    return {sorted->output(0), count};
}

Output dense_mask(const Output & rows, const Output & valid, const Output & n_kv, const Output & n_rows,
                  const ov::element::Type & type) {
    auto shape = std::make_shared<ov::op::v3::ShapeOf>(rows, ov::element::i32);
    auto tokens = std::make_shared<ov::op::v8::Gather>(shape, axis(0), scalar(0));
    auto end = std::make_shared<ov::op::v1::Add>(n_kv, n_rows);
    auto extended = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{tokens, std::make_shared<ov::op::v0::Unsqueeze>(end, axis(0))}, 0);
    auto masked = type == ov::element::f16 ? Constant::create(type, {}, {ov::float16(negative_infinity)}) :
                                           Constant::create(type, {}, {negative_infinity});
    auto base = std::make_shared<ov::op::v3::Broadcast>(masked, extended);
    auto rejected = std::make_shared<ov::op::v4::Range>(n_kv, end, scalar(1), ov::element::i32);
    auto slots = std::make_shared<ov::op::v1::Select>(valid, rows, rejected);
    auto keep = std::make_shared<ov::op::v3::Broadcast>(Constant::create(type, {}, {0}), shape);
    auto updated = std::make_shared<ov::op::v3::ScatterElementsUpdate>(base, slots, keep, scalar(1));
    return std::make_shared<ov::op::v8::Slice>(updated, axis(0),
        std::make_shared<ov::op::v0::Unsqueeze>(n_kv, axis(0)), axis(1), axis(1));
}

}  // namespace

QsaRows make_qsa_row_plan(const Output & blocks, const Output & tail, const Output & width, int block_size) {
    if (block_size == 1) {
        auto rows = physical_rows(blocks, tail);
        return sort_qsa_rows(rows, valid_rows(rows, width), row_width(rows));
    }
    auto first = std::make_shared<ov::op::v8::Gather>(blocks, scalar(0), scalar(2));
    auto ids = std::make_shared<ov::op::v1::Divide>(first, scalar(block_size));
    return sort_qsa_rows(ids, valid_rows(first, width), row_width(first));
}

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
    const auto keep = process_view_input_new(context, 0);
    const auto n_kv = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(keep, ov::element::i32), scalar(3), scalar(0));
    const auto leading_axes = Constant::create(ov::element::i64, {2}, {0, 1});
    const auto matrix = [&leading_axes](const Output & input) {
        return std::make_shared<ov::op::v0::Squeeze>(input, leading_axes);
    };
    auto blocks = matrix(process_view_input_new(context, 3));
    auto score = matrix(process_view_input_new(context, 2));
    auto picks = matrix(process_view_input_new(context, 1));
    auto picked_rows = std::make_shared<ov::op::v8::Gather>(blocks, picks, scalar(0));
    auto picked_scores = std::make_shared<ov::op::v6::GatherElements>(score, picks, 1);
    auto visible = std::make_shared<ov::op::v1::Greater>(picked_scores,
        Constant::create(picked_scores->get_element_type(), {}, {negative_infinity}));
    auto visible_rows = std::make_shared<ov::op::v0::Unsqueeze>(visible, axis(-1));
    auto selected = std::make_shared<ov::op::v1::Select>(visible_rows, picked_rows, scalar(-1));
    auto tail = matrix(process_view_input_new(context, 4));
    auto rows = physical_rows(selected, tail);
    auto valid = valid_rows(rows, n_kv);
    auto n_rows = row_width(rows);
    auto plan = sort_qsa_rows(rows, valid, n_rows);

    auto mask = std::make_shared<ov::op::v0::Unsqueeze>(dense_mask(rows, valid, n_kv, n_rows, keep.get_element_type()),
        leading_axes);
    mask->get_rt_info()[qsa_selection_key] = QsaSelection{
        {std::make_shared<ov::op::v0::Unsqueeze>(plan.rows, leading_axes),
         std::make_shared<ov::op::v0::Unsqueeze>(plan.count, leading_axes)},
        selected, tail, n_kv};
    return rename_outputs_with_suffix({mask}, context.get_name());
}

}  // namespace ov::frontend::ggml::op
