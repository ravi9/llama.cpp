#include "../op_table.h"
#include "../pass/canonicalize_gated_residual.h"
#include "../utils.h"

#include <cstring>
#include <openvino/op/add.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reduce_mean.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/sigmoid.hpp>
#include <openvino/op/unsqueeze.hpp>

namespace ov::frontend::ggml::op {

OutputVector translate_dsv4_hc_pre(const NodeContext & context) {
    num_inputs_check(context, 2, 2);
    auto x = process_view_input_new(context, 0);
    auto gate = process_view_input_new(context, 1);
    const auto shape = context.get_input_shape(0).to_shape();
    const auto streams = static_cast<int64_t>(shape[2]);
    const auto width = static_cast<int64_t>(shape[3]);
    const auto split = ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {1, -1, streams, width});
    x = std::make_shared<ov::op::v1::Reshape>(x, split, false);
    gate = std::make_shared<ov::op::v1::Reshape>(gate, split, false);

    const auto y = std::make_shared<ov::op::v1::Multiply>(x, std::make_shared<ov::op::v0::Sigmoid>(gate));
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-2});
    float scale;
    std::memcpy(&scale, context.get_output_op_params(), sizeof(scale));
    ov::Output<ov::Node> result;
    if (scale == 1.0f / static_cast<float>(streams)) {
        result = std::make_shared<ov::op::v1::ReduceMean>(y, axis, false);
        result.get_node()->get_rt_info()[pass::gated_residual_read] = true;
    } else {
        result = std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v1::ReduceSum>(y, axis, false),
            ov::op::v0::Constant::create(y->get_element_type(), {}, {scale}));
    }

    return rename_outputs_with_suffix({std::make_shared<ov::op::v0::Unsqueeze>(
        result, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}))}, context.get_name());
}

OutputVector translate_dsv4_hc_post(const NodeContext & context) {
    num_inputs_check(context, 3, 3);
    auto x = process_view_input_new(context, 0);
    auto residual = process_view_input_new(context, 1);
    auto gate = process_view_input_new(context, 2);

    const auto shape = context.get_input_shape(1).to_shape();
    const auto streams = static_cast<int64_t>(shape[2]);
    const auto width = static_cast<int64_t>(shape[3]);
    const auto reshape = [](const ov::Output<ov::Node> & v, const std::vector<int64_t> & dims) {
        auto target = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
        return std::make_shared<ov::op::v1::Reshape>(v, target, false);
    };

    auto scaled = std::make_shared<ov::op::v1::Multiply>(
        reshape(x, {1, -1, 1, width}), reshape(gate, {1, -1, streams, 1}));
    const std::vector<int64_t> flat = {1, 1, -1, streams * width};
    auto combined = std::make_shared<ov::op::v1::Add>(reshape(residual, flat), reshape(scaled, flat));
    return rename_outputs_with_suffix({reshape(combined, {1, -1, streams, width})}, context.get_name());
}

}  // namespace ov::frontend::ggml::op
