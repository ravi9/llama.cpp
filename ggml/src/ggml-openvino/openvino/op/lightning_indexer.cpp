#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <openvino/op/add.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/relu.hpp>
#include <openvino/op/transpose.hpp>

namespace ov::frontend::ggml::op {

OutputVector translate_lightning_indexer(const NodeContext & context) {
    num_inputs_check(context, 4, 4);

    auto query = process_view_input_new(context, 0);
    auto key = process_view_input_new(context, 1);
    auto weights = process_view_input_new(context, 2);
    auto mask = process_view_input_new(context, 3);

    const auto axes = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
    const auto keys = std::make_shared<ov::op::v1::Transpose>(
        std::make_shared<ov::op::v0::Convert>(key, ov::element::f32), axes);
    const auto scores = std::make_shared<ov::op::v0::MatMul>(query, keys, false, true);

    // [B, T, H, K]: apply one weight per query head before summing the scores.
    const auto head_weights = std::make_shared<ov::op::v1::Transpose>(
        weights, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 3, 1}));
    const auto weighted = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Relu>(scores), head_weights);
    const auto reduced = std::make_shared<ov::op::v1::ReduceSum>(
        weighted, ov::op::v0::Constant::create(ov::element::i64, {}, {2}), true);
    const auto summed = std::make_shared<ov::op::v1::Transpose>(reduced, axes);
    auto result = std::make_shared<ov::op::v1::Add>(summed, std::make_shared<ov::op::v0::Convert>(mask, ov::element::f32));
    return rename_outputs_with_suffix({result}, context.get_name());
}

}  // namespace ov::frontend::ggml::op
