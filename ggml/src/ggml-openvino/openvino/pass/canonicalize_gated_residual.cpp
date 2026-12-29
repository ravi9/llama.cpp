#include "canonicalize_gated_residual.h"

#include <openvino/core/graph_util.hpp>
#include <openvino/core/rt_info.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/power.hpp>
#include <openvino/op/reduce_mean.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/sigmoid.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/sqrt.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/swish.hpp>
#include <openvino/op/tile.hpp>

#include <vector>
#include <openvino/pass/pattern/op/wrap_type.hpp>

namespace ov::frontend::ggml::pass {
namespace {

using Output = ov::Output<ov::Node>;
using Constant = ov::op::v0::Constant;
using MatMul = ov::op::v0::MatMul;
using Multiply = ov::op::v1::Multiply;
using Reshape = ov::op::v1::Reshape;
using Slice = ov::op::v8::Slice;

template <typename Op>
std::shared_ptr<Op> as(const Output & value) {
    return ov::as_type_ptr<Op>(value.get_node_shared_ptr());
}

std::vector<int64_t> dims(const Output & value) {
    auto constant = as<Constant>(value);
    return constant ? constant->cast_vector<int64_t>() : std::vector<int64_t>{};
}

bool is_scalar(const Output & value, float expected) {
    auto constant = as<Constant>(value);
    return constant && ov::shape_size(constant->get_shape()) == 1 && constant->cast_vector<float>()[0] == expected;
}

Output reshape(const Output & value, const std::vector<int64_t> & shape) {
    return std::make_shared<Reshape>(value, Constant::create(ov::element::i64, {shape.size()}, shape), false);
}

Output strip_reshapes(Output value) {
    while (auto node = as<Reshape>(value)) {
        value = node->input_value(0);
    }
    return value;
}

bool weight_matmul(const std::shared_ptr<MatMul> & mm) {
    return mm && !mm->get_transpose_a() && mm->get_transpose_b() &&
           mm->input_value(1).get_partial_shape().is_static() && mm->input_value(1).get_shape().size() == 2;
}

bool is_row_slice(const std::shared_ptr<Slice> & slice, size_t begin, size_t end) {
    if (!slice || slice->get_input_size() != 5) {
        return false;
    }
    const auto rank = slice->input_value(0).get_partial_shape().rank();
    const auto axis = dims(slice->input_value(4));
    return rank.is_static() && (axis == std::vector<int64_t>{-1} || axis == std::vector<int64_t>{rank.get_length() - 1}) &&
           dims(slice->input_value(1)) == std::vector<int64_t>{static_cast<int64_t>(begin)} &&
           dims(slice->input_value(2)) == std::vector<int64_t>{static_cast<int64_t>(end)} &&
           dims(slice->input_value(3)) == std::vector<int64_t>{1};
}

bool collect_row_slices(const Output & value, size_t rows, std::vector<std::shared_ptr<Slice>> & slices) {
    for (const auto & target : value.get_target_inputs()) {
        auto user = target.get_node()->shared_from_this();
        if (auto slice = ov::as_type_ptr<Slice>(user)) {
            slices.push_back(slice);
        } else if (ov::is_type<Reshape>(user) && target.get_index() == 0) {
            const auto & shape = user->get_output_partial_shape(0);
            if (!shape.rank().is_static() || shape.size() < 2 || shape[shape.size() - 1] != static_cast<int64_t>(rows) ||
                !collect_row_slices(user->output(0), rows, slices)) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

// Slice each constant before dequantization so the plugin still sees the original compressed format.
Output slice_weight(const Output & value, size_t rows, size_t begin, size_t end) {
    const auto & shape = value.get_partial_shape();
    if (!shape.is_static() || shape.size() < 2 || shape[0].get_length() != static_cast<int64_t>(rows)) {
        return {};
    }
    auto node = value.get_node_shared_ptr();
    if (auto constant = as<Constant>(value)) {
        auto new_shape = constant->get_shape();
        const size_t row_bits = ov::shape_size(new_shape) / rows * constant->get_element_type().bitwidth();
        if (row_bits % 8 != 0) {
            return {};
        }
        new_shape[0] = end - begin;
        const auto * data = static_cast<const uint8_t *>(constant->get_data_ptr());
        // These bytes have a new offset and size in the serialized model.
        return std::make_shared<Constant>(constant->get_element_type(), new_shape, data + begin * (row_bits / 8));
    }

    ov::OutputVector inputs;
    if (as<ov::op::v0::Convert>(value)) {
        inputs = {slice_weight(node->input_value(0), rows, begin, end)};
    } else if (as<Multiply>(value) || as<ov::op::v1::Subtract>(value)) {
        for (const auto & input : node->input_values()) {
            const auto & input_shape = input.get_partial_shape();
            if (as<Constant>(input) && input_shape.is_static() &&
                (ov::shape_size(input_shape.to_shape()) == 1 ||
                 (input_shape.size() == shape.size() && input_shape[0].get_length() == 1))) {
                inputs.push_back(input);
            } else {
                if (input_shape.rank() != shape.rank()) {
                    return {};
                }
                inputs.push_back(slice_weight(input, rows, begin, end));
            }
        }
    } else if (as<Reshape>(value)) {
        const auto & src_shape = node->get_input_partial_shape(0);
        if (!src_shape.is_static() || src_shape.size() != 3 || shape.size() != 2 ||
            src_shape[0] != shape[0] || src_shape[1].get_length() * src_shape[2].get_length() != shape[1].get_length()) {
            return {};
        }
        inputs = {slice_weight(node->input_value(0), rows, begin, end),
                  Constant::create(ov::element::i64, {2}, {static_cast<int64_t>(end - begin), shape[1].get_length()})};
    } else {
        return {};
    }
    for (const auto & input : inputs) {
        if (!input.get_node()) {
            return {};
        }
    }

    auto result = node->clone_with_new_inputs(inputs);
    ov::copy_runtime_info(node, result);
    return result;
}

bool unscale(Output & value, float scale) {
    auto mul = as<Multiply>(value);
    for (size_t i = 0; mul && i < 2; ++i) {
        if (is_scalar(mul->input_value(1 - i), scale) &&
            mul->input_value(i).get_partial_shape().same_scheme(value.get_partial_shape())) {
            value = mul->input_value(i);
            return true;
        }
    }
    return false;
}

Output project(const Output & value, const Output & weight, float scale, const ov::Shape & scale_shape) {
    auto mm = std::make_shared<MatMul>(value, weight, false, true);
    return std::make_shared<Multiply>(mm, Constant::create(weight.get_element_type(), scale_shape, {scale}));
}

bool has_branch_shape(const Output & value, int64_t streams, int64_t width) {
    const auto & shape = value.get_partial_shape();
    if (shape.rank() != 4 || shape[0] != 1 || shape[3] != width || !shape[2].compatible(streams)) {
        return false;
    }
    if (shape[2] == streams) {
        return true;
    }
    // Decode can leave the initial Tile's stream axis dynamic. Its extent is a multiple of the repeat count,
    // so broadcasting against a known stream count cannot expand it from one stream.
    auto tile = as<ov::op::v0::Tile>(value);
    return tile && dims(tile->input_value(1)) == std::vector<int64_t>{1, 1, streams, 1};
}

Output flatten_residual(const Output & residual, int64_t streams, int64_t width) {
    const std::vector<int64_t> flat{1, 1, -1, streams * width};
    auto src = residual;
    while (auto view = as<Reshape>(src)) {
        src = view->input_value(0);
        const auto & shape = src.get_partial_shape();
        if (shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[3] == streams * width) {
            return src;
        }
    }

    // PLE adds to the branch domain. Flatten both operands so the split after the Add survives reshape elimination.
    auto add = as<ov::op::v1::Add>(residual);
    if (add && has_branch_shape(add->input_value(0), streams, width) &&
               has_branch_shape(add->input_value(1), streams, width)) {
        auto flattened = add->clone_with_new_inputs({reshape(add->input_value(0), flat), reshape(add->input_value(1), flat)});
        auto split = reshape(flattened, {1, -1, streams, width});
        ov::copy_runtime_info(add, {flattened, split.get_node_shared_ptr()});
        ov::replace_node(add, ov::OutputVector{split});
        return flattened;
    }
    return reshape(residual, flat);
}

bool canonicalize(const std::shared_ptr<ov::Node> & root) {
    auto weighted = as<Multiply>(root->input_value(0));
    if (!weighted) {
        return false;
    }
    auto x_view = as<Reshape>(weighted->input_value(0));
    auto sigmoid = as<ov::op::v0::Sigmoid>(weighted->input_value(1));
    if (!x_view || !sigmoid) {
        return false;
    }
    const auto split = dims(x_view->input_value(1));
    if (split.size() != 4 || split[0] != 1 || split[1] != -1 || split[2] != 4 || split[3] < 16 || split[3] % 16 != 0) {
        return false;
    }
    const int64_t streams = split[2];
    const int64_t width = split[3];
    const int64_t flat_width = streams * width;
    const float scale = 1.0f / static_cast<float>(streams);

    auto x_gain = as<Multiply>(strip_reshapes(x_view->input_value(0)));
    auto up = as<MatMul>(strip_reshapes(sigmoid->input_value(0)));
    auto swish = weight_matmul(up) ? as<ov::op::v4::Swish>(up->input_value(0)) : nullptr;
    if (!x_gain || !swish || swish->get_input_size() != 1 || up->input_value(1).get_shape()[0] != static_cast<size_t>(flat_width)) {
        return false;
    }
    const auto gain = x_gain->input_value(1);
    auto norm = as<Multiply>(x_gain->input_value(0));
    if (!norm || !gain.get_partial_shape().is_static() || ov::shape_size(gain.get_shape()) != static_cast<size_t>(flat_width) ||
        gain.get_shape().size() < 2 || gain.get_shape().back() != static_cast<size_t>(width) ||
        gain.get_shape()[gain.get_shape().size() - 2] != static_cast<size_t>(streams)) {
        return false;
    }

    auto residual = norm->input_value(0);
    auto reciprocal = as<ov::op::v1::Divide>(norm->input_value(1));
    auto rms = reciprocal && is_scalar(reciprocal->input_value(0), 1.0f) ? as<ov::op::v0::Sqrt>(reciprocal->input_value(1)) : nullptr;
    auto biased = rms ? as<ov::op::v1::Add>(rms->input_value(0)) : nullptr;
    auto mean = biased ? as<ov::op::v1::ReduceMean>(biased->input_value(0)) : nullptr;
    auto square = mean ? as<Multiply>(mean->input_value(0)) : nullptr;
    if (!has_branch_shape(residual, streams, width) ||
        !square || square->input_value(0) != residual || square->input_value(1) != residual ||
        !mean->get_keep_dims() || dims(mean->input_value(1)) != std::vector<int64_t>{-1} ||
        !as<Constant>(biased->input_value(1)) || ov::shape_size(biased->input_value(1).get_shape()) != 1) {
        return false;
    }

    auto low = swish->input_value(0);
    const auto down_slice = as<Slice>(low);
    if (down_slice) {
        low = strip_reshapes(down_slice->input_value(0));
    }
    const auto scaled_low = low;
    const bool scaled_output = unscale(low, scale);
    const auto down = as<MatMul>(low);
    if (!weight_matmul(down)) {
        return false;
    }
    auto act = down->input_value(0);
    if ((!scaled_output && !unscale(act, scale)) || strip_reshapes(act) != x_gain->output(0)) {
        return false;
    }

    auto down_weight = down->input_value(1);
    const size_t rows = down_weight.get_shape()[0];
    const size_t bottleneck = up->input_value(1).get_shape()[1];
    if (bottleneck == 0 || bottleneck % 16 != 0 || down_weight.get_shape()[1] != static_cast<size_t>(flat_width) ||
        rows != bottleneck + (down_slice ? streams : 0)) {
        return false;
    }

    std::shared_ptr<Slice> inject;
    std::vector<int64_t> inject_shape;
    Output inject_weight;
    if (down_slice) {
        std::vector<std::shared_ptr<Slice>> slices;
        if (!is_row_slice(down_slice, 0, bottleneck) ||
            !collect_row_slices(scaled_low, rows, slices) || slices.size() != 2) {
            return false;
        }
        inject = slices[0] == down_slice ? slices[1] : slices[0];
        if (!is_row_slice(inject, bottleneck, rows)) {
            return false;
        }
        const auto & shape = inject->get_output_partial_shape(0);
        size_t token_axes = 0;
        for (size_t i = 0; i + 1 < shape.size(); ++i) {
            token_axes += shape[i] != 1;
            inject_shape.push_back(shape[i].is_static() ? shape[i].get_length() : -1);
        }
        if (token_axes > 1) {
            return false;
        }
        inject_shape.push_back(streams);

        inject_weight = slice_weight(down_weight, rows, bottleneck, rows);
        down_weight = slice_weight(down_weight, rows, 0, bottleneck);
        if (!inject_weight.get_node() || !down_weight.get_node()) {
            return false;
        }
    }

    const std::vector<int64_t> flat{1, 1, -1, flat_width};
    const std::vector<int64_t> branches{1, 1, -1, streams, width};
    auto residual_split = reshape(flatten_residual(residual, streams, width), branches);
    auto sq = std::make_shared<ov::op::v1::Power>(residual_split,
        Constant::create(residual.get_element_type(), {}, {2.0f}));
    auto branch_mean = mean->clone_with_new_inputs({sq, mean->input_value(1)});
    auto branch_rms = rms->clone_with_new_inputs({biased->clone_with_new_inputs({branch_mean, biased->input_value(1)})});
    auto inv = reciprocal->clone_with_new_inputs({reciprocal->input_value(0), branch_rms});
    auto normalized = std::make_shared<Multiply>(residual_split, inv);
    auto rbar = std::make_shared<Multiply>(reshape(normalized, flat), reshape(gain, {flat_width}));

    // The extra leading singleton keeps MatMulMultiplyFusion from folding the scale into the weight.
    auto down_projection = project(rbar, down_weight, scale, {1, 1, 1, 1, 1});
    auto activated = swish->clone_with_new_inputs({down_projection});
    auto gate = sigmoid->clone_with_new_inputs({up->clone_with_new_inputs({activated, up->input_value(1)})});
    auto mix = std::make_shared<Multiply>(reshape(rbar, branches), reshape(gate, branches));
    auto result = root->clone_with_new_inputs({mix, root->input_value(1)});
    result->set_friendly_name(root->get_friendly_name() + "/gr_read");
    ov::copy_runtime_info(root, result);
    auto squeezed = std::make_shared<ov::op::v0::Squeeze>(result, Constant::create(ov::element::i64, {1}, {1}));
    ov::replace_node(root, ov::OutputVector{squeezed});
    if (inject) {
        auto inject_value = project(rbar, inject_weight, scale, {1, 1, 1, 1});
        if (!inject_value.get_partial_shape().same_scheme(inject->get_output_partial_shape(0))) {
            inject_value = reshape(inject_value, inject_shape);
        }
        inject_value.get_node()->set_friendly_name(inject->get_friendly_name());
        ov::copy_runtime_info(inject, inject_value.get_node_shared_ptr());
        ov::replace_node(inject, ov::OutputVector{inject_value});
    }
    return true;
}

}  // namespace

CanonicalizeGatedResidual::CanonicalizeGatedResidual() {
    auto read = ov::pass::pattern::wrap_type<ov::op::v1::ReduceMean>();
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(read, "CanonicalizeGatedResidual"),
        [](ov::pass::pattern::Matcher & matcher) {
            const auto root = matcher.get_match_root();
            return root->get_rt_info().count(gated_residual_read) && canonicalize(root);
        });
}

}  // namespace ov::frontend::ggml::pass
