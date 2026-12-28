#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <openvino/op/add.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/equal.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/maximum.hpp>
#include <openvino/op/minimum.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/pad.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reduce_sum.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/scaled_dot_product_attention.hpp>
#include <openvino/op/scatter_update.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>
#include <openvino/op/softmax.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/tanh.hpp>
#include <openvino/op/tile.hpp>
#include <openvino/op/topk.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#if __has_include(<openvino/op/sparse_attention.hpp>)
#include "qsa.h"
#include <openvino/core/model.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/if.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/sparse_attention.hpp>
#include <openvino/op/squeeze.hpp>
#define GGML_OPENVINO_HAS_SPARSE_ATTENTION
#endif
#include <optional>
#include <string>
#include <unordered_set>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {
static std::optional<ov::Output<ov::Node>> find_scatter_updates(const ov::Output<ov::Node> & root) {
    std::vector<ov::Output<ov::Node>> pending{root};
    std::unordered_set<const ov::Node *> visited;
    std::optional<ov::Output<ov::Node>> updates;
    while (!pending.empty()) {
        auto output = pending.back();
        pending.pop_back();
        auto node = output.get_node_shared_ptr();
        if (!node || !visited.insert(node.get()).second) {
            continue;
        }
        if (auto scatter = ov::as_type_ptr<ov::op::v3::ScatterUpdate>(node)) {
            OPENVINO_ASSERT(!updates.has_value(), "HFA KV input contains multiple ScatterUpdate ancestors");
            updates = scatter->input_value(2);
            continue;
        }
        for (const auto & input : node->inputs()) {
            pending.push_back(input.get_source_output());
        }
    }
    return updates;
}

static ov::Output<ov::Node> reshape_present_kv(const ov::Output<ov::Node> & updates,
                                                int64_t n_heads_kv,
                                                int64_t head_size) {
    auto shape = updates.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 4,
                    "HFA present KV updates must be rank 4");
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(
        updates,
        ov::op::v0::Constant::create(
            ov::element::i64, {4}, std::vector<int64_t>{1, -1, n_heads_kv, head_size}),
        false);
    return std::make_shared<ov::op::v1::Transpose>(
        reshaped, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
}

static int extract_layer(const std::string & name) {
    const auto begin = name.find("_l");
    OPENVINO_ASSERT(begin != std::string::npos, "HFA KV input has no layer suffix: ", name);
    return std::stoi(name.substr(begin + 2));
}

static ov::Output<ov::Node> reshape_flat_kv(const ov::Output<ov::Node> & kv_flat,
                                            size_t view_offset_bytes,
                                            size_t nb1_bytes,
                                            int64_t n_head,
                                            int64_t head_size,
                                            const ov::Output<ov::Node> & attention_size) {
    int64_t n_state = n_head * head_size;
    int64_t layer_start_elem = (int64_t) (view_offset_bytes / (nb1_bytes / n_state));
    // Dynamic slice: [layer_start_elem, layer_start_elem + n_kv * n_state)
    auto start_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {layer_start_elem});
    auto n_state_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {n_state});
    // end = start + attention_size * n_state  (both static + dynamic)
    auto kv_len_elems = std::make_shared<ov::op::v1::Multiply>(attention_size, n_state_c);
    auto end_c = std::make_shared<ov::op::v1::Add>(start_c, kv_len_elems);
    auto step_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto axis_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {3});
    auto sliced = std::make_shared<ov::op::v8::Slice>(kv_flat, start_c, end_c, step_c, axis_c);

    // KV cache is laid out as {n_kv, n_head, head_size} in memory
    // Reshape to {1, n_kv, n_head, head_size}, then transpose to {1, n_head, n_kv, head_size}
    // as required by SDPA.
    auto one_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto n_head_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {n_head});
    auto head_size_c = ov::op::v0::Constant::create(ov::element::i64, {1}, {head_size});
    // reshape: {n_kv*n_state} -> {1, n_kv, n_head, head_size}
    auto new_shape =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{one_c, attention_size, n_head_c, head_size_c}, 0);
    auto reshaped = std::make_shared<ov::op::v1::Reshape>(sliced, new_shape, false);
    // transpose: {1, n_kv, n_head, head_size} -> {1, n_head, n_kv, head_size}
    auto perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
    auto ret = std::make_shared<ov::op::v1::Transpose>(reshaped, perm);
    return ret;
}

#ifdef GGML_OPENVINO_HAS_SPARSE_ATTENTION
using QsaOutput = ov::Output<ov::Node>;

static QsaOutput make_qsa_attention(const QsaOutput & query,
                                    const QsaOutput & key,
                                    const QsaOutput & value,
                                    QsaRows selection,
                                    const QsaOutput & scale,
                                    int64_t kv_capacity,
                                    const QsaOutput & block4_end = {}) {
    using ov::element::i32;
    const auto scalar = [](int32_t v) { return ov::op::v0::Constant::create(i32, {}, {v}); };
    const bool block4 = block4_end.get_node() != nullptr;
    const int64_t pitch = block4 ? kv_capacity / 4 : kv_capacity;
    if (selection.rows.get_partial_shape()[3].is_dynamic()) {
        // SparseSDPA specializes the row-list pitch. Valid physical rows are unique and fit in the KV allocation.
        const auto zero = ov::op::v0::Constant::create(i32, {4}, {0});
        const auto prefix = ov::op::v0::Constant::create(i32, {3}, {0, 0, 0});
        const auto row_axis = ov::op::v0::Constant::create(i32, {1}, {3});
        const auto capacity = ov::op::v0::Constant::create(i32, {1}, {pitch});
        const auto width = std::make_shared<ov::op::v8::Gather>(
            std::make_shared<ov::op::v3::ShapeOf>(selection.rows, i32), row_axis, scalar(0));
        const auto extra = std::make_shared<ov::op::v1::Maximum>(
            std::make_shared<ov::op::v1::Subtract>(capacity, width), scalar(0));
        const auto pad_end = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix, extra}, 0);
        auto padded = std::make_shared<ov::op::v12::Pad>(
            selection.rows, zero, pad_end, scalar(INT32_MAX), ov::op::PadMode::CONSTANT);
        auto clipped = std::make_shared<ov::op::v8::Slice>(
            padded, ov::op::v0::Constant::create(i32, {1}, {0}), capacity,
            ov::op::v0::Constant::create(i32, {1}, {1}), row_axis);
        selection.rows = std::make_shared<ov::op::v1::Reshape>(
            clipped, ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {0, 1, -1, pitch}), true);
    }
    if (block4) {
        using ov::element::i64;
        const auto zero = ov::op::v0::Constant::create(i64, {1}, {0});
        const auto one = ov::op::v0::Constant::create(i64, {1}, {1});
        const auto axis = ov::op::v0::Constant::create(i64, {1}, {2});
        auto k_prefix = std::make_shared<ov::op::v8::Slice>(key, zero, block4_end, one, axis);
        auto v_prefix = std::make_shared<ov::op::v8::Slice>(value, zero, block4_end, one, axis);
        auto key_length = std::make_shared<ov::op::v0::Convert>(block4_end, i32);
        return std::make_shared<ov::op::v17::SparseAttention>(query, k_prefix, v_prefix, selection.rows, selection.count,
                                                            key_length, scale, 4, 1, true);
    }
    const auto axis = ov::op::v0::Constant::create(i32, {1}, {2});
    const auto query_length = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(query, i32), axis, scalar(0));
    const auto extra_rows = std::make_shared<ov::op::v1::Subtract>(
        query_length, ov::op::v0::Constant::create(i32, {1}, {1}));
    const auto pads_end = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{
        ov::op::v0::Constant::create(i32, {2}, {0, 0}), extra_rows,
        ov::op::v0::Constant::create(i32, {1}, {0})}, 0);
    const auto pads_begin = ov::op::v0::Constant::create(i32, {4}, {0});
    const auto padded_key = std::make_shared<ov::op::v12::Pad>(key, pads_begin, pads_end, ov::op::PadMode::CONSTANT);
    const auto padded_value = std::make_shared<ov::op::v12::Pad>(value, pads_begin, pads_end, ov::op::PadMode::CONSTANT);
    const auto key_length = std::make_shared<ov::op::v8::Gather>(
        std::make_shared<ov::op::v3::ShapeOf>(padded_key, i32), axis, scalar(0));

    // Padding puts every selected physical cell inside the causal bound.
    return std::make_shared<ov::op::v17::SparseAttention>(query, padded_key, padded_value, selection.rows, selection.count,
                                                        key_length, scale, 1, 1, true);
}

static QsaOutput translate_split_qsa(const QsaOutput & query,
                                    const QsaOutput & key,
                                    const QsaOutput & value,
                                    const QsaSelection & selection,
                                    const QsaOutput & scale,
                                    int64_t kv_capacity,
                                    const QsaOutput & end) {
    const ov::OutputVector inputs{query, key, value, selection.blocks, selection.tail, selection.width, end};
    const auto make_body = [&](bool use_block4) {
        ov::ParameterVector params;
        for (const auto & input : inputs) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(input.get_element_type(), input.get_partial_shape()));
        }
        QsaRows plan = make_qsa_row_plan(params[3], params[4], params[5], use_block4 ? 4 : 1);
        auto batch = get_dimensions(params[0], {0});
        auto one = ov::op::v0::Constant::create(ov::element::i64, {2}, {1, -1});
        auto plan_shape = std::make_shared<ov::op::v3::ShapeOf>(plan.rows, ov::element::i64);
        auto rows_target = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{batch, one, get_dimensions(plan_shape, {1})}, 0);
        auto count_target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch, one}, 0);
        plan.rows = std::make_shared<ov::op::v1::Reshape>(plan.rows, rows_target, false);
        plan.count = std::make_shared<ov::op::v1::Reshape>(plan.count, count_target, false);
        auto result = make_qsa_attention(params[0], params[1], params[2], plan, scale, kv_capacity,
                                         use_block4 ? QsaOutput{params[6]} : QsaOutput{});
        return std::make_shared<ov::Model>(ov::OutputVector{result}, params);
    };

    auto block4 = make_body(true);
    auto block1 = make_body(false);
    auto has_block4 = std::make_shared<ov::op::v1::Greater>(
        std::make_shared<ov::op::v0::Squeeze>(end), ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    auto dispatch = std::make_shared<ov::op::v8::If>(has_block4);
    dispatch->set_then_body(block4);
    dispatch->set_else_body(block1);
    for (size_t i = 0; i < inputs.size(); ++i) {
        dispatch->set_input(inputs[i], block4->get_parameters()[i], block1->get_parameters()[i]);
    }
    return dispatch->set_output(block4->get_results()[0], block1->get_results()[0]);
}

static QsaOutput translate_qsa_attention(const QsaOutput & query,
                                         const QsaOutput & key,
                                         const QsaOutput & value,
                                         const QsaOutput & mask,
                                         const QsaOutput & scale,
                                         int64_t kv_capacity,
                                         const NodeContext & context) {
    using ov::element::i32;
    const auto scalar = [](int32_t v) { return ov::op::v0::Constant::create(i32, {}, {v}); };
    auto qsa = get_qsa_selection(mask);
    if (context.has_input("qsa_block4_end") && kv_capacity >= 4 && qsa.blocks.get_node() &&
        qsa.blocks.get_partial_shape()[2] == 4) {
        return translate_split_qsa(query, key, value, qsa, scale, kv_capacity, context.get_input("qsa_block4_end"));
    }
    QsaRows selection = context.has_input("qsa_split_kv") ? QsaRows{} : qsa.physical;
    if (!selection.rows.get_node()) {
        // Keep the physical KV cells from the GGML mask. A logical pool can span disjoint cells.
        const auto width = std::make_shared<ov::op::v8::Gather>(
            std::make_shared<ov::op::v3::ShapeOf>(mask, i32), scalar(3), scalar(0));
        const auto rows = std::make_shared<ov::op::v4::Range>(scalar(0), width, scalar(1), i32);
        const auto visible = std::make_shared<ov::op::v1::Equal>(
            mask, ov::op::v0::Constant::create(mask.get_element_type(), {}, {0}));
        const auto candidates = std::make_shared<ov::op::v1::Select>(visible, rows, scalar(INT32_MAX));
        const auto selected = std::make_shared<ov::op::v11::TopK>(
            candidates, width, -1, ov::op::TopKMode::MIN, ov::op::TopKSortType::SORT_VALUES, i32);
        selection = {selected->output(0), std::make_shared<ov::op::v1::ReduceSum>(
            std::make_shared<ov::op::v0::Convert>(visible, i32), scalar(-1), false)};
    }
    return make_qsa_attention(query, key, value, selection, scale, kv_capacity);
}
#endif

OutputVector translate_flash_attn_ext(const NodeContext & context) {
    num_inputs_check(context, 3, 5);
    // Inputs are q, k, v, then the optional mask and sinks; supports_op rejects sinks without a mask
    const bool has_mask = context.get_input_size() >= 4;
    const bool has_sink = context.get_input_size() == 5;

    auto q_f32 = context.get_input(0);
    auto k = context.get_input(1);
    auto v = context.get_input(2);
    const auto k_cache = k;
    const auto v_cache = v;
    const int op_case = context.get_op_case();

    if (op_case == 1 || op_case == 2) {
        int64_t n_state_head = (int64_t) context.get_view_input_ggml_shape(1, 0)[3];
        int64_t n_head = (int64_t) context.get_view_input_ggml_shape(1, 0)[1];
        size_t nb1 = context.get_view_input_stride(1, 0)[2];
        size_t offset = context.get_view_input_offset(1, 0);
        ov::Output<ov::Node> attention_size;
        if (op_case == 1) {
            attention_size = context.get_input("attention_size");
        } else {
            attention_size = context.get_input("attention_size_static");
        }
        k = reshape_flat_kv(k, offset, nb1, n_head, n_state_head, attention_size);
        v = reshape_flat_kv(v, offset, nb1, n_head, n_state_head, attention_size);
    }

    // op_case 4 needs nothing here: K and V are inputs in attention layout already, [1, n_head, n_kv, head_size].
    if (op_case == 3) {
        // whisper: K and V are the rows of one layer, [1, n_kv, n_head, head_size] (see GgmlOvDecoder::find_flat_kv_rows)
        auto perm = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
        k = std::make_shared<ov::op::v1::Transpose>(k, perm);
        v = std::make_shared<ov::op::v1::Transpose>(v, perm);
    }

    float * params = reinterpret_cast<float *>(context.get_output_op_params());
    float scale = params[0];
    const float logit_softcap = params[2];

    auto q = std::make_shared<ov::op::v0::Convert>(q_f32, ov::element::f16);
    // a BF16 KV cache is converted to f16 like Q, as an f32 cache is by llama: values above 65504 become inf
    if (k.get_element_type() == ov::element::bf16) {
        k = std::make_shared<ov::op::v0::Convert>(k, ov::element::f16);
    }
    if (v.get_element_type() == ov::element::bf16) {
        v = std::make_shared<ov::op::v0::Convert>(v, ov::element::f16);
    }
    auto scale_node = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, std::vector<float>{scale});

    ov::Output<ov::Node> res;

    ov::Output<ov::Node> mask;
    if (has_mask) {
        mask = get_kq_mask_input(context, 3);
        if (mask.get_element_type() != ov::element::f16) {
            mask = std::make_shared<ov::op::v0::Convert>(mask, ov::element::f16);
        }
    }

    ov::Output<ov::Node> sink;
    if (has_sink) {
        sink = context.get_input(4);
        if (sink.get_element_type() != q->get_element_type()) {
            sink = std::make_shared<ov::op::v0::Convert>(sink, q->get_element_type());
        }
        sink = std::make_shared<ov::op::v1::Reshape>(
            sink,
            ov::op::v0::Constant::create(ov::element::i64, {4},
                                         std::vector<int64_t>{1, context.get_input_shape(0)[1].get_length(), 1, 1}),
            false);
    }

    auto q_shape = context.get_input_shape(0).to_shape();
    auto k_shape = context.get_input_shape(1).to_shape();
    auto v_shape = context.get_input_shape(2).to_shape();
    const int64_t num_heads = q_shape[1];
    const int64_t num_heads_kv = k_shape[1];
    const int64_t head_size = q_shape[3];
    const int64_t factor = num_heads / num_heads_kv;

#ifdef GGML_OPENVINO_HAS_SPARSE_ATTENTION
    if (ggml_openvino_is_gpu() && !context.is_static() && !context.is_stateful() && has_mask && !has_sink &&
        context.has_input("qsa_kv_capacity") && logit_softcap == 0.0f && context.get_input_names()[3].rfind("kq_mask_qsa-", 0) == 0 &&
        head_size % 16 == 0 && v_shape[3] % 16 == 0 &&
        k.get_element_type() == ov::element::f16 && v.get_element_type() == ov::element::f16) {
        auto query = std::make_shared<ov::op::v1::Reshape>(q,
            ov::op::v0::Constant::create<int64_t>(ov::element::i64, {4}, {0, num_heads, -1, head_size}), true);
        const auto kv_capacity = ov::as_type_ptr<ov::op::v0::Constant>(
            context.get_input("qsa_kv_capacity").get_node_shared_ptr())->cast_vector<int64_t>()[0];
        auto sparse = translate_qsa_attention(query, k, v, mask, scale_node, kv_capacity, context);
        auto transposed = std::make_shared<ov::op::v1::Transpose>(
            sparse, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        res = std::make_shared<ov::op::v0::Convert>(transposed, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }
#endif

    // Manual GQA attention: enabled by default on GPU in stateless mode.
    // Set GGML_OPENVINO_MANUAL_GQA_ATTN to a positive value (e.g. 1) to force-enable,
    // or to 0 to force-disable. Unset falls back to the device-based default.
    static const bool manual_gqa_enabled = ggml_openvino_manual_gqa_enabled();
    // The manual path reshapes Q, K, V and the output with one head size; models whose K/V head sizes differ
    // from Q's (e.g. MLA) take the SDPA path.
    const bool same_head_size = k_shape[3] == q_shape[3] && v_shape[3] == q_shape[3];
    // SDPA has no logit soft-capping (gemma-2), so soft-capped attention always takes the manual path, also in
    // stateful execution. Only SDPA applies sinks, so attention with sinks never takes the manual path
    // (supports_op rejects sinks with soft-capping)
    const bool use_manual_gqa_attention =
        !has_sink &&
        (logit_softcap != 0.0f || (manual_gqa_enabled && factor > 1 && num_heads_kv > 1 && !context.is_stateful())) &&
        same_head_size;
    FRONT_END_OP_CONVERSION_CHECK(logit_softcap == 0.0f || use_manual_gqa_attention,
                                  "FLASH_ATTN_EXT with logit soft-capping is not supported with different K/V head "
                                  "sizes");

    if (use_manual_gqa_attention) {
        // Q, K, V arrive as [B, n_heads(_kv), S, head_size], where B is the active
        // batch (n_seq_active) and may be > 1 (llama-perplexity, llama-server -np > 1)
        // or dynamic. K and V are Transposes of the KV cache; they must feed the MatMuls
        // directly (4-D, no Reshape in between) so that the GPU plugin folds the transpose
        // into the Gemm instead of copying the whole transposed cache on every token.
        // The query heads that share a KV head are stacked along the row axis:
        //   Q:      [B, num_heads, S_q, head_size] -> [B, num_heads_kv, factor * S_q, head_size]
        //           (a pure reshape: the query heads of one KV head are adjacent)
        //   scores: [B, num_heads_kv, factor * S_q, S_k]
        // The leading 0 + special_zero=true copies B at runtime, so this is correct for
        // B == 1, B > 1, and dynamic B alike.
        auto q_r = std::make_shared<ov::op::v1::Reshape>(
            q,
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, num_heads_kv, -1, head_size}),
            true);

        // QK^T -> [B, num_heads_kv, factor * S_q, S_k]
        auto qk = std::make_shared<ov::op::v0::MatMul>(q_r, k, /*tA=*/false, /*tB=*/true);
        ov::Output<ov::Node> probs;
        if (logit_softcap != 0.0f) {
            // as ggml: softcap * tanh(qk * scale / softcap)
            probs = std::make_shared<ov::op::v1::Multiply>(
                qk,
                ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{scale / logit_softcap}));
            probs = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v0::Tanh>(probs),
                ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{logit_softcap}));
        } else {
            probs = std::make_shared<ov::op::v1::Multiply>(qk, scale_node);
        }

        if (has_mask) {
            // Mask arrives as [B, 1, S_q, S_k]. Row j * S_q + s of the scores belongs to query position s, so
            // repeat the mask factor times along the rows, [B, 1, factor * S_q, S_k], and add it to the 4-D
            // scores. Keeping the scores 4-D from the MatMul to the Softmax lets the GPU plugin fuse the scale
            // and the mask into the Gemm: a reshape of the scores in between costs a full pass over them per
            // layer, which is large in prefill. The tiled mask is the same in every layer.
            // The GPU plugin fuses this attention into its SDPA kernel, which works on blocks of keys: a block
            // fully masked with -inf for a row gives NaN (see the SDPA path below), so use a large finite value.
            auto mask_finite = std::make_shared<ov::op::v1::Maximum>(
                mask, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{-30000.0f}));
            auto mask_tiled = std::make_shared<ov::op::v0::Tile>(
                mask_finite,
                ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, factor, 1}));
            probs = std::make_shared<ov::op::v1::Add>(probs, mask_tiled);
        }
        probs = std::make_shared<ov::op::v8::Softmax>(probs, /*axis=*/-1);

        // softmax @ V -> [B, num_heads_kv, factor * S_q, head_size]
        auto attn = std::make_shared<ov::op::v0::MatMul>(probs, v);

        // Reshape back to [B, num_heads, S_q, head_size] (combine num_heads_kv * factor).
        auto out_4d_shape =
            ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, num_heads, -1, head_size});
        auto out_4d = std::make_shared<ov::op::v1::Reshape>(attn, out_4d_shape, true);

        // The standard SDPA path's downstream is Transpose(0,2,1,3) -> Convert(f32).
        // Replicate it here so callers see the same output layout/dtype.
        res = std::make_shared<ov::op::v1::Transpose>(
            out_4d, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    // Default path: explicit Broadcast -> SDPA. Kept as the fallback because
    // (a) it goes through the GPU plugin's micro-SDPA fast path (FlashAttention
    // tiles via DPAS), and (b) the manual path above is still being validated.
    auto tile_kv = [&](int64_t n_heads, int64_t n_heads_kv, int64_t hs, ov::Output<Node> kv, bool transposed = false) {
        int64_t f = n_heads / n_heads_kv;
        if (f > 1 && n_heads_kv > 1) {
            ov::Output<ov::Node> kv_broadcast_shape;
            ov::Output<ov::Node> kv_unsqueezed;
            ov::Output<ov::Node> new_kv_shape;
            auto unsqueeze_axes = ov::op::v0::Constant::create(ov::element::i64, Shape{}, {2});
            kv_unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(kv, unsqueeze_axes);

            kv_broadcast_shape = ov::op::v0::Constant::create(ov::element::i64, {5},
                                                              {(int64_t) 1, (int64_t) 1, f, (int64_t) 1, (int64_t) 1});
            new_kv_shape = ov::op::v0::Constant::create(
                ov::element::i64, {4},
                transposed ? std::vector<int64_t>{0, n_heads, hs, -1} : std::vector<int64_t>{0, n_heads, -1, hs});

            kv = std::make_shared<ov::op::v3::Broadcast>(kv_unsqueezed, kv_broadcast_shape,
                                                         ov::op::BroadcastType::BIDIRECTIONAL);
            kv = std::make_shared<ov::op::v1::Reshape>(kv, new_kv_shape, true);
        }
        return kv;
    };

    // Transposed V cache [1, heads, head_size, rows] (GenAI's NPUW_LLM_OPTIMIZE_V_TENSORS layout).
    const bool v_transposed = ggml_openvino_npu_kv_head_major_enabled() && context.is_static() &&
                              context.get_input_names()[2].find("cache_v_l") != std::string::npos;

    // Only a static LLM prefill has HFA history inputs. An encoder can have an attention mask but no history.
    const bool use_hfa_gate = ggml_openvino_npu_hfa_prefill_enabled() && context.has_input("ggml_hfa_mask") &&
                              has_mask && !has_sink && !is_pruned_mask_name(context.get_input_names()[3]);
    if (use_hfa_gate) {
        const int layer = extract_layer(context.get_input_names()[1]);
        auto past_k = context.get_input("ggml_hfa_past_cache_k_l" + std::to_string(layer));
        auto past_v = context.get_input("ggml_hfa_past_cache_v_l" + std::to_string(layer));
        auto hfa_mask = context.get_input("ggml_hfa_mask");
        auto present_k_updates = find_scatter_updates(k_cache);
        auto present_v_updates = find_scatter_updates(v_cache);
        if (!present_v_updates && v_transposed) {
            // Transposed V prefill outputs the chunk rows themselves (see set_rows); the window Slice wraps them.
            ov::Output<ov::Node> rows = v_cache;
            while (auto slice = ov::as_type_ptr<ov::op::v8::Slice>(rows.get_node_shared_ptr())) {
                rows = slice->input_value(0);
            }
            present_v_updates = rows;
        }
        OPENVINO_ASSERT(present_k_updates.has_value() && present_v_updates.has_value(),
                        "HFA prefill requires ScatterUpdate-backed K/V cache inputs");
        if (ggml_openvino_npu_kv_head_major_enabled()) {
            // Head-major cache: past and the new rows are already [1, heads, rows, head_size]
            // (V: [1, heads, head_size, rows] when transposed).
            k = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_k, *present_k_updates}, 2);
            v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_v, *present_v_updates},
                                                     v_transposed ? 3 : 2);
        } else {
            auto present_k = reshape_present_kv(*present_k_updates, num_heads_kv, head_size);
            auto present_v = reshape_present_kv(*present_v_updates, num_heads_kv, head_size);
            // Past K/V come in ggml cache layout [1, past, heads, head_size]; NPUW HFA reads tiles from it directly.
            auto to_bhsd = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
            k = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{std::make_shared<ov::op::v1::Transpose>(past_k, to_bhsd), present_k}, 2);
            v = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{std::make_shared<ov::op::v1::Transpose>(past_v, to_bhsd), present_v}, 2);
        }
        k = tile_kv(num_heads, num_heads_kv, head_size, k);
        v = tile_kv(num_heads, num_heads_kv, head_size, v, v_transposed);

        auto q_scaled = std::make_shared<ov::op::v1::Multiply>(q, scale_node);
        auto scores = std::make_shared<ov::op::v0::MatMul>(q_scaled, k, false, true);
        auto masked_scores = std::make_shared<ov::op::v1::Add>(scores, hfa_mask);
        auto probs = std::make_shared<ov::op::v8::Softmax>(masked_scores, -1);
        auto attended = std::make_shared<ov::op::v0::MatMul>(probs, v, false, v_transposed);
        auto transposed = std::make_shared<ov::op::v1::Transpose>(
            attended, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        auto output_shape = ov::op::v0::Constant::create(
            ov::element::i64, {3}, std::vector<int64_t>{0, -1, num_heads * head_size});
        res = std::make_shared<ov::op::v1::Reshape>(transposed, output_shape, true);
        auto restored_shape = ov::op::v0::Constant::create(
            ov::element::i64, {4}, std::vector<int64_t>{0, -1, num_heads, head_size});
        res = std::make_shared<ov::op::v1::Reshape>(res, restored_shape, true);
        res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    k = tile_kv(num_heads, num_heads_kv, head_size, k);
    v = tile_kv(num_heads, num_heads_kv, head_size, v, v_transposed);

    // The NPU 4000 compiler (Lunar Lake) computes ScaledDotProductAttention wrongly when K has one KV head and is
    // square, that is when the attended rows equal the head size (gemma-4 E2B: 512 rows with its 512-wide
    // full-attention heads, 256 rows with its 256-wide sliding-window heads). The same attention as separate MatMuls
    // is correct there. Remove when the NPU compiler computes the op correctly for this shape.
    const auto k_dims = k.get_partial_shape();
    const bool npu_square_k = ggml_openvino_npu_is_4000() && !has_sink && num_heads_kv == 1 &&
                              k_dims.rank().is_static() && k_dims.size() == 4 && k_dims[2].is_static() &&
                              k_dims[3].is_static() && k_dims[2].get_length() == k_dims[3].get_length();

    if (v_transposed || npu_square_k) {
        // The attention as separate ops. SDPA has no transposed-V form: as GenAI does, that case uses
        // MatMul(probs, V^T, transpose_b).
        auto q_scaled = std::make_shared<ov::op::v1::Multiply>(q, scale_node);
        ov::Output<ov::Node> scores = std::make_shared<ov::op::v0::MatMul>(q_scaled, k, false, true);
        if (has_mask) {
            scores = std::make_shared<ov::op::v1::Add>(scores, mask);
        }
        auto probs = std::make_shared<ov::op::v8::Softmax>(scores, -1);
        auto attended = std::make_shared<ov::op::v0::MatMul>(probs, v, false, v_transposed);
        res = std::make_shared<ov::op::v1::Transpose>(
            attended, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
        res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
        return rename_outputs_with_suffix({res}, context.get_name());
    }

    // With n_seq_active read from the mask shape, the GPU plugin knows Q's head size and uses its fused SDPA kernel.
    // That kernel works on blocks of keys: a block fully masked with -inf for a row gives exp(-inf - -inf) = NaN,
    // which spreads to the row's result, so mask with a large finite value instead
    if (has_mask && ggml_openvino_is_gpu() && !context.is_stateful() && ggml_openvino_shape_from_mask_enabled()) {
        mask = std::make_shared<ov::op::v1::Maximum>(
            mask, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{-30000.0f}));
    }

    constexpr auto causal = false;
    if (has_mask && has_sink) {
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, scale_node, sink, causal);
        res = std::make_shared<ov::op::v1::Transpose>(
            sdpa, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
    } else if (has_mask) {
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, scale_node, causal);
        res = std::make_shared<ov::op::v1::Transpose>(
            sdpa, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
    } else {
        // SDPA's fourth input is a mask; use a neutral mask to pass the requested scale as input five.
        auto neutral_mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.0f});
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, neutral_mask, scale_node, causal);
        res = std::make_shared<ov::op::v1::Transpose>(
            sdpa, ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
    }
    res = std::make_shared<ov::op::v0::Convert>(res, ov::element::f32);
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
