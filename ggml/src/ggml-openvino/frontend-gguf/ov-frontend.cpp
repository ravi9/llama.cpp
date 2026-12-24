// frontend.h implemented with the OpenVINO GGUF frontend (openvino::frontend::gguf).

#include "../frontend.h"
#include "../ggml-quants.h"
#include "../openvino/pass/align_eltwise_ranks.h"
#include "../openvino/pass/keep_cache_results.h"
#include "../openvino/paged_gdn_fusion.h"
#include "../openvino/pass/kv_state_seq_axis.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "gguf-decoder.h"
#include "gguf-settings.h"

#include <cstring>
#include <limits>
#include <memory>
#include <openvino/core/except.hpp>
#include <openvino/frontend/extension/conversion.hpp>
#include <openvino/frontend/extension/decoder_transformation.hpp>
#include <openvino/frontend/gguf/frontend.hpp>
#include <openvino/frontend/gguf/make_stateful.hpp>
#include <openvino/frontend/gguf/push_scale_before_matmul.hpp>
#include <openvino/op/ops.hpp>
#include <openvino/pass/manager.hpp>
#include <set>
#include <vector>

std::shared_ptr<GgmlOvDecoder> ov_frontend_make_decoder(
    ggml_cgraph * cgraph,
    const ModelParams & model_params,
    const ComputeParams & compute_params,
    const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights,
    bool is_static,
    bool is_stateful,
    bool model_is_splitted,
    bool is_prefill,
    int prefill_chunk_size) {
    auto decoder = std::make_shared<GgmlOvGgufDecoder>(cgraph, model_params, compute_params, model_weights, is_static,
                                                       is_stateful, model_is_splitted, is_prefill, prefill_chunk_size);
    decoder->initialize();
    return decoder;
}

// A weight Constant holding just what `view` selects of the weight it views, or nullptr if the view does not keep
// whole rows of the weight. The bytes are copied: the Constant owns its data.
static std::shared_ptr<ov::Node> make_view_weight_node(const ggml_tensor * view) {
    const ggml_tensor * base = view->view_src;
    const size_t row_size = ggml_row_size(view->type, view->ne[0]);
    if (view->type != base->type || view->nb[0] != ggml_type_size(view->type) || base->data == nullptr) {
        return nullptr;
    }
    std::vector<uint8_t> base_data(ggml_nbytes(base));
    ggml_backend_tensor_get(base, base_data.data(), 0, base_data.size());
    std::vector<uint8_t> rows(row_size * ggml_nrows(view));
    size_t dst = 0;
    for (int64_t i3 = 0; i3 < view->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < view->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < view->ne[1]; ++i1) {
                const size_t src = view->view_offs + i3 * view->nb[3] + i2 * view->nb[2] + i1 * view->nb[1];
                if (src + row_size > base_data.size()) {
                    return nullptr;
                }
                std::memcpy(rows.data() + dst, base_data.data() + src, row_size);
                dst += row_size;
            }
        }
    }

    // the contiguous tensor the rows now form
    ggml_tensor contiguous = *view;
    contiguous.view_src = nullptr;
    contiguous.view_offs = 0;
    contiguous.extra = nullptr;
    contiguous.data = rows.data();
    contiguous.nb[0] = ggml_type_size(view->type);
    contiguous.nb[1] = row_size;
    for (int i = 2; i < GGML_MAX_DIMS; ++i) {
        contiguous.nb[i] = contiguous.nb[i - 1] * contiguous.ne[i - 1];
    }

    std::shared_ptr<ov::Node> node;
    if (ggml_is_quantized(view->type)) {
        // without an output buffer the decompression subgraph owns its tensors; use_bias as for naive weights
        node = process_weight_tensor(&contiguous, rows.data(), nullptr, /*use_bias=*/true).weight_node;
    } else {
        // as GgmlOvDecoder::create_weight_node: 3-D (expert) weights keep their full shape
        const ov::Shape shape = view->ne[2] > 1 || view->ne[3] > 1 ?
                                    GgmlOvDecoder::get_shape(view) :
                                    ov::Shape{static_cast<size_t>(view->ne[1]), static_cast<size_t>(view->ne[0])};
        node = std::make_shared<ov::op::v0::Constant>(GgmlOvDecoder::get_ov_type(view), shape, rows.data());
    }
    return node;
}

std::shared_ptr<GgmlOvDecoder> ov_frontend_make_decoder(
    ggml_cgraph * cgraph,
    const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights) {
    // A naive graph (e.g. one op of test-backend-ops) can read a view, computed by an earlier graph, of a tensor that
    // is a weight here. The view is an input of its own (GgmlOvGgufDecoder::is_external_view), and nothing serves its
    // name: the shared input analysis leaves views of weights to the weight, and the frontend reads inputs by name.
    // Give such a view a weight of its own, from the rows it selects.
    auto weights = model_weights;
    for (int n = 0; n < cgraph->n_nodes; ++n) {
        const ggml_tensor * node = cgraph->nodes[n];
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * src = node->src[i];
            if (src == nullptr || src->view_src == nullptr ||
                !GgmlOvGgufDecoder::is_external_view(cgraph, src, /*naive=*/true)) {
                continue;
            }
            // the weight rule of GgmlOvDecoder::create_weight_nodes
            const ggml_tensor * base = src->view_src;
            const bool is_weight =
                (base->buffer != nullptr && base->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) ||
                ggml_is_quantized(base->type) || (node->op == GGML_OP_MUL_MAT_ID && i == 0);
            const auto name = GgmlOvGgufDecoder::external_view_name(src);
            if (!is_weight || weights.count(name) != 0) {
                continue;
            }
            if (auto weight = make_view_weight_node(src)) {
                weight->set_friendly_name(name);
                weights[name] = weight;
            }
        }
    }
    auto decoder = std::make_shared<GgmlOvGgufDecoder>(cgraph, weights);
    decoder->initialize();
    return decoder;
}

// The stateful KV state is Concat-appended and holds one row per cached token, while ggml binds masks sized to its
// own (padded) cache. Re-slice the full mask to the state length, and rebuild
// the sliding-window mask from positions, since ggml caps self_kq_mask_swa at the SWA cache size
// while the state keeps growing. The window is the runtime input "swa_window": it is recovered from
// each call's ggml mask, and the value seen when the model is compiled (e.g. 1 for a one-token
// checkpoint chunk) does not hold for later calls. Runs after GGUFMakeStateful.
static bool rewrite_stateful_masks(const std::shared_ptr<ov::Model> & model) {
    std::shared_ptr<ov::op::v0::Parameter> inp_pos;
    std::vector<std::shared_ptr<ov::op::v0::Parameter>> masks;
    std::shared_ptr<ov::op::v0::Parameter> mask_swa;
    for (const auto & param : model->get_parameters()) {
        const auto & name = param->get_friendly_name();
        if (name == "inp_pos") {
            inp_pos = param;
        } else if (name == "self_kq_mask" || name == "KQ_mask") {
            masks.push_back(param);
        } else if (name == "self_kq_mask_swa") {
            mask_swa = param;
        }
    }
    if (!inp_pos) {
        return false;
    }
    using namespace ov::op;
    auto i64 = [](int64_t v) {
        return v0::Constant::create(ov::element::i64, {1}, {v});
    };
    auto i64_scalar = [](int64_t v) {
        return v0::Constant::create(ov::element::i64, {}, {v});
    };

    // inp_pos is [1, 1, 1, n_planes * n_tokens]; the first n_tokens entries are the token positions.
    auto pos_flat =
        std::make_shared<v0::Convert>(std::make_shared<v1::Reshape>(inp_pos, i64(-1), false), ov::element::i64);
    auto last_pos_plus_one = [&](const ov::Output<ov::Node> & mask) -> ov::Output<ov::Node> {
        auto n_tokens =
            std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(mask, ov::element::i64), i64(2), i64_scalar(0));
        auto query_pos = std::make_shared<v8::Slice>(pos_flat, i64(0), n_tokens, i64(1), i64(0));
        auto last = std::make_shared<v8::Gather>(query_pos, i64(-1), i64_scalar(0));
        return std::make_shared<v1::Add>(last, i64(1));
    };
    // Snapshot the consumers before building the replacement, which reads the Parameter itself.
    auto replace_uses = [](const std::set<ov::Input<ov::Node>> & uses, const ov::Output<ov::Node> & replacement) {
        for (auto input : uses) {
            input.replace_source_output(replacement);
        }
    };
    // The state holds one row per cached token. With M-RoPE the positions can repeat or jump (image tokens), so take
    // the length from a KV state (Assign(Concat(past, new_rows))) and use the positions only if there is none.
    ov::Output<ov::Node> state_len;
    for (const auto & sink : model->get_sinks()) {
        auto concat = ov::as_type_ptr<v0::Concat>(sink->get_input_node_shared_ptr(0));
        if (ov::as_type_ptr<v6::Assign>(sink) && concat) {
            const auto rank = concat->get_output_partial_shape(0).rank();
            if (rank.is_static()) {
                const int64_t axis = concat->get_axis() < 0 ? concat->get_axis() + rank.get_length() : concat->get_axis();
                state_len = std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(concat, ov::element::i64),
                                                         i64(axis), i64_scalar(0));
                break;
            }
        }
    }
    auto slice_to_state = [&](const std::shared_ptr<v0::Parameter> & mask) {
        const auto uses = mask->output(0).get_target_inputs();
        auto stop = state_len.get_node() ? state_len : last_pos_plus_one(mask);
        auto sliced = std::make_shared<v8::Slice>(mask, i64(0), stop, i64(1), i64(3));
        replace_uses(uses, sliced);
    };
    for (const auto & mask : masks) {
        slice_to_state(mask);
    }
    if (mask_swa) {
        // keep[q, k] = 0 <= pos[q] - k < swa_window, over cached positions k = 0..last_pos.
        auto swa_window = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1});
        swa_window->set_friendly_name("swa_window");
        swa_window->output(0).get_tensor().set_names({"swa_window"});
        model->add_parameters({swa_window});
        const auto uses = mask_swa->output(0).get_target_inputs();
        auto n_tokens = std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(mask_swa, ov::element::i64), i64(2),
                                                     i64_scalar(0));
        auto query_pos = std::make_shared<v8::Slice>(pos_flat, i64(0), n_tokens, i64(1), i64(0));
        auto total_len = std::make_shared<v0::Squeeze>(last_pos_plus_one(mask_swa));
        auto cached_pos = std::make_shared<v4::Range>(i64_scalar(0), total_len, i64_scalar(1), ov::element::i64);
        auto query_col =
            std::make_shared<v1::Reshape>(query_pos, v0::Constant::create(ov::element::i64, {2}, {-1, 1}), false);
        auto cached_row =
            std::make_shared<v1::Reshape>(cached_pos, v0::Constant::create(ov::element::i64, {2}, {1, -1}), false);
        auto diff = std::make_shared<v1::Subtract>(query_col, cached_row);
        auto keep = std::make_shared<v1::LogicalAnd>(std::make_shared<v1::GreaterEqual>(diff, i64_scalar(0)),
                                                     std::make_shared<v1::Less>(diff, swa_window));
        std::shared_ptr<ov::Node> mask = std::make_shared<v1::Select>(
            keep, v0::Constant::create(ov::element::f32, {}, {0.0f}),
            v0::Constant::create(ov::element::f32, {}, {-std::numeric_limits<float>::infinity()}));
        mask = std::make_shared<v0::Unsqueeze>(mask, v0::Constant::create(ov::element::i64, {2}, {0, 1}));
        mask = std::make_shared<v0::Convert>(mask, mask_swa->get_element_type());
        replace_uses(uses, mask);
    }
    model->validate_nodes_and_infer_types();
    return true;
}

// The GGUF frontend converts to a stateless model; a stateful execution is opted into by the caller, which registers
// the KV-cache rewrite (and the mask rewrite that goes with it) as extensions. A naive graph converts the same way.
std::shared_ptr<ov::Model> ov_frontend_convert(const std::shared_ptr<GgmlOvDecoder> & decoder, bool naive) {
    GGML_UNUSED(naive);
    auto gguf_decoder = std::dynamic_pointer_cast<GgmlOvGgufDecoder>(decoder);
    OPENVINO_ASSERT(gguf_decoder, "ggml-openvino: the decoder was not created by ov_frontend_make_decoder()");
    ov::frontend::gguf::FrontEnd frontend;
    // Work around a GPU-plugin defect with rank-mismatched eltwise ops fused into `rms` (see the pass). Opt out with
    // GGML_OPENVINO_DISABLE_ELTWISE_RANK_ALIGN=1.
    if (ggml_openvino_is_gpu() && !ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_ELTWISE_RANK_ALIGN")) {
        frontend.add_extension(
            std::make_shared<ov::frontend::DecoderTransformationExtension>([](std::shared_ptr<ov::Model> model) {
                ov::pass::Manager manager;
                manager.register_pass<ov::frontend::ggml::pass::AlignEltwiseOperandRanks>(
                    /*match_power_rms_norm=*/true);
                return manager.run_passes(model);
            }));
    }
    // An f16 plugin overflows on blocks whose unscaled result is out of range (Granite's residual multiplier); apply the
    // scale before the MatMul instead of after it. Opt out with GGML_OPENVINO_DISABLE_SCALE_REORDER=1.
    if (ggml_openvino_scale_reorder_enabled()) {
        frontend.add_extension(
            std::make_shared<ov::frontend::DecoderTransformationExtension>([](std::shared_ptr<ov::Model> model) {
                ov::pass::Manager manager;
                manager.register_pass<ov::frontend::gguf::pass::PushScaleBeforeMatMul>();
                return manager.run_passes(model);
            }));
    }
    // Like the in-tree translator, softplus defaults to the overflow-safe relu(x) + log1p(exp(-|x|)); the native
    // SoftPlus of the frontend is used with GGML_OPENVINO_NATIVE_SOFTPLUS=1.
    if (!ggml_openvino_getenv_int("GGML_OPENVINO_NATIVE_SOFTPLUS")) {
        frontend.add_extension(std::make_shared<ov::frontend::ConversionExtension>(
            "GGML_UNARY_OP_SOFTPLUS", [](const ov::frontend::NodeContext & context) -> ov::OutputVector {
                using namespace ov::op;
                auto x = context.get_input(0);
                auto c = [&](float v) {
                    return v0::Constant::create(x.get_element_type(), ov::Shape{}, {v});
                };
                auto y = std::make_shared<v0::Exp>(std::make_shared<v0::Negative>(std::make_shared<v0::Abs>(x)));
                // log1p(y) for y in (0, 1]. log(1 + y) loses a small y to rounding in 1 + y (all of it below x = -16
                // in f32), so y < 0.01 takes the series y - y^2/2 + y^3/3 - y^4/4.
                std::shared_ptr<ov::Node> series =
                    std::make_shared<v1::Subtract>(c(1.0f / 3), std::make_shared<v1::Multiply>(y, c(0.25f)));
                series = std::make_shared<v1::Subtract>(c(0.5f), std::make_shared<v1::Multiply>(y, series));
                series = std::make_shared<v1::Subtract>(c(1.0f), std::make_shared<v1::Multiply>(y, series));
                series = std::make_shared<v1::Multiply>(y, series);
                auto direct = std::make_shared<v0::Log>(std::make_shared<v1::Add>(c(1.0f), y));
                auto log_term = std::make_shared<v1::Select>(std::make_shared<v1::Less>(y, c(0.01f)), series, direct);
                return {std::make_shared<v1::Add>(std::make_shared<v0::Relu>(x), log_term)};
            }));
    }
    // KV-only prefill (GGML_OPENVINO_KV_ONLY_PREFILL): keep only the cache outputs, as the shared pass pipeline of the
    // in-tree translator does; the backend binds the outputs of such a model by get_cache_output_names().
    if (gguf_decoder->is_kv_only_outputs()) {
        frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(
            [cache_outputs = gguf_decoder->get_cache_output_names()](std::shared_ptr<ov::Model> model) {
                ov::pass::Manager manager;
                manager.register_pass<ov::frontend::ggml::pass::KeepCacheResults>(cache_outputs);
                return manager.run_passes(model);
            }));
    }
    if (gguf_decoder->is_stateful()) {
        frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(
            ov::frontend::gguf::pass::GGUFMakeStateful()));
        // Must run after GGUFMakeStateful, which creates the ReadValue/Assign pairs it rewrites.
        if (!ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_KV_STATE_RELAYOUT")) {
            frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(
                ov::frontend::ggml::pass::KVStateSeqAxis()));
        }
        frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(
            [](std::shared_ptr<ov::Model> model) { return rewrite_stateful_masks(model); }));
    }
    return frontend.convert(frontend.load(std::static_pointer_cast<ov::frontend::gguf::GgufDecoder>(gguf_decoder)));
}

bool ov_frontend_kv_windows() {
    // "kv_view" descriptors (gguf-decoder.cpp) need attention_size to be the live length of the view, and the
    // static graphs bind the whole context.
    return false;
}

bool ov_frontend_stateful_kv_by_tokens() {
    // IMROPE models: the state grows by tokens, not by position planes.
    return true;
}

int64_t ov_frontend_compact_recurrent_slot_begin(const GgmlOvDecoder &) {
    return -1;
}

ov::frontend::ggml::PagedGdnBanks ov_frontend_paged_gdn_banks(const GgmlOvDecoder &,
                                                              const std::vector<std::string> &,
                                                              const std::vector<std::string> &) {
    // The GGUF frontend does not update cache banks in place.
    return {};
}

void ov_frontend_prepare_paged_gdn_banks(const GgmlOvDecoder &, const std::vector<std::string> &) {}

const char * ov_frontend_name() {
    return "gguf";
}

uint64_t ov_frontend_cache_salt() {
    // Never 0, so compiled models of this frontend never share cache entries with the in-tree translator's.
    // The other settings the conversion reads are in the backend's settings fingerprint (model-cache.cpp).
    uint64_t salt = 2;
    salt = salt * 131 + (ggml_openvino_scale_reorder_enabled() ? 1u : 0u);
    return salt;
}
