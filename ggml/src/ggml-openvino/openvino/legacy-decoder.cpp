#include "legacy-decoder.h"

#include "ggml-impl.h"
#include "ggml-openvino/ggml-openvino-extra.h"
#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// The in-tree translator's side of the decoder: op_case variants, the runtime inputs it reads, and the
// index-based node accessors of ov::frontend::ggml::GgmlDecoder. The graph analysis is in ../ggml-decoder.cpp.

void GgmlOvLegacyDecoder::on_model_inputs_computed() {
    // Active recurrent row map of a fused GPU recurrence
    if (!m_naive && !m_is_static && !m_is_stateful && !m_model_is_splitted && ggml_openvino_is_gpu() &&
        m_compute_params.s_copy_active_slot_len > 0) {
        const ggml_tensor * rows = nullptr;
        for (const auto & [name, tensor] : m_inputs) {
            if (tensor->type == GGML_TYPE_I32 && is_s_copy_leaf(tensor)) {
                if (rows && rows != tensor) {
                    return;  // Different recurrent row maps cannot share one active shape.
                }
                rows = tensor;
            }
        }
        if (rows && m_compute_params.s_copy_active_slot_len <= ggml_nelements(rows)) {
            m_inputs["rs_active_rows"] = const_cast<ggml_tensor *>(rows);
            m_model_inputs["rs_active_rows"] = {ov::element::i32, ov::PartialShape{1, 1, 1, -1}};
        }
    }
}

std::map<std::string, std::string> GgmlOvLegacyDecoder::get_kv_param_res_names() const {
    return GgmlOvDecoder::get_kv_param_res_names();
}

// True if the GDN attention output is only read by rms_norm (gated norm, e.g. qwen3.5) and the state by
// cache writeback CPYs. Then q may be pre-scaled, since rms_norm cancels the scale. Static (NPU) path only.
// The static block write and the flat scatter return the entire buffer. Quantized KV casts bypass the scatter.
bool GgmlOvLegacyDecoder::is_cpy_buffer_writeback(const NodeInfo & info) const {
    const auto * node = info.node;
    if (node->op != GGML_OP_CPY || !node->view_src) {
        return false;
    }
    return info.node_op_case == 4 || ((info.node_op_case == 5 || info.node_op_case == 6) &&
                                      !GgmlOvDecoder::is_quantized_kvcache(node) &&
                                      !GgmlOvDecoder::is_quantized_kvcache(node->src[0]));
}

bool GgmlOvLegacyDecoder::is_gdn_out_prescaled(const ggml_tensor * gdn) const {
    if (!ggml_openvino_is_npu()) {
        return false;
    }
    bool has_norm = false;
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const ggml_tensor * n = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s == gdn && n->op != GGML_OP_VIEW) {
                return false;
            }
            if (s == nullptr || s->op != GGML_OP_VIEW || s->src[0] != gdn) {
                continue;
            }
            if (n->op == GGML_OP_RMS_NORM) {
                has_norm = true;
            } else if (n->op != GGML_OP_CPY) {
                return false;
            }
        }
    }
    return has_norm;
}

static bool is_gdn_output_gate_view(const ggml_tensor * node, const ggml_cgraph * graph) {
    if (node->op != GGML_OP_VIEW || !ggml_is_contiguous(node) || node->view_offs != 0 ||
        !node->src[0] || node->src[0]->op != GGML_OP_MUL_MAT ||
        ggml_nelements(node) != ggml_nelements(node->src[0])) {
        return false;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * consumer = graph->nodes[i];
        if (consumer->op != GGML_OP_MUL || std::memcmp(node->ne, consumer->ne, sizeof(node->ne)) != 0) { continue; }
        for (int j = 0; j < 2; ++j) {
            const auto * gate = consumer->src[j];
            const auto * norm = consumer->src[1 - j];
            if (gate->op != GGML_OP_UNARY || gate->src[0] != node) { continue; }
            if (norm->op == GGML_OP_MUL) { norm = norm->src[0]; }
            if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                return true;
            }
        }
    }
    return false;
}

int GgmlOvLegacyDecoder::compute_op_case(const ggml_tensor * node) const {
    int op_case = 0;
    switch (node->op) {
    case GGML_OP_RESHAPE: {
        if (m_naive) {
            break;
        }
        auto name = std::string(node->name);
        auto * src = node->src[0];
        if (src->op == GGML_OP_MUL && node->ne[0] == src->ne[0] * src->ne[1] && node->ne[3] == 1) {
            for (int j = 0; j < 2; ++j) {
                const auto * norm = src->src[j];
                if (norm->op == GGML_OP_MUL) {
                    norm = norm->src[0];
                }
                if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                    norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                    // The post-GDN projection rejoins the flat token stream.
                    return node->ne[2] == 1 ? 5 : 6;
                }
            }
        }
        // Identify recurrent sequence reshapes before size checks, which are ambiguous for one token.
        bool recurrent_sequence = false;
        for (int i = 0; i < m_cgraph->n_nodes && !recurrent_sequence; ++i) {
            const auto * consumer = m_cgraph->nodes[i];
            if (consumer->op == GGML_OP_ROPE && consumer->src[1] == node) {
                return 11;
            } else if (consumer->op == GGML_OP_MUL_MAT_ID && consumer->src[1] == node) {
                return 1;
            } else if (consumer->op == GGML_OP_GATED_DELTA_NET) {
                for (int j : {3, 4}) {
                    const auto * gate = consumer->src[j];
                    if (gate->op == GGML_OP_UNARY) {
                        gate = gate->src[0];
                    }
                    if (gate == node) {
                        return 10;
                    }
                }
            } else if (consumer->op == GGML_OP_SSM_CONV) {
                const auto * concat = consumer->src[0];
                if (concat->op == GGML_OP_CONCAT && concat->src[1]->op == GGML_OP_TRANSPOSE) {
                    const auto * seq = concat->src[1]->src[0];
                    // Short convolutions may gate two views of the same projection before transposing.
                    if (seq->op == GGML_OP_MUL && seq->src[0]->op == GGML_OP_VIEW && seq->src[0]->src[0] == node &&
                        seq->src[1]->op == GGML_OP_VIEW && seq->src[1]->src[0] == node) {
                        seq = node;
                    }
                    // Mamba splits the convolution input from its packed projection.
                    recurrent_sequence = seq == node || (seq->op == GGML_OP_VIEW && seq->src[0] == node);
                } else if (concat->op == GGML_OP_CONT && concat->src[0]->op == GGML_OP_TRANSPOSE) {
                    const auto * cols = concat->src[0]->src[0];
                    recurrent_sequence = cols->op == GGML_OP_CONCAT && cols->op_params[0] == 1 && cols->src[1] == node;
                }
            } else if (consumer->op == GGML_OP_UNARY && ggml_get_unary_op(consumer) == GGML_UNARY_OP_SOFTPLUS) {
                const auto * biased = consumer->src[0];
                recurrent_sequence = biased->op == GGML_OP_ADD && biased->src[0] == node;
            } else if (consumer->op == GGML_OP_MUL) {
                for (int j = 0; j < 2; ++j) {
                    const auto * gate = consumer->src[j];
                    const auto * norm = consumer->src[1 - j];
                    if (gate->op != GGML_OP_UNARY || gate->src[0] != node) {
                        continue;
                    }
                    if (norm->op == GGML_OP_MUL) {
                        norm = norm->src[0];
                    }
                    if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                        norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                        return 10;
                    }
                }
            }
        }
        if (recurrent_sequence && node->ne[0] == src->ne[0] && node->ne[3] == 1) {
            return 6;
        }
        if (node->ne[0] == src->ne[0] && node->ne[2] == 1 && node->ne[3] == 1) {
            return 5;
        }
        if (src->op == GGML_OP_RESHAPE && src->src[0]->ne[0] == node->ne[0] && src->src[0]->ne[1] == node->ne[1]) {
            // The OpenVINO flash attention output has a sequence dim, so a batch of several sequences needs the reshape.
            op_case = src->src[0]->op == GGML_OP_FLASH_ATTN_EXT ? 0 : 4;
        } else if (node->ne[0] == 1 && node->ne[1] == src->ne[0] && ggml_nrows(src) == 1) {
            // [n] -> [1, n] (gemma-4 gathers the positions of its output rows this way): the source dim
            // becomes dim 1. The next check matches too, but would make dim 2 dynamic.
            op_case = 3;
        } else if (node->ne[0] * node->ne[1] == src->ne[0]) {
            op_case = 1;
        } else if (src->ne[0] * src->ne[1] == node->ne[0]) {
            op_case = 2;
            if (src->ne[2] * src->ne[3] == node->ne[1]) {
                op_case = 5;
            }
        } else if (node->ne[0] == 1 && src->ne[0] * src->ne[1] * src->ne[2] == node->ne[1]) {
            op_case = 3;
        } else if (node->ne[0] * node->ne[1] == src->ne[0] * src->ne[1] && node->ne[2] == src->ne[2] &&
                   node->ne[3] == src->ne[3]) {
            // head regroup, e.g. mamba2's [head_dim, n_head, n_tokens, n_seqs] -> [d_inner/n_group, n_group, n_tokens, n_seqs]
            op_case = 1;
        } else if (name.find("linear_attn_qkv_mixed") == 0 || name.find("alpha") == 0) {
            op_case = 6;
        } else if (name.find("linear_attn_out") == 0) {
            op_case = 7;
        } else if (name.find("state_predelta") == 0) {
            op_case = 8;
        }
        const auto it = m_node_dynamic_dims.find(const_cast<ggml_tensor *>(node));
        const int dynamic_dim = it != m_node_dynamic_dims.end() ? it->second : -1;
        // op_case 5 flattens to [x, n_tokens]; a deeper dynamic dim means the size match above held only because
        // there is one token, e.g. the last-layer expert groups with a single output row. op_case 3 ([n] -> [1, n])
        // matches the same way, e.g. the last-layer expert probabilities [n_expert, 1] -> [1, n_expert, 1]
        if (op_case == 1 || op_case == 2 || op_case == 3 || (op_case == 5 && dynamic_dim > 1)) {
            // The rules above read the token dim off a 2D source. With a deeper source, e.g. the MoE expert groups
            // [n_exp_per_group, n_groups, n_tokens], the tracked dynamic dim is the reliable one:
            // op_case 2 marks ggml dim 1, op_case 1 dim 2, op_case 8 dim 3
            if (dynamic_dim == 1) {
                op_case = 2;
            } else if (dynamic_dim == 2) {
                op_case = 1;
            } else if (dynamic_dim == 3) {
                op_case = 8;
            }
        }
        if (op_case == 1 && m_is_stateful) {
            // Recurrent convolution and GDN gates retain their rank-4 layout.
            // The gathered states may come through a view of the one gather of all states (see build_rs).
            const auto * gather = src->op == GGML_OP_VIEW ? src->src[0] : src;
            bool recurrent = gather->op == GGML_OP_GET_ROWS && is_recurrent_cache(gather->src[0]);
            for (int i = 0; i < m_cgraph->n_nodes && !recurrent; ++i) {
                const auto * consumer = m_cgraph->nodes[i];
                if (consumer->op == GGML_OP_GATED_DELTA_NET) {
                    for (int j : {3, 4}) {
                        const auto * gate = consumer->src[j];
                        if (gate->op == GGML_OP_UNARY) {
                            gate = gate->src[0];
                        }
                        recurrent = recurrent || gate == node;
                    }
                } else if (consumer->op == GGML_OP_MUL) {
                    for (int j = 0; j < 2; ++j) {
                        const auto * gate = consumer->src[j];
                        const auto * norm = consumer->src[1 - j];
                        if (gate->op != GGML_OP_UNARY || gate->src[0] != node) {
                            continue;
                        }
                        if (norm->op == GGML_OP_MUL) {
                            norm = norm->src[0];
                        }
                        recurrent = recurrent || (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_VIEW &&
                                                   norm->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET);
                    }
                }
            }
            if (recurrent) {
                op_case = 9;
            }
        }
        break;
    }
    case GGML_OP_PERMUTE: {
        if (node->src[0]->op != GGML_OP_VIEW) {
            op_case = 1;
        } else if (node->src[0]->src[0]->op == GGML_OP_NONE) {
            // kv cache tensor
            std::string src_name(node->view_src->name);
            int layer = extract_layer_from_name(src_name).value();
            // a transposed V cache view is contiguous too when the attended length is the whole cache (one ubatch
            // that fills it)
            const bool v_trans_cache = m_model_params.v_trans && src_name.rfind("cache_v_l", 0) == 0;
            // with several streams the view is contiguous within each stream only: the streams are kv_size cells apart
            const ggml_tensor * view = node->src[0];
            const bool stream_contiguous = view->nb[0] == ggml_type_size(view->type) &&
                                           view->nb[1] == ggml_row_size(view->type, view->ne[0]) &&
                                           view->nb[2] == view->nb[1] * view->ne[1];
            if (stream_contiguous && !v_trans_cache) {
                // -  19: [    64,     8,   256,     1] VIEW            cache_k_l0 (view)             [ 2,   128,  1024, 1048576]
                //         [   512,  1024,     1,     1]      0: NONE     cache_k_l0                    [ 2,  1024, 1048576, 1048576]
                // -  20: [    64,   256,     8,     1] PERMUTE         cache_k_l0 (view) (permuted)  [ 2,  1024,   128, 1048576]
                //         [    64,     8,   256,     1]      0: VIEW     cache_k_l0 (view)             [ 2,   128,  1024, 1048576]
                if (!is_swa_layer(layer)) {
                    op_case = 3;
                } else {
                    op_case = 4;
                }
            } else {
                // special case of cache v when `-fa off`
                // -  17: [   256,     8,    64,     1] VIEW            cache_v_l0 (view)             [ 2, 131072,  2048, 1048576]
                //         [   512,  1024,     1,     1]      0: NONE     cache_v_l0                   [ 2,  1024, 1048576, 1048576]
                // -  18: [   256,    64,     8,     1] PERMUTE         cache_v_l0 (view) (permuted)  [ 2,  2048, 131072, 1048576]
                //         [   256,     8,    64,     1]      0: VIEW     cache_v_l0 (view)            [ 2, 131072,  2048, 1048576]
                if (!is_swa_layer(layer)) {
                    op_case = 5;
                } else {
                    op_case = 6;
                }
            }
        } else {
            // rope'ed query tensor
            op_case = 2;
        }
        break;
    }
    case GGML_OP_SET_ROWS: {
        if (is_conv_state_snapshot_writeback(node)) {
            op_case = 3;
            break;
        }
        if (is_column_set_rows(node)) {
            op_case = 4;
            break;
        }
        // `-fa off` writes the V cache transposed, through a [1, n] reshape of the cache: one element per row
        if (node->src[2] != nullptr && node->src[2]->op == GGML_OP_RESHAPE && node->src[2]->ne[0] == 1 &&
            is_kvcache(node->src[2]->src[0], nullptr)) {
            op_case = 1;
        } else if (!is_kvcache_write(node)) {
            op_case = 2;
        }
        break;
    }
    case GGML_OP_MUL_MAT: {
        if (node->src[1]->op == GGML_OP_SOFT_MAX) {
            // In the case of `-fa off`, softmax is used, v_trans=true, the dynamic dim is ne[0] for cache_v
            op_case = 2;
        }
        break;
    }
    case GGML_OP_GET_ROWS: {
        // GET_ROWS gathering recurrent state cache rows via the inp->s_copy index list:
        // src[0] is a reshape of cache_r/cache_s, src[1] is a view of the s_copy leaf, or the leaf itself
        // when one gather covers all states (see build_rs).
        // op_case 1/2: active/extra rows, independent of cache capacity.
        if (node->src[0]->op == GGML_OP_RESHAPE && node->src[0]->src[0] != nullptr &&
            is_recurrent_cache(node->src[0]->src[0])) {
            if (node->src[1]->op == GGML_OP_VIEW) {
                op_case = node->src[1]->view_offs == 0 ? 1 : 2;
            }
            // op_case 3: every s_copy row (is_rs_cache_gather). States in place map the ubatch cells to
            // themselves, so the whole gather moves nothing, like the empty one.
            if (!m_is_static && m_compute_params.s_copy_active_slot_len != -1 && is_rs_cache_gather(node)) {
                op_case = 3;
            }
        } else if (is_get_rows_batched_4d(node)) {
            // with one token the batch dims look like a 3D gather; the tracked token dim tells them apart
            const auto it = m_node_dynamic_dims.find(const_cast<ggml_tensor *>(node));
            if (node->ne[3] > 1 || (it != m_node_dynamic_dims.end() && it->second == 3)) {
                op_case = 5;
            }
        }
        break;
    }
    case GGML_OP_ROPE: {
        const int mode = node->op_params[2];
        switch (mode) {
        case GGML_ROPE_TYPE_NEOX: {
            op_case = 1;
            break;
        }
        case GGML_ROPE_TYPE_IMROPE: {
            op_case = 2;
            break;
        }
        case GGML_ROPE_TYPE_VISION: {
            op_case = 3;
            break;
        }
        case GGML_ROPE_TYPE_MROPE: {
            op_case = 4;
            break;
        }
        default:
            op_case = 0;
            break;
        }
        break;
    }
    case GGML_OP_VIEW: {
        if (!m_naive && !m_is_static && is_gdn_output_gate_view(node, m_cgraph)) {
            return 5;
        }
        if (is_sampling_view(node)) {
            return 3;
        }
        if (m_moe_tiled_replaced.count(node)) {
            return 1;  // identity: expert-plane view of an expert sum replaced by translate_moe_tiled
        }
        if (node->view_offs == 0 && node->src[0]->op == GGML_OP_GET_ROWS && is_recurrent_cache(node->src[0]->src[0]) &&
            node->ne[0] == node->src[0]->ne[0] && node->ne[2] == 1 && node->ne[3] == 1 &&
            m_compute_params.s_copy_active_slot_len != -1 && (m_is_static || !is_rs_cache_gather(node->src[0]))) {
            // build_rs gathers active and inactive rows together; consumers need only the
            // active prefix, whose length changes independently of the gather's row count.
            // The rows moved into the cache are sliced by the writeback (rs_src_begin) instead.
            return 4;
        }
        if (!m_is_static && m_compute_params.s_copy_active_slot_len != -1 &&
            m_compute_params.rs_read_slots.count(tensor_ov_name(node)) != 0) {
            // the ubatch states read from the cache, at a first slot that moves with the batch
            return 6;
        }
        if (is_direct_gdn_view(node)) {
            // The GDN translator publishes native attention/state outputs under these VIEW names.
            op_case = 2;
            break;
        }
        if (m_is_static && node->src[0] != nullptr &&
            (node->src[0]->op == GGML_OP_GATED_DELTA_NET || node->src[0]->op == GGML_OP_CONCAT)) {
            // VIEW slicing a GATED_DELTA_NET combined [attn|state] output, or the conv_input
            // CONCAT. The consuming CPY/RMS_NORM op recovers the true window at runtime via
            // ssm_state_size / the fixed conv kernel width, so this VIEW must stay an identity
            // pass-through of the full source here too (it already is on the dynamic path);
            // otherwise the generic static-mode Slice below would bake in the *captured*
            // cgraph's token count, which is wrong once the compiled static model runs with a
            // different token count (prefill chunk size or 1).
            op_case = 1;
            break;
        }
        break;
    }
    case GGML_OP_RMS_NORM: {
        if (node->src[0]->op == GGML_OP_VIEW) {
            if (is_same_shape(node->src[0]->src[0], node->src[0])) {
                op_case = 1;
            } else if (is_direct_gdn_view(node->src[0])) {
                // GDN attention is routed directly to this VIEW by get_output_names(). 3: the GDN q input may be
                // pre-scaled, and the norm then scales its eps to match; 4: it is not.
                op_case = is_gdn_out_prescaled(node->src[0]->src[0]) ? 3 : 4;
            } else if (node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                // packed [attn | state] output, sliced by the norm. 5: pre-scaled, as in 3; 2: not.
                op_case = is_gdn_out_prescaled(node->src[0]->src[0]) ? 5 : 2;
            }
        }
        break;
    }
    case GGML_OP_MUL: {
        const auto * norm = node->src[0];
        const auto * weight = node->src[1];
        if (norm->op == GGML_OP_RMS_NORM && norm->src[0]->op == GGML_OP_RESHAPE &&
            weight->op == GGML_OP_NONE && weight->ne[0] == norm->ne[0] && weight->ne[1] == norm->ne[1] &&
            weight->ne[1] > 1 && weight->ne[2] == 1 && weight->ne[3] == 1 && ggml_openvino_is_gpu()) {
            return 1;
        }
        break;
    }
    case GGML_OP_GATED_DELTA_NET: {
        if (is_gdn_out_prescaled(node)) {
            op_case = 1;
        }
        break;
    }
    case GGML_OP_POOL_1D:
    case GGML_OP_POOL_2D: {
        const ggml_op_pool pool_mode = static_cast<ggml_op_pool>(node->op_params[0]);
        switch (pool_mode) {
        case GGML_OP_POOL_MAX: {
            op_case = 1;
            break;
        }
        case GGML_OP_POOL_AVG: {
            op_case = 2;
            break;
        }
        default:
            op_case = 0;
            break;
        }
        break;
    }
    case GGML_OP_UPSCALE: {
        const int32_t mode_flags = node->op_params[0];
        const ggml_scale_mode scale_mode = static_cast<ggml_scale_mode>(mode_flags & 0xFF);
        switch (scale_mode) {
        case GGML_SCALE_MODE_NEAREST: {
            op_case = 1;
            break;
        }
        case GGML_SCALE_MODE_BILINEAR: {
            op_case = 2;
            break;
        }
        case GGML_SCALE_MODE_BICUBIC: {
            op_case = 3;
            break;
        }
        default:
            op_case = 0;
            break;
        }
        break;
    }
    case GGML_OP_CPY: {
        const auto * dst = node->src[1];
        const auto * base = node->view_src;
        const bool dst_view = dst && dst->op == GGML_OP_VIEW && base && dst->view_src == base;
        const bool plain_view = dst_view && base->op == GGML_OP_NONE && ggml_is_contiguous(dst) &&
                                !is_recurrent_cache(base) && strncmp(base->name, "cache_", strlen("cache_")) != 0;
        if (node->src[0]->op == GGML_OP_VIEW) {
            if (node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                if (is_gdn_snapshot_writeback(node)) {
                    op_case = is_direct_gdn_view(node->src[0]) ? 12 : 11;
                } else if (!m_model_params.has_rs_rollback) {
                    // Write native GDN state into the runtime active range of the cache.
                    op_case = 10;
                } else {
                    op_case = 1;
                }
            } else if (is_ssm_state_writeback(node)) {
                op_case = 13;
                break;
            } else if (GgmlOvLegacyDecoder::is_conv_state_writeback(node)) {
                op_case = 2;
                break;
            } else if (plain_view || (dst_view && is_conv_states_all_tensor(base))) {
                // View writeback into a contiguous block of a plain (non-KV, non-recurrent) tensor at
                // a static offset, e.g. the mamba-style conv state copy into its cache row.
                op_case = 4;
                break;
            } else if (node->src[0]->src[0]->op == GGML_OP_GET_ROWS && node->src[1] != nullptr &&
                       node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr &&
                       is_recurrent_cache(node->src[1]->view_src)) {
                // Remainder view of the combined state gather (see build_rs).
                op_case = 3;
            }
        } else if (node->src[0]->op == GGML_OP_GET_ROWS && node->src[1] != nullptr &&
                   node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr &&
                   is_recurrent_cache(node->src[1]->view_src)) {
            // s_copy defrag remainder writeback: gathered extra state rows copied back into the cache
            op_case = 3;
        } else if (node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr) {
            // op_case 5: KV write for decoder self-attention (dynamic write offset)
            // op_case 6: KV write for encoder self-attn or cross-attn (static offset)
            const ggml_tensor * kv_buf = node->src[1]->view_src;
            if (kv_buf->ne[1] == 1 && kv_buf->ne[2] == 1 && kv_buf->ne[3] == 1) {
                op_case = 6;
                // Forward-scan the graph for a FLASH_ATTN_EXT that reads from
                // the same buffer. Having a mask (src[3] != nullptr) implies
                // decoder self-attention and the write offset is dynamic.
                for (int i = 0; i < m_cgraph->n_nodes; i++) {
                    const ggml_tensor * n = m_cgraph->nodes[i];
                    if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                        continue;
                    }
                    // K (src[1]) and V (src[2]) are 3-D views whose view_src is
                    // the flat KV buffer we are writing to.
                    if ((n->src[1] != nullptr && n->src[1]->view_src == kv_buf) ||
                        (n->src[2] != nullptr && n->src[2]->view_src == kv_buf)) {
                        if (n->src[3] != nullptr) {
                            op_case = 5;  // decoder self-attention: mask present
                        }
                        break;
                    }
                }
            } else if (plain_view) {
                op_case = 4;
            }
        }
        break;
    }
    case GGML_OP_ADD: {
        if (m_moe_tiled_replaced.count(node)) {
            op_case = 4;  // inner ADD of an expert sum replaced by translate_moe_tiled
            break;
        }
        moe_block block;
        if (ggml_openvino_moe_tiled_enabled() && match_moe_block(node, block)) {
            // The whole MoE block in the batched form: 2 with the weights as they are, 3 normalized and clamped
            op_case = block.clamp != nullptr ? 3 : 2;
        } else if (is_moe_expert_sum_add(node)) {
            // Outermost ADD of a MoE expert-plane sum chain: translated as a single
            // ReduceSum over the base tensor instead of N-1 chained Adds over N Slices.
            op_case = 1;
        }
        break;
    }
    case GGML_OP_SCALE:
    case GGML_OP_FILL: {
        if (node->view_src && node->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
            op_case = 1;
        }
        break;
    }
    case GGML_OP_PAD: {
        // [TAG_NO_CACHE_PAD]: K and V padded on dim 2, or the KQ bias on dim 0, at the end, up to the KQ mask width
        int padded_dim = -1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (node->op_params[2 * d] != 0 || (node->op_params[2 * d + 1] != 0 && padded_dim >= 0)) {
                return 0;
            }
            if (node->op_params[2 * d + 1] != 0) {
                padded_dim = d;
            }
        }
        if (padded_dim != 0 && padded_dim != 2) {
            break;
        }
        for (int i = 0; i < m_cgraph->n_nodes; ++i) {
            const auto * consumer = m_cgraph->nodes[i];
            const ggml_tensor * mask = consumer->op == GGML_OP_FLASH_ATTN_EXT ? consumer->src[3] :
                                       consumer->op == GGML_OP_SOFT_MAX       ? consumer->src[1] :
                                                                                nullptr;
            if (mask != nullptr && mask->ne[0] == node->ne[padded_dim]) {
                return 1;
            }
        }
        break;
    }
    case GGML_OP_L2_NORM: {
        if (std::string(node->name).find("predelta") != std::string::npos) {
            op_case = 1;
        }
        break;
    }
    case GGML_OP_FLASH_ATTN_EXT: {
        if (node->src[1] != nullptr && node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr) {
            const ggml_tensor * kv_buf = node->src[1]->view_src;
            if (kv_buf->ne[1] == 1 && kv_buf->ne[2] == 1 && kv_buf->ne[3] == 1) {
                op_case = (node->src[3] != nullptr) ? 1 : 2;
            }
        }
        break;
    }
    default:
        break;
    }
    return op_case;
}


void GgmlOvLegacyDecoder::add_extra_inputs() {
    m_model_extra_inputs.clear();
    m_host_gather_rows.clear();
    if (m_is_static) {
        for (const auto & info : m_node_info_list) {
            if (is_host_gather_rows(info.node)) {
                const std::string name = std::string(host_rows_prefix) + info.node_name;
                m_host_gather_rows[name] = info.node;
                const size_t rows = is_inp_tok_broadcast(info.node->src[1], info.node) ? 1 : get_static_n_tokens();
                m_model_extra_inputs[name] = {ov::element::f32,
                                              ov::Shape{1, 1, rows, (size_t) info.node->ne[0]},
                                              0,
                                              true,
                                              {},
                                              -1};
            }
        }
    }

    // Extra inputs:
    // 1. `attention_size`, used in FLASH_ATTN where the shape of the matmul's are 256 aligned,
    //     see llama_kv_cache_unified::get_n_kv and llama_kv_cache_unified::get_padding.
    // 2. `n_seq_active` and `seq_active_start`, used in FLASH_ATTN_EXT to indicate the active sequences in the batch

    auto create_1d_input = [this](const std::string & name, int64_t value, bool force_parameter = false) {
        m_model_extra_inputs[name] = {ov::element::i64, ov::Shape{1}, value, force_parameter || !m_is_static, {}, -1};
    };

    for (const auto & [name, shape] : m_compute_params.vision_shapes) {
        m_model_extra_inputs[name] = {ov::element::i64, ov::Shape{shape.size()}, 0, true, {}, -1};
    }
    for (int i = 0; i < m_cgraph->n_nodes && !m_compute_params.vision_projections.empty(); ++i) {
        const auto * node = m_cgraph->nodes[i];
        if (node->op != GGML_OP_UPSCALE) {
            continue;
        }
        const auto name = tensor_ov_name(node);
        if (m_compute_params.vision_projections.count("vision_y_" + name) == 0) {
            continue;
        }
        m_model_extra_inputs["vision_y_" + name] = {ov::element::f32,
            ov::Shape{size_t(node->ne[1]), size_t(node->src[0]->ne[1])}, 0, true, {}, -1,
            ov::PartialShape{-1, node->src[0]->ne[1]}};
        m_model_extra_inputs["vision_x_" + name] = {ov::element::f32,
            ov::Shape{size_t(node->src[0]->ne[0]), size_t(node->ne[0])}, 0, true, {}, -1,
            ov::PartialShape{node->src[0]->ne[0], -1}};
    }

    if (m_compute_params.attention_size != -1) {
        create_1d_input("attention_size", m_compute_params.attention_size);
    }
    if (m_compute_params.attention_size_static != -1) {
        create_1d_input("attention_size_static", m_compute_params.attention_size_static);
    }
    if (m_compute_params.attention_size_swa != -1) {
        create_1d_input("attention_size_swa", m_compute_params.attention_size_swa);
    }
    // only the stateful SWA mask consumes this
    if (is_stateful() && m_compute_params.swa_window != -1) {
        create_1d_input("swa_window", m_compute_params.swa_window);
    }
    create_1d_input("n_seq_active", m_compute_params.n_seq_active);
    create_1d_input("seq_active_start", m_compute_params.seq_active_start);
    create_1d_input("seq_active_end", m_compute_params.seq_active_start + m_compute_params.n_seq_active);
    if (m_compute_params.token_len_per_seq != -1) {
        create_1d_input("token_len_per_seq", m_compute_params.token_len_per_seq);
    }
    // whisper writes the decoder KV of a batch at kv_head, the slot whisper_kv_cache_find_slot() picked. With beam
    // search that is often a free run inside the cache rather than its end, so the start of each such write (CPY
    // op_case 5) is a runtime input. It is named by the node index: the tensor names of the first graph after the
    // cache is (re)allocated differ from the later ones (the views are named before ggml names the cache leaf).
    // Naive (single-op) graphs have no such write.
    for (size_t i = 0; i < m_node_info_list.size(); i++) {
        const ggml_tensor * node = m_node_info_list[i].node;
        if (node->op == GGML_OP_CPY && m_node_info_list[i].node_op_case == 5) {
            const ggml_tensor * dst = node->src[1];
            create_1d_input("kv_write_start_n" + std::to_string(i), static_cast<int64_t>(dst->view_offs / dst->nb[0]),
                            /*force_parameter=*/true);
        }
    }
    if (m_is_static && m_is_prefill && !m_model_params.is_cacheless_attn && ggml_openvino_npu_hfa_prefill_enabled()) {
        if (m_compute_params.n_seq_active != 1) {
            throw std::runtime_error("GGML_OPENVINO_NPU_HFA_PREFILL currently requires one active sequence");
        }
        if (!m_model_params.swa_layers.empty()) {
            throw std::runtime_error("GGML_OPENVINO_NPU_HFA_PREFILL does not yet support sliding-window layers");
        }
        const auto chunk_size = static_cast<size_t>(m_prefill_chunk_size);
        const auto input_len = static_cast<size_t>(m_compute_params.input_len);
        const auto num_chunks = (input_len + chunk_size - 1) / chunk_size;
        // Head-major KV: the past is the whole cache storage [1, heads, attention_size, head_size].
        const bool head_major = ggml_openvino_npu_kv_head_major_enabled();
        const auto past_capacity = head_major ? static_cast<size_t>(m_compute_params.attention_size) :
                                                std::max(chunk_size, (num_chunks - 1) * chunk_size);
        for (const auto & [kv_name, kv_tensor] : m_inputs) {
            if (kv_name.rfind("cache_k_l", 0) != 0 && kv_name.rfind("cache_v_l", 0) != 0) {
                continue;
            }
            const auto n_heads_kv = static_cast<size_t>(get_n_heads_kv_for_tensor(kv_tensor));
            const auto combined_dim = static_cast<size_t>(kv_tensor->ne[0]);
            GGML_ASSERT(n_heads_kv > 0 && combined_dim % n_heads_kv == 0);
            const auto head_size = combined_dim / n_heads_kv;
            // flash_attn_ext looks the past input up by layer, so drop the graph-ordinal suffix ("#l12").
            const std::string cache_name = kv_name.substr(0, kv_name.find('#'));
            const bool v_transposed = head_major && kv_name.rfind("cache_v_l", 0) == 0;
            m_model_extra_inputs["ggml_hfa_past_" + cache_name] = {
                get_ov_type(kv_tensor),
                v_transposed ? ov::Shape{1, n_heads_kv, head_size, past_capacity} :
                head_major   ? ov::Shape{1, n_heads_kv, past_capacity, head_size} :
                               ov::Shape{1, past_capacity, n_heads_kv, head_size},
                0, true, {}, -1};
        }
        m_model_extra_inputs["ggml_hfa_mask"] = {
            ov::element::f16, ov::Shape{1, 1, chunk_size, past_capacity + chunk_size}, 0, true, {}, -1};
    }

    // n_seq_active and attention_size(_swa) are dimensions of the KQ masks. Read them from the mask shape inside the
    // model: the GPU plugin then gets the Q Reshape and KV Slice shapes from shape inference instead of waiting for
    // the input values on the device
    if (!m_is_static && !m_is_stateful && ggml_openvino_shape_from_mask_enabled()) {
        auto from_mask = [this](const std::string & name, const std::string & mask, int64_t axis) {
            auto it = m_model_extra_inputs.find(name);
            if (it != m_model_extra_inputs.end() && !mask.empty() && m_model_inputs.count(mask) != 0) {
                it->second.shape_source = mask;
                it->second.shape_axis = axis;
            }
        };
        const auto & full = m_compute_params.mask_name;
        const auto & swa = m_compute_params.mask_swa_name;
        from_mask("attention_size", full, 3);
        from_mask("attention_size_swa", swa, 3);
        from_mask("n_seq_active", full.empty() ? swa : full, 0);
    }

    if (m_compute_params.cache_rs_reset_idx != -1) {
        // Whether/which cache slot to reset varies per compute call (e.g. a new sequence starting
        // vs. continued decoding). can_reuse_statically() does not invalidate the cached static
        // model on ComputeParams changes, so these must stay runtime Parameters even when static
        // (translate_recurrent_cache_reset only uses them in value comparisons, never as Slice bounds, so this
        // does not reintroduce dynamic shapes).
        create_1d_input("cache_rs_reset_idx", m_compute_params.cache_rs_reset_idx, /*force_parameter=*/true);
        create_1d_input("cache_rs_reset_len", m_compute_params.cache_rs_reset_len, /*force_parameter=*/true);
    }

    if (m_compute_params.s_copy_active_slot_len != -1) {
        create_1d_input("s_copy_active_slot_len", m_compute_params.s_copy_active_slot_len);
        if (m_model_inputs.count("rs_active_rows") != 0) {
            // The row-map prefix is rebound with its current length on every compute.
            // Shape consumers must not wait for a scalar uploaded to the GPU.
            auto & active = m_model_extra_inputs.at("s_copy_active_slot_len");
            active.shape_source = "rs_active_rows";
            active.shape_axis = 3;
        }
        if (m_is_static) {
            // Number of real tokens in the current prefill chunk. The last chunk is padded with
            // fabricated token ids; attention masks them out, but the recurrent (GDN/conv) path
            // would otherwise fold them into cache_r/cache_s permanently. Varies per chunk, so it
            // must stay a runtime Parameter; it is only compared against a Range or used as Gather
            // indices, so it does not make any shape dynamic.
            create_1d_input("chunk_valid_len", get_static_n_tokens(), /*force_parameter=*/true);
        }
    }

    if (m_compute_params.s_copy_active_slot_len != -1) {
        for (const auto & [node_name, slot] : m_compute_params.rs_read_slots) {
            create_1d_input("rs_slot_begin_" + node_name, slot);
        }
    }
    for (const auto & [node_name, writeback] : m_compute_params.rs_writebacks) {
        create_1d_input("rs_slot_begin_" + node_name, writeback.slot_begin);
        if (!m_is_static && writeback.src_begin >= 0) {
            create_1d_input("rs_src_begin_" + node_name, writeback.src_begin);
        }
        if (writeback.seq_count >= 0) {
            create_1d_input("rs_seq_count_" + node_name, writeback.seq_count);
            create_1d_input("rs_snapshot_stride_" + node_name, writeback.snapshot_stride);
        }
        if (writeback.window_count >= 0) {
            create_1d_input("rs_window_count_" + node_name, writeback.window_count);
        }
    }
    m_compute_params.replay.reset();
    if (!m_naive && !m_is_static && !m_is_stateful && !m_model_is_splitted) {
        for (int i = 0; i < m_cgraph->n_nodes; ++i) {
            const auto gdn = m_cgraph->nodes[i];
            if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->op_params[1] <= 0) continue;
            const auto B = gdn->src[2]->ne[3];
            const ggml_tensor * rows = gdn->src[5];
            while (rows && (rows->op == GGML_OP_VIEW || rows->op == GGML_OP_RESHAPE)) rows = rows->src[0];
            if (rows && rows->op == GGML_OP_NONE) {
                // the states are read in place from the cache: take the gather that moves them into their cells
                const ggml_tensor * bank = rows;
                rows = nullptr;
                for (int j = 0; j < m_cgraph->n_nodes && !rows; ++j) {
                    const ggml_tensor * src = m_cgraph->nodes[j]->src[0];
                    while (src && (src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE)) {
                        src = src->src[0];
                    }
                    if (m_cgraph->nodes[j]->op == GGML_OP_GET_ROWS && src == bank) {
                        rows = m_cgraph->nodes[j];
                    }
                }
            }
            if (!rows || rows->op != GGML_OP_GET_ROWS) continue;
            rows = rows->src[1];
            while (rows && rows->op == GGML_OP_VIEW) rows = rows->src[0];
            const auto * replay_counts = gdn->src[9];
            if (B <= 0 || !rows || rows->type != GGML_TYPE_I32 || !rows->data || !ggml_is_contiguous(rows) ||
                ggml_nelements(rows) < B || !replay_counts || replay_counts->type != GGML_TYPE_I32 ||
                !replay_counts->data || !ggml_is_contiguous(replay_counts) || ggml_nelements(replay_counts) != B) {
                continue;
            }
            const ggml_tensor * root = gdn->src[5];
            while (root && (root->op == GGML_OP_VIEW || root->op == GGML_OP_RESHAPE || root->op == GGML_OP_GET_ROWS)) root = root->src[0];
            int64_t head = -1, reset_begin = 0, reset_count = 0;
            for (int j = 0; j < m_cgraph->n_nodes; ++j) {
                const auto t = m_cgraph->nodes[j];
                if (t->view_src != root) continue;
                if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == gdn)
                    head = t->src[1]->view_offs / root->nb[1];
                if (is_recurrent_cache_reset(t)) {
                    reset_begin = t->src[0]->view_offs / root->nb[1];
                    reset_count = ggml_nelements(t->src[0]) / root->ne[0];
                }
            }
            if (head < 0) continue;
            auto & replay = m_compute_params.replay.emplace();
            const auto * copy = static_cast<const int32_t *>(rows->data);
            const auto n_rows = ggml_nelements(rows);
            for (int64_t j = 0; j < n_rows; ++j) {
                const auto dst = head + j;
                if (j < B || dst != copy[j]) {
                    replay.row_pairs.push_back(dst);
                    replay.row_pairs.push_back(copy[j]);
                }
            }
            for (int64_t j = 0; j < reset_count; ++j) {
                replay.reset_rows.push_back(reset_begin + j);
            }
            const auto * counts = static_cast<const int32_t *>(replay_counts->data);
            replay.counts.assign(counts, counts + B);
            m_model_extra_inputs["rs_replay_counts"] = {
                ov::element::i32, ov::Shape{replay.counts.size()}, 0, true, {}, -1, ov::PartialShape{-1}};
            m_model_extra_inputs["rs_replay_commit_live"] = {
                ov::element::i32, ov::Shape{}, gdn->op_params[2] == 0, true, {}, -1};
            break;
        }
    }
    if (!m_is_static && !m_compute_params.sampling_rows.empty()) {
        m_model_extra_inputs["sampling_rows"] =
            {ov::element::i64, ov::Shape{m_compute_params.sampling_rows.size()}, 0, true, {}, -1};
    } else {
        for (const auto & [node_name, row] : m_compute_params.sampling_rows) {
            create_1d_input("sampling_row_" + node_name, row);
        }
    }
    for (const auto & [node_name, rows] : m_compute_params.gdn_attention_rows) {
        create_1d_input("gdn_attention_rows_" + node_name, rows);
    }
}

std::string GgmlOvLegacyDecoder::get_hfa_history_input_name() const {
    for (const auto & [name, tensor] : m_inputs) {
        const auto * op = get_tensor_used_op(tensor);
        if (op != nullptr && is_inp_pos(tensor, op)) {
            return name;
        }
    }
    throw std::runtime_error("HFA prefill position input was not found");
}

ov::PartialShape GgmlOvLegacyDecoder::get_input_shape(int node_idx, const std::string & name) const {
    return ov::PartialShape(get_shape(m_node_info_list[node_idx].node_inputs.at(name)));
}

std::vector<size_t> GgmlOvLegacyDecoder::get_input_stride(int node_idx, const std::string & name) const {
    return get_stride(m_node_info_list[node_idx].node_inputs.at(name));
}

size_t GgmlOvLegacyDecoder::get_view_input_size(int node_idx, const std::string & name) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        return it->second.size();
    }
    return 0;
}

size_t GgmlOvLegacyDecoder::get_view_input_offset(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return it->second[view_index].second->view_offs;
        }
    }
    return 0;
}

size_t GgmlOvLegacyDecoder::get_view_input_src_offset(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return view_tensor->src[0]->view_offs;
            }
        }
    }
    return 0;
}

std::vector<size_t> GgmlOvLegacyDecoder::get_view_input_stride(int node_idx,
                                                         const std::string & name,
                                                         size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return get_stride(it->second[view_index].second);
        }
    }
    return {};
}

std::vector<size_t> GgmlOvLegacyDecoder::get_view_input_src_stride(int node_idx,
                                                             const std::string & name,
                                                             size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return get_stride(view_tensor->src[0]);
            }
        }
    }
    return {};
}

ov::Shape GgmlOvLegacyDecoder::get_view_input_ggml_shape(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return get_shape(it->second[view_index].second);
        }
    }
    return {};
}

ov::Shape GgmlOvLegacyDecoder::get_view_input_src_ggml_shape(int node_idx,
                                                       const std::string & name,
                                                       size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return get_shape(view_tensor->src[0]);
            }
        }
    }
    return {};
}

ov::PartialShape GgmlOvLegacyDecoder::get_view_input_ov_shape(int node_idx,
                                                        const std::string & name,
                                                        size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * tensor = it->second[view_index].second;
            ov::PartialShape shape = ov::PartialShape{get_shape(tensor)};

            // Check if this tensor has a dynamic dimension
            auto dynamic_it = m_node_dynamic_dims.find(tensor);
            if (dynamic_it != m_node_dynamic_dims.end() && dynamic_it->second != -1) {
                int dynamic_dim_index = dynamic_it->second;
                // GGML uses reverse indexing, so convert to OpenVINO indexing
                shape[3 - dynamic_dim_index] = m_is_static ? get_static_n_tokens() : -1;
            }

            return shape;
        }
    }
    return {};
}

ov::PartialShape GgmlOvLegacyDecoder::get_view_input_src_ov_shape(int node_idx,
                                                            const std::string & name,
                                                            size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                auto * src_tensor = view_tensor->src[0];
                ov::PartialShape shape = ov::PartialShape{get_shape(src_tensor)};

                // Check if this tensor has a dynamic dimension
                auto dynamic_it = m_node_dynamic_dims.find(src_tensor);
                if (dynamic_it != m_node_dynamic_dims.end() && dynamic_it->second != -1) {
                    int dynamic_dim_index = dynamic_it->second;
                    // GGML uses reverse indexing, so convert to OpenVINO indexing
                    shape[3 - dynamic_dim_index] = m_is_static ? get_static_n_tokens() : -1;
                }

                return shape;
            }
        }
    }
    return {};
}

std::string GgmlOvLegacyDecoder::get_view_input_name(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            return it->second[view_index].first;
        }
    }
    return "";
}

std::string GgmlOvLegacyDecoder::get_view_input_src_name(int node_idx, const std::string & name, size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it != m_node_info_list[node_idx].node_inputs_views.end()) {
        if (view_index < it->second.size()) {
            auto * view_tensor = it->second[view_index].second;
            if (view_tensor && view_tensor->src[0]) {
                return tensor_ov_name(view_tensor->src[0]);
            }
        }
    }
    return "";
}

ov::element::Type GgmlOvLegacyDecoder::get_input_type(int node_idx, const std::string & name) const {
    return get_ov_type(m_node_info_list[node_idx].node_inputs.at(name));
}

size_t GgmlOvLegacyDecoder::get_input_size() const {
    return m_model_inputs.size();
}

size_t GgmlOvLegacyDecoder::get_input_size(int node_idx) const {
    return m_node_info_list[node_idx].node_inputs_names.size();
}

std::vector<std::string> GgmlOvLegacyDecoder::get_input_names(int node_idx) const {
    return m_node_info_list[node_idx].node_inputs_names;
}

ov::PartialShape GgmlOvLegacyDecoder::get_output_shape(int node_idx) const {
    auto * ggml_tensor = m_node_info_list[node_idx].node;
    return ov::PartialShape(get_shape(ggml_tensor));
}

ov::element::Type GgmlOvLegacyDecoder::get_output_type(const int node_idx) const {
    return get_ov_type(m_node_info_list[node_idx].node);
}

int GgmlOvLegacyDecoder::get_input_ggml_type(int node_idx, const std::string & name) const {
    return m_node_info_list[node_idx].node_inputs.at(name)->type;
}

int GgmlOvLegacyDecoder::get_output_ggml_type(int node_idx) const {
    return m_node_info_list[node_idx].node->type;
}

std::vector<size_t> GgmlOvLegacyDecoder::get_output_stride(int node_idx) const {
    auto * ggml_tensor = m_node_info_list[node_idx].node;
    return get_stride(ggml_tensor);
}

bool GgmlOvLegacyDecoder::is_direct_gdn_view(const ggml_tensor * node) const {
    if (node == nullptr || node->op != GGML_OP_VIEW || node->src[0] == nullptr ||
        node->src[0]->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    for (int i = 0; i < m_cgraph->n_nodes; ++i) {
        if (m_cgraph->nodes[i] == node->src[0]) {
            return get_output_names(i).size() > 1;
        }
    }
    return false;
}

std::vector<std::string> GgmlOvLegacyDecoder::get_output_names(int node_idx) const {
    const auto & info = m_node_info_list[node_idx];
    auto * node = info.node;
    if (is_cpy_buffer_writeback(info)) {
        // Only readers inside this graph need a separate value for the written block.
        const auto base_name = tensor_ov_name(node->view_src);
        if (get_tensor_used_op(node) == nullptr) {
            return {base_name};
        }
        return {info.node_name, base_name};
    }
    if (is_ssm_state_writeback(node)) {
        // the written state block plus the full updated cache (see translate_cpy op_case 13)
        return {info.node_name, tensor_ov_name(node->view_src)};
    }
    // Naive (op test) graphs have no runtime slot inputs for the native state writeback, so they keep the packed
    // [attention | state] output, which the consumers slice through the generic view path.
    if (!m_naive && node->op == GGML_OP_GATED_DELTA_NET &&
        (!m_model_params.has_rs_rollback || node->op_params[0] > 1)) {
        std::string attn_name;
        std::string state_name;
        for (int i = node_idx + 1; i < m_cgraph->n_nodes; i++) {
            auto * consumer = m_cgraph->nodes[i];
            if (consumer->op != GGML_OP_VIEW || consumer->src[0] != node) {
                continue;
            }
            // GGML packs [attention | state]. The attention VIEW starts at offset 0 and the
            // state VIEW starts after the token-dependent attention segment.
            auto & name = consumer->view_offs == 0 ? attn_name : state_name;
            if (!name.empty()) {
                return {m_node_info_list[node_idx].node_name};
            }
            name = tensor_ov_name(consumer);
        }
        if (!attn_name.empty() && !state_name.empty()) {
            if (m_model_params.has_rs_rollback) {
                return {m_node_info_list[node_idx].node_name, attn_name, state_name};
            }
            return {attn_name, state_name};
        }
    }
    return {m_node_info_list[node_idx].node_name};
}

std::string GgmlOvLegacyDecoder::get_inplace_op_src(int node_idx) const {
    auto * node = m_node_info_list[node_idx].node;
    if (is_ssm_state_writeback(node)) {
        // translate_cpy publishes the updated cache as a second named output
        return "";
    }
    // Reset lengths (also in static mode) and dynamic remainder views can become nonempty
    // after compilation. Keep their alias updates in the translated cache chain.
    const bool runtime_recurrent_write = !m_naive && is_recurrent_cache(node->view_src) &&
                                          (is_recurrent_cache_reset(node) || !m_is_static);
    if (!is_inplace_op(node) || node->view_src == nullptr ||
        (ggml_nbytes(node) == 0 && !runtime_recurrent_write)) {
        return "";
    }
    const int op_case = m_node_info_list[node_idx].node_op_case;
    if (node->op == GGML_OP_CPY && (op_case == 1 || op_case == 2 || op_case == 3) &&
        m_compute_params.s_copy_active_slot_len == -1) {
        return "";
    }
    return tensor_ov_name(node->view_src);
}

bool GgmlOvLegacyDecoder::is_view_like_alias_of(int node_idx, const std::string & view_src_name) const {
    auto * node = m_node_info_list[node_idx].node;
    if (node->view_src == nullptr || tensor_ov_name(node->view_src) != view_src_name) {
        return false;
    }
    return node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW;
}

const std::string & GgmlOvLegacyDecoder::get_op_name() const {
    static const std::string unknown_name = "UNKNOWN_OP_NAME";
    return unknown_name;
}


const std::string & GgmlOvLegacyDecoder::get_op_name(int node_idx) const {
    return m_node_info_list[node_idx].node_name;
}

int32_t * GgmlOvLegacyDecoder::get_input_op_params(int node_idx, const std::string & name) const {
    return m_node_info_list[node_idx].node_inputs.at(name)->op_params;
}

int32_t * GgmlOvLegacyDecoder::get_output_op_params(int node_idx) const {
    return m_node_info_list[node_idx].node->op_params;
}

size_t GgmlOvLegacyDecoder::get_output_op_offset(int node_idx) const {
    return m_node_info_list[node_idx].node->view_offs;
}

void GgmlOvLegacyDecoder::visit_subgraph(std::function<void(std::shared_ptr<GgmlDecoder>, int node_idx)> node_visitor) const {
    // One copy for the whole walk: translators only read the decoder, and a copy per node costs a full
    // copy of the node list for every node.
    auto decoder = std::make_shared<GgmlOvLegacyDecoder>(*this);
    for (int node_idx = 0; node_idx < m_cgraph->n_nodes; node_idx++) {
        if (m_cgraph->nodes[node_idx]->op == GGML_OP_NONE) {
            continue;
        }
        node_visitor(decoder, node_idx);
    }
}


const std::string & GgmlOvLegacyDecoder::get_op_type(int node_idx) const {
    return m_node_info_list[node_idx].node_op_type;
}

const std::string & GgmlOvLegacyDecoder::get_op_type() const {
    static const std::string unknown_op = "UNKNOWN_GGML_OP";
    return unknown_op;
}

int32_t GgmlOvLegacyDecoder::get_view_input_dynamic_dim(int node_idx,
                                                        const std::string & name,
                                                        size_t view_index) const {
    auto it = m_node_info_list[node_idx].node_inputs_views.find(name);
    if (it == m_node_info_list[node_idx].node_inputs_views.end() || view_index >= it->second.size()) {
        return -1;
    }
    auto dim = m_node_dynamic_dims.find(it->second[view_index].second);
    return dim == m_node_dynamic_dims.end() ? -1 : dim->second;
}
