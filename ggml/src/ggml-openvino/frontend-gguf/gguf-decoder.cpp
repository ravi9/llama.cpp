#include "gguf-decoder.h"

#include "ggml-impl.h"
#include "ggml.h"
#include "gguf-settings.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <openvino/core/except.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/runtime/tensor.hpp>
#include <set>
#include <stdexcept>

// The OpenVINO GGUF frontend's side of the decoder: node-scoped accessors, typed attributes, op_case variants,
// KV-cache read descriptors and runtime inputs. The graph analysis is in ../ggml-decoder.cpp.

namespace {

std::shared_ptr<ov::op::v0::Parameter> create_parameter(const std::string & name,
                                                        const ov::element::Type & type,
                                                        const ov::PartialShape & shape) {
    auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
    param->set_friendly_name(name);
    param->output(0).get_tensor().set_names({name});
    return param;
}

float op_param_float(const ggml_tensor * node, size_t index) {
    float value = 0.0f;
    memcpy(&value, reinterpret_cast<const float *>(node->op_params) + index, sizeof(float));
    return value;
}

ov::frontend::gguf::RopeConfig rope_config_from_params(const int32_t * params, bool per_op) {
    ov::frontend::gguf::RopeConfig config;
    if (params == nullptr) {
        return config;
    }
    config.n_dims = params[1];
    config.truncate = params[3] == 0;
    config.n_ctx_orig = params[4];
    memcpy(&config.freq_base, params + 5, sizeof(float));
    memcpy(&config.freq_scale, params + 6, sizeof(float));
    memcpy(&config.ext_factor, params + 7, sizeof(float));
    memcpy(&config.attn_factor, params + 8, sizeof(float));
    memcpy(&config.beta_fast, params + 9, sizeof(float));
    memcpy(&config.beta_slow, params + 10, sizeof(float));
    memcpy(config.sections.data(), params + 11, sizeof(int32_t) * config.sections.size());
    config.per_op = per_op;
    config.is_imrope = params[2] == GGML_ROPE_TYPE_IMROPE;
    return config;
}

std::vector<int64_t> permute_order_from_params(const int32_t * params) {
    std::vector<int64_t> perm_values{0, 2, 1, 3};
    if (params != nullptr) {
        for (size_t input_axis = 0; input_axis < perm_values.size(); ++input_axis) {
            const size_t output_axis = static_cast<size_t>(params[input_axis]);
            perm_values[perm_values.size() - 1 - output_axis] =
                static_cast<int64_t>(perm_values.size() - 1 - input_axis);
        }
    }
    return perm_values;
}

}  // namespace

bool GgmlOvGgufDecoder::is_full_single_slot_writeback(const ggml_tensor * node) {
    return node->view_src != nullptr && node->view_src->ne[1] == 1 && node->src[1] != nullptr &&
           node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src == node->view_src &&
           node->src[1]->view_offs == 0 && ggml_nbytes(node->src[1]) == ggml_nbytes(node->view_src);
}

// A CPY whose destination is its storage or a VIEW chain of it, and covers a contiguous range of it. The model output
// is the storage, so the copy must update the storage, not only produce a value.
bool GgmlOvGgufDecoder::is_plain_inplace_copy(const ggml_tensor * node) {
    if (node->op != GGML_OP_CPY || node->view_src == nullptr || node->src[1] == nullptr || node->src[1] == node ||
        node->view_src->type != node->type || !ggml_is_contiguous(node)) {
        return false;
    }
    const ggml_tensor * dst = node->src[1];
    while (dst != node->view_src && dst->op == GGML_OP_VIEW && dst->src[0] != nullptr) {
        dst = dst->src[0];
    }
    return dst == node->view_src;
}

bool GgmlOvGgufDecoder::is_recurrent_state_reset(const ggml_tensor * node) {
    if (node == nullptr || node->view_src == nullptr || !is_recurrent_cache(node->view_src)) {
        return false;
    }
    if (node->op == GGML_OP_SCALE) {
        return true;
    }
    float fill_value = 1.0f;
    memcpy(&fill_value, node->op_params, sizeof(float));
    return node->op == GGML_OP_FILL && fill_value == 0.0f;
}

std::string GgmlOvGgufDecoder::gguf_op_type(const ggml_tensor * node) {
    if (node->op == GGML_OP_FILL && is_recurrent_state_reset(node)) {
        return "GGML_OP_SCALE";
    }
    return compute_op_type(node);
}

std::string GgmlOvGgufDecoder::tensor_ov_name(const ggml_tensor * tensor) const {
    if (tensor == nullptr) {
        return "";
    }
    if ((tensor->flags & GGML_TENSOR_FLAG_COMPUTE) || is_kvcache(tensor, nullptr)) {
        // Hash-table slots depend on tensor addresses and differ between contexts.
        // Graph ordinals disambiguate duplicate names while keeping compiled-model
        // ports identical for equivalent graphs in different contexts.
        const auto * node = std::find(m_cgraph->nodes, m_cgraph->nodes + m_cgraph->n_nodes, tensor);
        if (node != m_cgraph->nodes + m_cgraph->n_nodes) {
            return std::string(tensor->name) + "#n" + std::to_string(node - m_cgraph->nodes);
        }
        const auto * leaf = std::find(m_cgraph->leafs, m_cgraph->leafs + m_cgraph->n_leafs, tensor);
        if (leaf != m_cgraph->leafs + m_cgraph->n_leafs) {
            return std::string(tensor->name) + "#l" + std::to_string(leaf - m_cgraph->leafs);
        }
        if (m_cgraph->leafs == nullptr || m_cgraph->n_leafs == 0) {
            // ggml_graph_view has no leaf list. The weight nodes are named by GgmlOvDecoder::get_tensor_name()
            // (create_weight_nodes), so a weight read here takes that name to resolve to its Constant.
            auto weight_name = get_tensor_name(m_cgraph, tensor);
            if (m_model_weights.count(weight_name) != 0) {
                return weight_name;
            }
        }
    }
    if (is_external_view(m_cgraph, tensor, m_naive)) {
        // A VIEW produced by an earlier split enters this graph as an input. Sibling views often share a
        // name (e.g. the s_copy main/extra slices are both " (view)"), so key it by what it selects.
        return external_view_name(tensor);
    }
    return tensor->name;
}

std::string GgmlOvGgufDecoder::external_view_name(const ggml_tensor * tensor) {
    return std::string(tensor->name) + "#v" + tensor->view_src->name + "+" + std::to_string(tensor->view_offs) + "x" +
           std::to_string(ggml_nelements(tensor));
}

ggml_tensor * GgmlOvGgufDecoder::node_input(ggml_tensor * node, int src_idx) const {
    ggml_tensor * src = node->src[src_idx];
    // ggml_cast() records the result as its own CPY destination (src[1] == node); the cast is
    // translated from src[0] and dst_type alone.
    if (src == nullptr || src == node) {
        return nullptr;
    }
    // A full single-slot writeback overwrites the whole cache; name the cache itself as the destination
    // (not a whole-storage VIEW of it) so the frontend rebinds the cache storage to the written value.
    if (src_idx == 1 && node->op == GGML_OP_CPY && is_full_single_slot_writeback(node)) {
        return node->view_src;
    }
    // A plain in-place copy is translated to the whole updated storage (op_case 11); a reader of the copy itself
    // reads the copied value, which is its source when shape and type match.
    if (m_naive && is_plain_inplace_copy(src) && src->src[0]->type == src->type &&
        ggml_are_same_shape(src->src[0], src)) {
        return src->src[0];
    }
    return src;
}

// The destination slot block of every recurrent-state writeback, plus the source window of a conv-state or packed
// GDN rollback write. The active sequences occupy a contiguous slot block [begin, begin + n_seqs) of the cache; these
// offsets move with the batch, so they are fed to the converted model as runtime inputs. Writes into a flat buffer
// (bailingmoe3 conv_states_all, whisper's KV buffers) land at an element offset that moves with the cache head. A
// write that replaces a whole single-slot cache has no offset.
std::map<std::string, GgmlOvGgufDecoder::Writeback> GgmlOvGgufDecoder::collect_writebacks() const {
    std::map<std::string, Writeback> writebacks;
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const ggml_tensor * node = m_cgraph->nodes[i];
        if (node->op != GGML_OP_CPY || node->view_src == nullptr || !is_recurrent_cache(node->view_src) ||
            node->src[1] == nullptr || node->src[1]->op != GGML_OP_VIEW || node->src[1]->view_src != node->view_src ||
            is_full_single_slot_writeback(node)) {
            continue;
        }
        const bool is_conv = is_conv_state_writeback(node);
        const bool is_gdn = node->src[0]->op == GGML_OP_VIEW && node->src[0]->src[0] != nullptr &&
                            node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET;
        const bool is_extra = node->src[0]->op == GGML_OP_GET_ROWS;
        const bool is_gdn_rollback = is_gdn && is_same_shape(node->src[0], node->src[1]);
        const ggml_tensor * dest_view = node->src[1];
        const ggml_tensor * cache = node->view_src;
        const bool is_flat =
            !is_conv && !is_gdn && !is_extra &&
            (is_conv_states_all_tensor(cache) || (cache->ne[1] == 1 && cache->ne[2] == 1 && cache->ne[3] == 1));
        const size_t row_bytes = cache->ne[0] * ggml_type_size(cache->type);
        if (row_bytes == 0 || !(is_conv || is_gdn || is_extra || is_flat)) {
            continue;
        }
        Writeback writeback;
        writeback.slot_begin = is_flat ? static_cast<int64_t>(dest_view->view_offs / ggml_type_size(cache->type)) :
                                         static_cast<int64_t>(dest_view->view_offs / row_bytes);
        if (is_conv) {
            writeback.src_begin = static_cast<int64_t>(node->src[0]->view_offs / node->src[0]->view_src->nb[0]);
        } else if (is_gdn_rollback) {
            writeback.src_begin = static_cast<int64_t>(node->src[0]->view_offs / node->src[0]->view_src->nb[1]);
        }
        writebacks[tensor_ov_name(node)] = writeback;
    }
    return writebacks;
}

void GgmlOvGgufDecoder::on_model_inputs_computed() {
    // Attention reads of a KV cache whose live length and first stream are runtime operands.
    m_node_extra.assign(m_node_info_list.size(), {});
    for (size_t i = 0; i < m_node_info_list.size(); i++) {
        auto description = describe_kv_view(m_node_info_list[i].node);
        if (description.first.empty()) {
            continue;
        }
        m_node_extra[i].kv_view = std::move(description.first);
        m_node_extra[i].kv_view_inputs = std::move(description.second);
        m_runtime_inputs.insert(m_node_extra[i].kv_view_inputs.begin(), m_node_extra[i].kv_view_inputs.end());
    }

    // Recurrent state offsets are runtime information, even for a static-shape model.
    m_writebacks = m_naive ? std::map<std::string, Writeback>{} : collect_writebacks();
    if (!m_naive) {
        if (m_compute_params.cache_rs_reset_idx != -1 && m_model_params.n_rs_slots != 1) {
            m_runtime_inputs.insert("cache_rs_reset_idx");
            m_runtime_inputs.insert("cache_rs_reset_len");
        }
        bool partial_state_writeback = false;
        for (int i = 0; i < m_cgraph->n_nodes; i++) {
            const ggml_tensor * node = m_cgraph->nodes[i];
            const bool is_gdn = node->op == GGML_OP_CPY && node->src[0]->op == GGML_OP_VIEW &&
                                node->src[0]->src[0] != nullptr && node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET;
            partial_state_writeback |=
                node->op == GGML_OP_CPY && node->view_src != nullptr && is_recurrent_cache(node->view_src) &&
                (is_conv_state_writeback(node) || is_gdn) && !is_full_single_slot_writeback(node);
        }
        if (m_is_static && partial_state_writeback) {
            // Valid tokens of a padded static chunk; keeps padding out of the recurrent state.
            m_runtime_inputs.insert("chunk_valid_len");
        }
        for (const auto & [name, writeback] : m_writebacks) {
            m_runtime_inputs.insert("rs_slot_begin_" + name);
            // Only a writeback that copies a moving source window has a source offset.
            if (writeback.src_begin >= 0 && !m_is_static) {
                m_runtime_inputs.insert("rs_src_begin_" + name);
            }
        }
    }

    m_model_input_nodes.clear();
    for (const auto & [name, info] : m_model_inputs) {
        m_model_input_nodes[name] = create_parameter(name, info.type, info.shape);
    }
    for (const auto & name : m_runtime_inputs) {
        m_model_input_nodes[name] = create_parameter(name, ov::element::i64, ov::PartialShape{1});
    }

    // attention_size(_swa) is the key dimension of the KQ mask. Read it from the mask shape inside the model instead
    // of binding it as a runtime input: the GPU plugin then gets the KV slice shapes from shape inference, rather than
    // waiting for the input value on the device, and can keep the fused attention and StatelessKV kernels.
    if (!m_is_static && !m_is_stateful && ggml_openvino_shape_from_mask_enabled()) {
        const auto from_mask = [this](const std::string & name, const std::string & mask) {
            const auto input_it = m_model_input_nodes.find(name);
            const auto mask_it = m_model_input_nodes.find(mask);
            if (input_it == m_model_input_nodes.end() || mask.empty() || mask_it == m_model_input_nodes.end()) {
                return;
            }
            auto mask_shape = std::make_shared<ov::op::v3::ShapeOf>(mask_it->second, ov::element::i64);
            auto key_dim = std::make_shared<ov::op::v8::Gather>(
                mask_shape, ov::op::v0::Constant::create(ov::element::i64, {1}, {3}),
                ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
            key_dim->set_friendly_name(name);
            input_it->second = key_dim;
        };
        from_mask("attention_size", m_compute_params.mask_name);
        from_mask("attention_size_swa", m_compute_params.mask_swa_name);
    }

    // The frontend seeds get_model_inputs() into its tensor map but no weights. This backend already decoded every
    // weight into a ready decompression subgraph at load time (ggml_openvino_*_weight_extra::weight_node), so hand
    // those over instead of having the frontend re-decode raw bytes the backend has overwritten with its layout.
    for (const auto & [weight_name, weight_node] : m_model_weights) {
        if (weight_node != nullptr) {
            m_model_input_nodes[weight_name] = weight_node;
        }
    }
}

void GgmlOvGgufDecoder::on_model_outputs_computed() {
    // The frontend does not write a SCALE or FILL back to its storage: the storage name still resolves to the input
    // (or to nothing, for a view input). The node covers a contiguous range of the storage, so bind the node instead.
    // Model graphs write their recurrent states through the update forms instead.
    if (!m_naive) {
        return;
    }
    std::map<const ggml_tensor *, ggml_tensor *> last_writer;
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        ggml_tensor * node = m_cgraph->nodes[i];
        if (node->view_src != nullptr && is_inplace_op(node)) {
            last_writer[node->view_src] = node;
        }
    }
    for (auto it = m_model_outputs.begin(); it != m_model_outputs.end();) {
        const auto writer = last_writer.find(it->second);
        if (writer == last_writer.end()) {
            ++it;
            continue;
        }
        ggml_tensor * node = writer->second;
        if ((node->op != GGML_OP_SCALE && node->op != GGML_OP_FILL) || is_recurrent_cache(node->view_src) ||
            !ggml_is_contiguous(node) || ggml_nbytes(node) == 0) {
            ++it;
            continue;
        }
        m_model_output_names.erase(it->first);
        it = m_model_outputs.erase(it);
        const auto name = tensor_ov_name(node);
        m_model_outputs[name] = node;
        m_model_output_names.insert(name);
    }
}

std::optional<int64_t> GgmlOvGgufDecoder::get_runtime_input_value(const std::string & name) const {
    if (name == "cache_rs_reset_idx") {
        return std::max(0, m_compute_params.cache_rs_reset_idx);
    }
    if (name == "cache_rs_reset_len") {
        // A step without a reset must not reuse the previous step's reset range.
        return m_compute_params.cache_rs_reset_idx < 0 ? 0 : m_compute_params.cache_rs_reset_len;
    }
    // KV-cache reads (see describe_kv_view).
    if (name == "attention_size") {
        return m_compute_params.attention_size;
    }
    if (name == "attention_size_swa") {
        return m_compute_params.attention_size_swa;
    }
    if (name == "seq_active_start") {
        return m_compute_params.seq_active_start;
    }
    if (name == "chunk_valid_len") {
        // Static prefill rebinds this per chunk (see get_ov_input_tensor_static_prefill).
        return get_static_n_tokens();
    }
    if (name == "swa_window") {
        // Stateful sliding-window mask (see rewrite_stateful_masks). An unknown window keeps every cached
        // position, which matches ggml as long as the context still fits in the window.
        return m_compute_params.swa_window > 0 ? m_compute_params.swa_window : std::numeric_limits<int32_t>::max();
    }
    const auto writeback = [this](const std::string & node_name) -> const Writeback * {
        const auto it = m_writebacks.find(node_name);
        return it == m_writebacks.end() ? nullptr : &it->second;
    };
    const std::string slot_prefix = "rs_slot_begin_";
    const std::string src_prefix = "rs_src_begin_";
    if (name.compare(0, slot_prefix.size(), slot_prefix) == 0) {
        if (const auto * w = writeback(name.substr(slot_prefix.size()))) {
            return w->slot_begin;
        }
    } else if (name.compare(0, src_prefix.size(), src_prefix) == 0) {
        if (const auto * w = writeback(name.substr(src_prefix.size()))) {
            return w->src_begin;
        }
    }
    return std::nullopt;
}

void GgmlOvGgufDecoder::add_extra_inputs() {
    m_model_extra_inputs.clear();
    if (m_naive) {
        return;
    }
    // The offsets move with the batch; read them from the graph being computed.
    m_writebacks = collect_writebacks();
    const auto add = [this](const std::string & name, const ov::element::Type & type, int64_t value) {
        m_model_extra_inputs[name] = {type, ov::Shape{1}, value, /*is_parameter=*/true, {}, -1};
    };
    for (const auto & name : m_runtime_inputs) {
        // A name without a value here is not an input of the converted model either: binding it fails loudly.
        if (const auto value = get_runtime_input_value(name)) {
            add(name, ov::element::i64, *value);
        }
    }
    if (m_is_stateful) {
        // Added to the converted model by GGUFMakeStateful to reorder the past KV state; ggml decodes a single beam.
        add("beam_idx", ov::element::i32, 0);
        // Added by rewrite_stateful_masks to the models with a sliding-window mask.
        if (!m_model_params.swa_layers.empty()) {
            add("swa_window", ov::element::i64, *get_runtime_input_value("swa_window"));
        }
    }
}

void GgmlOvGgufDecoder::before_infer(ggml_cgraph * cgraph) const {
    if (m_model_params.n_rs_slots != 1 || m_compute_params.cache_rs_reset_len <= 0) {
        return;
    }
    GGML_ASSERT(m_compute_params.cache_rs_reset_idx == 0 && m_compute_params.cache_rs_reset_len == 1);

    std::set<ggml_backend_buffer_t> buffers;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        auto * node = cgraph->nodes[i];
        if (is_recurrent_state_reset(node) && node->view_src->ne[1] == 1 && node->view_src->buffer != nullptr) {
            buffers.insert(node->view_src->buffer);
        }
    }
    for (auto * buffer : buffers) {
        ggml_backend_buffer_clear(buffer, 0);
    }
}

void GgmlOvGgufDecoder::clear_model_weights() {
    // The pre-built weight nodes are also seeded into m_model_input_nodes for the frontend; drop them there too, or
    // a cached decoder keeps every weight alive.
    for (const auto & [weight_name, weight_node] : m_model_weights) {
        m_model_input_nodes.erase(weight_name);
    }
    GgmlOvDecoder::clear_model_weights();
}

void GgmlOvGgufDecoder::visit_subgraph(
    std::function<void(std::shared_ptr<ov::frontend::gguf::GgufDecoder>)> node_visitor) const {
    // Copy the decoder's (heavy) model-scope state once, then rebind it to each node by advancing m_node_idx. The
    // frontend consumes the bound decoder synchronously and never retains it past the call, so a single reused
    // instance is safe, and the walk stays O(n_nodes) instead of copying every map per node.
    auto decoder = std::make_shared<GgmlOvGgufDecoder>(*this);
    for (int node_idx = 0; node_idx < m_cgraph->n_nodes; node_idx++) {
        decoder->m_node_idx = node_idx;
        node_visitor(decoder);
    }
}

ov::PartialShape GgmlOvGgufDecoder::get_input_shape(const std::string & name) const {
    OPENVINO_ASSERT(m_node_idx >= 0, "GGUF decoder: node accessor called at model scope");
    // Static ggml shape metadata; the OpenVINO tensors carry the dynamic extents of the model Parameters.
    return ov::PartialShape(get_shape(m_node_info_list[m_node_idx].node_inputs.at(name)));
}

int64_t GgmlOvGgufDecoder::get_input_view_element_offset(const std::string & name) const {
    if (m_node_idx < 0) {
        return 0;
    }
    const auto * view = m_node_info_list[m_node_idx].node_inputs.at(name);
    if (view->op != GGML_OP_VIEW) {
        return 0;
    }
    return static_cast<int64_t>(view->view_offs / ggml_type_size(view->type));
}

size_t GgmlOvGgufDecoder::get_input_size() const {
    if (m_node_idx >= 0) {
        return get_input_names(m_node_idx).size();
    }
    return m_model_input_nodes.size();
}

std::vector<std::string> GgmlOvGgufDecoder::get_input_names() const {
    OPENVINO_ASSERT(m_node_idx >= 0, "GGUF decoder: node accessor called at model scope");
    return get_input_names(m_node_idx);
}

ov::PartialShape GgmlOvGgufDecoder::get_output_shape() const {
    OPENVINO_ASSERT(m_node_idx >= 0, "GGUF decoder: node accessor called at model scope");
    // Static like get_input_shape; shape polymorphism is carried by the dynamic Parameters.
    return ov::PartialShape(get_shape(m_node_info_list[m_node_idx].node));
}

std::vector<std::string> GgmlOvGgufDecoder::get_output_names() const {
    OPENVINO_ASSERT(m_node_idx >= 0, "GGUF decoder: node accessor called at model scope");
    return {m_node_info_list[m_node_idx].node_name};
}

const std::string & GgmlOvGgufDecoder::get_op_type() const {
    if (m_node_idx >= 0) {
        return m_node_info_list[m_node_idx].node_op_type;
    }
    static const std::string unknown_op = "UNKNOWN_GGML_OP";
    return unknown_op;
}

const std::string & GgmlOvGgufDecoder::get_op_name() const {
    if (m_node_idx >= 0) {
        return m_node_info_list[m_node_idx].node_name;
    }
    static const std::string model_scope = "ggml_cgraph";
    return m_node_info_list.empty() ? model_scope : m_node_info_list.front().node_name;
}

int GgmlOvGgufDecoder::compute_op_case(const ggml_tensor * node) const {
    int op_case = 0;
    switch (node->op) {
    case GGML_OP_RESHAPE: {
        if (m_naive) {
            break;
        }
        auto * src = node->src[0];
        // Identify recurrent sequence reshapes before size checks, which are ambiguous for one token.
        bool recurrent_sequence = false;
        for (int i = 0; i < m_cgraph->n_nodes && !recurrent_sequence; ++i) {
            const auto * consumer = m_cgraph->nodes[i];
            if (consumer->op == GGML_OP_MUL_MAT_ID && consumer->src[1] == node) {
                return 1;
            } else if (consumer->op == GGML_OP_SSM_CONV) {
                const auto * concat = consumer->src[0];
                if (concat->op == GGML_OP_CONCAT) {
                    const auto * transposed = concat->src[1];
                    recurrent_sequence = transposed->op == GGML_OP_TRANSPOSE && transposed->src[0] == node;
                }
            } else if (consumer->op == GGML_OP_UNARY && ggml_get_unary_op(consumer) == GGML_UNARY_OP_SOFTPLUS) {
                const auto * biased = consumer->src[0];
                recurrent_sequence = biased->op == GGML_OP_ADD && biased->src[0] == node;
            }
        }
        if (recurrent_sequence && node->ne[0] == src->ne[0] && node->ne[3] == 1) {
            return 6;
        }
        if (node->ne[0] == src->ne[0] && node->ne[2] == 1 && node->ne[3] == 1) {
            return 5;
        }
        if (src->op == GGML_OP_RESHAPE && src->src[0]->ne[0] == node->ne[0] && src->src[0]->ne[1] == node->ne[1]) {
            op_case = 4;
        } else if (node->ne[0] * node->ne[1] == src->ne[0]) {
            op_case = 1;
        } else if (src->ne[0] * src->ne[1] == node->ne[0]) {
            op_case = 2;
            if (src->ne[2] * src->ne[3] == node->ne[1]) {
                op_case = 5;
            }
        } else if (node->ne[0] == 1 && src->ne[0] * src->ne[1] * src->ne[2] == node->ne[1]) {
            op_case = 3;
        }
        break;
    }
    case GGML_OP_RMS_NORM: {
        if (node->src[0]->op == GGML_OP_VIEW) {
            if (is_same_shape(node->src[0]->src[0], node->src[0])) {
                op_case = 1;
            } else if (!m_model_params.has_rs_rollback && node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                // GDN attention is routed directly to this VIEW by get_output_names().
                op_case = 3;
            } else if (node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                op_case = 2;
            }
        }
        break;
    }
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
        if (node->src[0]->op == GGML_OP_VIEW) {
            if (node->src[0]->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                if (!m_model_params.has_rs_rollback) {
                    // op_case 7 replaces a single-slot cache; op_case 10 writes native GDN state
                    // into an active range of a larger non-rollback cache.
                    op_case = is_full_single_slot_writeback(node) ? 7 : 10;
                } else {
                    op_case = 1;
                }
            } else if (GgmlOvGgufDecoder::is_conv_state_writeback(node)) {
                op_case = is_full_single_slot_writeback(node) ? 8 : 2;
                break;
            } else if (is_conv_states_all_tensor(node->view_src) && node->src[1] != nullptr &&
                       node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src == node->view_src) {
                op_case = 4;
                break;
            } else if (node->src[0]->src[0]->op == GGML_OP_GET_ROWS && node->src[1] != nullptr &&
                       node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr &&
                       is_recurrent_cache(node->src[1]->view_src) && node->src[1]->view_src->ne[1] == 1) {
                // defrag remainder writeback of a single-slot cache, taken from a view of the one gather of
                // all states (see build_rs)
                op_case = 9;
            }
        } else if (node->src[0]->op == GGML_OP_GET_ROWS && node->src[1] != nullptr &&
                   node->src[1]->op == GGML_OP_VIEW && node->src[1]->view_src != nullptr &&
                   is_recurrent_cache(node->src[1]->view_src)) {
            // s_copy defrag remainder writeback: gathered extra state rows copied back into the cache
            op_case = node->src[1]->view_src->ne[1] == 1 ? 9 : 3;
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
            }
        }
        // op_case 11 (naive graphs): other contiguous copy into its storage, written as a flat update of the
        // storage. Naive graphs have no runtime slot inputs, so a GDN state copy into a multi-slot cache (op_case 10)
        // is one too.
        if (m_naive && (op_case == 0 || op_case == 10) && is_plain_inplace_copy(node)) {
            op_case = 11;
        }
        break;
    }
    case GGML_OP_SCALE:
    case GGML_OP_FILL: {
        if ((node->op == GGML_OP_SCALE || is_recurrent_state_reset(node)) && node->view_src &&
            node->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
            op_case = node->view_src->ne[1] == 1 ? 2 : 1;
        }
        break;
    }
    default:
        break;
    }
    return op_case;
}

bool GgmlOvGgufDecoder::is_external_view(const ggml_cgraph * cgraph, const ggml_tensor * tensor, bool naive) {
    if (cgraph == nullptr || tensor == nullptr || tensor->op != GGML_OP_VIEW || tensor->view_src == nullptr) {
        return false;
    }
    const auto nodes_end = cgraph->nodes + cgraph->n_nodes;
    if (std::find(cgraph->nodes, nodes_end, tensor) != nodes_end) {
        return false;
    }
    const ggml_tensor * root = tensor;
    while (root->op == GGML_OP_VIEW && root->src[0] != nullptr) {
        root = root->src[0];
    }
    // A view of the KV cache is read through describe_kv_view. A naive (single-op) graph has no KV cache: its
    // sources sit in an ANY-usage buffer like one, but a view computed by an earlier graph is an input of its own.
    if (!naive && is_kvcache(root, nullptr)) {
        return false;
    }
    const auto leafs_end = cgraph->leafs + cgraph->n_leafs;
    return std::find(cgraph->nodes, nodes_end, root) == nodes_end &&
           std::find(cgraph->leafs, leafs_end, root) == leafs_end;
}

std::vector<std::string> GgmlOvGgufDecoder::get_input_names(int node_idx) const {
    const auto & info = m_node_info_list[node_idx];
    const auto * node = info.node;
    auto inputs = info.node_inputs_names;
    if ((node->op == GGML_OP_SCALE || is_recurrent_state_reset(node)) && info.node_op_case == 1 &&
        is_runtime_input("cache_rs_reset_idx")) {
        inputs[0] = tensor_ov_name(node->view_src);
        inputs.push_back("cache_rs_reset_idx");
        inputs.push_back("cache_rs_reset_len");
    } else if (node->op == GGML_OP_CPY && info.node_op_case >= 1 && info.node_op_case <= 3 &&
               is_runtime_input("rs_slot_begin_" + info.node_name)) {
        if (info.node_op_case == 1 || info.node_op_case == 2) {
            inputs[0] = tensor_ov_name(node->src[0]->src[0]);
        }
        inputs[1] = tensor_ov_name(node->view_src);
        inputs.push_back("rs_slot_begin_" + info.node_name);
        if (info.node_op_case == 2) {
            // A padded static chunk's conv window ends at its last valid token.
            inputs.push_back(m_is_static ? std::string("chunk_valid_len") : "rs_src_begin_" + info.node_name);
        }
    } else if (node->op == GGML_OP_GATED_DELTA_NET && is_runtime_input("chunk_valid_len")) {
        inputs.push_back("chunk_valid_len");
    } else if (node->op == GGML_OP_CPY &&
               ((info.node_op_case >= 4 && info.node_op_case <= 6) || info.node_op_case == 11)) {
        // Flat-buffer writes (conv_states_all, whisper KV): update the whole buffer from a runtime element offset.
        inputs[1] = tensor_ov_name(node->view_src);
        if (is_runtime_input("rs_slot_begin_" + info.node_name)) {
            inputs.push_back("rs_slot_begin_" + info.node_name);
        }
    }
    const auto & extra = m_node_extra[node_idx];
    inputs.insert(inputs.end(), extra.kv_view_inputs.begin(), extra.kv_view_inputs.end());
    return inputs;
}

ov::Any GgmlOvGgufDecoder::get_attribute(const std::string & name) const {
    const ggml_tensor * node = m_node_idx >= 0 ? m_node_info_list[m_node_idx].node : nullptr;
    if (name == "rope_config") {
        return rope_config_from_params(
            node != nullptr && node->op == GGML_OP_ROPE ? node->op_params : m_model_params.rope_params,
            m_model_params.mixed_rope_params);
    }
    if (name == "swa_window_size") {
        return m_compute_params.swa_window;
    }
    if (node == nullptr) {
        return ov::Any{};
    }
    const int op_case = m_node_info_list[m_node_idx].node_op_case;

    const bool recurrent_copy = node->op == GGML_OP_CPY && op_case >= 1 && op_case <= 3 &&
                                is_runtime_input("rs_slot_begin_" + m_node_info_list[m_node_idx].node_name);
    switch (node->op) {
    case GGML_OP_NONE: {
        if (name == "data" || name == "quant_type") {
            const auto node_name = tensor_ov_name(node);
            if (m_model_weights.find(node_name) != m_model_weights.end()) {
                if (name == "data") {
                    const size_t nbytes = ggml_nbytes(node);
                    return ov::Tensor(ov::element::u8, ov::Shape{nbytes}, node->data);
                }
                return std::string(ggml_type_name(node->type));
            }
        }
        break;
    }

    case GGML_OP_SCALE:
        if (name == "axis" && op_case == 1 && is_runtime_input("cache_rs_reset_idx")) {
            return int64_t{2};
        }
        if (name == "scale") {
            return op_param_float(node, 0);
        }
        if (name == "bias") {
            return op_param_float(node, 1);
        }
        break;

    case GGML_OP_CPY:
        // A full single-slot recurrent-state writeback (op_case 7: GDN state, 8: conv state) replaces the
        // whole flat cache; it is expressed as an update at offset 0 so the cache storage is rebound.
        if (name == "axis") {
            if (recurrent_copy) {
                return int64_t{2};
            }
            if ((op_case >= 4 && op_case <= 8) || op_case == 11) {
                return int64_t{3};
            }
        }
        if (name == "flat_destination" && op_case == 11) {
            return true;
        }
        if (name == "destination_offset" && ((op_case >= 4 && op_case <= 6) || op_case == 11)) {
            return static_cast<int64_t>(node->view_offs / ggml_type_size(node->type));
        }
        if (name == "destination_offset" && (op_case == 7 || op_case == 8)) {
            return int64_t{0};
        }
        if (name == "source_slice" && recurrent_copy) {
            if (op_case == 1) {
                // The state tail of the GATED_DELTA_NET result holds exactly the copied elements, in rows
                // of the result's packed width (S_v * H).
                const ggml_tensor * gdn = node->src[0]->src[0];
                OPENVINO_ASSERT(gdn->ne[0] > 0 && ggml_nelements(node) % gdn->ne[0] == 0,
                                "GDN copy must cover whole packed rows");
                return std::vector<int64_t>{2, -ggml_nelements(node) / gdn->ne[0], -1};
            }
            if (op_case == 2) {
                return std::vector<int64_t>{3, 0, node->src[0]->ne[0]};
            }
        }
        if (name == "reshape_target") {
            if (recurrent_copy && op_case <= 2) {
                return std::vector<int64_t>{1, 1, -1, node->ne[0]};
            }
            if ((op_case >= 4 && op_case <= 8) || op_case == 11) {
                return std::vector<int64_t>{1, 1, 1, -1};
            }
        }
        break;

    case GGML_OP_RESHAPE:
        if (name == "reshape_target") {
            const auto shape = get_shape(node);
            std::vector<int64_t> target(shape.begin(), shape.end());
            const int dynamic_dim = m_naive ? -1 : get_op_dynamic_dim(m_node_idx);
            if (dynamic_dim >= 0) {
                target[GGML_MAX_DIMS - 1 - dynamic_dim] = -1;
            }
            // The op_case axis is inferred unless the dynamic axis already is (a Reshape takes one -1).
            const bool has_inferred = dynamic_dim >= 0;
            if (op_case == 1) {
                target[0] = 0;
                if (!has_inferred) {
                    target[1] = -1;
                }
            } else if (op_case == 2) {
                target[0] = 0;
                if (!has_inferred) {
                    target[2] = -1;
                }
            }
            return target;
        }
        if (name == "special_zero") {
            return op_case == 1 || op_case == 2;
        }
        break;

    case GGML_OP_CONT:
        if (name == "cont_reshape" && !ggml_are_same_shape(node, node->src[0])) {
            const auto shape = get_shape(node);
            std::vector<int64_t> target(shape.begin(), shape.end());
            const int dynamic_dim = m_naive ? -1 : get_op_dynamic_dim(m_node_idx);
            if (dynamic_dim >= 0) {
                target[GGML_MAX_DIMS - 1 - dynamic_dim] = -1;
            }
            return target;
        }
        [[fallthrough]];
    case GGML_OP_VIEW:
        if (name == "kv_view" && !m_node_extra[m_node_idx].kv_view.empty()) {
            return m_node_extra[m_node_idx].kv_view;
        }
        if (name == "view_slice" || name == "view_reshape") {
            auto description = describe_view(node, name == "view_reshape");
            if (!description.empty()) {
                return description;
            }
        }
        if (name == "output_dynamic_axis") {
            const int axis = m_naive ? -1 : get_op_dynamic_dim(m_node_idx);
            return axis < 0 ? -1 : GGML_MAX_DIMS - 1 - axis;
        }
        break;

    case GGML_OP_ROPE:
        if (name == "rope_mode") {
            switch (node->op_params[2]) {
            case GGML_ROPE_TYPE_NORMAL:
                return std::string("normal");
            case GGML_ROPE_TYPE_NEOX:
                return std::string("neox");
            case GGML_ROPE_TYPE_IMROPE:
                return std::string("imrope");
            case GGML_ROPE_TYPE_MROPE:
                return std::string("mrope");
            case GGML_ROPE_TYPE_VISION:
                return std::string("vision");
            default:
                throw std::runtime_error("Unsupported GGML RoPE mode: " + std::to_string(node->op_params[2]));
            }
        }
        if (name == "rope_offset") {
            return static_cast<int64_t>(node->op_params[15]);
        }
        break;

    case GGML_OP_RMS_NORM:
    case GGML_OP_NORM:
    case GGML_OP_L2_NORM:
        if (name == "eps") {
            return op_param_float(node, 0);
        }
        break;

    case GGML_OP_SOFT_MAX:
        if (name == "scale") {
            return op_param_float(node, 0);
        }
        if (name == "max_bias") {
            return op_param_float(node, 1);
        }
        break;

    case GGML_OP_FLASH_ATTN_EXT:
        if (name == "scale") {
            return op_param_float(node, 0);
        }
        if (name == "max_bias") {
            return op_param_float(node, 1);
        }
        if (name == "kq_soft_cap") {
            return op_param_float(node, 2);
        }
        if (name == "has_mask") {
            return node->src[3] != nullptr;
        }
        // Stateful graphs keep the fused SDPA, which the stateful-SDPA fusion expects.
        if (name == "manual_gqa_attention") {
            return !m_is_stateful && ggml_openvino_manual_gqa_enabled();
        }
        // Fold a small attention scale into Q (see ggml_openvino_scale_reorder_enabled).
        if (name == "prescale_q") {
            return ggml_openvino_scale_reorder_enabled();
        }
        break;

    case GGML_OP_GLU:
        // GLU family (SWIGLU / GEGLU / SWIGLU_OAI): op_params[1]=swapped, [2]=alpha, [3]=limit.
        if (name == "swapped") {
            return node->op_params[1] != 0;
        }
        if (name == "glu_alpha") {
            return op_param_float(node, 2);
        }
        if (name == "glu_limit") {
            return op_param_float(node, 3);
        }
        break;

    case GGML_OP_ARGSORT:
        if (name == "sort_order") {
            return node->op_params[0];
        }
        break;

    case GGML_OP_CLAMP:
        if (name == "clamp_min") {
            return op_param_float(node, 0);
        }
        if (name == "clamp_max") {
            return op_param_float(node, 1);
        }
        break;

    case GGML_OP_CONCAT:
        if (name == "concat_axis") {
            return node->op_params[0];
        }
        break;

    case GGML_OP_FILL:
        if (is_recurrent_state_reset(node)) {
            // presented to the frontend as SCALE by 0 on the cache view
            if (name == "axis" && op_case == 1 && is_runtime_input("cache_rs_reset_idx")) {
                return int64_t{2};
            }
            if (name == "scale" || name == "bias") {
                return 0.0f;
            }
            break;
        }
        if (name == "fill_value") {
            return op_param_float(node, 0);
        }
        break;

    case GGML_OP_TOP_K:
        if (name == "k") {
            return static_cast<int64_t>(node->ne[0]);
        }
        break;

    case GGML_OP_REPEAT:
        if (name == "repeats") {
            OPENVINO_ASSERT(node->src[0] != nullptr, "REPEAT requires a source operand");
            const auto input_shape = get_shape(node->src[0]);
            const auto output_shape = get_shape(node);
            std::vector<int64_t> repeats(input_shape.size(), 1);
            for (size_t axis = 0; axis < repeats.size(); ++axis) {
                OPENVINO_ASSERT(input_shape[axis] > 0 && output_shape[axis] % input_shape[axis] == 0,
                                "REPEAT output dimensions must be integer multiples of the input dimensions");
                repeats[axis] = static_cast<int64_t>(output_shape[axis] / input_shape[axis]);
            }
            return repeats;
        }
        break;

    case GGML_OP_PERMUTE:
        if (name == "perm") {
            return permute_order_from_params(node->op_params);
        }
        break;

    case GGML_OP_IM2COL:
        if (name == "im2col_params") {
            return std::vector<int32_t>(node->op_params, node->op_params + 7);
        }
        break;

    case GGML_OP_IM2COL_3D:
        if (name == "im2col_params") {
            return std::vector<int32_t>(node->op_params, node->op_params + 10);
        }
        break;

    case GGML_OP_CONV_2D:
    case GGML_OP_CONV_2D_DW:
        if (name == "conv_params") {
            return std::vector<int64_t>(node->op_params, node->op_params + 6);
        }
        break;

    case GGML_OP_CONV_TRANSPOSE_1D:
        if (name == "conv_params") {
            return std::vector<int64_t>(node->op_params, node->op_params + 3);
        }
        break;

    case GGML_OP_CONV_TRANSPOSE_2D:
        if (name == "conv_params") {
            return std::vector<int64_t>(node->op_params, node->op_params + 1);
        }
        break;

    case GGML_OP_CONV_3D:
        if (name == "conv_params") {
            return std::vector<int64_t>(node->op_params, node->op_params + 12);
        }
        break;

    case GGML_OP_UPSCALE:
        if (name == "interpolation_mode") {
            return node->op_params[0];
        }
        if (name == "upscale_sizes") {
            return std::vector<int64_t>{node->ne[1], node->ne[0]};
        }
        break;

    case GGML_OP_PAD:
        if (name == "pad_params") {
            return std::vector<int32_t>(node->op_params, node->op_params + 8);
        }
        if (name == "pad_circular") {
            return node->op_params[8] != 0;
        }
        break;

    case GGML_OP_TRI:
        if (name == "tri_type") {
            return node->op_params[0];
        }
        break;

    case GGML_OP_POOL_2D:
        // {op, k0, k1, s0, s1, p0, p1}
        if (name == "pool_params") {
            return std::vector<int32_t>(node->op_params, node->op_params + 7);
        }
        break;

    case GGML_OP_ROLL:
        if (name == "roll_shifts") {
            return std::vector<int32_t>(node->op_params, node->op_params + 4);
        }
        break;

    case GGML_OP_SET:
        if (name == "set_offset_elems") {
            return static_cast<int64_t>(static_cast<size_t>(reinterpret_cast<const uint32_t *>(node->op_params)[3]) /
                                        ggml_type_size(node->type));
        }
        break;

    default:
        break;
    }

    if (name == "output_type" || name == "dst_type") {
        return get_ov_type(node);
    }
    if (name == "is_swa") {
        if (auto layer = extract_layer_from_name(node->name); layer.has_value()) {
            return is_swa_layer(layer.value()) != 0;
        }
        return false;
    }
    if (name == "view_offset_bytes") {
        size_t offset = node->view_offs;
        if (node->op == GGML_OP_VIEW) {
            // view_offs is relative to the storage root; op_params retains the src[0]-relative offset.
            memcpy(&offset, node->op_params, sizeof(offset));
        }
        return static_cast<int64_t>(offset);
    }
    if (name == "view_input_strides" && node->src[0] != nullptr) {
        return std::vector<int64_t>{(int64_t) node->src[0]->nb[0], (int64_t) node->src[0]->nb[1],
                                    (int64_t) node->src[0]->nb[2], (int64_t) node->src[0]->nb[3]};
    }
    if (name == "view_output_strides") {
        return std::vector<int64_t>{(int64_t) node->nb[0], (int64_t) node->nb[1], (int64_t) node->nb[2],
                                    (int64_t) node->nb[3]};
    }
    if (name == "input_ggml_shape" && node->src[0] != nullptr) {
        return get_shape(node->src[0]);
    }
    if (name == "gdn_state_slots" && node->op == GGML_OP_GATED_DELTA_NET) {
        return static_cast<int64_t>(node->op_params[0]);
    }
    if (name == "force_ref") {
        return false;
    }
    return ov::Any{};
}

std::vector<int64_t> GgmlOvGgufDecoder::describe_view(const ggml_tensor * node, bool reshape) const {
    const ggml_tensor * src = node->src[0];
    if (node->op != GGML_OP_VIEW || src == nullptr) {
        return {};
    }
    size_t offset = 0;
    memcpy(&offset, node->op_params, sizeof(offset));  // relative to src[0]
    const int dynamic_src = [&] {
        auto it = m_node_dynamic_dims.find(const_cast<ggml_tensor *>(src));
        return m_naive || it == m_node_dynamic_dims.end() ? -1 : it->second;
    }();

    // GATED_DELTA_NET packs [attention rows | recurrent-state rows] along ggml axis 1. The attention
    // view keeps everything ahead of the trailing state rows, whose count is fixed while the token
    // count is not; the state view is that fixed-size tail.
    if (src->op == GGML_OP_GATED_DELTA_NET) {
        // ggml_gated_delta_net: K snapshot slots (op_params[0]) of S_v rows per sequence.
        const int64_t state_rows = static_cast<int64_t>(src->op_params[0]) * src->src[2]->ne[0] * src->src[2]->ne[3];
        if (offset == 0) {
            // [n_seqs, tokens, heads, head_size]; n_seqs is fixed for the converted model (can_reuse_for).
            if (reshape) {
                return {node->ne[3], -1, node->ne[1], node->ne[0]};
            }
            return {2, 0, -state_rows};
        }
        if (reshape) {
            return {node->ne[3], node->ne[2], node->ne[1], node->ne[0]};
        }
        return {2, -state_rows, state_rows};
    }

    // A pure slice: same strides as the source and exactly one axis shortened. Expressing it as an
    // explicit slice keeps a dynamic source axis dynamic, which the strided fallback cannot do.
    if (reshape) {
        return {};
    }
    int axis = -1;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (node->nb[i] != src->nb[i]) {
            return {};
        }
        if (node->ne[i] != src->ne[i]) {
            if (axis != -1) {
                return {};
            }
            axis = i;
        }
    }
    if (axis == -1 || ggml_is_quantized(src->type) || node->nb[axis] == 0 || offset % node->nb[axis] != 0) {
        return {};
    }
    int64_t start = static_cast<int64_t>(offset / node->nb[axis]);
    const int64_t length = node->ne[axis];
    // Anything inside the offset must be a whole number of steps along the sliced axis only.
    if (start + length > src->ne[axis] || offset >= node->nb[axis] * static_cast<size_t>(src->ne[axis])) {
        return {};
    }
    if (dynamic_src == axis && start > 0) {
        // A window of the dynamic axis is only expressible when it ends at the axis end.
        if (start + length != src->ne[axis]) {
            return {};
        }
        start = -length;
    }
    return {GGML_MAX_DIMS - 1 - axis, start, length};
}

std::pair<std::vector<int64_t>, std::vector<std::string>> GgmlOvGgufDecoder::describe_kv_view(
    const ggml_tensor * node) const {
    if (m_naive || m_is_static || m_is_stateful || node->op != GGML_OP_VIEW) {
        return {};
    }
    const ggml_tensor * cache = node->src[0];
    if (cache == nullptr || cache->op != GGML_OP_NONE || cache->view_src != nullptr || !is_kvcache(cache, nullptr) ||
        ggml_is_quantized(cache->type)) {
        return {};
    }
    // Only attention reads qualify; recurrent state caches share the buffer type but are read by
    // SCALE / CPY / GET_ROWS.
    bool consumed = false;
    bool masked_attention = false;
    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        const ggml_tensor * user = m_cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (user->src[j] != node) {
                continue;
            }
            if (user->op != GGML_OP_PERMUTE && user->op != GGML_OP_FLASH_ATTN_EXT && user->op != GGML_OP_MUL_MAT) {
                return {};
            }
            consumed = true;
            masked_attention |= user->op == GGML_OP_FLASH_ATTN_EXT && user->src[3] != nullptr;
        }
    }
    if (!consumed) {
        return {};
    }

    size_t offset = 0;
    memcpy(&offset, node->op_params, sizeof(offset));  // relative to src[0]
    const int64_t es = static_cast<int64_t>(ggml_type_size(cache->type));
    const int64_t * ne = node->ne;
    const size_t * nb = node->nb;
    const auto bytes = [&](int64_t elements) {
        return static_cast<size_t>(elements * es);
    };

    if (cache->ne[1] == 1 && cache->ne[2] == 1 && cache->ne[3] == 1) {
        if (ne[3] != 1 || nb[0] != bytes(1) || nb[2] != bytes(ne[0]) || nb[1] % es != 0) {
            return {};
        }
        const int64_t width = static_cast<int64_t>(nb[1]) / es;
        if (width != ne[0] * ne[2] || offset % bytes(width) != 0 || cache->ne[0] % width != 0) {
            return {};
        }
        std::vector<int64_t> d{1, width, ne[2], ne[0], 1, static_cast<int64_t>(offset / bytes(width)),
                               0, 0,     2,     1,     3, ne[1]};
        // Self-attention grows with the decoded tokens; cross-attention reads the fixed encoder length.
        if (masked_attention && m_compute_params.attention_size == ne[1]) {
            return {d, {"attention_size"}};
        }
        return {d, {}};
    }

    const int64_t width = cache->ne[0];
    const int64_t cells = cache->ne[1];
    const int64_t streams = cache->ne[2];
    const size_t stream_bytes = bytes(width * cells);
    if (cache->ne[3] != 1 || offset % stream_bytes != 0 || (ne[3] != 1 && nb[3] != stream_bytes)) {
        return {};
    }
    std::vector<int64_t> d;
    int64_t length = 0;
    if (nb[0] == bytes(1) && nb[1] == bytes(ne[0]) && nb[2] == bytes(width) && ne[0] * ne[1] <= width &&
        ne[2] <= cells) {
        d = {streams, width, ne[1], ne[0], ne[3], 0, 0, 0, 1, 2, 3, ne[2]};
        length = ne[2];
    } else if (nb[0] == bytes(1) && nb[2] == bytes(cells) && nb[1] == bytes(ne[2] * cells) && ne[1] * ne[2] <= width &&
               ne[0] <= cells) {
        d = {streams, width, ne[1], ne[2], ne[3], 0, 1, 0, 3, 2, 1, ne[0]};
        length = ne[0];
    } else {
        return {};
    }
    const int64_t first_stream = static_cast<int64_t>(offset / stream_bytes);
    if (streams > 1 && first_stream != m_compute_params.seq_active_start) {
        return {};
    }
    const auto layer = extract_layer_from_name(cache->name);
    const bool swa = layer.has_value() && is_swa_layer(layer.value());
    const int live_length = swa ? m_compute_params.attention_size_swa : m_compute_params.attention_size;
    // The live length must be the runtime value the mask describes; a fixed length would be frozen into a
    // model that is reused across decode steps, so leave such a view to the generic path.
    if (live_length != length) {
        return {};
    }
    std::vector<std::string> inputs{swa ? "attention_size_swa" : "attention_size"};
    if (streams > 1) {
        inputs.push_back("seq_active_start");
    }
    return {d, inputs};
}

// The dynamic-axis propagation the frontend's translators were built against. It differs from the core's (which
// follows the in-tree translator's output layouts, e.g. for GATED_DELTA_NET and CONCAT), and the frontend derives
// slice and reshape attributes from it (describe_view, "reshape_target", "output_dynamic_axis").
void GgmlOvGgufDecoder::compute_node_dynamic_dims() {
    auto visit_node = [&](auto && self, ggml_tensor * node) -> void {
        if (!node) {
            return;
        }

        if (node->op == GGML_OP_CPY) {
            m_node_dynamic_dims[node] = -1;
        }

        if (m_node_dynamic_dims.count(node)) {
            return;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            ggml_tensor * src = node->src[i];
            if (src == nullptr) {
                continue;
            }
            struct ggml_tensor * root_src = nullptr;
            // if (src->org_src) {
            //     root_src = src->org_src;
            // }
            if (root_src) {
                if (is_inp_tok(root_src, node) || is_inp_pos(root_src, node) || is_output_idx(root_src, node)) {
                    m_node_dynamic_dims[root_src] = 0;
                    m_node_dynamic_dims[src] = m_node_dynamic_dims[root_src];
                    continue;
                }
                self(self, root_src);
                m_node_dynamic_dims[src] = m_node_dynamic_dims[root_src];
            } else {
                if (is_inp_tok(src, node) || is_inp_pos(src, node) || is_output_idx(src, node)) {
                    m_node_dynamic_dims[src] = 0;
                    continue;
                }
                if (is_inp_scale_rows(src, node)) {
                    m_node_dynamic_dims[src] = 1;
                    continue;
                }
                if (node->op == GGML_OP_VIEW && src->op == GGML_OP_NONE && is_kvcache(src, node) && src->ne[1] > 1 &&
                    !m_model_is_splitted) {
                    m_node_dynamic_dims[src] = 1;
                    continue;
                }
                self(self, src);
            }
        }
        switch (node->op) {
        case GGML_OP_NONE:
            m_node_dynamic_dims[node] = -1;
            break;
        case GGML_OP_GET_ROWS:
            // out.ne = {src0.ne[0], idx.ne[0], idx.ne[1], idx.ne[2]}: index axis d lands on output axis d + 1.
            // A dynamic src0 only changes which rows exist, never the output extent.
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                const int idx_dyn = m_node_dynamic_dims[node->src[1]];
                if (idx_dyn < GGML_MAX_DIMS - 1) {
                    m_node_dynamic_dims[node] = idx_dyn + 1;
                }
            }
            break;
        case GGML_OP_MUL:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
            }
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[1]];
            }
            break;
        case GGML_OP_MUL_MAT: {
            // out.ne = {src0.ne[1], src1.ne[1], src1.ne[2], src1.ne[3]}. Axis 0 of both operands is the
            // contracted axis and vanishes. src1 (activations / tokens) takes priority over src0 when both
            // carry a dynamic axis, matching the token-count axis the rest of the graph tracks.
            m_node_dynamic_dims[node] = -1;
            const int d0 = m_node_dynamic_dims[node->src[0]];
            const int d1 = m_node_dynamic_dims[node->src[1]];
            if (d1 >= 1) {
                m_node_dynamic_dims[node] = d1;
            } else if (d0 == 1) {
                m_node_dynamic_dims[node] = 0;
            } else if (d0 >= 2) {
                m_node_dynamic_dims[node] = d0;
            }
            break;
        }
        case GGML_OP_PERMUTE:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                // ggml_permute stores op_params[i] = the result axis that source axis i moves to.
                const int dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                m_node_dynamic_dims[node] = node->op_params[dynamic_dim_idx];
                // OPENVINO_ASSERT(dynamic_dim_value == node->ne[m_node_dynamic_dims[node]],
                //                 "Dynamic dim value mismatch for node: " + std::string(node->name) +
                //                     " and its src[0]: " + std::string(node->src[0]->name));
            }
            break;
        case GGML_OP_VIEW: {
            // Use stride-based matching: the stride of a VIEW dimension directly
            // encodes which source dimension it indexes into, so it uniquely
            // identifies the dynamic dim even when two dims share the same size.
            m_node_dynamic_dims[node] = -1;
            if (node->src[0]->op == GGML_OP_GATED_DELTA_NET) {
                // The attention rows are reshaped to [n_seq, tokens, heads, head_size]; the state tail is static.
                size_t view_offset = 0;
                memcpy(&view_offset, node->op_params, sizeof(view_offset));
                if (view_offset == 0 && m_node_dynamic_dims[node->src[0]] != -1) {
                    m_node_dynamic_dims[node] = 2;
                }
                break;
            }
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                auto dynamic_dim_value = node->src[0]->ne[dynamic_dim_idx];
                auto dynamic_dim_stride =
                    node->src[0]->nb[dynamic_dim_idx] / ggml_type_size(node->src[0]->type) * ggml_type_size(node->type);
                // Size-1 axes can share a stride (a graph captured with one token, or a single KV head);
                // prefer the matching axis that keeps the source extent, then one that is not size 1.
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (node->nb[i] != dynamic_dim_stride) {
                        continue;
                    }
                    if (m_node_dynamic_dims[node] == -1 ||
                        (node->ne[m_node_dynamic_dims[node]] == 1 && node->ne[i] > 1)) {
                        m_node_dynamic_dims[node] = i;
                    }
                    if (node->ne[i] == dynamic_dim_value) {
                        m_node_dynamic_dims[node] = i;
                        break;
                    }
                }
                if (m_node_dynamic_dims[node] != -1 && dynamic_dim_value != node->ne[m_node_dynamic_dims[node]] &&
                    !is_kvcache(node->src[0], node)) {
                    m_node_dynamic_dims[node] = -1;
                    // an empty view, e.g. the extra states of a single-slot recurrent cache, always mismatches
                    if (ggml_nelements(node) > 0) {
                        GGML_LOG_WARN("ggml-openvino: dynamic dim value mismatch for VIEW node '%s', src[0]: '%s'\n",
                                      node->name, node->src[0]->name);
                    }
                }
            }
            break;
        }
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE: {
            if (is_same_shape(node->src[0], node)) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
                break;
            }
            // RESHAPE requires src[0] to be contiguous, so both src and result
            // have standard compact strides: nb[i] = type_size * prod(ne[0..i-1]).
            // Match src->nb[dynamic_dim] against result->nb[i] to find the output
            // dimension whose flat-memory boundary aligns with the source dynamic
            // boundary. This is unambiguous (result strides are strictly monotone)
            // and handles merged-lower-dim cases that ne-value matching misses.
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                auto dynamic_dim_stride = node->src[0]->nb[dynamic_dim_idx];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (node->nb[i] == dynamic_dim_stride && node->ne[i] == node->src[0]->ne[dynamic_dim_idx]) {
                        m_node_dynamic_dims[node] = i;
                        break;
                    }
                }
                if (m_node_dynamic_dims[node] == -1) {
                    GGML_LOG_WARN("ggml-openvino: cannot determine dynamic dim for RESHAPE node '%s'\n", node->name);
                }
            }
            break;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            // Output shape is hard-coded in ggml_flash_attn_ext as:
            //   ne = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] }
            // i.e. output dim 0 <- v dim 0 (head_size, static)
            //      output dim 1 <- q dim 2 (n_heads,   static)
            //      output dim 2 <- q dim 1 (n_tokens,  potentially dynamic)
            //      output dim 3 <- q dim 3 (batch,     static)
            // Using the fixed q-dim -> output-dim mapping table.
            // q is src[0]; the mapping from q's dynamic dim to the output dim is:
            //   q dim 1 -> output dim 2
            //   q dim 2 -> output dim 1
            //   q dim 3 -> output dim 3
            //   q dim 0 -> output dim 0  (head_size axis, unlikely to be dynamic)
            constexpr int q_to_out[GGML_MAX_DIMS] = {0, 2, 1, 3};
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto q_dynamic_dim = m_node_dynamic_dims[node->src[0]];
                m_node_dynamic_dims[node] = q_to_out[q_dynamic_dim];
            }
            break;
        }
        case GGML_OP_CONT:
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[0]] != -1) {
                auto dynamic_dim_idx = m_node_dynamic_dims[node->src[0]];
                if (ggml_are_same_shape(node, node->src[0])) {
                    m_node_dynamic_dims[node] = dynamic_dim_idx;
                } else {
                    size_t src_logical_nb[GGML_MAX_DIMS];
                    src_logical_nb[0] = ggml_type_size(node->src[0]->type);
                    src_logical_nb[1] = src_logical_nb[0] * (node->src[0]->ne[0] / ggml_blck_size(node->src[0]->type));
                    for (int i = 2; i < GGML_MAX_DIMS; i++) {
                        src_logical_nb[i] = src_logical_nb[i - 1] * node->src[0]->ne[i - 1];
                    }

                    auto dynamic_dim_stride = src_logical_nb[dynamic_dim_idx] / ggml_type_size(node->src[0]->type) *
                                              ggml_type_size(node->type);
                    int matched_dim_count = 0;
                    int first_matched_dim = -1;
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        if (node->nb[i] == dynamic_dim_stride && node->ne[i] == node->src[0]->ne[dynamic_dim_idx]) {
                            if (first_matched_dim == -1) {
                                first_matched_dim = i;
                            }
                            m_node_dynamic_dims[node] = i;
                            matched_dim_count++;
                        }
                    }
                    if (matched_dim_count > 1 && node->src[0]->ne[dynamic_dim_idx] == 1) {
                        // Single-token capture: every trailing dim is size 1 with the same stride, so
                        // the match is ambiguous. The lowest index is the real axis; the rest are
                        // ggml's size-1 padding. Bailing out here would bake the captured token count
                        // into the static prefill model, which then runs with a different one.
                        m_node_dynamic_dims[node] = first_matched_dim;
                    } else if (matched_dim_count != 1) {
                        m_node_dynamic_dims[node] = -1;
                        GGML_LOG_WARN("ggml-openvino: cannot determine dynamic dim for CONT node '%s', src[0]: '%s'\n",
                                      node->name, node->src[0]->name);
                    }
                }
            }
            break;
        case GGML_OP_CONCAT:
            m_node_dynamic_dims[node] = -1;
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (node->src[0]->ne[i] != node->ne[i]) {
                    m_node_dynamic_dims[node] = i;
                    break;
                }
            }
            break;
        case GGML_OP_SSM_CONV:
        case GGML_OP_GATED_DELTA_NET:
            m_node_dynamic_dims[node] = 1;
            break;
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_NORM:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_GLU:
        case GGML_OP_ROPE:
        case GGML_OP_SCALE:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_ADD_ID:
        case GGML_OP_UNARY:
        case GGML_OP_CUMSUM:
        case GGML_OP_FILL:
        case GGML_OP_SET:
        case GGML_OP_DIAG:
        case GGML_OP_TRI:
        case GGML_OP_DUP:
        // Shape-preserving elementwise ops: the dynamic dim is unchanged from src[0].
        // DIV/CLAMP are used in the MoE routing-weight normalization
        // (sum_rows -> clamp -> div). If they are left untracked here the dynamic
        // (token) dim is lost there, the captured prefill token count gets baked into
        // the downstream reshapes, and every decoder layer after layer 0 turns static
        // (which then triggers the GPU in-place-concat KV-cache corruption).
        case GGML_OP_DIV:
        case GGML_OP_CLAMP:
        case GGML_OP_PAD:
        // Element-wise math (e.g. the squared-ReLU FFN uses SQR), ROLL and UPSCALE keep the dynamic extent.
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_ROLL:
        case GGML_OP_UPSCALE:
            m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]];
            break;
        case GGML_OP_TOP_K:
            // ne[0] becomes k; the other axes are kept.
            m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]] > 0 ? m_node_dynamic_dims[node->src[0]] : -1;
            break;
        case GGML_OP_POOL_2D:
            // Pooling resizes ggml axes 0 and 1 only.
            m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[0]] >= 2 ? m_node_dynamic_dims[node->src[0]] : -1;
            break;
        case GGML_OP_REPEAT:
            // REPEAT's output shape is supplied by src[1]. Keep a varying repeat factor as a
            // runtime shape operand instead of freezing the captured ratio into an attribute.
            if (node->src[1] != nullptr) {
                m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[1]];
            } else {
                // ggml_repeat_4d has no shape operand: the source's dynamic axis survives only if it is
                // not tiled.
                const int src_dim = m_node_dynamic_dims[node->src[0]];
                m_node_dynamic_dims[node] =
                    src_dim >= 0 && node->src[0]->ne[src_dim] == node->ne[src_dim] ? src_dim : -1;
            }
            break;
        case GGML_OP_SUM_ROWS:
            // SUM_ROWS reduces ggml axis 0 to size 1 and preserves all other axes, so the
            // dynamic dim is preserved unless it was axis 0 (then it is summed away).
            m_node_dynamic_dims[node] =
                (m_node_dynamic_dims[node->src[0]] == 0) ? -1 : m_node_dynamic_dims[node->src[0]];
            break;
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_SOLVE_TRI:
            m_node_dynamic_dims[node] = m_node_dynamic_dims[node->src[1]];
            break;
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
        case GGML_OP_SUM:
        case GGML_OP_MEAN:
            m_node_dynamic_dims[node] = -1;
            break;
        case GGML_OP_IM2COL: {
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                const bool is_2D = node->op_params[6] == 1;
                const int src_dyn = m_node_dynamic_dims[node->src[1]];
                if (is_2D) {
                    if (src_dyn == 0) {
                        m_node_dynamic_dims[node] = 1;  // IW -> OW
                    } else if (src_dyn == 1) {
                        m_node_dynamic_dims[node] = 2;  // IH -> OH
                    } else if (src_dyn == 3) {
                        m_node_dynamic_dims[node] = 3;  // N  -> N
                    }
                } else {
                    if (src_dyn == 0) {
                        m_node_dynamic_dims[node] = 1;  // IW -> OW
                    } else if (src_dyn == 2) {
                        m_node_dynamic_dims[node] = 2;  // N  -> N  (1D: b->ne[2] is the batch/channel dim)
                    }
                }
                if (m_node_dynamic_dims[node] != -1) {
                    OPENVINO_ASSERT(node->src[1]->ne[src_dyn] == node->ne[m_node_dynamic_dims[node]],
                                    "Dynamic dim value mismatch for IM2COL node: " + std::string(node->name) +
                                        " and its src[1]: " + std::string(node->src[1]->name));
                }
            }
            break;
        }
        case GGML_OP_IM2COL_3D: {
            m_node_dynamic_dims[node] = -1;
            if (m_node_dynamic_dims[node->src[1]] != -1) {
                const int src_dyn = m_node_dynamic_dims[node->src[1]];
                if (src_dyn == 0) {
                    m_node_dynamic_dims[node] = 1;  // IW -> OW
                } else if (src_dyn == 1) {
                    m_node_dynamic_dims[node] = 2;  // IH -> OH
                } else if (src_dyn == 3) {
                    m_node_dynamic_dims[node] = 3;  // N  -> N
                }
                if (m_node_dynamic_dims[node] != -1) {
                    OPENVINO_ASSERT(node->src[1]->ne[src_dyn] == node->ne[m_node_dynamic_dims[node]],
                                    "Dynamic dim value mismatch for IM2COL_3D node: " + std::string(node->name) +
                                        " and its src[1]: " + std::string(node->src[1]->name));
                }
            }
            break;
        }
        default:
            // Record "no tracked dynamic axis" explicitly. Consumers read this map with operator[], which
            // would otherwise insert 0 (= dynamic ggml axis 0) for an op that never wrote an entry.
            m_node_dynamic_dims[node] = -1;
            GGML_LOG_DEBUG("ggml-openvino: compute_node_dynamic_dims: unhandled op %s for node '%s'\n",
                           ggml_op_name(node->op), node->name);
            break;
        }
    };

    for (int i = 0; i < m_cgraph->n_nodes; i++) {
        ggml_tensor * node = m_cgraph->nodes[i];
        visit_node(visit_node, node);
    }

    // print the nodes in m_cgraph name & shape with the dynamic dim (the dynamic dim is the dimension with -1 in m_node_dynamic_dims) for debugging
    if (0) {
        for (int i = 0; i < m_cgraph->n_nodes; i++) {
            ggml_tensor * node = m_cgraph->nodes[i];
            int dynamic_dim = m_node_dynamic_dims[node];
            std::cout << "[" << i << "] " << "node_name: " << node->name << " op: " << ggml_op_name(node->op)
                      << " shape: [";
            for (int j = 0; j < 4; j++) {
                if (j == dynamic_dim) {
                    std::cout << "*";
                } else {
                    std::cout << node->ne[j];
                }
                if (j < 3) {
                    std::cout << ", ";
                }
            }
            std::cout << "]" << '\n';
            // print the src name & shape with the dynamic dim for debugging
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                ggml_tensor * src = node->src[j];
                if (src == nullptr) {
                    continue;
                }
                int src_dynamic_dim = m_node_dynamic_dims[src];
                std::cout << "    [" << j << "] src_name: " << src->name << " [";
                for (int k = 0; k < 4; k++) {
                    if (k == src_dynamic_dim) {
                        std::cout << "*";
                    } else {
                        std::cout << src->ne[k];
                    }
                    if (k < 3) {
                        std::cout << ", ";
                    }
                }
                std::cout << "]" << '\n';
            }
            std::cout << '\n';
        }
    }
}
