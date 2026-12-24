#pragma once

#include "../ggml-decoder.h"

#include <functional>
#include <map>
#include <memory>
#include <openvino/frontend/gguf/decoder.hpp>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

// GgmlOvDecoder as seen by the OpenVINO GGUF frontend (ov::frontend::gguf). Unlike the in-tree translator, the GGUF
// frontend walks the graph with NODE-scoped decoders: visit_subgraph() hands it one decoder bound to each node in
// turn, and every per-node accessor below refers to that node. Operation parameters are exposed as typed attributes
// (get_attribute) instead of raw ggml op_params. Values that move with the batch while a converted model is reused
// (KV live length, first active stream, recurrent writeback offsets, ...) are model Parameters the backend fills per
// inference, through the extra inputs of GgmlOvDecoder.
class GgmlOvGgufDecoder : public GgmlOvDecoder,
                          public ov::frontend::gguf::GgufDecoder {
public:
    // Graph decoder
    GgmlOvGgufDecoder(ggml_cgraph * cgraph,
                      const ModelParams & model_params,
                      const ComputeParams & compute_params,
                      const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights,
                      bool is_static,
                      bool is_stateful,
                      bool model_is_splitted,
                      bool is_prefill,
                      int prefill_chunk_size) :
        GgmlOvDecoder(cgraph,
                      model_params,
                      compute_params,
                      model_weights,
                      is_static,
                      is_stateful,
                      model_is_splitted,
                      is_prefill,
                      prefill_chunk_size) {}

    // Naive graph decoder
    GgmlOvGgufDecoder(ggml_cgraph * cgraph, const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights) :
        GgmlOvDecoder(cgraph, model_weights) {}

    GgmlOvGgufDecoder(const GgmlOvGgufDecoder &) = default;

    // ---- ov::frontend::gguf::GgufDecoder, node scope --------------------------------------------------------------

    ov::Any get_attribute(const std::string & name) const override;

    int64_t get_input_view_element_offset(const std::string & name) const override;

    ov::PartialShape get_input_shape(const std::string & name) const override;

    size_t get_input_size() const override;

    std::vector<std::string> get_input_names() const override;

    ov::PartialShape get_output_shape() const override;

    std::vector<std::string> get_output_names() const override;

    const std::string & get_op_type() const override;

    const std::string & get_op_name() const override;

    // ---- ov::frontend::gguf::GgufDecoder, model scope -------------------------------------------------------------

    void visit_subgraph(
        std::function<void(std::shared_ptr<ov::frontend::gguf::GgufDecoder>)> node_visitor) const override;

    // Parameters for the graph inputs and the runtime inputs, plus the backend's pre-built weight subgraphs.
    const std::map<std::string, std::shared_ptr<ov::Node>> & get_model_inputs() const override {
        return m_model_input_nodes;
    }

    std::vector<std::string> get_model_output_names() const override {
        return {m_model_output_names.begin(), m_model_output_names.end()};
    }

    // ---- GgmlOvDecoder ----------------------------------------------------------------------------------------------

    // Values of the runtime inputs for the current compute parameters.
    void add_extra_inputs() override;

    // The active sequence count and the active recurrent slot count change the extents of many tensors at once
    // (queries, masks, the s_copy split, the gated-delta-net state rows). The frontend tracks one dynamic axis per
    // tensor, so they are baked into the converted model, which then holds for one value of each.
    bool can_reuse_for(const ComputeParams & compute_params) const override {
        return m_compute_params.n_seq_active == compute_params.n_seq_active &&
               m_compute_params.s_copy_active_slot_len == compute_params.s_copy_active_slot_len;
    }

    bool is_external_view_input(const ggml_tensor * tensor) const override {
        return is_external_view(m_cgraph, tensor, m_naive);
    }

    bool binds_view_extra_by_shape() const override { return true; }

    // Clears a single-slot recurrent cache that the graph resets; the frontend has no runtime reset input for it.
    void before_infer(ggml_cgraph * cgraph) const override;

    void clear_model_weights() override;

    // Op type the frontend dispatches on: like GgmlOvDecoder::compute_op_type, except that a recurrent cache reset
    // by FILL is presented as the SCALE by 0 the frontend translates.
    static std::string gguf_op_type(const ggml_tensor * node);

    // A VIEW consumed by the graph whose storage root is neither a node nor a leaf of it (a scheduler split input).
    static bool is_external_view(const ggml_cgraph * cgraph, const ggml_tensor * tensor, bool naive);

    // Name of an external view (is_external_view): sibling views often share a ggml name, so it is keyed by what the
    // view selects.
    static std::string external_view_name(const ggml_tensor * tensor);

    // A step that restarts a recurrent state: the graph zeroes the cache rows of the sequences that begin, with
    // ggml_scale(.., 0) in older llama.cpp and ggml_fill(.., 0) in newer.
    static bool is_recurrent_state_reset(const ggml_tensor * node);

    // A recurrent writeback that overwrites the whole single-slot cache.
    static bool is_full_single_slot_writeback(const ggml_tensor * node);

    static bool is_plain_inplace_copy(const ggml_tensor * node);

protected:
    std::string tensor_ov_name(const ggml_tensor * tensor) const override;

    ggml_tensor * node_input(ggml_tensor * node, int src_idx) const override;

    int compute_op_case(const ggml_tensor * node) const override;

    std::string node_op_type(const ggml_tensor * node) const override { return gguf_op_type(node); }

    // The frontend's translators take static extents from the graph inputs (e.g. the recurrent caches) unless the
    // input is shaped explicitly as a token-sized input.
    bool input_follows_dynamic_dims() const override { return false; }

    std::optional<int> graph_input_dynamic_dim(const ggml_tensor * src, const ggml_tensor * node) const override;
    bool frontend_node_dynamic_dim(ggml_tensor * node) override;

    // KV-cache read descriptors, the runtime inputs and the model input nodes.
    void on_model_inputs_computed() override;

    // Naive graphs: moves the output of an in-place SCALE or FILL from its storage to the node itself.
    void on_model_outputs_computed() override;

private:
    // Per-node data of this frontend, parallel to m_node_info_list.
    struct NodeExtra {
        // A VIEW reading a KV cache with runtime bounds: the frontend "kv_view" descriptor and the runtime
        // operands (live length, first stream) appended after the cache.
        std::vector<int64_t> kv_view;
        std::vector<std::string> kv_view_inputs;
    };

    // Destination (and source) offsets of a recurrent-state writeback that move with the batch.
    struct Writeback {
        int64_t slot_begin = 0;
        int64_t src_begin = -1;
    };

    std::vector<std::string> get_input_names(int node_idx) const;

    bool is_runtime_input(const std::string & name) const { return m_runtime_inputs.count(name) != 0; }

    std::optional<int64_t> get_runtime_input_value(const std::string & name) const;

    // Writebacks of the current graph, keyed by node name.
    std::map<std::string, Writeback> collect_writebacks() const;

    // "view_slice" ({ov_axis, start, length}) / "view_reshape" (OV-order target, -1 on the token axis) for
    // VIEWs the frontend cannot recover from strides alone; empty when the generic stride path applies.
    std::vector<int64_t> describe_view(const ggml_tensor * node, bool reshape) const;

    // "kv_view" descriptor for a VIEW that reads a KV cache, with the runtime operands it needs; empty
    // when the view is not a recognized KV-cache read.
    std::pair<std::vector<int64_t>, std::vector<std::string>> describe_kv_view(const ggml_tensor * node) const;

    std::vector<NodeExtra> m_node_extra;
    // Names of the runtime inputs this decoder declared. A converted model keeps the Parameters it was built with,
    // so the set only grows when the decoder is rebound to another graph.
    std::set<std::string> m_runtime_inputs;
    std::map<std::string, Writeback> m_writebacks;
    std::map<std::string, std::shared_ptr<ov::Node>> m_model_input_nodes;
    // Node the decoder is bound to by visit_subgraph(), -1 at model scope.
    int m_node_idx = -1;
};
