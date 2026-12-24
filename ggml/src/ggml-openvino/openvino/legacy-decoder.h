#pragma once

#include "../ggml-decoder.h"
#include "decoder.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

// GgmlOvDecoder as seen by the in-tree translator (ov::frontend::ggml): index-based node accessors, raw ggml
// op_params and the translator's op_case variants. The translator reads the whole graph through one decoder and
// addresses nodes by index.
class GgmlOvLegacyDecoder : public GgmlOvDecoder,
                            public ov::frontend::ggml::GgmlDecoder {
public:
    // Graph decoder
    GgmlOvLegacyDecoder(ggml_cgraph * cgraph,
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
    GgmlOvLegacyDecoder(ggml_cgraph * cgraph, const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights) :
        GgmlOvDecoder(cgraph, model_weights) {}

    GgmlOvLegacyDecoder(const GgmlOvLegacyDecoder &) = default;

    // ---- ov::frontend::ggml::GgmlDecoder ----------------------------------------------------------------------------

    ov::Any get_attribute(const std::string & name) const override {
        GGML_UNUSED(name);
        return nullptr;
    }

    ov::PartialShape get_input_shape(int node_idx, const std::string & name) const override;

    std::vector<size_t> get_input_stride(int node_idx, const std::string & name) const override;

    size_t get_view_input_size(int node_idx, const std::string & name) const override;

    size_t get_view_input_offset(int node_idx, const std::string & name, size_t view_index) const override;

    size_t get_view_input_src_offset(int node_idx, const std::string & name, size_t view_index) const override;

    std::vector<size_t> get_view_input_stride(int node_idx, const std::string & name, size_t view_index) const override;

    std::vector<size_t> get_view_input_src_stride(int node_idx,
                                                  const std::string & name,
                                                  size_t view_index) const override;

    ov::Shape get_view_input_ggml_shape(int node_idx, const std::string & name, size_t view_index) const override;

    ov::Shape get_view_input_src_ggml_shape(int node_idx, const std::string & name, size_t view_index) const override;

    ov::PartialShape get_view_input_ov_shape(int node_idx, const std::string & name, size_t view_index) const override;

    ov::PartialShape get_view_input_src_ov_shape(int node_idx,
                                                 const std::string & name,
                                                 size_t view_index) const override;

    std::string get_view_input_name(int node_idx, const std::string & name, size_t view_index) const override;

    std::string get_view_input_src_name(int node_idx, const std::string & name, size_t view_index) const override;

    ov::element::Type get_input_type(int node_idx, const std::string & name) const override;

    size_t get_input_size() const override;

    size_t get_input_size(int node_idx) const override;

    void get_input_node(size_t input_port_idx,
                        std::string & producer_name,
                        std::string & producer_output_port_name,
                        size_t & producer_output_port_index) const override {
        GGML_UNUSED(input_port_idx);
        GGML_UNUSED(producer_name);
        GGML_UNUSED(producer_output_port_name);
        GGML_UNUSED(producer_output_port_index);
    }

    std::vector<std::string> get_input_names(int node_idx) const override;

    ov::PartialShape get_output_shape(int node_idx) const override;

    ov::element::Type get_output_type(int node_idx) const override;

    int get_input_ggml_type(int node_idx, const std::string & name) const override;

    int get_output_ggml_type(int node_idx) const override;

    std::vector<size_t> get_output_stride(int node_idx) const override;

    int32_t * get_input_op_params(int node_idx, const std::string & name) const override;

    int32_t * get_output_op_params(int node_idx) const override;

    size_t get_output_op_offset(int node_idx) const override;

    std::vector<std::string> get_output_names(int node_idx) const override;

    std::string get_inplace_op_src(int node_idx) const override;

    bool is_view_like_alias_of(int node_idx, const std::string & view_src_name) const override;

    const std::string & get_op_type() const override;

    const std::string & get_op_type(int node_idx) const override;

    const std::string & get_op_name() const override;

    const std::string & get_op_name(int node_idx) const override;

    int32_t get_op_dynamic_dim(int node_idx) const override { return GgmlOvDecoder::get_op_dynamic_dim(node_idx); }

    int32_t get_view_input_dynamic_dim(int node_idx, const std::string & name, size_t view_index) const override;

    std::vector<int64_t> get_vision_reshape_pattern(int node_idx) const override {
        return vision_reshape_pattern(m_node_info_list[node_idx].node);
    }

    void visit_subgraph(std::function<void(std::shared_ptr<GgmlDecoder>, int node_idx)> node_visitor) const override;

    int get_op_case(int node_idx) const override { return m_node_info_list[node_idx].node_op_case; }

    const std::map<std::string, ModelInputInfo> & get_model_inputs() const override { return m_model_inputs; }

    const std::map<std::string, ModelExtraInputInfo> & get_model_extra_inputs() const override {
        return m_model_extra_inputs;
    }

    const std::map<std::string, std::shared_ptr<ov::Node>> & get_model_weights() const override {
        return m_model_weights;
    }

    std::set<std::string> get_model_output_names() const override { return m_model_output_names; }

    bool is_kv_only_outputs() const override { return GgmlOvDecoder::is_kv_only_outputs(); }

    std::set<std::string> get_cache_output_names() const override { return GgmlOvDecoder::get_cache_output_names(); }

    int32_t * get_rope_params() const override { return GgmlOvDecoder::get_rope_params(); }

    int get_ssm_state_size() const override { return GgmlOvDecoder::get_ssm_state_size(); }

    int get_ctx_size() const override { return GgmlOvDecoder::get_ctx_size(); }

    // GgmlDecoder's pure virtual; forwards to (and hides) the core function of the same name
    std::map<std::string, std::string> get_kv_param_res_names() const override;

    bool is_static() const override { return GgmlOvDecoder::is_static(); }

    bool is_stateful() const override { return GgmlOvDecoder::is_stateful(); }

    bool is_prefill() const override { return GgmlOvDecoder::is_prefill(); }

    int get_static_n_tokens() const override { return GgmlOvDecoder::get_static_n_tokens(); }

    bool is_splited_model() const override { return GgmlOvDecoder::is_splited_model(); }

    int is_swa_layer(int layer) const override { return GgmlOvDecoder::is_swa_layer(layer); }

    // ---- GgmlOvDecoder ----------------------------------------------------------------------------------------------

    // attention sizes, active sequences, recurrent writeback offsets, NPU HFA history, fused recurrence controls
    void add_extra_inputs() override;

    std::string get_hfa_history_input_name() const override;

    // True if `node` is a VIEW of a GATED_DELTA_NET output that the translator routes to directly (see
    // get_output_names).
    bool is_direct_gdn_view(const ggml_tensor * node) const;

protected:
    int compute_op_case(const ggml_tensor * node) const override;

    void on_model_inputs_computed() override;

    bool is_cpy_buffer_writeback(const NodeInfo & info) const override;

private:
    bool is_gdn_out_prescaled(const ggml_tensor * gdn) const;
};
