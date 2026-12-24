// frontend.h implemented with the in-tree GGML-to-OpenVINO translator (ov::frontend::ggml).

#include "../frontend.h"
#include "frontend.h"
#include "input_model.h"
#include "legacy-decoder.h"
#include "paged_gdn_fusion.h"
#include "recurrent_state_rows.h"

#include <memory>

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
    auto decoder =
        std::make_shared<GgmlOvLegacyDecoder>(cgraph, model_params, compute_params, model_weights, is_static,
                                              is_stateful, model_is_splitted, is_prefill, prefill_chunk_size);
    decoder->initialize();
    return decoder;
}

std::shared_ptr<GgmlOvDecoder> ov_frontend_make_decoder(
    ggml_cgraph * cgraph,
    const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights) {
    auto decoder = std::make_shared<GgmlOvLegacyDecoder>(cgraph, model_weights);
    decoder->initialize();
    return decoder;
}

std::shared_ptr<ov::Model> ov_frontend_convert(const std::shared_ptr<GgmlOvDecoder> & decoder, bool naive) {
    auto legacy_decoder = std::dynamic_pointer_cast<GgmlOvLegacyDecoder>(decoder);
    OPENVINO_ASSERT(legacy_decoder, "ggml-openvino: the decoder was not created by ov_frontend_make_decoder()");
    auto input_model = std::make_shared<ov::frontend::ggml::InputModel>(legacy_decoder);
    return ov::frontend::ggml::FrontEnd::convert(input_model, naive);
}

bool ov_frontend_kv_windows() {
    // The translator slices the KV cache to attention_size rows; padded rows are masked.
    return true;
}

bool ov_frontend_stateful_kv_by_tokens() {
    // The stateful KV length grows by inp_pos->ne[0].
    return false;
}

int64_t ov_frontend_compact_recurrent_slot_begin(const GgmlOvDecoder & decoder) {
    return ov::frontend::ggml::compact_recurrent_slot_begin(decoder);
}

ov::frontend::ggml::PagedGdnBanks ov_frontend_paged_gdn_banks(const GgmlOvDecoder & decoder,
                                                              const std::vector<std::string> & inputs,
                                                              const std::vector<std::string> & outputs) {
    return ov::frontend::ggml::get_paged_gdn_banks(decoder, inputs, outputs);
}

void ov_frontend_prepare_paged_gdn_banks(const GgmlOvDecoder & decoder, const std::vector<std::string> & banks) {
    ov::frontend::ggml::prepare_paged_gdn_banks(decoder, banks);
}

const char * ov_frontend_name() {
    return "ggml";
}

uint64_t ov_frontend_cache_salt() {
    // Everything the translator depends on is already in the backend's cache key.
    return 0;
}
