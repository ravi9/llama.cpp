#pragma once

// The seam between the frontend-independent backend (buffers, graph analysis, compilation, caching, inference) and the
// OpenVINO frontend that converts a ggml graph into an ov::Model. Exactly one implementation is compiled in:
//   openvino/       the in-tree GGML-to-OpenVINO translator (default)
//   frontend-gguf/  the OpenVINO GGUF frontend, openvino::frontend::gguf (GGML_OPENVINO_GGUF_FRONTEND=ON)

#include "ggml.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct ggml_cgraph;
struct ggml_tensor;
struct ModelParams;
struct ComputeParams;
class GgmlOvDecoder;

namespace ov {
class Model;
class Node;
}  // namespace ov

namespace ov::frontend::ggml {
struct PagedGdnBanks;
}  // namespace ov::frontend::ggml

struct ggml_openvino_op_support {
    bool is_supported = true;
    std::string reason;
};

// Creates the frontend's decoder for a graph and runs its analysis (GgmlOvDecoder::initialize).
std::shared_ptr<GgmlOvDecoder> ov_frontend_make_decoder(
    ggml_cgraph * cgraph,
    const ModelParams & model_params,
    const ComputeParams & compute_params,
    const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights,
    bool is_static,
    bool is_stateful = false,
    bool model_is_splitted = false,
    bool is_prefill = false,
    int prefill_chunk_size = 256);

// Same, for a naive (single-op) graph, e.g. from test-backend-ops.
std::shared_ptr<GgmlOvDecoder> ov_frontend_make_decoder(
    ggml_cgraph * cgraph,
    const std::map<std::string, std::shared_ptr<ov::Node>> & model_weights);

// Converts the graph described by `decoder`, which ov_frontend_make_decoder() created.
std::shared_ptr<ov::Model> ov_frontend_convert(const std::shared_ptr<GgmlOvDecoder> & decoder, bool naive = false);

// The frontend's part of supports_op(): does it translate the type (and variant) of `op`? Every other rule (devices,
// numerics, graph patterns, tensor types) is shared, in ggml_openvino_op_supported(), so both frontends accept the
// same cases.
ggml_openvino_op_support ov_frontend_supports_op(const ggml_tensor * op);

// Why the frontend can't translate this GATED_DELTA_NET variant, nullptr if it can. The shared GATED_DELTA_NET rules
// check it in their order (it aborts under GGML_OPENVINO_GDN_NATIVE_STATE, like the other GATED_DELTA_NET reasons).
const char * ov_frontend_gdn_unsupported_reason(const ggml_tensor * op);

// Whether the frontend resolves src[i] of `op` although its strides are not on an element grid (see
// ggml_openvino_has_strides_on_element_grid).
bool ov_frontend_supports_off_grid_src(const ggml_tensor * op, int i);

// Whether the frontend resolves src[i] of `op` although it is a view whose rows overlap (e.g. a sliding window).
bool ov_frontend_supports_overlapping_rows_src(const ggml_tensor * op, int i);

// True if the frontend reads the KV cache through windows the backend chooses: attention_size rounded up to a power of
// two on GPU and, on static (NPU) graphs, prefill windows, decode buckets, head-major KV and HFA, with the KQ mask
// padded to the window with -inf. A growing context then reuses a few compiled shapes. False keeps attention_size at
// the live KV length of the graph on dynamic graphs and binds the whole context on static graphs.
bool ov_frontend_kv_windows();

// True if a stateful KV cache grows by the graph's token count (IMROPE packs several position planes per token into
// inp_pos); false if it grows by inp_pos->ne[0].
bool ov_frontend_stateful_kv_by_tokens();

// Name prefixes of a frontend's recurrent replay (in-tree translator: RecurrentReplayFusion): the inputs that bind a
// whole cache bank, and the outputs that hold the updated rows of a bank. The backend binds them to the cache.
inline constexpr std::string_view ov_frontend_replay_bank_input_prefix = "__ggml_replay_input_";
inline constexpr std::string_view ov_frontend_replay_cache_rows_prefix = "__ggml_replay_rows_";

// First cache slot of the recurrent state rows that the converted model reads and writes compactly, -1 if there is none
// (in-tree translator: RecurrentStateRows).
int64_t ov_frontend_compact_recurrent_slot_begin(const GgmlOvDecoder & decoder);

// The cache banks that the converted model updates in place (in-tree translator: PagedGatedDeltaNet), found from the
// compiled model's input and output names. Empty if there are none.
ov::frontend::ggml::PagedGdnBanks ov_frontend_paged_gdn_banks(const GgmlOvDecoder & decoder,
                                                              const std::vector<std::string> & inputs,
                                                              const std::vector<std::string> & outputs);

// Called before each inference: the row moves of the banks from ov_frontend_paged_gdn_banks().
void ov_frontend_prepare_paged_gdn_banks(const GgmlOvDecoder & decoder, const std::vector<std::string> & banks);

// Short frontend name for logs, e.g. "ggml" or "gguf".
const char * ov_frontend_name();

// Folded into the compiled-model cache key: settings that change what the frontend produces. 0 adds nothing.
uint64_t ov_frontend_cache_salt();

// Provided by the backend:
// supports_op() of the backend apart from the device selection: ov_frontend_supports_op() plus the shared rules
ggml_openvino_op_support ggml_openvino_op_supported(const ggml_tensor * op);
// whether the backend handles tensors of this type
bool ggml_openvino_supports_type(ggml_type type);
// whether every stride of `t` is a multiple of the next smaller one (OV slices whole elements per axis)
bool ggml_openvino_has_strides_on_element_grid(const ggml_tensor * t);
// whether src[i] of `op` is a quantized tensor shape the backend's weight decompression handles (2-D, or a 3-D
// MUL_MAT_ID expert table or batched MUL_MAT weight)
bool ggml_openvino_supports_quantized_src(const ggml_tensor * op, int i);
