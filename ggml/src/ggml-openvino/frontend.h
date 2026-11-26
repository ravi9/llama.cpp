#pragma once

// The seam between the frontend-independent backend (buffers, graph analysis, compilation, caching, inference) and the
// OpenVINO frontend that converts a ggml graph into an ov::Model. Exactly one implementation is compiled in:
//   frontend-ggml/  the in-tree GGML-to-OpenVINO translator (default)
//   frontend-gguf/  the OpenVINO GGUF frontend, openvino::frontend::gguf (GGML_OPENVINO_GGUF_FRONTEND=ON)

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>

struct ggml_cgraph;
struct ggml_tensor;
struct ModelParams;
struct ComputeParams;
class GgmlOvDecoder;

namespace ov {
class Model;
class Node;
}  // namespace ov

struct ggml_openvino_op_support {
    bool is_supported = true;
    std::string reason;
};

// Creates the frontend's decoder for a graph and runs its analysis (GgmlOvDecoder::initialize).
std::shared_ptr<GgmlOvDecoder> ov_frontend_make_decoder(ggml_cgraph * cgraph,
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

// Whether the frontend resolves src[i] of `op` although its strides are not on an element grid (see
// ggml_openvino_has_strides_on_element_grid).
bool ov_frontend_supports_off_grid_src(const ggml_tensor * op, int i);

// True if the frontend reads the KV cache through windows the backend chooses: attention_size rounded up to a power of
// two on GPU and, on static (NPU) graphs, prefill windows, decode buckets, head-major KV and HFA, with the KQ mask
// padded to the window with -inf. A growing context then reuses a few compiled shapes. False keeps attention_size at
// the live KV length of the graph on dynamic graphs and binds the whole context on static graphs.
bool ov_frontend_kv_windows();

// Name prefix of the Assign variables through which a frontend's recurrent replay writes a caller-owned remote cache
// bank (in-tree translator: RecurrentReplayFusion). The backend binds these states to the cache after compilation.
inline constexpr std::string_view ov_frontend_replay_cache_state_prefix = "__ggml_replay_cache_";

// Called before each inference of a compiled graph, for the frontend's own preparation of the bound inputs (in-tree
// translator: the recurrent state moves of PagedGatedDeltaNet, see prepare_paged_gdn_banks).
void ov_frontend_prepare_infer(const GgmlOvDecoder & decoder);

// Short frontend name for logs, e.g. "ggml" or "gguf".
const char * ov_frontend_name();

// Folded into the compiled-model cache key: settings that change what the frontend produces. 0 adds nothing.
uint64_t ov_frontend_cache_salt();

// Provided by the backend:
// supports_op() of the backend apart from the device selection: ov_frontend_supports_op() plus the shared rules
ggml_openvino_op_support ggml_openvino_op_supported(const ggml_tensor * op);
// the tensor types the backend handles, for `op` and its sources
ggml_openvino_op_support ggml_openvino_supports_op_types(const ggml_tensor * op);
// whether every stride of `t` is a multiple of the next smaller one (OV slices whole elements per axis)
bool ggml_openvino_has_strides_on_element_grid(const ggml_tensor * t);
// whether src[i] of `op` is a quantized tensor shape the backend's weight decompression handles (2-D, or a 3-D
// MUL_MAT_ID expert table or batched MUL_MAT weight)
bool ggml_openvino_supports_quantized_src(const ggml_tensor * op, int i);
