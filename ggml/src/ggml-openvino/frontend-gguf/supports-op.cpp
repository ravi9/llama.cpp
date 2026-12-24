#include "../frontend.h"
#include "../ggml-openvino-extra.h"
#include "ggml-openvino.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "gguf-decoder.h"

#include <string>
#include <unordered_set>

// The OpenVINO GGUF frontend's part of supports_op(): the ggml ops it translates, minus the variants it converts
// wrongly or not at all. The rules shared by both frontends are in ../supports-op.cpp. A variant not rejected here that
// the frontend can't convert fails at graph conversion, so add it here when one is found.

ggml_openvino_op_support ov_frontend_supports_op(const ggml_tensor * op) {
    // ggml operations the OpenVINO GGUF frontend translates; keep in step with the frontend's op table
    static const std::unordered_set<std::string> supported = {
        // clang-format off
        "GGML_OP_NONE",
        "GGML_OP_ADD", "GGML_OP_ADD_ID", "GGML_OP_ARGSORT", "GGML_OP_CLAMP", "GGML_OP_CONCAT",
        "GGML_OP_CONT", "GGML_OP_CONV_2D", "GGML_OP_CONV_2D_DW", "GGML_OP_CONV_3D", "GGML_OP_CONV_TRANSPOSE_1D",
        "GGML_OP_CONV_TRANSPOSE_2D", "GGML_OP_COS", "GGML_OP_CPY", "GGML_OP_CUMSUM", "GGML_OP_DIAG",
        "GGML_OP_DIV", "GGML_OP_DUP", "GGML_OP_FILL", "GGML_OP_FLASH_ATTN_EXT", "GGML_OP_GATED_DELTA_NET",
        "GGML_OP_GET_ROWS", "GGML_OP_IM2COL", "GGML_OP_IM2COL_3D", "GGML_OP_L2_NORM", "GGML_OP_LOG", "GGML_OP_MEAN",
        "GGML_OP_MUL", "GGML_OP_MUL_MAT",
        "GGML_OP_MUL_MAT_ID", "GGML_OP_NORM", "GGML_OP_PAD", "GGML_OP_PERMUTE", "GGML_OP_POOL_2D", "GGML_OP_REPEAT",
        "GGML_OP_RESHAPE", "GGML_OP_RMS_NORM", "GGML_OP_ROLL", "GGML_OP_ROPE", "GGML_OP_SCALE", "GGML_OP_SET",
        "GGML_OP_SET_ROWS", "GGML_OP_SIN", "GGML_OP_SOFT_MAX", "GGML_OP_SQR", "GGML_OP_SQRT",
        "GGML_OP_SSM_CONV", "GGML_OP_SSM_SCAN", "GGML_OP_SUB", "GGML_OP_SUM", "GGML_OP_SUM_ROWS", "GGML_OP_TOP_K",
        "GGML_OP_TRANSPOSE", "GGML_OP_TRI", "GGML_OP_UPSCALE", "GGML_OP_VIEW",
        "GGML_UNARY_OP_ELU", "GGML_UNARY_OP_EXP", "GGML_UNARY_OP_EXPM1", "GGML_UNARY_OP_GELU", "GGML_UNARY_OP_GELU_ERF",
        "GGML_UNARY_OP_GELU_QUICK", "GGML_UNARY_OP_HARDSIGMOID", "GGML_UNARY_OP_NEG", "GGML_UNARY_OP_RELU",
        "GGML_UNARY_OP_ROUND",
        "GGML_UNARY_OP_SIGMOID", "GGML_UNARY_OP_SILU", "GGML_UNARY_OP_SOFTPLUS", "GGML_UNARY_OP_STEP",
        "GGML_UNARY_OP_TANH",
        "GGML_GLU_OP_GEGLU", "GGML_GLU_OP_GEGLU_QUICK", "GGML_GLU_OP_SWIGLU", "GGML_GLU_OP_SWIGLU_CLAMP",
        "GGML_GLU_OP_SWIGLU_OAI",
        // clang-format on
    };
    const std::string op_type = GgmlOvGgufDecoder::gguf_op_type(op);
    if (supported.count(op_type) == 0) {
        return {false, "op " + op_type + " is not supported"};
    }

    // A q8_0 / q4_0 KV cache is read and written in the ggml block layout (i8 rows), which only the GGML frontend
    // translates (SET_ROWS quantizes, the KV PERMUTE dequantizes). If the cache is in this backend's buffer, no other
    // backend can run the ops that touch it: stop with the reason instead of the scheduler's generic abort. A cache in
    // another backend's buffer (e.g. -nkvo) only falls back.
    if (op->op != GGML_OP_NONE) {
        const ggml_tensor * quantized_kv = GgmlOvDecoder::is_quantized_kvcache(op) ? op : nullptr;
        for (int i = 0; i < GGML_MAX_SRC && op->src[i] != nullptr && quantized_kv == nullptr; i++) {
            quantized_kv = GgmlOvDecoder::is_quantized_kvcache(op->src[i]) ? op->src[i] : nullptr;
        }
        if (quantized_kv != nullptr) {
            const ggml_tensor * storage = quantized_kv->view_src ? quantized_kv->view_src : quantized_kv;
            if (storage->buffer != nullptr && ggml_backend_buffer_is_openvino(storage->buffer)) {
                GGML_ABORT(
                    "ggml-openvino: the OpenVINO GGUF frontend does not support a quantized KV cache (-ctk / -ctv q8_0 "
                    "or q4_0), op %s. Use an f16 KV cache or build without GGML_OPENVINO_GGUF_FRONTEND",
                    ggml_op_name(op->op));
            }
            return {false, "a quantized KV cache is not supported by the OpenVINO GGUF frontend"};
        }
    }

    // the frontend's GET_ROWS gathers only with ne[3] == 1; with ne[3] > 1 it outputs a larger tensor than ggml's, and
    // copying it out overruns the ggml buffer
    if (op->op == GGML_OP_GET_ROWS && op->ne[3] != 1) {
        return {false, "GET_ROWS with ne[3] != 1 (ne[3]=" + std::to_string(op->ne[3]) + ") is not supported"};
    }

    // the frontend multiplies in f16, so src1 values beyond the f16 range would overflow
    if (op->op == GGML_OP_MUL_MAT && ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
        return {false, "MUL_MAT with an f32 precision src1 is not supported"};
    }

    // a 3-D MXFP4 tensor is stored in the packed layout that only MUL_MAT_ID reads, not as one matrix per batch
    if (op->op == GGML_OP_MUL_MAT && op->src[0]->type == GGML_TYPE_MXFP4 && op->src[0]->ne[2] > 1) {
        return {false, "MUL_MAT with a 3D MXFP4 src[0] is not supported"};
    }
    return {true, ""};
}

const char * ov_frontend_gdn_unsupported_reason(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return nullptr;
}

bool ov_frontend_supports_off_grid_src(const ggml_tensor * op, int i) {
    GGML_UNUSED(op);
    GGML_UNUSED(i);
    return false;
}

bool ov_frontend_supports_overlapping_rows_src(const ggml_tensor * op, int i) {
    GGML_UNUSED(op);
    GGML_UNUSED(i);
    return false;
}
