#include "../frontend.h"
#include "../ggml-openvino-extra.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "gguf-decoder.h"

#include <string>
#include <unordered_set>

// The OpenVINO GGUF frontend's part of supports_op(): the ggml ops it translates and the variants it does not
// handle. The rules shared by both frontends are in ../supports-op.cpp.

ggml_openvino_op_support ov_frontend_supports_op(const ggml_tensor * op) {
    // ggml operations the OpenVINO GGUF frontend translates; keep in step with the frontend's op table
    static const std::unordered_set<std::string> supported = {
        // clang-format off
        "GGML_OP_NONE",
        "GGML_OP_ADD", "GGML_OP_ADD_ID", "GGML_OP_ARGSORT", "GGML_OP_CLAMP", "GGML_OP_CONCAT",
        "GGML_OP_CONT", "GGML_OP_CONV_2D", "GGML_OP_CONV_2D_DW", "GGML_OP_CONV_3D", "GGML_OP_CONV_TRANSPOSE_1D",
        "GGML_OP_CONV_TRANSPOSE_2D", "GGML_OP_COS", "GGML_OP_CPY", "GGML_OP_CUMSUM", "GGML_OP_DIAG",
        "GGML_OP_DIV", "GGML_OP_DUP", "GGML_OP_FILL", "GGML_OP_FLASH_ATTN_EXT", "GGML_OP_GATED_DELTA_NET",
        "GGML_OP_GET_ROWS", "GGML_OP_IM2COL", "GGML_OP_IM2COL_3D", "GGML_OP_L2_NORM", "GGML_OP_LOG", "GGML_OP_MEAN", "GGML_OP_MUL", "GGML_OP_MUL_MAT",
        "GGML_OP_MUL_MAT_ID", "GGML_OP_NORM", "GGML_OP_PAD", "GGML_OP_PERMUTE", "GGML_OP_POOL_2D", "GGML_OP_REPEAT",
        "GGML_OP_RESHAPE", "GGML_OP_RMS_NORM", "GGML_OP_ROLL", "GGML_OP_ROPE", "GGML_OP_SCALE", "GGML_OP_SET",
        "GGML_OP_SET_ROWS", "GGML_OP_SIN", "GGML_OP_SOFT_MAX", "GGML_OP_SOLVE_TRI", "GGML_OP_SQR", "GGML_OP_SQRT",
        "GGML_OP_SSM_CONV", "GGML_OP_SSM_SCAN", "GGML_OP_SUB", "GGML_OP_SUM", "GGML_OP_SUM_ROWS", "GGML_OP_TOP_K",
        "GGML_OP_TRANSPOSE", "GGML_OP_TRI", "GGML_OP_UPSCALE", "GGML_OP_VIEW",
        "GGML_UNARY_OP_ELU", "GGML_UNARY_OP_EXP", "GGML_UNARY_OP_EXPM1", "GGML_UNARY_OP_GELU", "GGML_UNARY_OP_GELU_ERF",
        "GGML_UNARY_OP_GELU_QUICK", "GGML_UNARY_OP_HARDSIGMOID", "GGML_UNARY_OP_NEG", "GGML_UNARY_OP_RELU", "GGML_UNARY_OP_ROUND",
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

    switch (op->op) {
    case GGML_OP_SET: {
        // the frontend SET writes src1 as one contiguous range of dst, so the dst view must be contiguous
        size_t expected = ggml_type_size(op->type);
        for (int i = 1; i < GGML_MAX_DIMS; i++) {
            expected *= op->src[1]->ne[i - 1];
            if (op->src[1]->ne[i] > 1 && static_cast<size_t>(op->op_params[i - 1]) != expected) {
                return {false, "SET into a non-contiguous region of dst is not supported"};
            }
        }
        break;
    }
    case GGML_OP_GET_ROWS: {
        if (op->ne[3] != 1) {
            return {false, "GET_ROWS with ne[3] != 1 (ne[3]=" + std::to_string(op->ne[3]) + ") is not supported"};
        }
        break;
    }
    case GGML_OP_SET_ROWS: {
        // the frontend SET_ROWS writes rows of a 2-D destination from one flat row index list
        if (op->ne[2] != 1 || op->ne[3] != 1) {
            return {false, "SET_ROWS into a destination with ne[2] or ne[3] != 1 is not supported"};
        }
        if (ggml_is_quantized(op->type)) {
            return {false, "SET_ROWS to quantized destination is not supported"};
        }
        break;
    }
    case GGML_OP_GATED_DELTA_NET: {
        if (op->op_params[0] > 1) {
            return {false, "GATED_DELTA_NET with rollback snapshots (K > 1) is not supported"};
        }
        break;
    }
    default:
        break;
    }
    return {true, ""};
}

bool ov_frontend_supports_off_grid_src(const ggml_tensor * op, int i) {
    GGML_UNUSED(op);
    GGML_UNUSED(i);
    return false;
}
