#include "../frontend.h"
#include "../ggml-decoder.h"
#include "../ggml-openvino-extra.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "op_table.h"

#include <string>
#include <tuple>
#include <unordered_set>

// The in-tree translator's part of supports_op(): the ops of its op table and the variants a translator does not
// handle. The rules shared by both frontends are in ../supports-op.cpp.

// A VIEW that regroups one contiguous span of every row of its contiguous source, e.g. the z/x/B/C
// splits of the fused mamba projections. The strides do not nest on an element grid, but
// process_view_input_new resolves it as a Slice of the source's innermost axis plus a Reshape.
// Keep in sync with the matching branch there; dynamic execution only.
static bool is_row_span_view(const ggml_tensor * t) {
    if (ggml_openvino_is_static() || ggml_openvino_stateful_enabled()) {
        return false;
    }
    const ggml_tensor * src = t->op == GGML_OP_VIEW ? t->src[0] : nullptr;
    // a RESHAPE source is fine (the translation reads its value); a chained VIEW is not, because
    // the view metadata then describes the intermediate view instead of the resolved input
    if (src == nullptr || src->op == GGML_OP_VIEW || !ggml_is_contiguous(src) || t->type != src->type) {
        return false;
    }
    const size_t es = ggml_type_size(t->type);
    int d = 0;
    size_t span = 1;
    while (d < GGML_MAX_DIMS && t->nb[d] == span * es) {
        span *= t->ne[d];
        d++;
    }
    if (d < 2) {
        return false;
    }
    for (int s = 1; d < GGML_MAX_DIMS; ++d, ++s) {
        if (t->ne[d] != src->ne[s] || t->nb[d] != src->nb[s]) {
            return false;
        }
    }
    return t->view_offs % es == 0 && t->view_offs / es + span <= (size_t) src->ne[0];
}

// A 1D sliding-window VIEW (e.g. gemma4a chunked K/V blocks): expands one contiguous source axis into
// [window_size, n_windows] with step < window_size. process_view_input_new translates it with Slice, Reshape and Concat.
static bool is_sliding_window_view(const ggml_tensor * t) {
    if (ggml_openvino_stateful_enabled()) {
        return false;
    }
    const ggml_tensor * src = t->op == GGML_OP_VIEW ? t->src[0] : nullptr;
    if (src == nullptr || src->op == GGML_OP_VIEW || !ggml_is_contiguous(src) ||
        t->type != src->type || ggml_is_quantized(t->type)) {
        return false;
    }
    for (int w = 0; w < GGML_MAX_DIMS - 1; ++w) {
        if (t->ne[w + 1] <= 1 || src->ne[w + 1] != 1 || t->ne[w] <= 0 || src->nb[w] == 0) {
            continue;
        }
        if (t->nb[w] != src->nb[w] || t->nb[w + 1] == 0 || t->nb[w + 1] % src->nb[w] != 0) {
            continue;
        }
        const size_t step = t->nb[w + 1] / src->nb[w];
        if (step >= static_cast<size_t>(t->ne[w])) {
            continue;
        }
        bool dims_ok = true;
        for (int d = 0; d < w && dims_ok; ++d) {
            dims_ok = (t->ne[d] == src->ne[d] && t->nb[d] == src->nb[d]);
        }
        for (int d = w + 2; d < GGML_MAX_DIMS && dims_ok; ++d) {
            dims_ok = (t->ne[d] == 1 && src->ne[d] == 1);
        }
        if (!dims_ok || t->view_offs < src->view_offs) {
            continue;
        }
        const size_t rel_offs = t->view_offs - src->view_offs;
        if (rel_offs % src->nb[w] != 0) {
            continue;
        }
        const size_t start = rel_offs / src->nb[w];
        if (start + static_cast<size_t>(t->ne[w + 1] - 1) * step + static_cast<size_t>(t->ne[w]) <=
            static_cast<size_t>(src->ne[w])) {
            return true;
        }
    }
    return false;
}

ggml_openvino_op_support ov_frontend_supports_op(const ggml_tensor * op) {
    // derive supported op sets from the op_table map, keys in
    // the map use the full macro name (e.g. "GGML_OP_ADD"), while
    // the ggml_*_op_name() helpers return only the trailing part (e.g. "ADD").
    // each set is built once and cached.
    static const auto build_supported_sets = [] {
        const auto & table = ov::frontend::ggml::get_supported_ops();
        std::unordered_set<ggml_op> ops;
        std::unordered_set<ggml_unary_op> unary_ops;
        std::unordered_set<ggml_glu_op> glu_ops;

        // GGML_OP_NONE has no translator but is always safe to add to the supported set.
        ops.insert(GGML_OP_NONE);

        for (int i = 0; i < GGML_OP_COUNT; ++i) {
            const std::string key = std::string("GGML_OP_") + ggml_op_name(static_cast<ggml_op>(i));
            if (table.count(key)) {
                ops.insert(static_cast<ggml_op>(i));
            }
        }
        for (int i = 0; i < GGML_UNARY_OP_COUNT; ++i) {
            const std::string key = std::string("GGML_UNARY_OP_") + ggml_unary_op_name(static_cast<ggml_unary_op>(i));
            if (table.count(key)) {
                unary_ops.insert(static_cast<ggml_unary_op>(i));
            }
        }
        for (int i = 0; i < GGML_GLU_OP_COUNT; ++i) {
            const std::string key = std::string("GGML_GLU_OP_") + ggml_glu_op_name(static_cast<ggml_glu_op>(i));
            if (table.count(key)) {
                glu_ops.insert(static_cast<ggml_glu_op>(i));
            }
        }
        return std::make_tuple(ops, unary_ops, glu_ops);
    };
    static const auto supported_sets = build_supported_sets();
    static const auto & supported_ops = std::get<0>(supported_sets);
    static const auto & supported_unary_ops = std::get<1>(supported_sets);
    static const auto & supported_glu_ops = std::get<2>(supported_sets);

    switch (op->op) {
    case GGML_OP_UNARY:
        if (supported_unary_ops.find(ggml_get_unary_op(op)) == supported_unary_ops.end()) {
            return {false,
                    "unary op " + std::string(ggml_unary_op_name(ggml_get_unary_op(op))) + " has no op translator"};
        }
        break;
    case GGML_OP_GLU:
        if (supported_glu_ops.find(ggml_get_glu_op(op)) == supported_glu_ops.end()) {
            return {false, "GLU op " + std::string(ggml_glu_op_name(ggml_get_glu_op(op))) + " has no op translator"};
        }
        break;
    default:
        if (supported_ops.find(op->op) == supported_ops.end()) {
            return {false, "op " + std::string(ggml_op_name(op->op)) + " has no op translator"};
        }
        break;
    }
    return {true, ""};
}

const char * ov_frontend_gdn_unsupported_reason(const ggml_tensor * op) {
    if (op->src[3]->ne[0] != 1 && (op->op_params[0] > 1 || ggml_openvino_gdn_native_state_enabled()) &&
        !ov::frontend::ggml::op::gdn_per_key_gate_supported()) {
        return "GATED_DELTA_NET with a per-key gate needs an OpenVINO GatedDeltaNet with a rank-4 gate for state "
               "snapshots or the native state layout";
    }
    return nullptr;
}

bool ov_frontend_supports_off_grid_src(const ggml_tensor * op, int i) {
    return is_row_span_view(op->src[i]) || (i == 1 && GgmlOvDecoder::is_gdn_snapshot_writeback(op)) ||
           (i == 2 && GgmlOvDecoder::is_conv_state_snapshot_writeback(op));
}

bool ov_frontend_supports_overlapping_rows_src(const ggml_tensor * op, int i) {
    return is_sliding_window_view(op->src[i]);
}
