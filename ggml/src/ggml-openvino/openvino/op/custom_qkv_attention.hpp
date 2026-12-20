#pragma once

#include <memory>
#include <openvino/op/op.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

// Query rows per work-group of CustomQKVAttention's batch path (TQ in custom_qkv_attention.cl and
// custom_qkv_merge.cl): 64 with a GQA factor that is a multiple of 8, else 128
inline int64_t qkv_tile_rows(int64_t gqa) {
    return gqa % 8 == 0 ? 64 : 128;
}

// Key splits per tile of the batch path (N_SPLIT in custom_qkv_attention.cl and custom_qkv_merge.cl)
constexpr int64_t QKV_KEY_SPLITS = 4;

// Attention on a q8_0 / q4_0 KV cache in the ggml block layout, for decode and batches. OpenVINO has no kernel for this
// op: the GPU plugin runs the OpenCL kernel that the GGML_OPENVINO_CUSTOM_KERNELS XML file names for the type
// "CustomQKVAttention" (openvino/kernels/custom_kernels.xml). Inputs:
//   0 q      [1, R, Hq, D] f16: the query rows, padded to R (1 for decode, else a multiple of 128)
//   1 k, 2 v the whole cache [1, ctx, Hkv, row bytes] i8
//   3 mask   [1, 1, R, ctx] f16, read only below n_rows and n_kv
//   4 n_kv   [1] i64, the attended rows
//   5 n_rows [1] i64, the real query rows
// Output f32 (G = Hq / Hkv), for each entry and q head: sum_i p_i v_i (D values), then m and l (see CustomQKVMerge):
//   R == 1: [1, Hkv, n_part, G * (D + 2)], the keys split into n_part ranges;
//   R > 1:  [4, Hkv, R * QKV_KEY_SPLITS / TQ / 4, TQ * G * (D + 2)] with TQ = qkv_tile_rows(G): per tile of TQ rows
//           and split of the keys, one entry per query row; B = 4 makes the XML's local size 256 * B = 1024.
class CustomQKVAttention : public ov::op::Op {
public:
    OPENVINO_OP("CustomQKVAttention")

    CustomQKVAttention() = default;

    CustomQKVAttention(const ov::OutputVector & inputs,
                       float scale,
                       int64_t head_size,
                       int64_t kv_type,
                       int64_t n_part) :
        Op(inputs),
        m_scale(scale),
        m_head_size(head_size),
        m_kv_type(kv_type),
        m_n_part(n_part) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        const auto & q = get_input_partial_shape(0);
        const auto & k = get_input_partial_shape(1);
        ov::Dimension b = ov::Dimension::dynamic(), y = ov::Dimension::dynamic(), x = ov::Dimension::dynamic();
        if (q[1].is_static() && q[2].is_static() && k[2].is_static()) {
            const int64_t gqa = q[2].get_length() / k[2].get_length();
            const int64_t entry = gqa * (m_head_size + 2);
            const int64_t r = q[1].get_length();
            const int64_t tq = qkv_tile_rows(gqa);
            b = r == 1 ? 1 : 4;
            y = r == 1 ? m_n_part : (r + tq - 1) / tq * QKV_KEY_SPLITS / 4;
            x = r == 1 ? entry : tq * entry;
        }
        set_output_type(0, ov::element::f32, ov::PartialShape{b, k[2], y, x});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector & inputs) const override {
        return std::make_shared<CustomQKVAttention>(inputs, m_scale, m_head_size, m_kv_type, m_n_part);
    }

    // The GPU plugin turns each visited attribute into a #define for the kernel (see the XML file).
    bool visit_attributes(ov::AttributeVisitor & visitor) override {
        visitor.on_attribute("scale", m_scale);
        visitor.on_attribute("head_size", m_head_size);
        visitor.on_attribute("kv_type", m_kv_type);
        visitor.on_attribute("n_part", m_n_part);
        return true;
    }

private:
    float m_scale = 1.0f;
    int64_t m_head_size = 128;
    int64_t m_kv_type = 0;  // 0 q8_0, 1 q4_0
    int64_t m_n_part = 128;
};

// Combines CustomQKVAttention's entries into [1, R, Hq, D] f16: out = sum_p w_p acc_p / sum_p w_p l_p with
// w_p = exp(m_p - max_p m_p) (one entry per row for batches). Kernel: "CustomQKVMerge" in the XML file.
class CustomQKVMerge : public ov::op::Op {
public:
    OPENVINO_OP("CustomQKVMerge")

    CustomQKVMerge() = default;

    CustomQKVMerge(const ov::Output<ov::Node> & parts, int64_t head_size, int64_t n_part, int64_t n_heads) :
        Op({parts}),
        m_head_size(head_size),
        m_n_part(n_part),
        m_n_heads(n_heads) {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        const auto & p = get_input_partial_shape(0);
        ov::Dimension rows = ov::Dimension::dynamic();
        if (p.is_static()) {
            rows = p[0].get_length() == 1 ? 1 :
                                            p[0].get_length() * p[2].get_length() *
                                                qkv_tile_rows(m_n_heads / p[1].get_length()) / QKV_KEY_SPLITS;
        }
        set_output_type(0, ov::element::f16, ov::PartialShape{1, rows, m_n_heads, m_head_size});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector & inputs) const override {
        return std::make_shared<CustomQKVMerge>(inputs[0], m_head_size, m_n_part, m_n_heads);
    }

    bool visit_attributes(ov::AttributeVisitor & visitor) override {
        visitor.on_attribute("head_size", m_head_size);
        visitor.on_attribute("n_part", m_n_part);
        visitor.on_attribute("n_heads", m_n_heads);
        return true;
    }

private:
    int64_t m_head_size = 128;
    int64_t m_n_part = 128;
    int64_t m_n_heads = 32;
};

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
