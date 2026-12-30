// Merge of CustomQKVAttention's entries, for the custom GPU op CustomQKVMerge.
// parts INPUT0  float, per entry and q head g: acc (D values), m, l
//       R == 1: [1, Hkv, N_PART, G * (D + 2)], one entry per key range;
//       R > 1:  [4, Hkv, R * N_SPLIT / TQ / 4, TQ * G * (D + 2)]: per tile and key split, one entry per query
//               row; work-group w = tile * N_SPLIT + split at [w / Y, :, w % Y] (Y = dim 2)
// out   OUTPUT0 [1, R, Hq, D] half: sum_p w_p acc_p / sum_p w_p l_p with w_p = exp(m_p - max_p m_p) (0 if no key)
// HEAD_SIZE (D) and N_PART come from the op attributes.
// Work-group: HEAD_SIZE work-items per (q head, query row); work-item i owns value i.

#define SG_SIZE 16
#define WG_SIZE HEAD_SIZE
#define N_SG (WG_SIZE / SG_SIZE)
#define TQ(gqa) ((gqa) % 8 == 0 ? 64 : 128)  // CustomQKVAttention's query rows per work-group
#define N_SPLIT 4

__attribute__((intel_reqd_sub_group_size(SG_SIZE)))
__kernel void custom_qkv_merge(const __global INPUT0_TYPE * parts, __global OUTPUT0_TYPE * out) {
    const uint n_r = OUTPUT0_DIMS[1];
    const uint gqa = OUTPUT0_DIMS[2] / INPUT0_DIMS[1];
    const uint h = get_group_id(0);
    const uint r = get_group_id(1);
    const uint lid = get_local_id(0);
    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    __global OUTPUT0_TYPE * o = out + OUTPUT0_OFFSET + r * OUTPUT0_PITCHES[1] + h * OUTPUT0_PITCHES[2] + lid;

    if (n_r > 1) {
        // combine the tile's key splits
        const uint y_dim = INPUT0_DIMS[2];
        const __global INPUT0_TYPE * e[N_SPLIT];
        float mx = -INFINITY;
        for (uint s = 0; s < N_SPLIT; s++) {
            const uint w = r / TQ(gqa) * N_SPLIT + s;
            e[s] = parts + INPUT0_OFFSET + w / y_dim * INPUT0_PITCHES[0] + (h / gqa) * INPUT0_PITCHES[1] +
                   w % y_dim * INPUT0_PITCHES[2] + ((r % TQ(gqa)) * gqa + h % gqa) * (HEAD_SIZE + 2);
            mx = fmax(mx, e[s][HEAD_SIZE]);
        }
        float num = 0.0f, den = 0.0f;
        for (uint s = 0; s < N_SPLIT; s++) {
            const float m_s = e[s][HEAD_SIZE];
            const float w = m_s == -INFINITY ? 0.0f : exp(m_s - mx);
            num += w * e[s][lid];
            den += w * e[s][HEAD_SIZE + 1];
        }
        *o = (OUTPUT0_TYPE) (den > 0.0f ? num / den : 0.0f);
        return;
    }

    const uint part_pitch = INPUT0_PITCHES[2];
    const __global INPUT0_TYPE * p0 =
        parts + INPUT0_OFFSET + (h / gqa) * INPUT0_PITCHES[1] + (h % gqa) * (HEAD_SIZE + 2);

    __local float w[N_PART];
    __local float red[N_SG];

    // max of the ranges' maxima
    float m = -INFINITY;
    for (uint p = lid; p < N_PART; p += WG_SIZE) {
        const float mp = p0[p * part_pitch + HEAD_SIZE];
        w[p] = mp;
        m = fmax(m, mp);
    }
    m = sub_group_reduce_max(m);
    if (lane == 0) {
        red[sg] = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mx = -INFINITY;
    for (uint i = 0; i < N_SG; i++) {
        mx = fmax(mx, red[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // weights and the denominator
    float l = 0.0f;
    for (uint p = lid; p < N_PART; p += WG_SIZE) {
        const float wp = w[p] == -INFINITY ? 0.0f : exp(w[p] - mx);
        w[p] = wp;
        l += wp * p0[p * part_pitch + HEAD_SIZE + 1];
    }
    l = sub_group_reduce_add(l);
    if (lane == 0) {
        red[sg] = l;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float den = 0.0f;
    for (uint i = 0; i < N_SG; i++) {
        den += red[i];
    }

    // numerator; empty ranges (w = 0, the same for the whole work-group) are skipped
    float acc = 0.0f;
    for (uint p = 0; p < N_PART; p++) {
        const float wp = w[p];
        if (wp != 0.0f) {
            acc += wp * p0[p * part_pitch + lid];
        }
    }
    *o = (OUTPUT0_TYPE) (den > 0.0f ? acc / den : 0.0f);
}
