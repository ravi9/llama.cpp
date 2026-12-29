// Attention on a ggml q8_0 / q4_0 KV cache in llama.cpp's layout, for the custom GPU op CustomQKVAttention
// (openvino/op/custom_qkv_attention.hpp): decode and batches in one op.
// K/V are the whole cache, the attended key count and the query row count are inputs, and the query rows are padded to
// R (1 for decode, else a multiple of 512), so the kernel's shapes change only with R.
//
// q      INPUT0  [1, R, Hq, D]   half: the query rows (B * S of the graph), padded to R
// k, v   INPUT1, INPUT2 [1, ctx, Hkv, row bytes]  char: each row is D / 32 ggml blocks
//        (q8_0: f16 scale + 32 int8, 34 bytes; q4_0: f16 scale + 16 bytes of 4-bit values, 18 bytes)
// mask   INPUT3  [1, 1, R, ctx]  half, read only below n_rows and n_kv
// n_kv   INPUT4  [1]  long: keys to attend (clamped to ctx)
// n_rows INPUT5  [1]  long: real query rows (clamped to R)
// out    OUTPUT0, for each query and q head g of the KV head: sum_i p_i v_i with p_i = exp(score_i - m), then m and
//        l = sum_i p_i (an empty or fully masked set of keys gives m = -inf, l = 0):
//        R == 1: [1, Hkv, N_PART, G * (D + 2)], one entry per key range (decode: the keys are split in ranges);
//        R > 1:  [4, Hkv, R * N_SPLIT / TQ / 4, TQ * G * (D + 2)]: per tile of TQ rows and split of the keys, one
//                entry per query row; work-group w = tile * N_SPLIT + split is at [w / Y, :, w % Y] (Y = dim 2).
//                B = 4 makes the XML's local size 256 * B = 1024 for batches (decode: 256).
// CustomQKVMerge combines the entries. SCALE, HEAD_SIZE (D) and KV_TYPE (0 q8_0, 1 q4_0) come from the op attributes.
//
// Work-group: 256 work-items (16 subgroups of 16) for decode, 1024 (64 subgroups) for batches.
// Decode: lane l of a subgroup owns the values [8 l, 8 l + 8) of a row; a range has max(MIN_KEYS, ceil(n_kv / N_PART))
// keys, done in chunks of PARTITION keys with a running max (online softmax), the q heads in blocks of G_BLOCK.
// Batch: a work-group takes TQ query rows and the q heads of one KV head (in groups of HPS); subgroup s takes 8 / HPS
// rows x HPS q heads = 8 queries, the M = 8 rows of the XMX (DPAS) multiply: rows 2 s, 2 s + 1 x 4 q heads (TQ 128),
// or with a GQA factor that is a multiple of 8, row s x 8 q heads (TQ 64), so that the K and V blocks are dequantized
// once for all q heads of the KV head (TQ x G = 512 queries per work-group for G 4 and 8). Per block of NB keys the
// work-group dequantizes the K and V rows once into local memory (f16, laid out as the DPAS B operands so that each
// operand is one subgroup block read), then each subgroup computes its 8 x NB scores and adds p * V with DPAS, keeping
// a running max. Local layout of both blocks: [16-key tile t][16-value chunk c][pair j][lane] of uints, where a uint
// holds values (2 j, 2 j + 1) of chunk c of key t * 16 + lane for K, and keys (t * 16 + 2 j, + 1) of value
// c * 16 + lane for V.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define PARTITION 256
#define MIN_KEYS 64
#define SG_SIZE 16
#define WG_SIZE 256                // decode
#define N_SG (WG_SIZE / SG_SIZE)
#define BAT_SG 64                  // batch: 1024 work-items
#define DPL (HEAD_SIZE / SG_SIZE)
#define G_BLOCK 4
#define HPS(gqa) ((gqa) % 8 == 0 ? 8 : 4)  // batch: q heads per subgroup
#define TQ(gqa) (BAT_SG * 8 / HPS(gqa))     // batch: query rows per work-group
#define N_SPLIT 4                  // batch: key splits per tile
#define NB 64
#if KV_TYPE == 0
#define BLOCK_BYTES 34
#else
#define BLOCK_BYTES 18
#endif
#if DPL != 8
#error "CustomQKVAttention: head size 128 only (8 values per lane)"
#endif
#if !defined(INPUT1_FORMAT_BFYX) || !defined(INPUT2_FORMAT_BFYX)
#error "CustomQKVAttention: K and V must be plain (BFYX) tensors"
#endif

#define INDEX(T, b, f, y, x) \
    (T##_OFFSET + (b) * T##_PITCHES[0] + (f) * T##_PITCHES[1] + (y) * T##_PITCHES[2] + (x) * T##_PITCHES[3])

// A row of one KV head: HEAD_SIZE / 32 blocks, ROW_BYTES bytes, 8-byte aligned (q8_0: 136 bytes, q4_0: 72).
#define ROW_BYTES (HEAD_SIZE / 32 * BLOCK_BYTES)
#define ROW_CHUNKS ((ROW_BYTES + 7) / 8)
#if ROW_CHUNKS > 2 * SG_SIZE
#error "CustomQKVAttention: row too long for the cooperative load"
#endif

// The 8-byte chunk i of the row, from the lane that loaded it
inline ulong row_chunk(const ulong mine, const ulong tail, const uint i) {
    const ulong a = intel_sub_group_shuffle(mine, i & (SG_SIZE - 1));
    const ulong b = intel_sub_group_shuffle(tail, i & (SG_SIZE - 1));
    return i < SG_SIZE ? a : b;
}

// Values j0 .. j0 + 7 of a row (they lie in one 32-value block). The subgroup loads the row with one coalesced read
// of 8-byte chunks (lane i: chunk i, and chunk 16 + i of a longer row); each lane then takes its 8 bytes and its
// block's scale from the chunks of the other lanes.
inline float8 load8(const __global char * row, const uint lane, const uint j0) {
    const __global ulong * c = (const __global ulong *) row;
    const ulong mine = lane < ROW_CHUNKS ? c[lane] : 0;
    const ulong tail = SG_SIZE + lane < ROW_CHUNKS ? c[SG_SIZE + lane] : 0;
    const uint blk = j0 / 32 * BLOCK_BYTES;
#if KV_TYPE == 0
    const uint start = blk + 2 + j0 % 32;
#else
    const uint start = blk + 2 + (j0 % 32 & 15);
#endif
    const uint sh = start % 8 * 8;
    const ulong lo = row_chunk(mine, tail, start / 8);
    const ulong hi = row_chunk(mine, tail, min(start / 8 + 1, (uint) ROW_CHUNKS - 1));
    const ulong data = sh == 0 ? lo : (lo >> sh) | (hi << (64 - sh));
    const ushort bits = (ushort) (row_chunk(mine, tail, blk / 8) >> (blk % 8 * 8));
    const float d = convert_float(as_half(bits));
#if KV_TYPE == 0
    return d * convert_float8(as_char8(data));
#else
    const uchar8 b = as_uchar8(data);
    const uchar8 n = j0 % 32 < 16 ? (b & (uchar8) 15) : (b >> (uchar8) 4);
    return d * (convert_float8(n) - 8.0f);
#endif
}

// Decode (R == 1): the keys of one range for all the q heads of a KV head.
inline void decode_range(const __global INPUT0_TYPE * q, const __global char * kc, const __global char * vc,
                         const __global INPUT3_TYPE * mask, __global OUTPUT0_TYPE * out, const uint n_kv,
                         const uint hkv, const uint gqa, __local float * scores, __local float * red,
                         __local float * sm_acc) {
    const uint n_part = OUTPUT0_DIMS[2];
    const uint part = get_group_id(1);
    const uint lid = get_local_id(0);
    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint j0 = lane * DPL;
    const uint per_part = max((uint) MIN_KEYS, (n_kv + n_part - 1) / n_part);
    const uint t_begin = min(part * per_part, n_kv);
    const uint t_end = min(t_begin + per_part, n_kv);
    const uint row_pitch = INPUT1_PITCHES[1];
    const __global half * mask_row = mask + INDEX(INPUT3, 0, 0, 0, 0);
    const uint mask_pitch = INPUT3_PITCHES[3];
    const uint q_head_pitch = INPUT0_PITCHES[2];
    const __global half * q0 = q + INDEX(INPUT0, 0, 0, hkv * gqa, j0);
    __global OUTPUT0_TYPE * o0 = out + INDEX(OUTPUT0, 0, hkv, part, 0);

    for (uint g0 = 0; g0 < gqa; g0 += G_BLOCK) {
        const uint ng = min((uint) G_BLOCK, gqa - g0);
        float8 qv[G_BLOCK];
        float8 acc[G_BLOCK];
        float m_run[G_BLOCK];
        float l_run[G_BLOCK];
        for (uint g = 0; g < G_BLOCK; g++) {
            qv[g] = g < ng ? convert_float8(vload8(0, q0 + (g0 + g) * q_head_pitch)) * (float) SCALE : (float8) 0.0f;
            acc[g] = (float8) 0.0f;
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
        }

        for (uint c = t_begin; c < t_end; c += PARTITION) {
            const uint n_t = min((uint) PARTITION, t_end - c);
            const __global char * kt = kc + c * row_pitch;
            const __global char * vt = vc + c * row_pitch;
            const __global half * mt = mask_row + c * mask_pitch;

            // 1. scores; no branch on the mask, so the loads of several keys are in flight
            __attribute__((opencl_unroll_hint(2))) for (uint i = sg; i < n_t; i += N_SG) {
                const float8 kv = load8(kt + i * row_pitch, lane, j0);
                const float mk = vload_half(i * mask_pitch, mt);
                for (uint g = 0; g < G_BLOCK; g++) {
                    const float score = sub_group_reduce_add(dot(qv[g].lo, kv.lo) + dot(qv[g].hi, kv.hi)) + mk;
                    if (lane == g) {
                        scores[g * PARTITION + i] = score;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // 2. max and exp per q head, rescale the sums so far
            for (uint g = 0; g < G_BLOCK; g++) {
                float m = -INFINITY;
                for (uint i = lid; i < n_t; i += WG_SIZE) {
                    m = fmax(m, scores[g * PARTITION + i]);
                }
                m = sub_group_reduce_max(m);
                if (lane == 0) {
                    red[g * N_SG + sg] = m;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float m_new[G_BLOCK];
            for (uint g = 0; g < G_BLOCK; g++) {
                m_new[g] = m_run[g];
                for (uint i = 0; i < N_SG; i++) {
                    m_new[g] = fmax(m_new[g], red[g * N_SG + i]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint g = 0; g < G_BLOCK; g++) {
                float sum = 0.0f;
                for (uint i = lid; i < n_t; i += WG_SIZE) {
                    const float p = m_new[g] == -INFINITY ? 0.0f : exp(scores[g * PARTITION + i] - m_new[g]);
                    scores[g * PARTITION + i] = p;
                    sum += p;
                }
                sum = sub_group_reduce_add(sum);
                if (lane == 0) {
                    red[g * N_SG + sg] = sum;
                }
                const float alpha = m_run[g] == -INFINITY ? 0.0f : exp(m_run[g] - m_new[g]);
                acc[g] *= alpha;
                l_run[g] *= alpha;
                m_run[g] = m_new[g];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint g = 0; g < G_BLOCK; g++) {
                for (uint i = 0; i < N_SG; i++) {
                    l_run[g] += red[g * N_SG + i];
                }
            }

            // 3. sum p_i v_i per q head
            __attribute__((opencl_unroll_hint(2))) for (uint i = sg; i < n_t; i += N_SG) {
                const float8 vv = load8(vt + i * row_pitch, lane, j0);
                for (uint g = 0; g < G_BLOCK; g++) {
                    acc[g] += scores[g * PARTITION + i] * vv;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);  // scores and red are reused by the next chunk
        }

        // sum the subgroups' values one q head at a time (keeps local memory within the batch path's size)
        for (uint g = 0; g < ng; g++) {
            vstore8(acc[g], 0, sm_acc + sg * HEAD_SIZE + j0);
            barrier(CLK_LOCAL_MEM_FENCE);
            __global OUTPUT0_TYPE * o = o0 + (g0 + g) * (HEAD_SIZE + 2);
            if (lid < HEAD_SIZE) {
                float a = 0.0f;
                for (uint i = 0; i < N_SG; i++) {
                    a += sm_acc[i * HEAD_SIZE + lid];
                }
                o[lid] = (OUTPUT0_TYPE) a;
            }
            if (lid == 0) {
                o[HEAD_SIZE] = (OUTPUT0_TYPE) m_run[g];
                o[HEAD_SIZE + 1] = (OUTPUT0_TYPE) l_run[g];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

// Batch (R > 1): all n_kv keys for TQ query rows and the q heads of one KV head.
inline void batch_tile(const __global INPUT0_TYPE * q, const __global char * kc, const __global char * vc,
                       const __global INPUT3_TYPE * mask, __global OUTPUT0_TYPE * out, const uint n_kv,
                       const uint hkv, const uint gqa, __local uint * k_blk, __local uint * v_blk) {
    const uint wg = get_group_id(1);
    const uint tile = wg / N_SPLIT;
    // the split's keys, whole NB blocks
    const uint per_split = ((n_kv + N_SPLIT - 1) / N_SPLIT + NB - 1) / NB * NB;
    const uint k_begin = min(wg % N_SPLIT * per_split, n_kv);
    const uint k_end = min(k_begin + per_split, n_kv);
    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint j0 = lane * DPL;
    const uint row_pitch = INPUT1_PITCHES[1];
    const uint mask_pitch = INPUT3_PITCHES[3];
    const uint q_head_pitch = INPUT0_PITCHES[2];
    // the subgroup's query rows (rps) and q heads per pass (hps)
    const uint hps = HPS(gqa);
    const uint rps = 8 / hps;
    const uint r0 = tile * TQ(gqa) + sg * rps;
    const __global half * mrow[2] = {mask + INDEX(INPUT3, 0, 0, r0, 0), mask + INDEX(INPUT3, 0, 0, r0 + rps - 1, 0)};

    for (uint g0 = 0; g0 < gqa; g0 += hps) {
        // A operand of the QK^T multiplies: per 16-value chunk c of D, query m (row r0 + m / hps, q head
        // g0 + m % hps) in component m, value c * 16 + lane
        short8 aq[HEAD_SIZE / 16];
        for (uint c = 0; c < HEAD_SIZE / 16; c++) {
            short qa[8];
            for (uint m = 0; m < 8; m++) {
                const __global half * qr = q + INDEX(INPUT0, 0, r0 + m / hps, hkv * gqa + g0 + m % hps, 0);
                qa[m] = as_short(qr[c * 16 + lane]);
            }
            aq[c] = vload8(0, qa);
        }
        float8 acc[HEAD_SIZE / 16];  // component m: query m, value c * 16 + lane
        for (uint c = 0; c < HEAD_SIZE / 16; c++) {
            acc[c] = (float8) 0.0f;
        }
        float m_run[8], l_lane[8];
        for (uint m = 0; m < 8; m++) {
            m_run[m] = -INFINITY;
            l_lane[m] = 0.0f;
        }

        for (uint kb = k_begin; kb < k_end; kb += NB) {
            // dequantize the block's K and V rows into local memory: subgroup sg takes K row sg, and with sg < NB / 2 also
            // the V rows 2 sg and 2 sg + 1
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint i = sg; i < NB + NB / 2; i += BAT_SG) {
                if (i < NB) {
                    const float8 x = kb + i < k_end ? load8(kc + (kb + i) * row_pitch, lane, j0) : (float8) 0.0f;
                    const uint4 u = as_uint4(convert_half8(x));  // value pairs (j0 + 2 e, + 1)
                    __local uint * kp = k_blk + ((i / 16 * 8 + lane / 2) * 8 + (lane & 1) * 4) * 16 + i % 16;
                    kp[0] = u.s0;
                    kp[16] = u.s1;
                    kp[32] = u.s2;
                    kp[48] = u.s3;
                } else {
                    // V as the DPAS B operand: keys 2 j and 2 j + 1 of value d packed in one uint
                    const uint t0 = kb + 2 * (i - NB);
                    const float8 x0 = t0 < k_end ? load8(vc + t0 * row_pitch, lane, j0) : (float8) 0.0f;
                    const float8 x1 = t0 + 1 < k_end ? load8(vc + (t0 + 1) * row_pitch, lane, j0) : (float8) 0.0f;
                    const uint8 u = convert_uint8(as_ushort8(convert_half8(x0))) |
                                    (convert_uint8(as_ushort8(convert_half8(x1))) << (uint8) 16);
                    const uint p = i - NB;  // key pair
                    vstore8(u, 0, v_blk + ((p / 8 * 8 + lane / 2) * 8 + p % 8) * 16 + (lane & 1) * 8);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // scores of the 8 queries for the block's keys, in 16-key tiles: lane = key
            float s[NB / 16][8];
            float bm[8];
            for (uint m = 0; m < 8; m++) {
                bm[m] = -INFINITY;
            }
            for (uint t = 0; t < NB / 16; t++) {
                float8 st = (float8) 0.0f;
                for (uint c = 0; c < HEAD_SIZE / 16; c++) {
                    const int8 b = as_int8(intel_sub_group_block_read8(k_blk + (t * 8 + c) * 128));
                    st = intel_sub_group_f16_f16_matrix_mad_k16(aq[c], b, st);
                }
                vstore8(st, 0, s[t]);
                const uint key = kb + t * 16 + lane;
                const float mk[2] = {key < k_end ? vload_half(key * mask_pitch, mrow[0]) : -INFINITY,
                                     key < k_end ? vload_half(key * mask_pitch, mrow[1]) : -INFINITY};
                for (uint m = 0; m < 8; m++) {
                    s[t][m] = s[t][m] * (float) SCALE + mk[m / hps];
                    bm[m] = fmax(bm[m], s[t][m]);
                }
            }
            float alpha[8];
            for (uint m = 0; m < 8; m++) {
                const float m_new = fmax(m_run[m], sub_group_reduce_max(bm[m]));
                alpha[m] = m_run[m] == -INFINITY ? 0.0f : native_exp(m_run[m] - m_new);
                float ls = 0.0f;
                for (uint t = 0; t < NB / 16; t++) {
                    s[t][m] = m_new == -INFINITY ? 0.0f : native_exp(s[t][m] - m_new);
                    ls += s[t][m];
                }
                l_lane[m] = l_lane[m] * alpha[m] + ls;
                m_run[m] = m_new;
            }
            const float8 av = vload8(0, alpha);
            for (uint c = 0; c < HEAD_SIZE / 16; c++) {
                acc[c] *= av;
            }
            // p * V: A = p (component m: query m, lane = key of the tile), B = V pairs (lane = value)
            for (uint t = 0; t < NB / 16; t++) {
                const short8 ap = as_short8(convert_half8(vload8(0, s[t])));
                for (uint c = 0; c < HEAD_SIZE / 16; c++) {
                    const int8 b = as_int8(intel_sub_group_block_read8(v_blk + (t * 8 + c) * 128));
                    acc[c] = intel_sub_group_f16_f16_matrix_mad_k16(ap, b, acc[c]);
                }
            }
        }

        // write the 8 queries: entry (row r0 + m / hps - tile * TQ, q head g0 + m % hps) of the tile's output row
        __global OUTPUT0_TYPE * o0 = out + INDEX(OUTPUT0, wg / OUTPUT0_DIMS[2], hkv, wg % OUTPUT0_DIMS[2], 0);
        for (uint m = 0; m < 8; m++) {
            const uint rr = sg * rps + m / hps;
            __global OUTPUT0_TYPE * o = o0 + (rr * gqa + g0 + m % hps) * (HEAD_SIZE + 2);
            for (uint c = 0; c < HEAD_SIZE / 16; c++) {
                float a[8];
                vstore8(acc[c], 0, a);
                o[c * 16 + lane] = (OUTPUT0_TYPE) a[m];
            }
            const float l = sub_group_reduce_add(l_lane[m]);
            if (lane == 0) {
                o[HEAD_SIZE] = (OUTPUT0_TYPE) m_run[m];
                o[HEAD_SIZE + 1] = (OUTPUT0_TYPE) l;
            }
        }
    }
}

__attribute__((intel_reqd_sub_group_size(SG_SIZE)))
__kernel void custom_qkv_attention(const __global INPUT0_TYPE * q,
                                   const __global INPUT1_TYPE * k,
                                   const __global INPUT2_TYPE * v,
                                   const __global INPUT3_TYPE * mask,
                                   const __global INPUT4_TYPE * kv_len,
                                   const __global INPUT5_TYPE * row_count,
                                   __global OUTPUT0_TYPE * out) {
    // the shape macros are array literals: read them once here, not in the loops
    const uint n_r = INPUT0_DIMS[1];
    const uint ctx = INPUT1_DIMS[1];
    const uint n_kv = (uint) clamp(kv_len[0], (INPUT4_TYPE) 0, (INPUT4_TYPE) ctx);
    const uint n_rows = (uint) clamp(row_count[0], (INPUT5_TYPE) 0, (INPUT5_TYPE) n_r);
    const uint n_heads_kv = INPUT1_DIMS[2];
    const uint gqa = INPUT0_DIMS[2] / n_heads_kv;
    const uint hkv = get_group_id(0);  // KV heads first: the work-groups that run together read the same rows
    const __global char * kc = (const __global char *) k + INDEX(INPUT1, 0, 0, hkv, 0);
    const __global char * vc = (const __global char *) v + INDEX(INPUT2, 0, 0, hkv, 0);

    // one local buffer for both paths: decode scores, red, sm_acc; batch K and V blocks
    // decode: G_BLOCK * PARTITION + G_BLOCK * N_SG + N_SG * HEAD_SIZE floats (13 KB); batch: NB * HEAD_SIZE floats
    // (32 KB at NB 64) -> 4 work-groups of 256 per Xe core
#define DEC_SMEM (G_BLOCK * PARTITION + G_BLOCK * N_SG + N_SG * HEAD_SIZE)
#define BAT_SMEM (NB * HEAD_SIZE)
    __local float smem[DEC_SMEM > BAT_SMEM ? DEC_SMEM : BAT_SMEM];

    if (n_r == 1) {
        decode_range(q, kc, vc, mask, out, n_kv, hkv, gqa, smem, smem + G_BLOCK * PARTITION,
                     smem + G_BLOCK * PARTITION + G_BLOCK * N_SG);
    } else if (get_group_id(1) / N_SPLIT * TQ(gqa) < n_rows) {
        batch_tile(q, kc, vc, mask, out, n_kv, hkv, gqa, (__local uint *) smem,
                   (__local uint *) (smem + NB * HEAD_SIZE / 2));
    }
}
