# GPU custom kernels

OpenCL kernels that the OpenVINO GPU plugin runs as custom ops. Set `GGML_OPENVINO_CUSTOM_KERNELS` to the path of [custom_kernels.xml](custom_kernels.xml) to use them:

```sh
GGML_OPENVINO_CUSTOM_KERNELS=ggml/src/ggml-openvino/openvino/kernels/custom_kernels.xml \
./build/bin/llama-completion -m model.gguf -fa on -ctk q8_0 -ctv q8_0 -p "..."
```

The release packages and the Docker image do not have these files: take this directory from the source tree of the same version.

The XML file names each kernel's source, its `#define`s and its work sizes. The GPU plugin reads it through the `CONFIG_FILE` property and compiles a kernel for each shape of its op. A translator uses a custom op only when the file has its kernel (`ggml_openvino_has_custom_kernel()`), so without the variable, or on other devices, nothing changes.

## Attention on a q8_0 / q4_0 KV cache

`FLASH_ATTN_EXT` with a q8_0 or q4_0 KV cache (`-ctk q8_0 -ctv q8_0`). Without the kernels, the built-in path dequantizes the attended part of the cache to f16 in every layer and for every token, which makes long-context decode slow. Two custom ops read the cache bytes directly:

| Op | Kernel | Does |
|---|---|---|
| `CustomQKVAttention` | [custom_qkv_attention.cl](custom_qkv_attention.cl) | Scores, online softmax and `p * V` on the q8_0 / q4_0 blocks. Decode (one query row): the keys are split into ranges, one work-group of 256 work-items per (KV head, range). Batches: one work-group of 1024 work-items per (KV head, tile of 128 query rows, or 64 with a GQA factor that is a multiple of 8, quarter of the keys); the K and V blocks are dequantized once into local memory and multiplied with XMX (DPAS). |
| `CustomQKVMerge` | [custom_qkv_merge.cl](custom_qkv_merge.cl) | Combines the partial results (one per key range or key split) into `[1, R, Hq, D]`. |

The op classes are in [custom_qkv_attention.hpp](../op/custom_qkv_attention.hpp). The translator ([flash_attn_ext.cpp](../op/flash_attn_ext.cpp)) uses them when both kernels are in the XML file, the cache is q8_0 or q4_0 in the 4-D layout (one sequence, or `-kvu`), the head size is 128, the GQA factor is a multiple of 4, every selected GPU has XMX (`GPU_HW_MATMUL` in `ov::device::capabilities`) and is Xe2 or newer (DPAS at subgroup size 16) and the attention has a mask and no soft-capping; otherwise it keeps the built-in path. Three points make a custom op work inside the per-token graph:

- **Shapes that rarely change.** Shapes are `#define`s, and each new shape costs a compile of the kernel in every layer. The ops therefore take the whole cache (`ctx` rows) plus the attended key count as an input, and the query rows padded to `R` (1 for decode, else a multiple of 512) plus the real row count as an input. A model compiles the kernels once for decode and once per value of `R`.
- **No copy of the cache.** The cache read stays a `VariadicSplit` of the cache with a runtime length, so the GPU plugin still writes the new rows in place (StatelessKV) and hands the whole cache to the kernel. K and V use `format="any"` in the XML file: with `BFYX` the plugin adds a reorder that copies the whole cache in every layer.
- **One custom op for decode and batches.** The kernel picks its path from the output shape: batch dimension 1 for decode, 4 for batches, which makes the XML's local size (`256*B`) 256 or 1024. One op keeps one compiled model; an `If` per layer would give each branch its own memory, which takes more VRAM after a prompt.

Limitations: GPU only; head size 128, a GQA factor (q heads per KV head) that is a multiple of 4 and GPUs with XMX, Xe2 or newer (not Arc A-series or Arrow Lake H), only; per-stream KV caches (`-np 2` without `-kvu`) and sliding-window layers keep the built-in path. With `-kvu`, several sequences use the kernels. Prompts with `-ub` above 512 can be slower than the built-in path. The model caches (`GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, and `CACHE_DIR` from `GGML_OPENVINO_CACHE_DIR` or `GGML_OPENVINO_GPU_CONFIG`) are off with the kernels.
