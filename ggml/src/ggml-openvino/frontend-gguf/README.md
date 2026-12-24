# OpenVINO GGUF frontend translation path

With `-DGGML_OPENVINO_GGUF_FRONTEND=ON`, the `ggml-openvino` backend converts ggml graphs with the OpenVINO GGUF
frontend (`openvino::frontend::gguf`), which owns the op translations, instead of the in-tree translator in
[`../openvino/`](../openvino). Everything else is the same backend: buffers, quantization, graph analysis
(`GgmlOvDecoder` in [`../ggml-decoder.h`](../ggml-decoder.h)), compilation, the compiled model cache and inference are
shared, and only this directory is compiled in place of the translator sources in `openvino/` (`openvino/*.cpp`, `openvino/op/*.cpp`) (see [`../frontend.h`](../frontend.h)).

| File | Contents |
| --- | --- |
| `gguf-decoder.*` | `GgmlOvGgufDecoder`: the `ov::frontend::gguf::GgufDecoder` interface over the shared graph analysis (typed attributes, node-scoped `visit_subgraph`, `kv_view` descriptors, runtime inputs) |
| `ov-frontend.cpp` | `frontend.h` for this path: `gguf::FrontEnd` conversion with its extensions and the stateful mask rewrite |
| `supports-op.cpp` | the list of ops the frontend translates and the variants it does not handle; the shared `supports_op` rules are in `../supports-op.cpp` |
| `gguf-settings.h` | settings read only on this path |

## Build

Add `-DGGML_OPENVINO_GGUF_FRONTEND=ON` to the usual OpenVINO configure line from [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md):

```sh
cmake -B build/ReleaseOV -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON -DGGML_OPENVINO_GGUF_FRONTEND=ON
cmake --build build/ReleaseOV --parallel
```

This requires an OpenVINO build that exports the `openvino::frontend::gguf` CMake target and has the GGUF frontend
changes of https://github.com/openvinotoolkit/openvino/pull/38769 (`openvino/frontend/gguf/push_scale_before_matmul.hpp`).
OpenVINO 2026.5 exports the target without that header. Configuration fails with an explicit error if either is missing.

## Differences from the in-tree translator

All `GGML_OPENVINO_*` variables in [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md) keep their meaning, with these exceptions:

- The KV length is not rounded up to shared buckets (power-of-two KV lengths on GPU, decode buckets on NPU): the
  frontend reads the KV cache through `kv_view` descriptors whose runtime length must be the live KV length of the graph.
- NPU HFA prefill (`GGML_OPENVINO_NPU_HFA_PREFILL`) needs a history-size input that only the in-tree translator creates,
  so it has no effect.
- Stateful execution uses the frontend's `GGUFMakeStateful`, followed by the shared `KVStateSeqAxis` relayout and a
  rewrite of the attention masks to the length of the state.
- A quantized KV cache (`-ctk` / `-ctv` `q8_0` or `q4_0`) is not supported. It stops with an error if the cache is in
  this backend's buffer; with `-nkvo` the attention runs on the CPU instead.
- `MUL_MAT` with an f32-precision src1 (`ggml_prec_set_src(..., GGML_PREC_F32, 1)`) and `SOLVE_TRI` run on the CPU.

Settings that only apply to this path:

| Variable | Devices | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `GGML_OPENVINO_DISABLE_SCALE_REORDER` | GPU, NPU | Boolean | `0` | Apply a constant scale (Granite's residual and attention multipliers) before the MatMul it follows instead of after it, so an f16 plugin does not overflow on blocks whose unscaled result is out of range. The result is identical in exact arithmetic. Not applied on the CPU, which runs in f32. `1` turns it off. |
