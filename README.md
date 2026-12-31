# Comfy Kitchen XPU

> [!IMPORTANT]
> **Experimental Intel XPU fork — limited validation scope**
>
> The XPU changes in this fork are developed and performance-tuned for work
> related to [Intel llm-scaler](https://github.com/intel/llm-scaler), primarily
> on Ubuntu 24.04 LTS with Intel Arc Pro B70.
>
> Other operating systems, GPU models, software environments, workloads, and
> configurations are outside the validated scope. Their compatibility,
> correctness, output quality, stability, and performance are not guaranteed.
>
> If you have a specific requirement outside the current scope, you may open a
> relevant issue with the complete environment, expected use case, and a
> reproducible example. Opening an issue provides a way to document and discuss
> the request. Whether it can be explored or supported will depend on its
> relevance, reproducibility, and available capacity. The validated scope will
> be updated only after any additional support has been implemented and
> validated.
>
> This work is experimental. Ongoing support, maintenance, compatibility
> updates, and future development depend on available time, capacity, and
> project priorities.

Intel XPU integration for
[Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen), backed
by the optional
[`omni_xpu_kernel`](https://github.com/intel/llm-scaler/tree/main/omni/omni_xpu_kernel)
native package.

This repository keeps Comfy Kitchen's public APIs and backend dispatch model,
then adds an experimental Intel XPU backend, QuantizedTensor integration,
target-aware companion-wheel tooling, and device validation for Intel BMG and
PTL-H GPUs.

> The Kitchen Python source is shared by BMG and PTL-H. The native
> `omni_xpu_kernel` wheel, CUTE/LGRF/core shared objects, Docker image, and
> acceptance results are **not** portable between GPU targets.

## Relationship to upstream

This repository is a fork of
[Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen). We thank
the upstream maintainers and contributors for the library architecture,
operator APIs, QuantizedTensor design, backend registry, eager/CUDA/Triton
implementations, packaging, and tests on which this work is built.

The XPU development line includes upstream Comfy Kitchen `0.2.45` at
[`ad95d1c60679cc449d42258892885935eef7d591`](https://github.com/Comfy-Org/comfy-kitchen/commit/ad95d1c60679cc449d42258892885935eef7d591).
The Intel-specific work in this fork is intentionally optional: importing
Comfy Kitchen remains safe when PyTorch XPU, `omni_xpu_kernel`, its native
extension, or Intel GPU hardware is absent.

The native XPU implementation comes from Intel's
[`llm-scaler`](https://github.com/intel/llm-scaler) project. We also thank its
maintainers and contributors; this repository provides the Comfy Kitchen
adapter and companion-wheel integration rather than redefining ownership of
that native project.

The original upstream CUDA and generic-backend README is retained
[at the bottom of this page](#upstream-readme-reference) for reference.

## What this fork adds

- An `xpu` backend that negotiates the native symbols actually supplied by
  `omni_xpu_kernel` before registering capabilities.
- Intel implementations and adapters for INT8, INT8 ConvRot, FP8
  quantize/dequantize and stochastic rounding, SVDQuant W4A4, arbitrary-2x2
  RoPE, fused RMSNorm+RoPE (including partial split-half in-place views), AdaLN,
  RMS-AdaLN, fused SwiGLU+INT8 input quantization, ConvRot W4A4, FP8 W8A16,
  managed GGUF dequantization, and Nunchaku-compatible SVDQuant W4A16 dispatch.
- Native XPU routes for Gated Delta decode, causal DeltaNet convolution,
  per-frame GroupNorm with SiLU and padding, FP16 linear and Conv3D, and the
  RMSNorm and scaled-residual stages of INT8 linear.
- XPU-aware QuantizedTensor lifecycle, device migration, `linear`, `mm`,
  `addmm`, transpose, serialization, and prepared-weight paths.
- Target-checked companion-wheel construction for BMG and PTL-H, including
  Torch ABI, package target, core AOT target, LGRF, CUTE, and clean-install
  validation.
- XPU operator tests, portable tensor tests, and self-hosted device workflows.

The XPU backend registers each capability independently from the native symbols
available in the installed companion wheel.

## XPU support matrix

This matrix follows the [upstream per-function format](https://github.com/Comfy-Org/comfy-kitchen#backend-capabilities-matrix)
for the fork's `0.2.45` API and matching `omni_xpu_kernel` companion package.
✓ means the fork has a native XPU route when the matching companion symbol is
present; an empty cell means it does not. Triton or PyTorch eager fallbacks do
not count as XPU backend support. A ✓ may still have dtype, shape, layout, or
numeric limits.

| Function | xpu |
| --- | --- |
| `quantize_per_tensor_fp8` | ✓ |
| `dequantize_per_tensor_fp8` | ✓ |
| `stochastic_rounding_fp8` | ✓ |
| `quantize_nvfp4` | |
| `dequantize_nvfp4` | |
| `scaled_mm_nvfp4` | |
| `quantize_mxfp8` | |
| `dequantize_mxfp8` | |
| `scaled_mm_mxfp8` | |
| `adaln` | ✓ |
| `rms_adaln` | ✓ |
| `na3d` | ✓ |
| `na2d` | |
| `sol_attn` | ✓ |
| `int8_attention` | |
| `apply_rope` | ✓ |
| `apply_rope1` | ✓ |
| `apply_rope_split_half` | ✓ |
| `apply_rope_split_half1` | ✓ |
| `rms_rope` | ✓ |
| `rms_rope1` | ✓ |
| `rms_rope_split_half` | ✓ |
| `rms_rope_split_half1` | ✓ |
| `quantize_int8_rowwise` | ✓ |
| `quantize_int8_tensorwise` | ✓ |
| `quantize_and_rotate_rowwise` | ✓ |
| `quantize_int8_convrot_weight` | ✓ |
| `dequantize_int8_simple` | ✓ |
| `dequantize_int8_simple_dtype` | ✓ |
| `dequantize_int8_convrot_weight_dtype` | ✓ |
| `int8_linear` | ✓ |
| `gemv_awq_w4a16` | ✓ |
| `quantize_svdquant_w4a4` | ✓ |
| `scaled_mm_svdquant_w4a4` | ✓ |
| `convrot_w4a4_linear` | ✓ |
| `quantize_convrot_w4a4_weight` | ✓ |
| `dequantize_convrot_w4a4_weight` | ✓ |
| `fp16_linear` | ✓ |
| `fp16_conv3d` | ✓ |
| `group_norm_silu_pad3d` | ✓ |
| `gated_delta_decode_fused` | ✓ |
| `deltanet_conv_step` | ✓ |
| `sol_attn_chunked` | ✓ |
| `svdquant_w4a16_linear` | ✓ |
| `dequantize_gguf` | ✓ |
| `prequantize_int8_attention` | |
| `int8_attention_from_prequantized` | |
| `flash_attention_decode` | ✓ |
| `flash_attention_decode_gqa` | ✓ |
| `flash_attention_decode_step_merge` | ✓ |
| `gated_delta_decode_deferred` | ✓ |
| `deltanet_conv_step_deferred` | ✓ |
| `quantize_w4a8_int8_weight` | |
| `dequantize_w4a8_int8_weight` | |
| `w4a8_int8_linear` | ✓ |

The B70 `na3d` route accepts contiguous, 64-byte-aligned BF16 Q/K/V with
head dimension 64. A companion exporting `na3d_windowed` supports positive
per-axis window sizes and independent causal flags for time, height and width.
Companions exporting only `na3d` retain their three non-causal windows
(`3×5×5`, `3×7×7`, `11×11×11`).

The eight RoPE functions also have in-place forms with the same XPU coverage.

XPU Sol attention supports rectangular Q/K through the existing sidecar when
`q_offset` is 64-aligned and each partial Q block can be exactly repeated to
fill its physical K block. This adapter pads Q to K's length, so its work and
temporary memory scale with K's length; the sidecar's quantized routing remains approximate. These
rectangular calls require `token_aug=0`. Other offsets and query tails retain
the Torch fallback, whose reference ignores `token_aug`.

For the measured B70 BF16 profile with batch 1, 4 heads, D128, K=8192,
Q=64 or 128, offset 64, `topk_ratio=.25` and `sink_blocks=[0,1]`, automatic
dispatch prefers Torch when it is available. The Q=128 Torch path improved
Graph time but used more temporary memory and was slower for ordinary calls
in the measured case. Use `ck.use_backend("xpu")` to retain the lower-memory
native route, or disable `eager` when Torch is unavailable.

`key_order_from` on XPU is accepted only when `sink_blocks` or `sink_q`
forces every attention pair to be exact, where row reordering is mathematically
unnecessary. Sparse row reordering remains unsupported and is rejected rather
than silently ignored.

The `zero_pad`/`out`/strided-view forms for Conv3D and GroupNorm remain
available. W4A8 and W6A8 use the upstream packed layout and quantization
contract. Native capabilities depend on the installed companion wheel.
Use `ck.list_backends()["xpu"]["capabilities"]` for registry operators and the
decode APIs' `is_available` functions for their separate native entry points.

XPU GQA decode splits queries longer than eight rows into native calls. Ring
windows additionally require a companion exporting `decode_attention_window`;
older companions use the Torch fallback. Tree and step merge still fall back
to Torch for more than eight rows. For the measured B70 BF16 profiles with
batch 1 and `(heads, kv_heads, head_dim, capacity)` equal to `(16, 4, 128, 4096)`
or `(32, 4, 256, 16384)`, automatic dispatch uses Torch for the measured slow
16-row non-ring and full-window cases, as well as the latter profile's 8-row
full-window case. Other shapes retain their existing dispatch. These Torch
paths can use more temporary device memory; `ck.use_backend("xpu")` retains native decode
for memory-constrained workloads. `ck.use_backend("eager")` selects Torch.
Native ring performance varies with window, shape, and Graph execution.

### SiTU activation

`input_act="situ"` consumes `[hidden | gate]` halves and halves the input width.
A matching companion provides native SiTU, optional ConvRot and INT8 quantization
for BF16/FP16 inputs with activated width up to 8192 and ConvRot groups 64/256.
This path is shared by INT8 and W4A8/W6A8 linear. Wider inputs and companions
without gated quantization use device-side Torch activation preparation.
Linear dispatch still follows the packed-decode requirements below. Backend
overrides continue to apply.

### ConvRot W4A4 on Intel XPU

Any model that calls `convrot_w4a4_linear` can use signed INT4 DPAS when
the installed companion supports the selected XPU. The BMG companion targets
Battlemage G21 and G31. It accepts FP16/BF16 inputs with `linear_dtype="int4"`,
input width divisible by 64, and contiguous, 64-byte-aligned packed INT4
weights with output width divisible by 16 and one scale per output. Kitchen
converts scales to FP32 and optional bias to the activation dtype before dispatch.
If the companion lacks the DPAS entry point or declines a supported projection,
Kitchen unpacks the signed INT4 values and uses its existing INT8 GEMM.
It uses the companion's signed unpack kernel when available and otherwise
decodes the nibbles with Torch on the same device.
`linear_dtype="int8"` continues to use INT8 activations.

### Decode APIs

`QuantizedTensor.linear_input_act` accepts the upstream input activation and
scaled-residual arguments. With a matching companion, symmetric W4A8 uses a
packed-weight native GEMV for one to eight activation rows, decoding each group
onto the INT8 grid inside the dot product. FP32 and FP8 E4M3 group scales and
the upstream codebook are supported without materializing a full INT8 weight.
Activation and residual preparation retain their existing contracts. W6A8,
row counts above eight and empty batches retain the established native INT8 GEMM route.
For W4A8 decode with one to eight rows, the XPU backend requires contiguous
`qdata` and `s_rel`, FP32 or FP8 E4M3 group scales, and a matching packed-decode
companion. A violated layout/dtype contract or missing companion raises an
explicit error before activation preparation; it does not silently materialize
a full INT8 weight and switch to the older GEMM API.
CUDA's resident MMA weight records are unpacked
to canonical storage when moved to XPU or CPU; XPU does not produce that layout.

BF16 GQA decode, current-step merging, and the growing INT8 KV cache use native
SYCL entry points in `omni_xpu_kernel`. They work with Kitchen Triton disabled
and respect an explicit eager override. GQA and step merge accept head dimension
256 and up to eight query rows; legacy single-query decode also accepts 128.
Older companion wheels retain the upstream Torch fallback where available.

The XPU INT8 cache retains 512-token pages and device-resident lengths. Its
codec preserves upstream Q/K H128 rotation and signed INT8 per-thread scale
groups, plus per-page/channel value scales. BF16 queries are quantized before
attention. XPU stores values without CUDA's MMA permutation, so cache bytes are
specific to their backend. Incremental updates retain the last two pages,
including when a speculative suffix is rejected; circular sources retain both
pages. The cache supports head dimension 256 and `(H / Hk) * S <= 64`.

Deferred DeltaNet convolution/decode has native SYCL support for DK=DV=128.
It commits the previous accepted prefix and verifies the current chain through
device-resident parity and side buffers, retaining FP32 recurrent state. The
upstream Torch path remains available for unsupported head dimensions or an
older companion wheel.

## XPU backend behavior

Backend priority is:

```text
xpu -> triton -> eager
```

The XPU backend becomes available only when:

1. `torch.xpu.is_available()` succeeds;
2. `omni_xpu_kernel` and its native extension load;
3. the required native INT8 symbols are present.

Optional SVDQuant W4A4/W4A16, normalization, FP8, RoPE, ConvRot, GGUF, and
new Kitchen operator capability groups are detected separately. A partial or
older native package
therefore advertises only the operations it actually implements. Triton
remains available on non-Windows XPU stacks that support it, with eager
implementations as the portable fallback.

On Windows, Triton is reported as unavailable by default because its JIT
compiler/runtime is not part of the validated XPU Portable path. Dispatch uses
the XPU backend first and then eager. An advanced environment with a working
Windows Triton toolchain can restore the original probing and registration
behavior by setting this variable before importing `comfy_kitchen`:

```powershell
$env:COMFY_KITCHEN_ENABLE_TRITON_WINDOWS = "1"
```

Check the active runtime explicitly:

```python
import comfy_kitchen as ck
import omni_xpu_kernel
import torch

backend = ck.list_backends()["xpu"]
print(
    {
        "torch": torch.__version__,
        "device": torch.xpu.get_device_name(0),
        "kitchen": ck.__version__,
        "xpu_available": backend["available"],
        "xpu_capabilities": backend["capabilities"],
        "kernel": omni_xpu_kernel.__version__,
        "package_target": omni_xpu_kernel.__xpu_target__,
        "core_aot_target": omni_xpu_kernel.core_aot_target(),
    }
)
```

Do not treat `backend["available"] == True` alone as release acceptance. Also
verify the Torch ABI, target identity, required capabilities, correctness
suite, and representative ComfyUI workflows.

## Build and installation

### Build the shared Kitchen wheel

The XPU integration uses the pure-Python Kitchen wheel; native Intel code stays
in `omni_xpu_kernel`.

```bash
git clone https://github.com/zhm-algo/comfy-kitchen-xpu.git
cd comfy-kitchen-xpu
python -m pip install build
python -m build --wheel
pip install --force-reinstall --no-deps dist/comfy_kitchen-0.2.45-py3-none-any.whl
```

The repository retains upstream CUDA source to keep future upstream updates
reviewable. The XPU wheel does not probe for CUDA, compile the CUDA extension,
or package `comfy_kitchen.backends.cuda`; it contains the XPU, Triton, and eager
Python backends, plus the optional upstream Ascend Python module.

### Build the target-specific companion wheel

Provide the approved `llm-scaler/omni/omni_xpu_kernel` and CUTLASS-SYCL source
checkouts, then select the real device target:

```bash
export OMNI_XPU_KERNEL_SOURCE=/path/to/llm-scaler/omni/omni_xpu_kernel
export CUTLASS_SYCL_ROOT=/path/to/sycl-tla
export TORCH_SPEC=torch==2.11.0+xpu
export EXPECTED_TORCH_MINOR=2.11

# Choose exactly one target: bmg or ptl-h.
export OMNI_XPU_DEVICE=ptl-h
export EXPECTED_XPU_TARGET=ptl-h

./packaging/omni_xpu_kernel/build_uv_wheel_matrix.sh 3.12
```

The release-oriented Linux build requires CUTE and fails instead of producing
an incomplete companion wheel. Core-only builds are useful for focused Kitchen
operator development but are not equivalent to the accepted ComfyUI stack.
See
[`packaging/omni_xpu_kernel/README.md`](packaging/omni_xpu_kernel/README.md)
for the artifact matrix and clean-install checks.

### Docker image integration

The ComfyUI image build uses the Intel upstream repository and compiles the
target-specific native wheel for the selected GPU:

```bash
git clone https://github.com/intel/llm-scaler.git
cd llm-scaler/omni

# On the matching host:
XPU_TARGET=bmg bash build.sh
# or
XPU_TARGET=ptl-h bash build.sh
```

The Docker build produces the same pure-Python Kitchen layer but recompiles
`omni_xpu_kernel` for the selected target. Image labels record the Kitchen
revision/version and XPU target.

For ConvRot W4A4 DPAS on Battlemage, build with `XPU_TARGET=bmg` from an Omni revision
that includes the signed INT4 companion and the ComfyUI quantized-format
adapter. Set `COMFY_KITCHEN_COMMIT` to a Kitchen revision with W4A4 dispatch
if the image recipe pins an older one.

## Current limitations

- Intel XPU support remains experimental and is not an upstream Comfy Kitchen
  release claim.
- Deferred Gated Delta requires a native companion supporting the 16-slot
  control ABI. Older 8-slot companions use the PyTorch fallback on XPU.
- NVFP4 and MXFP8 currently use fallback implementations on XPU and remain
  native-kernel gaps. AWQ dtypes outside the native FP16/BF16 path use eager.
- W4A8 packed decode requires a companion exporting
  `int8.w4a8_linear_prequantized`; query
  `int8.supports_w4a8_linear_prequantized()` before using it directly.
  W4A8 decode on the XPU backend reports unsupported layouts, group-scale
  dtypes and missing packed-decode companions explicitly.
  Asymmetric correction retains eager. W6A8, prefill and requantization keep
  their established preparation paths.
- Native wheels are CPython-, Torch-ABI-, and target-specific.
- BMG and PTL-H performance numbers are not portable across devices.
- Full-image measurements include changes outside Kitchen and cannot establish
  an isolated Kitchen speedup.

---

## Upstream README reference

The following retains upstream documentation for reference and may not reflect
the latest upstream README. See the
[upstream 0.2.45 README](https://github.com/Comfy-Org/comfy-kitchen/blob/ad95d1c60679cc449d42258892885935eef7d591/README.md)
for the current release documentation.

<details>
<summary>Expand the upstream Comfy Kitchen README</summary>

# Comfy Kitchen

Fast kernel library for Diffusion inference with multiple compute backends.

## Backend Capabilities Matrix

| Function                    | eager | cuda | triton | hip | ascend |
|-----------------------------|-------|------|--------|-----|-----|
| `quantize_per_tensor_fp8`   | ✓     | ✓    | ✓      | ✓   |     |
| `dequantize_per_tensor_fp8` | ✓     | ✓    | ✓      | ✓   |     |
| `stochastic_rounding_fp8`   | ✓     | ✓    |        | ✓   |     |
| `quantize_nvfp4`            | ✓     | ✓    | ✓      |     |     |
| `dequantize_nvfp4`          | ✓     | ✓    | ✓      | ✓   |     |
| `scaled_mm_nvfp4`           | ✓     | ✓    |        |     |     |
| `quantize_mxfp8`            | ✓     | ✓    | ✓      |     |     |
| `dequantize_mxfp8`          | ✓     |      |        | ✓   |     |
| `scaled_mm_mxfp8`           | ✓     |      |        |     |     |
| `adaln`                     | ✓     | ✓    | ✓      | ✓   |     |
| `rms_adaln`                 | ✓     | ✓    | ✓      | ✓   |     |
| `na3d`                      | ✓     | ✓    | ✓      | ✓   |     |
| `na2d`                      | ✓     | ✓    | ✓      | ✓   |     |
| `sol_attn`                  | ✓     | ✓    |        | ✓   |     |
| `int8_attention`            |       | ✓    |        | ✓   |     |
| `apply_rope`                | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `apply_rope1`               | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `apply_rope_split_half`     | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `apply_rope_split_half1`    | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope`                  | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope1`                 | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope_split_half`       | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `rms_rope_split_half1`      | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `quantize_int8_rowwise`     | ✓     | ✓    | ✓      | ✓   | ✓   |
| `quantize_int8_tensorwise`  | ✓     | ✓    |        | ✓   | ✓   |
| `quantize_and_rotate_rowwise` | ✓   | ✓    | ✓      | ✓   | ✓*  |
| `quantize_int8_convrot_weight` | ✓  | ✓    |        | ✓   |     |
| `dequantize_int8_simple`    | ✓     | ✓    |        | ✓   | ✓   |
| `dequantize_int8_simple_dtype` | ✓  | ✓    |        | ✓   | ✓   |
| `dequantize_int8_convrot_weight_dtype` | ✓ | ✓ |    | ✓   |     |
| `int8_linear`               | ✓     | ✓    | ✓      | ✓   | ✓*  |
| `gemv_awq_w4a16`            | ✓     | ✓    |        | ✓   |     |
| `quantize_svdquant_w4a4`    | ✓     | ✓    |        | ✓   |     |
| `scaled_mm_svdquant_w4a4`   | ✓     | ✓    |        | ✓   |     |
| `convrot_w4a4_linear`       | ✓     | ✓    |        | ✓   | ✓*  |
| `quantize_convrot_w4a4_weight` | ✓  | ✓    |        | ✓   |     |
| `dequantize_convrot_w4a4_weight` | ✓ | ✓   |        | ✓   |     |
| `delaunay3d`                |       | ✓    |        | ✓   |     |
| `mesh_bvh`                  |       | ✓    |        | ✓   |     |
| `closest_point_on_mesh`     |       | ✓    |        | ✓   |     |
| `closest_hit_on_mesh`       |       | ✓    |        | ✓   |     |
| `connected_components`      |       | ✓    |        | ✓   |     |
| `edge_collapse_checks`      |       | ✓    |        | ✓   |     |
| `min_cut`                   |       | ✓    |        | ✓   |     |

Each of the eight rope entries also has an in-place form (`apply_rope_`,
`rms_rope_split_half1_`, ...) with the same backend coverage as the row above.

## HIP backend (AMD RDNA2 / RDNA3 / RDNA3.5 / RDNA4)

The `hip` backend implements the quantized paths with its own kernels: WMMA
matrix-core GEMMs on RDNA3/RDNA3.5/RDNA4, and non-WMMA kernels (quantizers,
INT8 dequantizers, RoPE and the fused RMSNorm+RoPE, AdaLN and RMS-AdaLN, the AWQ
GEMV) that also run on RDNA2. It does not link or call hipBLAS/hipBLASLt; every
matmul is compiled from the sources in `comfy_kitchen/backends/hip/`.

Both rope kernels address their inputs through the tensor's own strides, so a q/k
pair permuted or sliced out of a packed qkv is read where it lies rather than
copied contiguous first. The in-place entries (`apply_rope_`, `rms_rope_` and
their split-half and single-tensor siblings) rotate a strided view in place for
the same reason: each thread owns one element pair and loads both before storing
either.

`int8_linear(input_act=...)` folds the activation into the fused ConvRot
quantizer's load, so an MLP's `linear(act(proj(x)))` never writes act's output to
HBM just to read it straight back.

What a GPU gets depends on whether it has matrix cores:

| Generation | gfx targets                 | Matrix cores | What runs                               |
|------------|-----------------------------|--------------|-----------------------------------------|
| RDNA4      | `gfx1200`, `gfx1201`        | WMMA + fp8   | All HIP-supported kernels, fp8 native   |
| RDNA3.5    | `gfx1150`-`gfx1153`         | WMMA, no fp8 | All HIP-supported kernels; fp8 widened  |
| RDNA3      | `gfx1100`-`gfx1103`         | WMMA, no fp8 | All HIP-supported kernels; fp8 widened  |
| RDNA2      | `gfx1030`-`gfx1036`         | none         | Non-WMMA kernels incl. AWQ GEMV; WMMA GEMMs decline |

fp8, int8 and int4 share one byte-addressed tile kernel (`gemm_wmma.h`). RDNA3
and RDNA4 spread a WMMA operand across the wave differently and RDNA3 has no fp8
WMMA (it widens to bf16, which is exact), so each has its own set of `Mma`
policies in `mma.h`; the tile kernel itself is shared.

RDNA2 has no matrix cores. It runs the kernels that do not need them (RoPE,
AdaLN and RMS-AdaLN, the quantizers, stochastic rounding, the AWQ GEMV) and does
not advertise the GEMMs, which fall through to triton/eager. In a process with a
mix of GPUs the capability set is the intersection, since kernels launch on the
tensor's own device.

A request outside a kernel's domain (swizzled operands, scaling other than
tensor-wise, a K that is not a multiple of 16) falls back to torch or eager.
RDNA has neither fp4 WMMA nor microscaling hardware, so NVFP4 and MXFP8 layouts
dequantize in HIP kernels and run a regular matmul; their quantizers stay on
eager. Set `COMFY_KITCHEN_DISABLE_HIP=1` to remove the backend from dispatch.

### Building

On a ROCm-only host, the backend is selected automatically when CUDA's `nvcc`
is absent. Both a system ROCm install and the pip `rocm-sdk` layout (which a
ROCm PyTorch build already pulls in) are detected, so on Linux and Windows alike
the usual build is:

```bash
pip install .
```

No environment variables, `CC`/`CXX` override or Visual Studio developer shell
are needed: the ROCm clang builds C, C++ and HIP alike and locates the MSVC
toolchain itself. CMake >= 3.26 and Ninja are required (Windows only ships a
Visual Studio generator, which has no HIP language support). On Windows the
Microsoft C++ build tools and Windows SDK must be installed, since clang links
against them and CMake compiles a resource file with the SDK's `rc.exe`, which
the build locates itself rather than expecting on `PATH`. Use the Visual Studio
2022 v143 toolset; newer MSVC toolsets are not yet reliable with ROCm.

When CUDA and ROCm toolchains are both installed, the source build defaults to
CUDA only. This avoids compiling an unused multi-architecture HIP binary on an
NVIDIA workstation. Request a combined build explicitly:

```bash
COMFY_KITCHEN_BUILD_HIP=1 pip install .
```

Architectures default to the validated GPUs the build machine can see, or to
every target in the backend's architecture manifest when it can see none (a CI
box), which is what the wheels carry. Detection reads the visible devices
through PyTorch, so under PEP 517 build isolation (a plain `pip install .`) it
sees nothing and falls back to the full target list; set `COMFY_HIP_ARCHS`, or
pass `--no-build-isolation`, to build for the local GPU instead. Building for
one target is much faster:

```bash
COMFY_HIP_ARCHS=gfx1201 pip install .
```

```powershell
$env:COMFY_HIP_ARCHS = "gfx1201"; pip install .
```

`PYTORCH_ROCM_ARCH` and `GPU_ARCHS` are honoured too. When the build machine sees
AMD GPUs but none is RDNA2/3/3.5/4 (CDNA has MFMA, not WMMA), the extension is
skipped rather than built (seeing no GPU at all falls back to the full target list
above instead);
`COMFY_KITCHEN_BUILD_HIP=1` requests HIP explicitly (and makes an unsupported
visible AMD GPU a hard error), while `COMFY_KITCHEN_BUILD_NO_HIP=1` suppresses
the backend entirely.

Architecture overrides are exact and fail closed. A compiler-recognized target
that is not in the manifest is rejected until its device and WMMA policies have
been reviewed and added.

Both extensions are built against the Python limited API on 3.12+, so a wheel
carrying CUDA and HIP side by side keeps its `abi3` tag. At runtime only the
extension matching PyTorch's CUDA or ROCm runtime is loaded.


## Quantized Tensors

The library provides `QuantizedTensor`, a `torch.Tensor` subclass that transparently intercepts PyTorch operations and dispatches them to optimized quantized kernels when available.

| Layout                 | Format       | HW Requirement  | Description                             |
|------------------------|--------------|-----------------|----------------------------------------|
| `TensorCoreFP8Layout`  | FP8 E4M3     | SM ≥ 8.9 (Ada)  | Per-tensor scaling, 1:1 element mapping |
| `TensorCoreNVFP4Layout`| NVFP4 E2M1   | SM ≥ 10.0 (Blackwell) | Block quantization with 16-element blocks |
| `TensorCoreMXFP8Layout`| MXFP8 E4M3   | SM ≥ 10.0 (Blackwell) | Block quantization with 32-element blocks, E8M0 scales |

```python
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout, TensorCoreNVFP4Layout

# Quantize a tensor
x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
qt = QuantizedTensor.from_float(x, TensorCoreFP8Layout)

# Operations dispatch to optimized kernels automatically
output = torch.nn.functional.linear(qt, weight_qt)

# Dequantize back to float
dq = qt.dequantize()
```


## Installation

### From PyPI

```bash
# Install default (Linux/Windows/MacOS)
pip install comfy-kitchen

# Install with CUBLAS for NVFP4 (+Blackwell)
pip install comfy-kitchen[cublas]
```

### Package Variants

- **CUDA wheels**: Linux x86_64 and Windows x64
- **Pure Python wheel**: Any platform, eager and triton backends only

Wheels are built for Python 3.10, 3.11, and 3.12+ (using Stable ABI for 3.12+).

### From Source

```bash
# Standard installation with CUDA support
pip install .

# Development installation
pip install -e ".[dev]"

# For faster rebuilds during development (skip build isolation)
pip install -e . --no-build-isolation -v
```

#### Build Options

These options require using `setup.py` directly (not `pip install`):

| Option | Command | Description | Default                                                                     |
|--------|---------|-------------|-----------------------------------------------------------------------------|
| `--no-cuda` | `python setup.py bdist_wheel --no-cuda` | Disable CUDA; without `--hip`, build a CPU-only wheel | Enabled (build with CUDA)                                                   |
| `--hip` | `python setup.py bdist_wheel --hip` | Add HIP explicitly (including to a CUDA build) | Auto only when CUDA is unavailable                                          |
| `--no-hip` | `python setup.py bdist_wheel --no-hip` | Disable HIP | Disabled                                                                    |
| `--hip-archs=...` | `python setup.py build_ext --hip-archs="gfx1200;gfx1201"` | HIP architectures to build for | Visible supported AMD GPUs, otherwise all supported targets                 |
| `--cuda-archs=...` | `python setup.py build_ext --cuda-archs="80;89"` | CUDA architectures to build for | `75-virtual;80;89;90a;100f;120f` (Linux), `75-virtual;80;89;120f` (Windows) |
| `--debug-build` | `python setup.py build_ext --debug-build` | Build in debug mode with symbols | Disabled (Release)                                                          |
| `--lineinfo` | `python setup.py build_ext --lineinfo` | Enable NVCC line info for profiling | Disabled                                                                    |

```bash
# Build CPU-only wheel (pure Python, no CUDA required)
python setup.py bdist_wheel --no-cuda

# Build with custom CUDA architectures
python setup.py build_ext --cuda-archs="80;89" bdist_wheel

# Debug build with line info for profiling
python setup.py build_ext --debug-build --lineinfo bdist_wheel
```



### Requirements

- **Python**: ≥3.10
- **PyTorch**: ≥2.5.0
- **CUDA Runtime** (for CUDA wheels): ≥13.0
  - Pre-built wheels require NVIDIA Driver r580+
  - Building from source requires CUDA Toolkit ≥12.8 and `CUDA_HOME` environment variable
- **nanobind**: ≥2.0.0 (for building from source)
- **CMake**: ≥3.26 (for building from source; the abi3 modules need FindPython's `Development.SABIModule`)

## Quick Start

```python
import comfy_kitchen as ck
import torch

# Automatic backend selection (hip -> cuda -> triton -> eager)
x = torch.randn(100, 100, device="cuda")
scale = torch.tensor([1.0], device="cuda")
result = ck.quantize_per_tensor_fp8(x, scale)

# Check which backends are available
print(ck.list_backends())

# Force a specific backend
result = ck.quantize_per_tensor_fp8(x, scale, backend="eager")

# Temporarily use a different backend
with ck.use_backend("triton"):
    result = ck.quantize_per_tensor_fp8(x, scale)
```

## Backend System

The library supports multiple backends:
- **eager**: Pure PyTorch implementation
- **cuda**: Custom CUDA C kernels (CUDA only)
- **hip**: Custom HIP kernels (WMMA GEMMs on RDNA3/3.5/4; non-WMMA kernels also on RDNA2)
- **triton**: Triton JIT-compiled kernels

### Automatic Backend Selection

When you call a function, the registry selects the best backend by checking **constraints** in priority order (`hip` → `cuda` → `triton` → `eager`):

```python
# Backend is selected automatically based on input constraints
result = ck.quantize_per_tensor_fp8(x, scale)

# On CPU tensors → falls back to eager (only backend supporting CPU)
# On CUDA tensors → uses cuda or triton (higher priority)
```

### Constraint System

Each backend declares constraints for its functions:

| Constraint | Description |
|------------|-------------|
| **Device** | Which device types are supported |
| **Dtype** | Allowed input/output dtypes per parameter |
| **Shape** | Shape requirements (e.g., 2D tensors, dimensions divisible by 16) |
| **Compute Capability** | Minimum GPU architecture (e.g., SM 8.0 for FP8, SM 10.0 for NVFP4) |

The registry validates inputs against these constraints **before** calling the backend—no try/except fallback patterns. If no backend can handle the inputs, a `NoCapableBackendError` is raised with details.

```python
# Debug logging to see backend selection
import logging
logging.getLogger("comfy_kitchen.dispatch").setLevel(logging.DEBUG)
```


## Testing

Run the test suite with pytest:

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_backends.py

# Run with verbose output
pytest -v

# Run specific test
pytest tests/test_backends.py::TestBackendSystem::test_list_backends
```
</details>
