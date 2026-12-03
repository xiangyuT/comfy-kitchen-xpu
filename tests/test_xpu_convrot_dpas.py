"""Packed CR W4A4 matches the existing Kitchen path, including partial tiles."""

import pytest
import torch

from comfy_kitchen.backends import xpu
from comfy_kitchen.tensor.convrot_w4a4 import convrot_w4a4_linear

pytestmark = [
    pytest.mark.xpu,
    pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU"),
]


@pytest.fixture
def backend():
    if not xpu.supports_convrot_w4a4_dpas(torch.device("xpu")):
        pytest.skip("requires the B70 DPAS companion")
    from comfy_kitchen.backends.xpu import convrot_w4a4
    return convrot_w4a4


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,n,use_bias", [((256,), 16, False), ((2, 17, 512), 48, True)])
def test_public_linear_matches_int8_reference(backend, monkeypatch, dtype, shape, n, use_bias):
    import comfy_kitchen as ck

    x = torch.randn(shape, device="xpu", dtype=dtype)
    x.reshape(-1, shape[-1])[0] = 0
    w = torch.randint(-128, 128, (n, shape[-1] // 2), device="xpu", dtype=torch.int8)
    scale = torch.rand(n, device="xpu")
    bias = torch.randn(n, device="xpu", dtype=dtype) if use_bias else None
    native = backend._CONVROT_W4A4_DPAS
    calls = []

    def observed(*args):
        output = native(*args)
        assert output is not None
        calls.append(output.shape)
        return output

    with ck.registry.use_backend("xpu"):
        monkeypatch.setattr(backend, "_CONVROT_W4A4_DPAS", observed)
        actual = convrot_w4a4_linear(x, w, scale, bias)
        monkeypatch.setattr(backend, "_CONVROT_W4A4_DPAS", None)
        reference = convrot_w4a4_linear(x, w, scale, bias)
    assert len(calls) == 1
    torch.testing.assert_close(actual, reference, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("case", ["odd_n", "unaligned", "fp32", "int8_activation"])
def test_old_companion_and_unsupported_calls_keep_fallback(backend, monkeypatch, case):
    native = backend._CONVROT_W4A4_DPAS
    n = 17 if case == "odd_n" else 32
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    x = torch.randn(3, 256, device="xpu", dtype=dtype)
    storage = torch.randint(-128, 128, (n * 128 + 1,), device="xpu", dtype=torch.int8)
    w = storage.narrow(0, int(case == "unaligned"), n * 128).view(n, 128)
    scales = torch.rand(n, device="xpu")
    mode = "int8" if case == "int8_activation" else "int4"
    if mode == "int4":
        assert native(x, w, scales, None) is None
    else:
        monkeypatch.setattr(backend, "_CONVROT_W4A4_DPAS", lambda *args: pytest.fail("unexpected S4 activation"))
    result = backend.convrot_w4a4_linear(x, w, scales, linear_dtype=mode)
    monkeypatch.setattr(backend, "_CONVROT_W4A4_DPAS", None)
    reference = backend.convrot_w4a4_linear(x, w, scales, linear_dtype=mode)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_epilogue_and_row_scales_match_kitchen(backend, dtype):
    rotated = torch.randn(33, 256, dtype=dtype, device="xpu")
    rotated[0].zero_()
    rotated[1, 0] = float("nan")
    rotated[2, 0] = float("inf")
    rotated[3, 0] = -float("inf")
    w = torch.randint(-128, 128, (48, 128), dtype=torch.int8, device="xpu")
    scales = torch.rand(48, device="xpu")
    bias = torch.randn(48, device="xpu", dtype=dtype)
    actual = backend._CONVROT_W4A4_DPAS(rotated, w, scales, bias)
    a, xscale = backend.eager_convrot.quantize_signed_int4_rowwise(rotated)
    qact = backend.svdq.unpack_int4(a.view(torch.uint8), signed=True)
    qw = backend.svdq.unpack_int4(w.view(torch.uint8), signed=True)
    accum = backend.int8.mm_int8(qact, qw.t().contiguous())
    expected = ((accum.float() * xscale[:, None]) * scales).to(dtype) + bias
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_scale_order_at_bf16_midpoint(backend):
    # An accumulator of 189 distinguishes (acc * xscale) * wscale from (acc * wscale) * xscale.
    rotated = torch.zeros(1, 256, dtype=torch.bfloat16, device="xpu")
    rotated[:, :27] = 3.65625
    weight = torch.full((16, 128), 0x11, dtype=torch.int8, device="xpu")
    ws = torch.full((16,), 0.011174286715686321, dtype=torch.float32, device="xpu")
    y = backend._CONVROT_W4A4_DPAS(rotated, weight, ws, None)
    xs = backend.eager_convrot.quantize_signed_int4_rowwise(rotated)[1]
    expected = ((189 * xs[:, None]) * ws).bfloat16()
    assert not torch.equal(expected, ((189 * ws) * xs[:, None]).bfloat16())
    assert torch.equal(y, expected)


@pytest.mark.parametrize("depth", [3072, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("offset", [0, 1])
def test_prepared_input_matches_reference_at_vector_and_tile_boundaries(backend, depth, dtype, offset):
    native = backend._CONVROT_W4A4_PREPARE
    if native is None:
        pytest.skip("companion lacks prepared W4A4 inputs")
    # Nine M tiles exercise the short final scheduling group. Offset 1 is
    # contiguous but not aligned for a 16-byte vector load.
    rows, cols = 257, 48
    x = torch.randn(rows * depth + offset, device="xpu", dtype=dtype)[offset:].view(rows, depth)
    x[0].zero_()
    x[1:4, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")], device=x.device, dtype=dtype)
    packed, scales = backend.eager_convrot.quantize_signed_int4_rowwise(x)
    a = backend.svdq.unpack_int4(packed.view(torch.uint8), signed=True)
    prepared = native(x)
    assert prepared is not None
    for _ in range(2):
        w = torch.randint(-128, 128, (cols, depth // 2), device=x.device, dtype=torch.int8)
        ws = torch.rand(cols, device=x.device)
        bias = torch.randn(cols, device=x.device, dtype=dtype)
        qw = backend.svdq.unpack_int4(w.view(torch.uint8), signed=True)
        accum = backend.int8.mm_int8(a, qw.t().contiguous())
        expected = ((accum.float() * scales[:, None]) * ws).to(dtype) + bias
        actual = prepared.try_project(w, ws, bias)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        assert prepared.try_project(w[:17], ws[:17], None) is None
        assert prepared.try_project(w, ws[:-1], None) is None


def test_prepared_input_declines_another_stream(backend):
    if backend._CONVROT_W4A4_PREPARE is None:
        pytest.skip("companion lacks prepared W4A4 inputs")
    x = torch.randn(4, 256, dtype=torch.bfloat16, device="xpu")
    weight = torch.zeros(16, 128, dtype=torch.int8, device=x.device)
    scales = torch.ones(16, device=x.device)
    prepared = backend._CONVROT_W4A4_PREPARE(x)
    with torch.xpu.stream(torch.xpu.Stream()):
        assert prepared.try_project(weight, scales) is None
    assert prepared.try_project(weight, scales) is not None
