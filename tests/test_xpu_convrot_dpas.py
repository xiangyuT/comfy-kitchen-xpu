"""Packed CR W4A4 matches the existing Kitchen path, including partial tiles."""

from types import SimpleNamespace

import pytest
import torch

from comfy_kitchen.backends import xpu
from comfy_kitchen.tensor.convrot_w4a4 import convrot_w4a4_linear

pytestmark = pytest.mark.xpu


@pytest.fixture
def backend():
    if not torch.xpu.is_available() or not xpu.supports_convrot_w4a4_dpas(torch.device("xpu")):
        pytest.skip("requires ConvRot W4A4 DPAS on the selected XPU")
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
    qact = backend.eager_convrot.prepare_int4_weight_for_int8_linear(a)
    qw = backend.eager_convrot.prepare_int4_weight_for_int8_linear(w)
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
def test_projection_matches_reference_at_vector_and_tile_boundaries(backend, depth, dtype, offset):
    # Nine M tiles exercise the short final scheduling group. Offset 1 is
    # contiguous but not aligned for a 16-byte vector load.
    rows, cols = 257, 48
    x = torch.randn(rows * depth + offset, device="xpu", dtype=dtype)[offset:].view(rows, depth)
    x[0].zero_()
    x[1:4, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")], device=x.device, dtype=dtype)
    packed, scales = backend.eager_convrot.quantize_signed_int4_rowwise(x)
    a = backend.eager_convrot.prepare_int4_weight_for_int8_linear(packed)
    w = torch.randint(-128, 128, (cols, depth // 2), device=x.device, dtype=torch.int8)
    ws = torch.rand(cols, device=x.device)
    bias = torch.randn(cols, device=x.device, dtype=dtype)
    qw = backend.eager_convrot.prepare_int4_weight_for_int8_linear(w)
    accum = backend.int8.mm_int8(a, qw.t().contiguous())
    expected = ((accum.float() * scales[:, None]) * ws).to(dtype) + bias
    native = backend._CONVROT_W4A4_DPAS
    actual = native(x, w, ws, bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert native(x, w[:17], ws[:17], None) is None
    assert native(x, w, ws[:-1], None) is None


def test_convrot_capabilities_follow_individual_operators(monkeypatch):
    query_devices = []

    def supports(device):
        query_devices.append(device)
        return device.index == 1

    monkeypatch.setattr(xpu, "_CONVROT_W4A4_DPAS", lambda *args: pytest.fail("unexpected projection probe"))
    monkeypatch.setattr(xpu, "_CONVROT_W4A4_DEVICE_SUPPORT", supports)
    monkeypatch.setattr(xpu, "_SVDQ_AVAILABLE", False)
    monkeypatch.setattr(xpu, "_SIGNED_INT4_UNPACK", None)
    monkeypatch.setattr(xpu, "_CONVROT_ROTATE_AVAILABLE", True)
    assert xpu.supports_convrot_w4a4_dpas("xpu:1")
    assert not xpu.supports_convrot_w4a4_dpas("xpu:0")
    assert not xpu.supports_convrot_w4a4_dpas("cpu")
    assert query_devices == [torch.device("xpu:1"), torch.device("xpu:0")]
    capabilities = xpu._build_constraints()
    assert "convrot_w4a4_linear" in capabilities
    assert "prepare_int4_weight_for_int8_linear" not in capabilities

    monkeypatch.setattr(xpu, "_CONVROT_ROTATE_AVAILABLE", False)
    monkeypatch.setattr(xpu, "_SIGNED_INT4_UNPACK", lambda *args: None)
    assert not xpu.supports_convrot_w4a4_dpas("xpu:1")
    capabilities = xpu._build_constraints()
    assert "convrot_w4a4_linear" not in capabilities
    assert "prepare_int4_weight_for_int8_linear" in capabilities


def test_optional_unpack_requires_native_and_python_entry_points():
    def unpack(*args):
        pytest.fail("probing unpack should not execute it")

    wrapper = SimpleNamespace(unpack_int4=unpack)
    native = SimpleNamespace(unpack_svdq_int4=unpack)
    assert xpu._probe_signed_int4_unpack(native, wrapper) is unpack
    assert xpu._probe_signed_int4_unpack(native, None) is None
    assert xpu._probe_signed_int4_unpack(native, SimpleNamespace(unpack_int4=False)) is None
    assert xpu._probe_signed_int4_unpack(None, wrapper) is None
    native.unpack_svdq_int4 = False
    assert xpu._probe_signed_int4_unpack(native, wrapper) is None


@pytest.mark.parametrize("accepted", [False, True])
def test_legacy_device_probe_uses_projection_once(backend, monkeypatch, accepted):
    calls = []

    def legacy(x, w, scales, bias):
        calls.append(x.device)
        return backend._CONVROT_W4A4_DPAS(x, w, scales, bias) if accepted else None

    monkeypatch.setattr(xpu, "_CONVROT_W4A4_DPAS", legacy)
    monkeypatch.setattr(xpu, "_CONVROT_W4A4_DEVICE_SUPPORT", None)
    device = torch.device("xpu", torch.xpu.current_device())
    assert xpu.supports_convrot_w4a4_dpas("xpu") is accepted
    assert xpu.supports_convrot_w4a4_dpas(device) is accepted
    assert calls == [device]


@pytest.mark.parametrize("n,linear_dtype", [(16, "int4"), (17, "int4"), (17, "int8")])
def test_unpack_fallback_without_svdq(backend, monkeypatch, n, linear_dtype):
    # Exercise DPAS and its rejected-N fallback with every possible packed byte.
    w = torch.arange(n * 128, device="xpu").to(torch.int8).view(n, 128)
    x = torch.randn(5, 256, device="xpu", dtype=torch.bfloat16)
    scales = torch.rand(n, device="xpu")
    expected = backend.convrot_w4a4_linear(x, w, scales, linear_dtype=linear_dtype)
    dequantized = backend.dequantize_convrot_w4a4_weight(w, scales)
    monkeypatch.setattr(backend, "_SIGNED_INT4_UNPACK", None)
    assert torch.equal(backend.prepare_int4_weight_for_int8_linear(w),
                       backend.eager_convrot.prepare_int4_weight_for_int8_linear(w))
    assert torch.equal(backend.dequantize_convrot_w4a4_weight(w, scales), dequantized)
    assert torch.equal(backend.convrot_w4a4_linear(x, w, scales, linear_dtype=linear_dtype), expected)


def test_unpack_preserves_empty_and_strided_layouts(backend):
    empty = torch.empty(0, 128, dtype=torch.int8, device="xpu")
    assert backend.prepare_int4_weight_for_int8_linear(empty).shape == (0, 256)
    w = torch.arange(256, device="xpu").to(torch.int8).view(8, 32).t()
    assert torch.equal(backend.prepare_int4_weight_for_int8_linear(w),
                       backend.prepare_int4_weight_for_int8_linear(w.contiguous()))
