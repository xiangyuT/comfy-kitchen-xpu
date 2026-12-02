"""B70 neighborhood attention parity and dispatch coverage."""

from types import SimpleNamespace

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import xpu
from comfy_kitchen.registry import registry
from tests.test_na import _ref_na3d


pytestmark = [
    pytest.mark.xpu,
    pytest.mark.skipif(
        not torch.xpu.is_available()
        or torch.xpu.get_device_properties().device_id != 0xE223,
        reason="requires Arc Pro B70",
    ),
]


@pytest.fixture(scope="module")
def native_kitchen():
    omni = pytest.importorskip("omni_xpu_kernel")
    if not omni.is_available():
        pytest.skip("companion native extension unavailable")
    native = getattr(omni._load_extension(), "kitchen", None)
    if not any(callable(getattr(native, name, None)) for name in ("na3d", "na3d_windowed")):
        pytest.skip("companion has no native na3d entry point")
    return native


@pytest.mark.parametrize("shape,window,scale", [
    ((1, 1, 1, 1, 1, 64), (11, 11, 11), 0.0),
    ((2, 3, 4, 5, 2, 64), (3, 5, 5), None),
    ((1, 5, 6, 9, 3, 64), (3, 7, 7), 1.0),
    ((1, 13, 12, 15, 1, 64), (11, 11, 11), 1.0),
])
def test_b70_na3d_matches_windows(native_kitchen, shape, window, scale):
    generator = torch.Generator().manual_seed(32)
    inputs = [torch.randn(shape, generator=generator, dtype=torch.bfloat16) for _ in range(3)]
    q, k, v = [a.to("xpu") for a in inputs]
    params = dict(q=q, k=k, v=v, kernel_size=list(window), is_causal=[False]*3, scale=scale)
    assert registry.get_capable_backend("na3d", params) == "xpu"
    actual = ck.na3d(**params)
    expected = _ref_na3d(*inputs, window, [False]*3, scale)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("window,causal", [
    ((1, 3, 5), (False, False, False)),
    ((5, 2, 13), (False, False, False)),
    ((2, 3, 14), (False, False, False)),
    ((4, 7, 18), (False, False, False)),
    ((3, 2, 33), (False, False, False)),
    ((101, 2, 67), (True, False, False)),
    ((3, 5, 7), (False, True, False)),
    ((2, 3, 14), (False, False, True)),
    ((3, 4, 33), (True, True, True)),
])
def test_b70_na3d_general_windows(native_kitchen, window, causal):
    # Wide enough for full and ragged K/V blocks; T/H/W also have partial query tiles.
    shape = (2, 3, 4, 39, 2, 64)
    generator = torch.Generator().manual_seed(991)
    inputs = [torch.randn(shape, generator=generator, dtype=torch.bfloat16) for _ in range(3)]
    q, k, v = [tensor.to("xpu") for tensor in inputs]
    params = dict(q=q, k=k, v=v, kernel_size=list(window), is_causal=list(causal), scale=0.125)
    if not callable(getattr(native_kitchen, "na3d_windowed", None)):
        pytest.skip("requires a companion with per-axis na3d")
    assert registry.get_capable_backend("na3d", params) == "xpu"
    actual = ck.na3d(**params).cpu()
    expected = _ref_na3d(*inputs, window, causal, 0.125)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


def test_b70_na3d_legacy_companion_window_dispatch(native_kitchen, monkeypatch):
    if not callable(getattr(native_kitchen, "na3d", None)):
        pytest.skip("requires the legacy na3d entry point")
    companion = SimpleNamespace(na3d=native_kitchen.na3d, na3d_windowed=False)
    legacy, windowed = xpu._probe_na3d(companion)
    monkeypatch.setattr(xpu, "_NA3D_LEGACY", legacy)
    monkeypatch.setattr(xpu, "_NA3D_WINDOWED", windowed)
    q = torch.randn((1, 2, 3, 5, 1, 64), device="xpu", dtype=torch.bfloat16)
    params = dict(q=q, k=q, v=q, kernel_size=[3, 5, 5], is_causal=[False]*3, scale=1.0)
    assert registry.get_capable_backend("na3d", params) == "xpu"
    host_q = q.cpu()
    expected = _ref_na3d(host_q, host_q, host_q, [3, 5, 5], [False]*3, 1.0)
    torch.testing.assert_close(ck.na3d(**params).cpu(), expected, rtol=0.02, atol=0.02)
    assert registry.get_capable_backend("na3d", dict(params, kernel_size=[3, 5, 7])) == "eager"
    assert registry.get_capable_backend("na3d", dict(params, is_causal=[True, False, False])) == "eager"


@pytest.mark.parametrize("case", ["dtype", "head_dim", "strides", "alignment"])
def test_b70_na3d_preserves_fallback(case):
    dtype = torch.float32 if case == "dtype" else torch.bfloat16
    shape = (1, 3, 4, 4, 2, 32 if case == "head_dim" else 64)
    q = torch.randn(shape, device="xpu", dtype=dtype)
    k, v = torch.randn_like(q), torch.randn_like(q)
    if case == "strides":
        k = k.transpose(2, 3)
    if case == "alignment":
        v = torch.randn(v.numel() + 1, device="xpu", dtype=dtype)[1:].view(shape)
    params = dict(q=q, k=k, v=v, kernel_size=[11]*3,
                  is_causal=[False]*3, scale=1.0)
    assert registry.get_capable_backend("na3d", params) == "eager"
    with ck.use_backend("eager"):
        expected = ck.na3d(**params)
    torch.testing.assert_close(ck.na3d(**params), expected, rtol=0, atol=0)
