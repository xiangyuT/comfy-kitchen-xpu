"""B70 neighborhood attention parity and dispatch coverage."""

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.registry import registry
from tests.test_na import _ref_na3d


pytestmark = [
    pytest.mark.xpu,
    pytest.mark.skipif(
        not torch.xpu.is_available()
        or torch.xpu.get_device_properties().device_id != 0xE223
        or "na3d" not in ck.list_backends().get("xpu", {}).get("capabilities", ()),
        reason="requires B70 and the matching native na3d companion",
    ),
]


@pytest.mark.parametrize("shape,window,scale", [
    ((1, 1, 1, 1, 1, 64), (11, 11, 11), 0.0),
    ((2, 3, 4, 5, 2, 64), (3, 5, 5), None),
    ((1, 5, 6, 9, 3, 64), (3, 7, 7), 1.0),
    ((1, 13, 12, 15, 1, 64), (11, 11, 11), 1.0),
])
def test_b70_na3d_matches_windows(shape, window, scale):
    generator = torch.Generator().manual_seed(32)
    inputs = [torch.randn(shape, generator=generator, dtype=torch.bfloat16) for _ in range(3)]
    q, k, v = [a.to("xpu") for a in inputs]
    params = dict(q=q, k=k, v=v, kernel_size=list(window), is_causal=[False]*3, scale=scale)
    assert registry.get_capable_backend("na3d", params) == "xpu"
    actual = ck.na3d(**params)
    expected = _ref_na3d(*inputs, window, [False]*3, scale)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("case", ["causal", "window", "dtype", "head_dim", "strides", "alignment"])
def test_b70_na3d_preserves_fallback(case):
    dtype = torch.float32 if case == "dtype" else torch.bfloat16
    shape = (1, 3, 4, 4, 2, 32 if case == "head_dim" else 64)
    q = torch.randn(shape, device="xpu", dtype=dtype)
    k, v = torch.randn_like(q), torch.randn_like(q)
    if case == "strides":
        k = k.transpose(2, 3)
    if case == "alignment":
        v = torch.randn(v.numel() + 1, device="xpu", dtype=dtype)[1:].view(shape)
    params = dict(q=q, k=k, v=v, kernel_size=[5, 5, 5] if case == "window" else [11]*3,
                  is_causal=[case == "causal", False, False], scale=1.0)
    assert registry.get_capable_backend("na3d", params) == "eager"
    with ck.use_backend("eager"):
        expected = ck.na3d(**params)
    torch.testing.assert_close(ck.na3d(**params), expected, rtol=0, atol=0)
