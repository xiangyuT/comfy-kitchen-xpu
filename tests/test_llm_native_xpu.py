"""Public Kitchen native decode/deferred integration with Triton disabled."""
import importlib
import pytest
import torch
import comfy_kitchen as ck
from comfy_kitchen.registry import registry

delta=importlib.import_module("comfy_kitchen.gated_delta")
cache_api=importlib.import_module("comfy_kitchen.int8_decode")

def _control(pending, parity, steps, branch=False):
    slots = list(range(delta.SLOT_MAX))
    parents = [-1] + list(range(delta.SLOT_MAX - 1))
    program = [i | 32 for i in range(delta.SLOT_MAX)]
    if branch and steps == 4:
        parents[:4] = [-1, 0, 0, 1]
        program[:4] = [32, 2, 33, 3]
        slots[:3] = [0, 1, 3]
    elif branch and steps == 8:
        parents[:8] = [-1, 0, 1, 2, 0, 1, 2, 3]
        program[:8] = [32, 4, 33, 5, 34, 6, 35, 7]
    elif branch and steps == 16:
        parents[:16] = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7]
        program[:16] = [32, 8, 33, 9, 34, 10, 35, 11, 36, 12, 37, 13, 38, 14, 39, 15]
        slots[:9] = [0, 1, 2, 3, 4, 5, 6, 7, 15]
    return torch.tensor([pending, parity, *slots, *parents, *program],
                        device="xpu", dtype=torch.int32)


def test_legacy_deferred_control_rejected():
    proj = torch.zeros(1, 1, 1)
    state = torch.zeros(1, 1, 1)
    weight = torch.zeros(1, 2)
    proj_buf = torch.zeros(2, 1, delta.SLOT_MAX, 1)
    qkv_buf = torch.zeros(2, 1, 1, delta.SLOT_MAX)
    ctl = torch.zeros(26, dtype=torch.int32)
    with pytest.raises(ValueError, match="50 entries"):
        delta.deltanet_conv_step_deferred(proj, state, weight, None, proj_buf, qkv_buf, ctl)
    with pytest.raises(ValueError, match="50 entries"):
        delta.gated_delta_decode_deferred(proj, weight, weight, weight, weight, state,
                                         1, 1, 1.0, proj, weight, 1e-6,
                                         qkv_buf, proj_buf, proj_buf, ctl)



@pytest.fixture
def xpu_no_triton():
    if not torch.xpu.is_available():pytest.skip("requires XPU")
    from omni_xpu_kernel import kitchen
    torch._dynamo.reset()
    was_disabled="triton" in registry._disabled
    registry.disable("triton")
    try:yield kitchen
    finally:
        torch._dynamo.reset()
        if not was_disabled:registry.enable("triton")


@pytest.fixture
def native_xpu(xpu_no_triton):
    if not xpu_no_triton.supports_int8_decode():
        pytest.skip("requires native LLM companion")
    return xpu_no_triton


@pytest.fixture
def native_deferred_16(xpu_no_triton):
    if not delta.deferred_is_available(torch.device("xpu:0")):
        pytest.skip("requires a 16-slot deferred companion")
    return xpu_no_triton


@pytest.fixture
def native_ring_xpu(xpu_no_triton):
    if not getattr(xpu_no_triton, "supports_decode_attention_window", lambda: False)():
        pytest.skip("requires a ring decode companion")
    return xpu_no_triton


def test_deferred_abi_probe_rejects_legacy(monkeypatch):
    from comfy_kitchen.backends.xpu import decode
    from omni_xpu_kernel import kitchen
    monkeypatch.setattr(decode, "_device_available", lambda device: True)
    monkeypatch.setattr(kitchen, "supports_gated_delta_deferred", lambda: True)
    assert not delta.deferred_is_available(torch.device("xpu:0"))
    monkeypatch.setattr(kitchen, "supports_gated_delta_deferred", lambda size: size == 26)
    assert not delta.deferred_is_available(torch.device("xpu:0"))
    monkeypatch.setattr(kitchen, "supports_gated_delta_deferred", lambda size: size == 50)
    assert delta.deferred_is_available(torch.device("xpu:0"))


def test_native_deferred_capability_and_override(native_deferred_16):
    assert native_deferred_16.supports_gated_delta_deferred(50)
    assert not native_deferred_16.supports_gated_delta_deferred(26)
    assert not native_deferred_16.supports_gated_delta_deferred()
    with ck.use_backend("eager"):
        assert not delta.deferred_is_available(torch.device("xpu:0"))


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_native_decode_public_route(native_xpu, dim):
    assert ck.flash_attention_decode_gqa_is_available(torch.device("xpu:0"))
    q=torch.randn(1,4,4,dim,device="xpu",dtype=torch.bfloat16)
    k=torch.randn(1,2,513,dim,device="xpu",dtype=q.dtype);v=torch.randn_like(k)
    length=torch.tensor([513],device="xpu",dtype=torch.int32)
    ref=importlib.import_module("comfy_kitchen.flash_attention")._decode_gqa_torch(q,k,v,length,True)[0]
    torch.testing.assert_close(ck.flash_attention_decode_gqa(q,k,v,length),ref,rtol=.01,atol=.002)
    legacy=ck.flash_attention_decode(q[:,:,:1].transpose(1,2),k.transpose(1,2),v.transpose(1,2),length)
    expected=native_xpu.decode_attention(q[:,:,:1],k,v,length,False)[0]
    torch.testing.assert_close(legacy,expected.reshape_as(legacy),rtol=0,atol=0)


@pytest.mark.parametrize("rows", [9, 16, 19])
@pytest.mark.parametrize("causal", [False, True])
def test_native_decode_long_query_chunks(native_xpu, monkeypatch, rows, causal):
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(4, 4, rows, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(4, 2, 49, 128, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([0, 5, 49, 80], device="xpu", dtype=torch.int64)
    expected, expected_lse = flash._decode_gqa_torch(q, k, v, lengths, causal)
    calls = []
    native = native_xpu.decode_attention
    def tracked(query, *args):
        calls.append(query.shape[2])
        return native(query, *args)
    monkeypatch.setattr(native_xpu, "decode_attention", tracked)
    monkeypatch.setattr(flash, "_decode_gqa_torch", lambda *args: pytest.fail("unexpected fallback"))
    out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, causal)
    assert calls == [min(8, rows - start) for start in range(0, rows, 8)]
    torch.testing.assert_close(out, expected, rtol=.01, atol=.003)
    torch.testing.assert_close(lse, expected_lse, rtol=1e-4, atol=.001)


def test_native_decode_long_query_graph_and_compile(native_xpu):
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(1, 4, 16, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 65, 128, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([16], device="xpu", dtype=torch.int32)
    def call():
        return ck.flash_attention_decode_gqa(q, k, v, lengths, True, True)
    call(); call(); torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out, lse = call()
    for length in (0, 5, 16, 65, 90, 12):
        lengths.fill_(length)
        graph.replay(); torch.xpu.synchronize()
        expected, expected_lse = flash._decode_gqa_torch(q, k, v, lengths, True)
        torch.testing.assert_close(out, expected, rtol=.01, atol=.003)
        torch.testing.assert_close(lse, expected_lse, rtol=1e-4, atol=.001)
    graphs = []
    def backend(gm, inputs):
        graphs.append(gm.code)
        return gm.forward
    compiled = torch.compile(ck.flash_attention_decode_gqa, backend=backend, fullgraph=True)
    actual, actual_lse = compiled(q, k, v, lengths, True, True)
    torch.testing.assert_close(actual, expected, rtol=.01, atol=.003)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-4, atol=.001)
    assert any("omni_xpu.kitchen_decode_attention" in code for code in graphs)


def test_ring_decode_legacy_companion_falls_back(native_xpu, monkeypatch):
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    from comfy_kitchen.backends.xpu import decode
    q = torch.randn(1, 4, 8, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 33, 128, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([67], device="xpu", dtype=torch.int32)
    expected, expected_lse = flash._decode_gqa_torch(q, k, v, lengths, True, 25)
    monkeypatch.setattr(decode, "window_is_available", lambda: False)
    monkeypatch.setattr(native_xpu, "decode_attention", lambda *args: pytest.fail("unexpected native route"))
    out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, True, 25)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)


@pytest.mark.parametrize("window", [0, 25])
def test_long_decode_respects_eager_override(native_xpu, monkeypatch, window):
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(1, 4, 16, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 49, 128, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([49], device="xpu", dtype=torch.int32)
    expected, expected_lse = flash._decode_gqa_torch(q, k, v, lengths, True, window)
    monkeypatch.setattr(native_xpu, "decode_attention", lambda *args: pytest.fail("unexpected native route"))
    monkeypatch.setattr(native_xpu, "decode_attention_window", lambda *args: pytest.fail("unexpected native route"), raising=False)
    with ck.use_backend("eager"):
        out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, True, window)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)


@pytest.mark.parametrize("heads,dim,capacity,rows,window", [
    (16, 128, 4096, 16, 0),
    (16, 128, 4096, 16, 4096),
    (32, 256, 16384, 16, 0),
    (32, 256, 16384, 8, 16384),
    (32, 256, 16384, 16, 16384),
])
def test_b70_measured_slow_paths_use_torch(native_ring_xpu, monkeypatch, heads, dim, capacity, rows, window):
    if "b70" not in torch.xpu.get_device_name(0).lower():
        pytest.skip("B70 performance policy")
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(1, heads, rows, dim, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 4, capacity, dim, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([2 * capacity + 1 if window else capacity], device="xpu", dtype=torch.int64)
    calls = []
    reference = flash._decode_gqa_torch
    def tracked(*args):
        calls.append(True)
        return reference(*args)
    monkeypatch.setattr(flash, "_decode_gqa_torch", tracked)
    out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, not bool(window), window)
    assert calls == [True]
    expected, expected_lse = reference(q, k, v, lengths, not bool(window), window)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)
    calls.clear()
    with ck.use_backend("xpu"):
        native_out, native_lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, not bool(window), window)
    assert calls == []
    torch.testing.assert_close(native_out, expected, rtol=.01, atol=.003)
    torch.testing.assert_close(native_lse, expected_lse, rtol=1e-4, atol=.001)


def test_gqa_performance_policy_scope_and_override(monkeypatch):
    from types import SimpleNamespace
    from comfy_kitchen.backends.xpu import decode
    monkeypatch.setattr(decode, "_b70_devices", lambda: (True, False))
    q = SimpleNamespace(shape=(1, 16, 16, 128), device=torch.device("xpu:0"))
    k = SimpleNamespace(shape=(1, 4, 4096, 128))
    assert decode.prefer_torch_decode(q, k, 0)
    assert decode.prefer_torch_decode(q, k, 4096)
    assert not decode.prefer_torch_decode(q, k, 256)
    q.device = torch.device("xpu:1")
    assert not decode.prefer_torch_decode(q, k, 0)
    q.device = torch.device("xpu:0")
    q.shape = (1, 16, 8, 128)
    assert not decode.prefer_torch_decode(q, k, 4096)
    q.shape = (1, 16, 16, 128)
    k.shape = (1, 4, 4097, 128)
    assert not decode.prefer_torch_decode(q, k, 0)
    k.shape = (1, 4, 4096, 128)
    with ck.use_backend("xpu"):
        assert not decode.prefer_torch_decode(q, k, 0)


def test_b70_long_decode_policy_graph_compile_and_native_override(native_xpu, monkeypatch):
    if "b70" not in torch.xpu.get_device_name(0).lower():
        pytest.skip("B70 performance policy")
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(1, 16, 16, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 4, 4096, 128, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([4096], device="xpu", dtype=torch.int64)
    def call():
        return ck.flash_attention_decode_gqa(q, k, v, lengths, True, True)
    call(); call(); torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out, lse = call()
    for length in (0, 7, 4096, 8193, 32):
        lengths.fill_(length)
        graph.replay(); torch.xpu.synchronize()
        expected, expected_lse = flash._decode_gqa_torch(q, k, v, lengths, True)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)
    graphs = []
    def backend(gm, inputs):
        graphs.append(gm.code)
        return gm.forward
    compiled = torch.compile(ck.flash_attention_decode_gqa, backend=backend, fullgraph=True)
    actual, actual_lse = compiled(q, k, v, lengths, True, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=0, atol=0)
    assert "omni_xpu.kitchen_decode_attention" not in graphs[-1]
    with ck.use_backend("xpu"):
        compiled_out, compiled_lse = compiled(q, k, v, lengths, True, True)
    assert "omni_xpu.kitchen_decode_attention" in graphs[-1]
    torch.testing.assert_close(compiled_out, expected, rtol=.01, atol=.003)
    torch.testing.assert_close(compiled_lse, expected_lse, rtol=1e-4, atol=.001)
    calls = []
    native = native_xpu.decode_attention
    def tracked(query, *args):
        calls.append(query.shape[2])
        return native(query, *args)
    monkeypatch.setattr(native_xpu, "decode_attention", tracked)
    with ck.use_backend("xpu"):
        native_out, native_lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, True)
    assert calls == [8, 8]
    torch.testing.assert_close(native_out, expected, rtol=.01, atol=.003)
    torch.testing.assert_close(native_lse, expected_lse, rtol=1e-4, atol=.001)


def test_gqa_compiled_policy_uses_actual_device(native_xpu):
    names = [torch.xpu.get_device_name(index).lower() for index in range(torch.xpu.device_count())]
    b70 = next((index for index, name in enumerate(names) if "b70" in name), None)
    b60 = next((index for index, name in enumerate(names) if "b60" in name), None)
    if b70 is None or b60 is None:
        pytest.skip("requires B70 and B60 devices")
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    executed = []
    def backend(gm, inputs):
        def run(*args):
            executed.append(gm.code)
            return gm.forward(*args)
        return run
    compiled = torch.compile(ck.flash_attention_decode_gqa, backend=backend, fullgraph=True)
    for index, expect_native in ((b70, False), (b60, True), (b70, False)):
        device = torch.device("xpu", index)
        q = torch.randn(1, 16, 16, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 4096, 128, device=device, dtype=q.dtype)
        v = torch.randn_like(k)
        lengths = torch.tensor([4096], device=device, dtype=torch.int64)
        out, lse = compiled(q, k, v, lengths, True, True)
        expected, expected_lse = flash._decode_gqa_torch(q, k, v, lengths, True)
        torch.testing.assert_close(out, expected, rtol=.01, atol=.003)
        torch.testing.assert_close(lse, expected_lse, rtol=1e-4, atol=.001)
        assert ("omni_xpu.kitchen_decode_attention" in executed[-1]) == expect_native


@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("rows", [1, 8, 16, 19])
@pytest.mark.parametrize("causal", [False, True])
def test_native_ring_public_route(native_ring_xpu, monkeypatch, dim, rows, causal):
    from tests.test_flash_decode_ring import reference
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(2, rows, 4, dim, device="xpu", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(2, 2, 49, dim + 8, device="xpu", dtype=q.dtype)[..., :dim]
    v = torch.randn_like(k)
    calls = []
    native = native_ring_xpu.decode_attention_window
    def tracked(query, *args):
        calls.append(query.shape[2])
        return native(query, *args)
    monkeypatch.setattr(native_ring_xpu, "decode_attention_window", tracked)
    monkeypatch.setattr(flash, "_decode_gqa_torch", lambda *args: pytest.fail("unexpected fallback"))
    for end in (0, 5, 25, 48, 49, 50, 127):
        ends = [end, max(0, end - 3)]
        lengths = torch.tensor(ends, device="xpu", dtype=torch.int64)
        out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, causal, 25)
        expected, expected_lse = reference(q, k, v, ends, 25, causal)
        torch.testing.assert_close(out, expected, rtol=.01, atol=.003)
        torch.testing.assert_close(lse, expected_lse, rtol=1e-4, atol=.001)
    assert calls == [min(8, rows - start) for start in range(0, rows, 8)] * 7


def test_native_ring_graph_and_compile(native_ring_xpu):
    from tests.test_flash_decode_ring import reference
    q = torch.randn(1, 4, 16, 128, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 49, 128, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([16], device="xpu", dtype=torch.int64)
    def call():
        return ck.flash_attention_decode_gqa(q, k, v, lengths, True, True, 25)
    call(); call(); torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out, lse = call()
    for end in (0, 5, 25, 48, 49, 50, 127, 2**31 + 5, 17):
        lengths.fill_(end)
        graph.replay(); torch.xpu.synchronize()
        expected, expected_lse = reference(q, k, v, [end], 25, True)
        torch.testing.assert_close(out, expected, rtol=.01, atol=.003)
        torch.testing.assert_close(lse, expected_lse, rtol=1e-4, atol=.001)
    graphs = []
    def backend(gm, inputs):
        graphs.append(gm.code)
        return gm.forward
    compiled = torch.compile(ck.flash_attention_decode_gqa, backend=backend, fullgraph=True)
    actual, actual_lse = compiled(q, k, v, lengths, True, True, 25)
    torch.testing.assert_close(actual, expected, rtol=.01, atol=.003)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-4, atol=.001)
    assert any("omni_xpu.kitchen_decode_attention_window" in code for code in graphs)


def test_native_cache_public_route(native_xpu):
    assert cache_api.is_available(torch.device("xpu:0"))
    cache=cache_api.Int8DecodeCache(1,1,1024,"xpu:0")
    k=torch.randn(1,1,1024,256,device="xpu",dtype=torch.bfloat16);v=torch.randn_like(k)
    length=torch.tensor([513],device="xpu",dtype=torch.int64)
    cache.update(k,v,length,True)
    q=torch.randn(1,2,4,256,device="xpu",dtype=k.dtype)
    out,lse=cache.attend(q,length)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    length.zero_();cache.update(k,v,length)
    out,lse=cache.attend(q,length)
    assert torch.equal(out,torch.zeros_like(out)) and torch.isneginf(lse).all()


def test_public_gqa_compile_retains_native_dispatch(native_xpu):
    q=torch.randn(1,4,2,256,device="xpu",dtype=torch.bfloat16)
    k=torch.randn(1,2,257,256,device="xpu",dtype=q.dtype);v=torch.randn_like(k)
    length=torch.tensor([257],device="xpu",dtype=torch.int32)
    graphs=[]
    def backend(gm,inputs):
        graphs.append(gm.code)
        return gm.forward
    compiled=torch.compile(ck.flash_attention_decode_gqa,backend=backend,fullgraph=True)
    expected=ck.flash_attention_decode_gqa(q,k,v,length)
    torch.testing.assert_close(compiled(q,k,v,length),expected,rtol=0,atol=0)
    assert any("omni_xpu.kitchen_decode_attention" in g for g in graphs)
    with ck.use_backend("eager"):
        eager=ck.flash_attention_decode_gqa(q,k,v,length)
        torch.testing.assert_close(compiled(q,k,v,length),eager,rtol=0,atol=0)
    assert "omni_xpu.kitchen_decode_attention" not in graphs[-1]


@pytest.mark.parametrize("dtype",[torch.bfloat16,torch.float16,torch.float32])
@pytest.mark.parametrize("steps",[1,4,8,16])
@pytest.mark.parametrize("branch", [False, True])
def test_native_deferred_matches_upstream_torch_replay(native_deferred_16,dtype,steps,branch,monkeypatch):
    torch.manual_seed(173)
    b,h,hk,d,hd=2,6,2,128,64
    channels=2*hk*d+h*d
    wa=torch.randn(h,hd,device="xpu",dtype=dtype)*.05;wb=torch.randn_like(wa)*.05
    dt=torch.randn(h,device="xpu");gd=-torch.rand(h,device="xpu")-.5
    nw=torch.rand(d,device="xpu",dtype=dtype)+.5
    cw=torch.randn(channels,4,device="xpu",dtype=dtype)*.1
    cb=torch.randn(channels,device="xpu",dtype=dtype)*.1
    state=torch.randn(b,h,d,d,device="xpu")*.1;ref_state=state.clone()
    conv=torch.randn(b,channels,3,device="xpu",dtype=dtype)*.1;ref_conv=conv.clone()
    qkv,proj,gates,sums=delta.deferred_buffers(b,channels,h,hk,dtype,torch.device("xpu"))
    for buf in (qkv,proj,gates,sums):buf.zero_()
    rq,rp,rg,rs=(t.clone() for t in (qkv,proj,gates,sums))
    ctl=_control(0,0,steps,branch)
    assert delta.deferred_is_available(torch.device("xpu:0"))
    calls=[]
    native_conv=native_deferred_16.deltanet_conv_deferred
    native_delta=native_deferred_16.gated_delta_decode_deferred
    def tracked_conv(*args,**kwargs):
        calls.append("conv")
        return native_conv(*args,**kwargs)
    def tracked_delta(*args,**kwargs):
        calls.append("delta")
        return native_delta(*args,**kwargs)
    monkeypatch.setattr(native_deferred_16,"deltanet_conv_deferred",tracked_conv)
    monkeypatch.setattr(native_deferred_16,"gated_delta_decode_deferred",tracked_delta)
    max_pending = 9 if branch and steps == 16 else min(steps,3) if branch else steps
    for parity,pending in [(0,0),(1,max_pending),(0,max(0,max_pending-1)),(1,0)]:
        ctl.copy_(_control(pending,parity,steps,branch))
        x=torch.randn(b,steps,hd,device="xpu",dtype=dtype)
        projections=torch.randn(b,steps,channels,device="xpu",dtype=dtype)*.2
        z=torch.randn(b,steps,h*d,device="xpu",dtype=dtype)
        delta._conv_deferred_torch(projections,ref_conv,cw,cb,rp,rq,ctl)
        expected=delta._decode_deferred_torch(x,wa,wb,dt,gd,ref_state,hk*d,hk,d**-.5,
            z,nw,1e-6,rq,rg,rs,ctl)
        delta.deltanet_conv_step_deferred(projections,conv,cw,cb,proj,qkv,ctl)
        tol=1e-5 if dtype==torch.float32 else .01
        torch.testing.assert_close(conv,ref_conv,rtol=0,atol=0)
        torch.testing.assert_close(proj,rp,rtol=0,atol=0)
        torch.testing.assert_close(qkv,rq,rtol=tol,atol=tol)
        actual=delta.gated_delta_decode_deferred(x,wa,wb,dt,gd,state,hk*d,hk,d**-.5,
            z,nw,1e-6,qkv,gates,sums,ctl)
        torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)
        torch.testing.assert_close(state,ref_state,rtol=tol,atol=tol*.1)
        # Matching state after pending=0 also proves the current chain remains uncommitted.
    assert calls == ["conv", "delta"] * 4


def test_decode_admission_respects_native_capability_and_override(monkeypatch):
    from comfy_kitchen.backends.xpu import decode
    from omni_xpu_kernel import kitchen
    monkeypatch.setattr(torch.xpu,"is_available",lambda:True)
    monkeypatch.setattr(torch.xpu,"device_count",lambda:1)
    monkeypatch.setattr(registry,"is_available",lambda name:name in ("xpu","eager"))
    monkeypatch.setattr(kitchen,"supports_decode_attention",lambda:True)
    assert decode.is_available("xpu:0")
    assert not decode.is_available("xpu:1")
    with ck.use_backend("eager"):assert not decode.is_available("xpu:0")
    monkeypatch.setattr(kitchen,"supports_decode_attention",lambda:False)
    assert not decode.is_available("xpu:0")


@pytest.mark.parametrize("magnitude",[0.,1e-8])
def test_deferred_zero_and_small_qk_normalization(native_deferred_16,magnitude):
    x=torch.zeros(1,2,8,device="xpu",dtype=torch.bfloat16)
    w=torch.zeros(2,8,device="xpu",dtype=x.dtype)
    dt=torch.zeros(2,device="xpu");gd=-torch.ones_like(dt)
    state=torch.randn(1,2,128,128,device="xpu")*.1;before=state.clone();ref=state.clone()
    qkv,proj,gates,sums=delta.deferred_buffers(1,512,2,1,x.dtype,x.device)
    qkv.fill_(magnitude);gates.zero_();sums.zero_()
    ctl=_control(0,0,2)
    z=torch.ones(1,2,256,device="xpu",dtype=x.dtype);nw=torch.ones(128,device="xpu",dtype=x.dtype)
    expected=delta._decode_deferred_torch(x,w,w,dt,gd,ref,128,1,128**-.5,z,nw,1e-6,
        qkv,gates.clone(),sums.clone(),ctl)
    actual=delta.gated_delta_decode_deferred(x,w,w,dt,gd,state,128,1,128**-.5,z,nw,1e-6,qkv,gates,sums,ctl)
    torch.testing.assert_close(actual,expected,rtol=.01,atol=.002)
    assert torch.equal(state,before)


@pytest.mark.parametrize("steps", [4, 16])
def test_deferred_graph_replays_device_parity_and_accepted_prefix(native_deferred_16,steps):
    b,s,h,hk,d,hd=1,steps,2,1,128,32;c=512
    dtype=torch.bfloat16
    x=torch.randn(b,s,hd,device="xpu",dtype=dtype)
    projections=torch.randn(b,s,c,device="xpu",dtype=dtype)*.1
    w=torch.randn(h,hd,device="xpu",dtype=dtype)*.05
    dt=torch.zeros(h,device="xpu");gd=-torch.ones_like(dt)
    z=torch.randn(b,s,h*d,device="xpu",dtype=dtype);nw=torch.ones(d,device="xpu",dtype=dtype)
    cw=torch.randn(c,4,device="xpu",dtype=dtype)*.1
    state=torch.randn(b,h,d,d,device="xpu")*.01
    conv=torch.zeros(b,c,3,device="xpu",dtype=dtype)
    qkv,proj,gates,sums=delta.deferred_buffers(b,c,h,hk,dtype,x.device)
    for a in (qkv,proj,gates,sums):a.zero_()
    ctl=_control(0,0,s)
    def call():
        delta.deltanet_conv_step_deferred(projections,conv,cw,None,proj,qkv,ctl)
        return delta.gated_delta_decode_deferred(x,w,w,dt,gd,state,d,hk,d**-.5,z,nw,1e-6,qkv,gates,sums,ctl)
    call();call();torch.xpu.synchronize()
    graph=torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):out=call()
    rc,rs,rq,rp,rg,rss=(a.clone() for a in (conv,state,qkv,proj,gates,sums))
    for parity,pending in [(1,0),(0,s),(1,2),(0,0)]:
        ctl.copy_(_control(pending,parity,s))
        delta._conv_deferred_torch(projections,rc,cw,None,rp,rq,ctl)
        expected=delta._decode_deferred_torch(x,w,w,dt,gd,rs,d,hk,d**-.5,z,nw,1e-6,rq,rg,rss,ctl)
        graph.replay();torch.xpu.synchronize()
        torch.testing.assert_close(out,expected,rtol=.01,atol=.002)
        torch.testing.assert_close(state,rs,rtol=.01,atol=.001)
        torch.testing.assert_close(conv,rc,rtol=0,atol=0)


def test_deferred_fullgraph_uses_native_operators(native_deferred_16):
    batch,steps,heads,key_heads,dim,hidden=1,16,2,1,128,32
    channels=2*key_heads*dim+heads*dim
    dtype=torch.bfloat16
    x=torch.randn(batch,steps,hidden,device="xpu",dtype=dtype)
    projections=torch.randn(batch,steps,channels,device="xpu",dtype=dtype)*.1
    weight=torch.randn(heads,hidden,device="xpu",dtype=dtype)*.05
    dt=torch.zeros(heads,device="xpu");decay=-torch.ones_like(dt)
    z=torch.randn(batch,steps,heads*dim,device="xpu",dtype=dtype)
    norm=torch.ones(dim,device="xpu",dtype=dtype)
    conv_weight=torch.randn(channels,4,device="xpu",dtype=dtype)*.1
    state=torch.randn(batch,heads,dim,dim,device="xpu")*.01
    conv=torch.zeros(batch,channels,3,device="xpu",dtype=dtype)
    qkv,proj,gates,sums=delta.deferred_buffers(batch,channels,heads,key_heads,dtype,x.device)
    for buf in (qkv,proj,gates,sums):buf.zero_()
    ref_state=state.clone();ref_conv=conv.clone()
    ref_qkv,ref_proj,ref_gates,ref_sums=(buf.clone() for buf in (qkv,proj,gates,sums))
    ctl=_control(0,0,steps)
    delta._conv_deferred_torch(projections,ref_conv,conv_weight,None,ref_proj,ref_qkv,ctl)
    expected=delta._decode_deferred_torch(x,weight,weight,dt,decay,ref_state,dim,key_heads,dim**-.5,
        z,norm,1e-6,ref_qkv,ref_gates,ref_sums,ctl)
    graphs=[]
    def backend(graph,inputs):
        graphs.append(graph.code)
        return graph.forward
    def run(projections,x,ctl):
        delta.deltanet_conv_step_deferred(projections,conv,conv_weight,None,proj,qkv,ctl)
        return delta.gated_delta_decode_deferred(x,weight,weight,dt,decay,state,dim,key_heads,dim**-.5,
            z,norm,1e-6,qkv,gates,sums,ctl)
    actual=torch.compile(run,backend=backend,fullgraph=True)(projections,x,ctl)
    torch.testing.assert_close(actual,expected,rtol=.01,atol=.002)
    torch.testing.assert_close(state,ref_state,rtol=.01,atol=.001)
    assert any("kitchen_deltanet_conv_deferred" in graph and
               "kitchen_gated_delta_decode_deferred" in graph for graph in graphs)


def test_public_tree_attention_lse_and_compile(native_xpu):
    flash = importlib.import_module("comfy_kitchen.flash_attention")
    q = torch.randn(1,4,4,256,device="xpu",dtype=torch.bfloat16)
    k = torch.randn(1,2,17,256,device="xpu",dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([17],device="xpu",dtype=torch.int32)
    out,lse = ck.flash_attention_decode_gqa(q,k,v,lengths,return_lse=True,causal=False)
    expected,el = flash._decode_gqa_torch(q,k,v,lengths,False)
    torch.testing.assert_close(out,expected,rtol=.01,atol=.003)
    torch.testing.assert_close(lse,el,rtol=1e-5,atol=1e-5)
    keys,values = k[:,:,:4],v[:,:,:4]
    mask = torch.tensor([1,3,5,11],device="xpu",dtype=torch.int32)
    result = torch.empty_like(out)
    ref = flash._tree_merge_torch(out,lse,q,keys,values,mask,torch.empty_like(out))
    compiled = torch.compile(ck.flash_attention_decode_tree_merge,backend="eager",fullgraph=True)
    assert compiled(out,lse,q,keys,values,mask,result) is result
    torch.testing.assert_close(result,ref,rtol=.01,atol=.003)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("convrot", [False, True])
def test_modulated_int8_composes_native_gemm(native_xpu, dtype, rms, convrot):
    torch.manual_seed(523)
    x = torch.randn(1, 7, 256, device="xpu", dtype=dtype)
    scale = torch.randn(1, 1, 256, device="xpu", dtype=dtype) * .1
    norm = torch.rand(256, device="xpu", dtype=dtype) + .5
    weight = torch.randint(-40, 41, (64, 256), device="xpu", dtype=torch.int8)
    weight_scale = torch.rand(64, device="xpu", dtype=torch.float32) * .002
    bias = torch.randn(64, device="xpu", dtype=dtype) * .01
    fn = ck.int8_linear_rms_modulated if rms else ck.int8_linear_modulated
    args = (x, norm, 1e-6, scale, weight, weight_scale) if rms else (x, scale, weight, weight_scale)
    with ck.use_backend("eager"):
        expected = fn(*args, bias=bias, out_dtype=dtype, convrot=convrot)
    with ck.use_backend("xpu"):
        result = fn(*args, bias=bias, out_dtype=dtype, convrot=convrot)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        actual = compiled(*args, bias=bias, out_dtype=dtype, convrot=convrot)
    torch.testing.assert_close(result, expected, rtol=.02, atol=.002)
    torch.testing.assert_close(actual, result, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_new_rms_gated_residual_device_fallback(native_xpu, dtype):
    x = torch.randn(2, 3, 256, device="xpu", dtype=dtype)
    residual = torch.randn_like(x)
    norm = torch.rand(256, device="xpu", dtype=dtype)
    gate = torch.randn(2, 1, 256, device="xpu", dtype=dtype)
    expected = residual + gate * torch.nn.functional.rms_norm(x, (256,), norm, 1e-6)
    result = ck.rms_gated_residual(x, norm, residual, gate, 1e-6)
    compiled = torch.compile(ck.rms_gated_residual, backend="eager", fullgraph=True)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(compiled(x, norm, residual, gate, 1e-6), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("zero_pad", [False, True])
def test_public_group_norm_stats_strip_out_and_compile(native_xpu, dtype, zero_pad):
    x = torch.randn(1, 32, 2, 7, 9, device="xpu", dtype=dtype)
    w = torch.randn(32, device="xpu", dtype=dtype)
    b = torch.randn_like(w)
    stats = ck.group_norm_stats3d(x, 8)
    strip = x[:, :, :, 1:5, ::2]
    kwargs = dict(num_groups=8, pad=(1, 1, 1, 1, 0), zero_pad=zero_pad, stats=stats)
    with ck.use_backend("eager"):
        expected = ck.group_norm_silu_pad3d(strip, w, b, **kwargs)
    with ck.use_backend("xpu"):
        result = ck.group_norm_silu_pad3d(strip, w, b, **kwargs)
        compiled = torch.compile(ck.group_norm_silu_pad3d, backend="eager", fullgraph=True)
        actual = compiled(strip, w, b, **kwargs)
        out = torch.empty_like(result)
        assert compiled(strip, w, b, out=out, **kwargs) is out
    tolerance = 2e-5 if dtype == torch.float32 else .01
    torch.testing.assert_close(result, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual, result, rtol=0, atol=0)
    torch.testing.assert_close(out, result, rtol=0, atol=0)


@pytest.mark.parametrize("rms", [False, True])
def test_mixed_dtype_modulation_uses_device_reference(native_xpu, rms):
    x = torch.randn(1, 3, 256, device="xpu", dtype=torch.bfloat16)
    scale = torch.randn(256, device="xpu", dtype=torch.float32)
    norm = torch.ones(256, device="xpu", dtype=torch.float32)
    weight = torch.randint(-20, 21, (32, 256), device="xpu", dtype=torch.int8)
    ws = torch.full((32,), .001, device="xpu")
    fn = ck.int8_linear_rms_modulated if rms else ck.int8_linear_modulated
    args = (x, norm, 1e-6, scale, weight, ws) if rms else (x, scale, weight, ws)
    with ck.use_backend("eager"):
        expected = fn(*args)
    torch.testing.assert_close(fn(*args), expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["modulated", "rms_modulated", "stats_strip", "tree"])
def test_new_api_default_inductor(native_xpu, operation):
    torch.manual_seed(653)
    dtype = torch.bfloat16
    if operation in ("modulated", "rms_modulated"):
        x = torch.randn(1, 7, 256, device="xpu", dtype=dtype)
        scale = torch.randn(256, device="xpu", dtype=dtype) * .1
        norm = torch.rand(256, device="xpu", dtype=dtype)
        weight = torch.randint(-40, 41, (64, 256), device="xpu", dtype=torch.int8)
        ws = torch.rand(64, device="xpu") * .002
        bias = torch.randn(64, device="xpu", dtype=dtype) * .01
        if operation == "modulated":
            def call(x):
                return ck.int8_linear_modulated(x, scale, weight, ws, bias, dtype)
        else:
            def call(x):
                return ck.int8_linear_rms_modulated(x, norm, 1e-6, scale, weight, ws, bias, dtype)
    elif operation == "stats_strip":
        x = torch.randn(1, 32, 2, 7, 9, device="xpu", dtype=dtype)
        w = torch.rand(32, device="xpu", dtype=dtype)
        b = torch.randn_like(w)
        def call(x):
            stats = ck.group_norm_stats3d(x, 8)
            return ck.group_norm_silu_pad3d(x[:, :, :, 1:5], w, b, 8,
                pad=(1, 1, 1, 1, 0), zero_pad=True, stats=stats)
    else:
        x = torch.randn(1, 4, 4, 64, device="xpu", dtype=dtype)
        k = torch.randn(1, 2, 17, 64, device="xpu", dtype=dtype)
        v = torch.randn_like(k)
        lengths = torch.tensor([17], device="xpu", dtype=torch.int32)
        mask = torch.tensor([1, 3, 5, 11], device="xpu", dtype=torch.int32)
        def call(x):
            out, lse = ck.flash_attention_decode_gqa(x, k, v, lengths, True, False)
            return ck.flash_attention_decode_tree_merge(out, lse, x, k[:, :, :4], v[:, :, :4], mask, torch.empty_like(out))
    expected = call(x)
    compiled = torch.compile(call, fullgraph=True)
    actual = compiled(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
