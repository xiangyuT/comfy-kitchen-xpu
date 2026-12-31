"""Public XPU dispatch and compile contracts; all numerical oracles run on XPU."""
import pytest
import torch
import comfy_kitchen as ck

pytestmark=pytest.mark.skipif(not ck.sol_attn_is_available(torch.device("xpu")),
                            reason="complete native XPU Sol sidecar unavailable")


@pytest.mark.parametrize("dtype",[torch.bfloat16,torch.float16])
@pytest.mark.parametrize("budget",[0,64,256])
@pytest.mark.parametrize("bias_kind",["none","float","bool"])
def test_public_exact_sink_output_and_dispatch(dtype,budget,bias_kind,monkeypatch):
    gen=torch.Generator(device="xpu").manual_seed(20147)
    q,k,v=torch.randn((2,257,3,3,128),device="xpu",dtype=dtype,generator=gen).unbind(2)
    bias=None
    if bias_kind=="float":bias=torch.randn((2,1,1,257),device="xpu",generator=gen)*0.2
    elif bias_kind=="bool":bias=torch.arange(257,device="xpu")%7!=0
    reference_bias=bias
    if bias_kind=="bool":reference_bias=torch.where(bias,0.0,float("-inf"))
    score=q.permute(0,2,1,3).float() @ k.permute(0,2,3,1).float()*128**-0.5
    if reference_bias is not None:score+=reference_bias
    wanted=(torch.softmax(score,-1) @ v.permute(0,2,1,3).float()).permute(0,2,1,3)
    calls=[]
    native=ck._xpu_backend.sol_attn
    def observe(**kwargs):
        calls.append(kwargs)
        return native(**kwargs)
    monkeypatch.setattr(ck._xpu_backend,"sol_attn",observe)
    out=ck.sol_attn(q,k,v,sink_blocks=[0,99],key_bias=bias,token_aug=budget)
    assert len(calls)==1 and calls[0]["token_aug"]==budget
    assert out.is_contiguous() and out.dtype==dtype and out.shape==q.shape
    torch.testing.assert_close(out.float(),wanted,rtol=0.02,atol=0.02)


@pytest.mark.parametrize("tail",[False,True])
@pytest.mark.parametrize("topk",[0.0,0.3])
@pytest.mark.parametrize("budget",[0,64,256])
def test_public_sparse_controls_reach_native(tail,topk,budget,monkeypatch):
    gen=torch.Generator(device="xpu").manual_seed(20219)
    q,k,v=torch.randn((1,577,3,3,128),device="xpu",dtype=torch.bfloat16,generator=gen).unbind(2)
    lengths=torch.tensor([61,57,52,48,39,63,47,59,60,1],device="xpu",dtype=torch.int32)
    gate=torch.randn(q.shape,device="xpu",generator=gen)*0.1
    native=ck._xpu_backend.sol_attn
    kwargs=dict(tau=1.3,topk_ratio=topk,tail=tail,block_len=lengths,
                coarse_gate=gate,token_aug=budget,sink_blocks=[0,1],sink_q=[0,1])
    expected=native(q,k,v,**kwargs)
    calls=[]
    def observe(**arguments):
        calls.append(arguments)
        return native(**arguments)
    monkeypatch.setattr(ck._xpu_backend,"sol_attn",observe)
    out=ck.sol_attn(q,k,v,**kwargs)
    assert len(calls)==1 and calls[0]["tail"]==tail and calls[0]["topk_ratio"]==topk
    assert calls[0]["coarse_gate"] is gate and calls[0]["block_len"] is lengths
    torch.testing.assert_close(out,expected,rtol=0,atol=0)


def test_public_custom_op_compile_shape_and_dtype():
    q,k,v=torch.randn((1,65,3,3,128),device="xpu",dtype=torch.bfloat16).unbind(2)
    def run(q,k,v):return ck.sol_attn(q,k,v,sink_blocks=[0,2],token_aug=64)
    compiled=torch.compile(run,backend="eager",fullgraph=True)
    output=compiled(q,k,v)
    torch.testing.assert_close(output,run(q,k,v),rtol=0,atol=0)
    assert output.is_contiguous()


@pytest.mark.parametrize("offset", [1, 16])
def test_query_offset_uses_eager_fallback(monkeypatch, offset):
    q=torch.randn((1,65,2,128),device="xpu",dtype=torch.bfloat16)
    k=torch.randn((1,96,2,128),device="xpu",dtype=q.dtype)
    v=torch.randn_like(k)
    def unexpected_native(*args, **kwargs):
        pytest.fail("offset attention must not use the XPU sidecar")
    monkeypatch.setattr(ck._xpu_backend,"sol_attn",unexpected_native)
    with ck.use_backend("eager"):
        expected=ck.sol_attn(q,k,v,q_offset=offset)
    actual=ck.sol_attn(q,k,v,q_offset=offset)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    with pytest.raises(ck.NoCapableBackendError, match="key_order_from"):
        ck.sol_attn(q,k,v,key_order_from=0)


@pytest.mark.parametrize("offset", [0, 64])
@pytest.mark.parametrize("topk", [0.0, 0.4])
@pytest.mark.parametrize("tail", [False, True])
def test_aligned_rectangular_sol_padding_matches_reference(offset, topk, tail):
    gen = torch.Generator(device="xpu").manual_seed(41013)
    q = torch.randn((1, 128, 2, 128), device="xpu", dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, 321, 2, 128), device="xpu", dtype=q.dtype, generator=gen)
    v = torch.randn((1, 321, 2, 128), device="xpu", dtype=q.dtype, generator=gen)
    padded = torch.zeros_like(k)
    padded[:, offset:offset + q.shape[1]].copy_(q)
    options = dict(tau=1.5, topk_ratio=topk, tail=tail, sink_blocks=[0, 1], sink_q=[0, 1])
    with ck.use_backend("eager"):
        expected = ck.sol_attn(q, k, v, q_offset=offset, **options)
    options["sink_q"] = [offset // 64, offset // 64 + 1]
    actual = ck._xpu_backend.sol_attn(padded, k, v, **options)[:, offset:offset + q.shape[1]]
    torch.testing.assert_close(actual.float(), expected.float(), atol=.03, rtol=.05)


@pytest.mark.parametrize("offset", [0, 64])
@pytest.mark.parametrize("topk", [0.0, 0.25])
@pytest.mark.parametrize("tail", [False, True])
def test_rectangular_and_padded_eager_semantics_match(offset, topk, tail):
    q = torch.randn((1, 128, 2, 128), device="xpu", dtype=torch.float32)
    k = torch.randn((1, 321, 2, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    padded = torch.zeros_like(k)
    padded[:, offset:offset + q.shape[1]].copy_(q)
    options = dict(tau=1.5, topk_ratio=topk, tail=tail, sink_blocks=[0, 1], sink_q=[0, 1])
    with ck.use_backend("eager"):
        expected = ck.sol_attn(q, k, v, q_offset=offset, **options)
        options["sink_q"] = [offset // 64, offset // 64 + 1]
        actual = ck.sol_attn(padded, k, v, **options)[:, offset:offset + q.shape[1]]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("tokens,key_tokens,offset", [(65, 96, 0), (80, 256, 64), (96, 256, 64), (66, 150, 64)])
@pytest.mark.parametrize("topk", [0.0, 0.25])
def test_repeated_query_tail_preserves_eager_semantics(tokens, key_tokens, offset, topk):
    q = torch.randn((1, tokens, 2, 128), device="xpu", dtype=torch.float32)
    k = torch.randn((1, key_tokens, 2, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    padded = torch.zeros_like(k)
    padded[:, offset:offset + tokens].copy_(q)
    remaining = tokens % 64
    last_start = offset + tokens - remaining
    physical = min(64, key_tokens - last_start)
    assert remaining and physical % remaining == 0
    padded[:, offset + tokens:last_start + physical].copy_(
        q[:, -remaining:].repeat(1, physical // remaining - 1, 1, 1))
    options = dict(tau=1.5, topk_ratio=topk, sink_blocks=[0, 1], sink_q=[0, 1])
    with ck.use_backend("eager"):
        expected = ck.sol_attn(q, k, v, q_offset=offset, **options)
        options["sink_q"] = [offset // 64, offset // 64 + 1]
        actual = ck.sol_attn(padded, k, v, **options)[:, offset:offset + tokens]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens,key_tokens,offset", [
    (128, 256, 0), (128, 321, 64), (129, 193, 64), (65, 96, 0), (80, 256, 64), (66, 150, 64),
])
@pytest.mark.parametrize("batch", [1, 2])
def test_public_aligned_rectangular_uses_native(monkeypatch, dtype, tokens, key_tokens, offset, batch):
    gen = torch.Generator(device="xpu").manual_seed(41037)
    q = torch.randn((batch, tokens, 3, 2, 128), device="xpu", dtype=dtype, generator=gen)[:, :, 0]
    k = torch.randn((batch, key_tokens, 2, 128), device="xpu", dtype=dtype, generator=gen)
    v = torch.randn((batch, key_tokens, 2, 128), device="xpu", dtype=dtype, generator=gen)
    options = dict(q_offset=offset, tau=1.5, sink_blocks=[0, 1], sink_q=[0, 1], topk_ratio=.4)
    with ck.use_backend("eager"):
        expected = ck.sol_attn(q, k, v, **options)
    calls = []
    native = ck._xpu_backend._sol.sol_attn
    def tracked(query, key, value, **kwargs):
        calls.append((query.shape, kwargs["sink_q"]))
        return native(query, key, value, **kwargs)
    monkeypatch.setattr(ck._xpu_backend._sol, "sol_attn", tracked)
    actual = ck.sol_attn(q, k, v, **options)
    assert calls == [(k.shape, (offset // 64, offset // 64 + 1))]
    assert actual.shape == q.shape and actual.dtype == dtype and actual.is_contiguous()
    torch.testing.assert_close(actual.float(), expected.float(), atol=.03, rtol=.05)


@pytest.mark.parametrize("bias_kind", ["float", "bool"])
def test_rectangular_native_key_bias_and_sinks(bias_kind):
    q = torch.randn((1, 128, 2, 128), device="xpu", dtype=torch.bfloat16)
    k = torch.randn((1, 256, 2, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    bias = (torch.randn((1, 1, 1, 256), device="xpu") * .1 if bias_kind == "float"
            else torch.arange(256, device="xpu") % 7 != 0)
    natural_bias = torch.where(bias, 0.0, float("-inf")) if bias_kind == "bool" else bias
    scores = q.permute(0, 2, 1, 3).float() @ k.permute(0, 2, 3, 1).float() * 128**-.5
    scores = scores + natural_bias
    expected = (scores.softmax(-1) @ v.permute(0, 2, 1, 3).float()).permute(0, 2, 1, 3)
    out = ck.sol_attn(q, k, v, q_offset=64, sink_blocks=[0, 4], key_bias=bias)
    torch.testing.assert_close(out.float(), expected, atol=.02, rtol=.02)


@pytest.mark.parametrize("tokens,offset,token_aug", [(128, 16, 0), (67, 0, 0), (128, 64, 64)])
def test_unsupported_rectangular_combinations_keep_fallback(monkeypatch, tokens, offset, token_aug):
    q = torch.randn((1, tokens, 2, 128), device="xpu", dtype=torch.bfloat16)
    k = torch.randn((1, 256, 2, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    options = dict(q_offset=offset, token_aug=token_aug)
    with ck.use_backend("eager"):
        expected = ck.sol_attn(q, k, v, **options)
    monkeypatch.setattr(ck._xpu_backend._sol, "sol_attn", lambda *args, **kwargs: pytest.fail("unexpected native route"))
    torch.testing.assert_close(ck.sol_attn(q, k, v, **options), expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [64, 128])
def test_b70_short_query_prefers_eager_with_native_override(monkeypatch, tokens):
    if "b70" not in torch.xpu.get_device_name(0).lower():
        pytest.skip("B70 performance policy")
    gen = torch.Generator(device="xpu").manual_seed(92000 + tokens)
    q = torch.randn((1, tokens, 4, 128), device="xpu", dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, 8192, 4, 128), device="xpu", dtype=q.dtype, generator=gen)
    v = torch.randn((1, 8192, 4, 128), device="xpu", dtype=q.dtype, generator=gen)
    options = dict(q_offset=64, topk_ratio=.25, sink_blocks=[0, 1])
    with ck.use_backend("eager"):
        expected = ck.sol_attn(q, k, v, **options)
    calls = []
    native = ck._xpu_backend._sol.sol_attn
    def tracked(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)
    monkeypatch.setattr(ck._xpu_backend._sol, "sol_attn", tracked)
    actual = ck.sol_attn(q, k, v, **options)
    assert calls == []
    torch.testing.assert_close(actual, expected, rtol=.01, atol=.001)
    with ck.use_backend("xpu"):
        forced = ck.sol_attn(q, k, v, **options)
    assert calls == [True] and torch.isfinite(forced).all()
    from comfy_kitchen.registry import registry
    registry.disable("eager")
    try:
        without_eager = ck.sol_attn(q, k, v, **options)
    finally:
        registry.enable("eager")
    assert calls == [True, True] and torch.isfinite(without_eager).all()


def test_sol_performance_policy_scope(monkeypatch):
    from types import SimpleNamespace
    from comfy_kitchen.backends.xpu import decode
    from comfy_kitchen.registry import registry
    monkeypatch.setattr(decode, "_b70_devices", lambda: (True, False))
    q = SimpleNamespace(shape=(1, 128, 4, 128), dtype=torch.bfloat16, device=torch.device("xpu:0"))
    k = SimpleNamespace(shape=(1, 8192, 4, 128))
    kwargs = dict(q=q, k=k, q_offset=64, topk_ratio=.25, sink_blocks=[0, 1], sink_q=[0, 0],
                  key_bias=None, tail=True, scale=None)
    policy = ck._xpu_backend._sol_prefer_eager
    assert policy(kwargs)
    q.device = torch.device("xpu:1")
    assert not policy(kwargs)
    q.device = torch.device("xpu:0")
    q.shape = (1, 256, 4, 128)
    assert not policy(kwargs)
    q.shape = (1, 128, 4, 128)
    q.dtype = torch.float16
    assert not policy(kwargs)
    q.dtype = torch.bfloat16
    kwargs["topk_ratio"] = .5
    assert not policy(kwargs)
    kwargs["topk_ratio"] = .25
    with ck.use_backend("xpu"):
        assert not policy(kwargs)
    registry.disable("eager")
    try:
        assert not policy(kwargs)
    finally:
        registry.enable("eager")
    priority = registry.selection_state()[0]
    registry.set_priority([backend for backend in priority if backend != "eager"])
    try:
        assert not policy(kwargs)
    finally:
        registry.set_priority(list(priority))


def test_sol_policy_uses_actual_device_type():
    from comfy_kitchen.registry import registry
    names = [torch.xpu.get_device_name(index).lower() for index in range(torch.xpu.device_count())]
    b70 = next((index for index, name in enumerate(names) if "b70" in name), None)
    b60 = next((index for index, name in enumerate(names) if "b60" in name), None)
    if b70 is None or b60 is None:
        pytest.skip("requires B70 and B60 devices")
    for index, expected in ((b70, "eager"), (b60, "xpu")):
        device = torch.device("xpu", index)
        q = torch.empty((1, 128, 4, 128), device=device, dtype=torch.bfloat16)
        k = torch.empty((1, 8192, 4, 128), device=device, dtype=q.dtype)
        kwargs = dict(q=q, k=k, v=k, tau=1.0, scale=None, sink_blocks=[0, 1], sink_q=[0, 0],
                      key_bias=None, topk_ratio=.25, tail=True, block_len=None, coarse_gate=None,
                      token_aug=0, q_offset=64, key_order_from=None)
        assert registry.get_capable_backend("sol_attn", kwargs) == expected


def test_b70_larger_query_keeps_native(monkeypatch):
    if "b70" not in torch.xpu.get_device_name(0).lower():
        pytest.skip("B70 performance policy")
    q = torch.randn((1, 256, 4, 128), device="xpu", dtype=torch.bfloat16)
    k = torch.randn((1, 8192, 4, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    calls = []
    native = ck._xpu_backend._sol.sol_attn
    def tracked(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)
    monkeypatch.setattr(ck._xpu_backend._sol, "sol_attn", tracked)
    out = ck.sol_attn(q, k, v, q_offset=64, topk_ratio=.25, sink_blocks=[0, 1])
    assert calls == [True] and torch.isfinite(out).all()


def test_b70_short_query_policy_graph_and_compile(monkeypatch):
    if "b70" not in torch.xpu.get_device_name(0).lower():
        pytest.skip("B70 performance policy")
    q = torch.randn((1, 128, 4, 128), device="xpu", dtype=torch.bfloat16)
    k = torch.randn((1, 8192, 4, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    options = dict(q_offset=64, topk_ratio=.25, sink_blocks=[0, 1])
    def call(query, key, value):
        return ck.sol_attn(query, key, value, **options)
    call(q, k, v); call(q, k, v); torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        actual = call(q, k, v)
    for factor in (.25, -.5):
        q.add_(factor)
        v.add_(factor)
        graph.replay(); torch.xpu.synchronize()
        with ck.use_backend("eager"):
            expected = call(q, k, v)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    calls = []
    native = ck._xpu_backend._sol.sol_attn
    def tracked(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)
    monkeypatch.setattr(ck._xpu_backend._sol, "sol_attn", tracked)
    compiled = torch.compile(call, backend="eager", fullgraph=True)
    result = compiled(q, k, v)
    assert calls == []
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)
    with ck.use_backend("xpu"):
        result = compiled(q, k, v)
    assert calls == [True] and torch.isfinite(result).all()


@pytest.mark.parametrize("sink_name", ["sink_blocks", "sink_q"])
@pytest.mark.parametrize("start", [0, 64, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_full_exact_key_order_uses_native(monkeypatch, sink_name, start, dtype):
    gen = torch.Generator(device="xpu").manual_seed(41053)
    q, k, v = torch.randn((1, 257, 3, 2, 128), device="xpu", dtype=dtype, generator=gen).unbind(2)
    scores = q.permute(0, 2, 1, 3).float() @ k.permute(0, 2, 3, 1).float() * 128**-.5
    expected = (scores.softmax(-1) @ v.permute(0, 2, 1, 3).float()).permute(0, 2, 1, 3)
    calls = []
    native = ck._xpu_backend._sol.sol_attn
    def tracked(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)
    monkeypatch.setattr(ck._xpu_backend._sol, "sol_attn", tracked)
    out = ck.sol_attn(q, k, v, key_order_from=start, **{sink_name: [0, 5]})
    assert calls == [True]
    torch.testing.assert_close(out.float(), expected, atol=.02, rtol=.02)


def test_sparse_key_order_is_not_ignored():
    q = torch.randn((1, 257, 2, 128), device="xpu", dtype=torch.bfloat16)
    with pytest.raises(ck.NoCapableBackendError, match="key_order_from"):
        ck.sol_attn(q, q, q, key_order_from=64, topk_ratio=.25)


@pytest.mark.parametrize("start", [-1, 1, 320])
def test_full_exact_key_order_rejects_invalid_start(start):
    q = torch.randn((1, 257, 2, 128), device="xpu", dtype=torch.bfloat16)
    with pytest.raises(ck.NoCapableBackendError, match="key_order_from"):
        ck.sol_attn(q, q, q, key_order_from=start, sink_blocks=[0, 5])


@pytest.mark.parametrize("control", ["key_bias", "block_len", "coarse_gate", "token_aug"])
def test_full_exact_key_order_rejects_incompatible_controls(control):
    q = torch.randn((1, 257, 2, 128), device="xpu", dtype=torch.bfloat16)
    values = {
        "key_bias": torch.zeros(257, device="xpu"),
        "block_len": torch.full((5,), 64, device="xpu", dtype=torch.int32),
        "coarse_gate": torch.zeros_like(q),
        "token_aug": 64,
    }
    with pytest.raises(ck.NoCapableBackendError, match="key_order_from"):
        ck.sol_attn(q, q, q, key_order_from=64, sink_blocks=[0, 5], **{control: values[control]})


@pytest.mark.parametrize("tokens", [80, 128])
def test_aligned_rectangular_graph_and_compile(tokens):
    q = torch.randn((1, tokens, 2, 128), device="xpu", dtype=torch.bfloat16)
    k = torch.randn((1, 256, 2, 128), device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    def call(query, key, value):
        return ck.sol_attn(query, key, value, q_offset=64, sink_blocks=[0, 1], topk_ratio=.25)
    before = tuple(t.clone() for t in (q, k, v))
    expected = call(q, k, v)
    for actual, original in zip((q, k, v), before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    compiled = torch.compile(call, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v), expected, rtol=0, atol=0)
    call(q, k, v); call(q, k, v); torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        actual = call(q, k, v)
    for factor in (0.25, -0.5, 1.0):
        q.add_(factor)
        k.mul_(1.01)
        v.add_(factor)
        graph.replay(); torch.xpu.synchronize()
        expected = call(q, k, v)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_full_exact_key_order_graph_and_compile():
    q, k, v = torch.randn((1, 257, 3, 2, 128), device="xpu", dtype=torch.bfloat16).unbind(2)
    def call(query, key, value):
        return ck.sol_attn(query, key, value, key_order_from=64, sink_blocks=[0, 5])
    expected = call(q, k, v)
    compiled = torch.compile(call, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v), expected, rtol=0, atol=0)
    call(q, k, v); call(q, k, v); torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        actual = call(q, k, v)
    for factor in (.25, -.5):
        q.add_(factor)
        k.mul_(1.01)
        v.add_(factor)
        graph.replay(); torch.xpu.synchronize()
        torch.testing.assert_close(actual, call(q, k, v), rtol=0, atol=0)


def test_native_adapter_preserves_positional_arguments():
    q, k, v = torch.randn((1, 128, 3, 2, 128), device="xpu", dtype=torch.bfloat16).unbind(2)
    positional = ck._xpu_backend.sol_attn(q, k, v, 1.5, None, [0, 1], [0, 1])
    named = ck._xpu_backend.sol_attn(q, k, v, tau=1.5, sink_blocks=[0, 1], sink_q=[0, 1])
    torch.testing.assert_close(positional, named, rtol=0, atol=0)


@pytest.mark.parametrize("bootstrap",[False,True])
def test_public_chunked_factory_replay_and_input_ownership(bootstrap):
    t,h=257,3;gen=torch.Generator(device="xpu").manual_seed(20333)
    packed=torch.randn((t,3*h*128),device="xpu",dtype=torch.bfloat16,generator=gen)
    before=packed.clone();calls=[]
    def factory():
        calls.append(1)
        return (packed[i:i+128] for i in range(0,t,128))
    freqs=torch.eye(2,device="xpu",dtype=torch.bfloat16).expand(1,t,1,48,2,2).contiguous()
    weights=(torch.ones(128,device="xpu",dtype=torch.bfloat16),)*2
    km=None if bootstrap else torch.zeros((h,128),device="xpu")
    vs=None if bootstrap else torch.full((h,128),0.1,device="xpu")
    out,next_k,next_v=ck.sol_attn_chunked(factory,t,h,freqs,weights,km,vs,
                                       sink_blocks=[0,5],token_aug=256)
    assert len(calls)==(2 if bootstrap else 1)
    torch.testing.assert_close(packed,before,rtol=0,atol=0)
    assert out.shape==(1,t,h,128) and out.dtype==torch.bfloat16 and out.is_contiguous()
    assert next_k.shape==next_v.shape==(h,128)
    assert next_k.dtype==next_v.dtype==torch.float32
    q,k,v=packed.view(1,t,3,h,128).unbind(2)
    q=(q.float()*torch.rsqrt(q.float().square().mean(-1,keepdim=True)+1e-6)).to(torch.bfloat16)
    k=(k.float()*torch.rsqrt(k.float().square().mean(-1,keepdim=True)+1e-6)).to(torch.bfloat16)
    score=q.permute(0,2,1,3).float() @ k.permute(0,2,3,1).float()*128**-0.5
    wanted=(torch.softmax(score,-1) @ v.permute(0,2,1,3).float()).permute(0,2,1,3)
    torch.testing.assert_close(out.float(),wanted,rtol=0.02,atol=0.02)


@pytest.mark.parametrize("device",[None,0,torch.device("xpu"),"xpu:0"])
def test_available_device_forms(device):
    assert ck.sol_attn_is_available(device)
