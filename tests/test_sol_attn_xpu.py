"""Public XPU dispatch and compile contracts; all numerical oracles run on XPU."""
import pytest
import torch
import comfy_kitchen as ck
from comfy_kitchen.registry import registry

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


def rectangular_topk_reference(q, k, v, offset, key_bias, ratio):
    # The native router ranks INT8 centroids. Reconstruct the ranks independently:
    # near the cutoff a float centroid can select a different entire key block.
    def means(tensor):
        return torch.stack([chunk.float().mean(1) for chunk in tensor.split(64, dim=1)], dim=2)

    def quantize(centroid, scale_floor):
        scale = (centroid.abs().amax(-1, keepdim=True) / 127).clamp_min(scale_floor)
        return (centroid / scale).round().clamp(-127, 127), scale

    qm = means(q)
    km = means(k)
    cq, qs = quantize(qm, 1e-8)
    ck_codes, ks = quantize(km - km.mean(dim=2, keepdim=True), 1e-12)
    scores = (cq @ ck_codes.transpose(-1, -2)) * qs * ks.transpose(-1, -2)
    nq, nk = scores.shape[-2:]
    ranked = scores.clone()
    ranked[..., 0] = -torch.inf  # the test requests one key sink
    count = min(nk - 2, max(1, round(ratio * (nk - 1))))
    cutoff = ranked.topk(count, dim=-1).values[..., -1:]
    exact = scores >= cutoff - cutoff.abs() * 1e-5
    keys = torch.arange(nk, device=q.device)
    gap = keys - torch.arange(nq, device=q.device)[:, None] - offset // 64
    exact |= (keys == 0) | ((gap >= -1) & (gap <= 1 + bool(offset % 64)))
    keep = exact.repeat_interleave(64, dim=2).repeat_interleave(64, dim=3)[:, :, :q.size(1), :k.size(1)]
    mask = key_bias[:, None, None, :].expand_as(keep).masked_fill(~keep, -torch.inf)
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(), attn_mask=mask
    ).transpose(1, 2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("offset,control", [
    (0, dict(tau=-1000)),
    (37, dict(tau=1.4)),
    (127, dict(topk_ratio=.25, tail=False)),
    (128, dict(tau=1.4, token_aug=64)),
])
def test_rectangular_sparse_attention(dtype, offset, control):
    gen = torch.Generator(device="xpu").manual_seed(35)
    def tensor(t):
        return torch.randn((2,t,2,128), device="xpu", dtype=dtype, generator=gen)
    q,k,v = tensor(197),tensor(713),tensor(713)
    bias = torch.zeros(2,713, device="xpu")
    bias[:, :19] = -torch.inf
    args = dict(q=q,k=k,v=v,q_offset=offset,sink_blocks=[0,1],key_bias=bias,**control)
    assert registry.get_capable_backend("sol_attn", args) == "xpu"
    assert ck.sol_attn_is_available(q.device)
    got = ck.sol_attn(**args)
    assert got.shape == q.shape and got.dtype == dtype and got.is_contiguous()
    if control.get("token_aug"):
        # A block-aligned suffix of a square call has the same grouped queries.
        prefix = tensor(offset)
        fullq = torch.cat([prefix, q, tensor(k.size(1)-offset-q.size(1))], dim=1)
        # Exclude the last partial block, whose means change when given extra Q rows.
        ref = ck.sol_attn(**dict(args,q=fullq,q_offset=0))[:,offset:offset+128]
        got = got[:,:128]
    elif control.get("topk_ratio"):
        ref = rectangular_topk_reference(q,k,v,offset,bias,control["topk_ratio"])
    else:
        with ck.use_backend("eager"):
            ref = ck.sol_attn(**args)
    cosine = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0)
    assert cosine.item() > (.999 if control.get("token_aug") or control.get("topk_ratio") else .994)


@pytest.mark.parametrize("bad", ["negative_offset", "offset_past_keys", "coarse_gate", "block_lengths"])
def test_rectangular_controls_rejected(bad):
    from comfy_kitchen.exceptions import NoCapableBackendError
    q = torch.zeros(1, 17, 1, 128, dtype=torch.bfloat16, device="xpu")
    k = torch.zeros(1, 80, 1, 128, dtype=q.dtype, device=q.device)
    kwargs = {
        "negative_offset": {"q_offset": -1}, "offset_past_keys": {"q_offset": 64},
        "coarse_gate": {"coarse_gate": q}, "block_lengths": {"block_len": torch.tensor([17], device=q.device)},
    }[bad]
    with pytest.raises(NoCapableBackendError):
        ck.sol_attn(q, k, k, **kwargs)


@pytest.mark.parametrize("t,tk,offset", [(1,65,64),(63,64,1),(64,65,1)])
def test_short_rectangular_query(t,tk,offset):
    gen = torch.Generator(device="xpu").manual_seed(t)
    q = torch.randn((1,t,1,128),device="xpu",dtype=torch.bfloat16,generator=gen)
    k,v = torch.randn((2,1,tk,1,128),device="xpu",dtype=q.dtype,generator=gen).unbind()
    out = ck.sol_attn(q,k,v,q_offset=offset,sink_q=[0,1],token_aug=64)
    dense = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float()
    ).transpose(1,2)
    assert torch.nn.functional.cosine_similarity(dense.flatten(),out.float().flatten(),dim=0) > .999
