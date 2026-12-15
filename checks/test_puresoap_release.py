"""Release audit for the winning native bounded SOAP recipe (CPU only)."""
import copy
import io
import pytest
import torch

from fizgig.training.soap import SOAP
from fizgig.training.optimizers import create_optimizer
from fizgig.training.state_safety import validate_optimizer_layout
from test_save_stop import data, tiny, _run, _losses, SPE  # noqa: F401


def make(params):
    opt, _ = create_optimizer("soap", params, .00025,
                             "max_precond_dim=512 precondition_frequency=10 weight_decay=0.01")
    assert type(opt) is SOAP
    return opt


def equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("rank,width", [(4,1024), (16,3072), (32,6144), (64,3072), (128,1024)])
@pytest.mark.parametrize("cut", [1,10,11])
def test_native_serialized_continuation(rank, width, cut):
    g = torch.Generator().manual_seed(42)
    params = [torch.nn.Parameter(torch.randn(rank,width,generator=g)*.01),
              torch.nn.Parameter(torch.zeros(width,rank))]
    opt = make(params)
    other = None
    for n in range(1,23):
        grads = [torch.randn(p.shape,generator=g)*.01 for p in params]
        # Missing gradient must suspend moment age and weight decay, not reset them.
        if n in (6,7):
            grads[1] = None
        before = [p.detach().clone() for p in params]
        for p, grad in zip(params,grads):
            p.grad = grad
        opt.step()
        if n == 1:
            for p, old in zip(params,before):
                assert torch.equal(p,old)  # initial covariance-only step
        if n in (6,7):
            assert torch.equal(params[1],before[1])
        if other is not None:
            for p,grad in zip(clones,grads):
                p.grad = grad
            other.step()
            for p,q in zip(params,clones):
                assert torch.equal(p,q)
            equal(opt.state_dict(),other.state_dict())
        if n == cut:
            f = io.BytesIO()
            torch.save(opt.state_dict(),f)
            f.seek(0)
            sd = torch.load(f,weights_only=True,map_location="cpu")
            clones = [torch.nn.Parameter(p.detach().clone()) for p in params]
            other = make(clones)
            validate_optimizer_layout(other,sd)
            other.load_state_dict(sd)
            equal(opt.state_dict(),other.state_dict())
    for p in params:
        state = opt.state[p]
        assert torch.isfinite(p).all()
        assert state["step"] == (21 if p is params[0] else 19)
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32
        for d, gg, q in zip(p.shape,state["GG"],state["Q"]):
            if d > 512:
                assert gg == q == []
            else:
                assert gg.shape == q.shape == (d,d)
                assert torch.isfinite(gg).all()
                torch.testing.assert_close(q.T @ q,torch.eye(d),atol=2e-5,rtol=2e-5)


@pytest.mark.parametrize("fault", ["missing","wrong_shape","skipped","age","frequency","dtype"])
def test_malformed_native_checkpoint_rejected_before_install(fault):
    p = torch.nn.Parameter(torch.ones(4,513))
    opt = make([p])
    p.grad = torch.randn_like(p)
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    s = sd["state"][0]
    if fault == "missing":
        del s["Q"]
    elif fault == "wrong_shape":
        s["GG"][0] = torch.zeros(3,3)
    elif fault == "skipped":
        s["Q"][1] = torch.eye(513)
    elif fault == "age":
        s["step"] = -1
    elif fault == "frequency":
        s["precondition_frequency"] = 0
    elif fault == "dtype":
        s["Q"][0] = s["Q"][0].half()
    other = make([torch.nn.Parameter(p.detach().clone())])
    before = copy.deepcopy(other.state_dict())
    with pytest.raises(ValueError,match="SOAP checkpoint"):
        other.load_state_dict(sd)
    equal(before,other.state_dict())


def test_native_cap_boundary():
    p = torch.nn.Parameter(torch.zeros(512,513))
    opt = make([p])
    p.grad = torch.randn_like(p)
    opt.step()
    assert opt.state[p]["GG"][0].shape == (512,512)
    assert opt.state[p]["GG"][1] == []
    assert opt.state[p]["Q"][1] == []


def test_native_trainer_save_stop(tiny,tmp_path):
    T,cfg = tiny
    out = tmp_path / "pure"
    kw = dict(optimizer_type="soap",learning_rate=.00025,
              optimizer_args="max_precond_dim=512 precondition_frequency=10 weight_decay=0.01",
              lr_scheduler="constant",ema_decay=.98)
    assert _run(T,cfg,out,press_at=SPE+2,**kw) == "stopped"
    state = out / "t-000002-state"
    (out / ".pause_requested").unlink()
    assert _run(T,cfg,out,resume=str(state),**kw) == "done"
    assert [r["s"] for r in _losses(out)] == list(range(1,3*SPE+1))
    assert (out / "t.safetensors").is_file()


def test_log_throttle_keeps_soap_diagnostics(monkeypatch):
    # Execute the real writer in isolation: no server launch or hardware probes.
    import ast
    import re
    import threading
    from pathlib import Path
    from types import SimpleNamespace
    path = Path(__file__).resolve().parents[1] / "src/fizgig/web/server.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="append_log")
    lock = threading.RLock()
    buf = io.StringIO()
    env = dict(_lock=lock,_log_n=[0],_log=[],_log_event=threading.Condition(lock),
               _run_log={"file":buf,"bar_at":100},_BAR=re.compile(r"\d+%\|"),
               LOG_CLEAR="clear",time=SimpleNamespace(time=lambda:101))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    write=env["append_log"]
    write("steps: 20%|bar\n")
    assert not buf.getvalue()
    for key in ("input","identity","epoch"):
        line = 'steps: 20%|bar INFO:[soap-final-'+key+'] {"epoch":1}\n'
        write(line)
        assert line in buf.getvalue()
    write('steps: 20%|bar [geometry-opt] update=1\n')
    assert "[geometry-opt]" in buf.getvalue()


def test_public_guard_policy_matches_explicit_guard_bitwise(monkeypatch):
    """Factory parity is with the guarded algorithm, not unsafe native SOAP."""
    monkeypatch.setenv("FIZGIG_PURESOAP_TRANSPORT", "guard")
    monkeypatch.setenv("FIZGIG_PURESOAP_SKIP_ROUNDTRIP", "0")
    monkeypatch.setenv("FIZGIG_PURESOAP_TELEMETRY", "0")
    g = torch.Generator().manual_seed(42)
    a = torch.nn.Parameter(torch.randn(32,6144,generator=g)*.01)
    b = torch.nn.Parameter(a.detach().clone())
    reference = make([a])
    reference.enable_puresoap(transport="guard", skip_roundtrip=False)
    public,label = create_optimizer("puresoap",[b],.00025)
    assert type(public) is SOAP and label.startswith("PureSOAP(")
    assert public.puresoap_policy() == (("guard", False),)
    for step in range(22):
        grad = torch.randn(a.shape,generator=g)
        a.grad, b.grad = grad.clone(), grad.clone()
        reference.step()
        public.step()
        assert torch.equal(a,b), step
        equal(reference.state_dict(), public.state_dict())
        assert torch.isfinite(b).all()
        if step == 11:
            # Continue from a real serialized guarded checkpoint after QR.
            stream = io.BytesIO()
            torch.save(public.state_dict(), stream)
            stream.seek(0)
            public, _ = create_optimizer("puresoap", [b], .00025)
            public.load_state_dict(torch.load(stream, weights_only=True))
            equal(reference.state_dict(), public.state_dict())
    legacy = copy.deepcopy(reference.state_dict())
    for group in legacy["param_groups"]:
        group.pop("puresoap_transport")
        group.pop("puresoap_skip_roundtrip")
    public.load_state_dict(legacy)
    assert public.puresoap_policy() == (("guard", False),)


@pytest.mark.parametrize("inconsistent", [False, True])
def test_guard_matches_independent_fixed_basis_update(inconsistent):
    """Safe native parity and the intentional difference on inconsistent moments.

    Set an exact, fixed identity basis so the expected adaptive update can
    be computed directly without using SOAP's projection or guard routines.
    """
    lr, beta, eps = .00025, .95, 1e-8
    a = torch.nn.Parameter(torch.zeros(2, 2))
    b = torch.nn.Parameter(torch.zeros_like(a))
    kwargs = dict(lr=lr, max_precond_dim=512, precondition_frequency=10,
                  weight_decay=0., eps=eps, betas=(beta, beta))
    native, guarded = SOAP([a], **kwargs), SOAP([b], **kwargs)
    guarded.enable_puresoap(transport="guard", skip_roundtrip=False, telemetry=True)
    for opt, p in ((native, a), (guarded, b)):
        p.grad = torch.ones_like(p)
        opt.step()
        state = opt.state[p]
        state["step"] = 1
        state["Q"] = [torch.eye(2), torch.eye(2)]
        state["exp_avg"].fill_(.125 if inconsistent else .01)
        state["exp_avg_sq"].fill_(0. if inconsistent else .25)
        p.grad.zero_()
    mass = 1. - beta ** 2
    mean = beta * (.125 if inconsistent else .01)
    variance = beta * (0. if inconsistent else .25)
    raw_denom = variance ** .5 + eps
    expected_native = -lr * mean / (mass ** .5 * raw_denom)
    expected_guarded = -lr * mean / (mass ** .5 * max(raw_denom, abs(mean) / mass ** .5))
    native.step()
    guarded.step()
    torch.testing.assert_close(a, torch.full_like(a, expected_native), rtol=2e-6, atol=1e-9)
    torch.testing.assert_close(b, torch.full_like(b, expected_guarded), rtol=2e-6, atol=1e-9)
    assert guarded.last_transport_stats["material_hits"] == (4 if inconsistent else 0)
    if inconsistent:
        assert torch.all(b.abs() <= lr * 1.00001)
        assert not torch.equal(a, b)
    else:
        assert torch.equal(a, b)


def test_public_default_transport_and_legacy_resume(monkeypatch):
    for key in ("FIZGIG_PURESOAP_TRANSPORT", "FIZGIG_PURESOAP_SKIP_ROUNDTRIP", "FIZGIG_PURESOAP_TELEMETRY"):
        monkeypatch.delenv(key, raising=False)
    g = torch.Generator().manual_seed(42)
    p = torch.nn.Parameter(torch.randn(8, 64, generator=g) * .01)
    opt, _ = create_optimizer("puresoap", [p], .00025)
    assert opt.puresoap_policy() == (("permutation", True),)
    for _ in range(22):
        p.grad = torch.randn(p.shape, generator=g)
        opt.step()
        assert torch.isfinite(p).all()
    state = copy.deepcopy(opt.state_dict())
    resumed, _ = create_optimizer("puresoap", [p], .00025)
    resumed.load_state_dict(state)
    assert resumed.puresoap_policy() == (("permutation", True),)
    equal(state, resumed.state_dict())
    for group in state["param_groups"]:
        group.pop("puresoap_transport")
        group.pop("puresoap_skip_roundtrip")
    resumed.load_state_dict(state)
    assert resumed.puresoap_policy() == (("guard", False),)


@pytest.mark.parametrize("raw", ["max_precond_dim=3073","max_precond_dim=0","max_precond_dim=True",
                                 "max_precond_dim=32.5","precondition_frequency=0","weight_decay=-1",
                                 "weight_decay=nan","memory_mode=compact","merge_dims=True","betas=0.9,0.99"])
def test_public_recipe_rejects_unsafe_args(raw):
    with pytest.raises(ValueError,match="PureSOAP"):
        create_optimizer("puresoap",[torch.nn.Parameter(torch.zeros(4,513))],.00025,raw)


@pytest.mark.parametrize("cap", [8,32,512,1024,1536,2048,3072])
def test_public_cap_changes_only_eligible_axes(cap):
    p = torch.nn.Parameter(torch.zeros(32,64))
    opt,_ = create_optimizer("puresoap",[p],.00025,f"max_precond_dim={cap}")
    p.grad = torch.ones_like(p)
    opt.step()
    for d,gg in zip(p.shape,opt.state[p]["GG"]):
        if d <= cap:
            assert gg.shape == (d,d)
        else:
            assert gg == []


@pytest.mark.parametrize("field,value", [("max_precond_dim",10000),("max_precond_dim",32),
                                         ("precondition_frequency",5),("merge_dims",True),
                                         ("betas",(.9,.99)),("weight_decay",0.0)])
def test_public_resume_rejects_recipe_override(field,value):
    p = torch.nn.Parameter(torch.ones(4,513))
    opt,_ = create_optimizer("puresoap",[p],.00025)
    p.grad = torch.ones_like(p)
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    sd["param_groups"][0][field] = value
    before = copy.deepcopy(opt.state_dict())
    with pytest.raises(ValueError,match="PureSOAP checkpoint recipe mismatch"):
        opt.load_state_dict(sd)
    equal(before,opt.state_dict())


def test_public_group_and_dtype_guards():
    p = torch.nn.Parameter(torch.zeros(4,513))
    with pytest.raises(ValueError,match="per-group"):
        create_optimizer("puresoap",[{"params":[p],"max_precond_dim":10000}],.00025)
    with pytest.raises(ValueError,match="FP32"):
        create_optimizer("puresoap",[torch.nn.Parameter(p.half())],.00025)
    legacy,_ = create_optimizer("soap",[p],.00025)
    assert legacy.param_groups[0]["max_precond_dim"] == 10000


def test_public_ui_help_and_preset():
    from fizgig.families import form
    from fizgig.families.registry import get
    from fizgig.training.optimizers import PURESOAP_DEFAULT_ARGS
    desc = get("krea2")
    row = next(r for s in form.form(desc)["sections"] for r in s["rows"]
               if r and r["key"] == "OPTIMIZER_TYPE")
    assert "puresoap" in row["choices"]
    assert "soap" not in row["choices"]
    assert row["choice_labels"]["puresoap"] == "PureSOAP"
    assert "larger" in row["choice_tips"]["puresoap"]
    cap = next(r for s in form.form(desc)["sections"] for r in s["rows"]
               if r and r["key"] == "PURESOAP_BOUND")
    assert cap["kind"] == "combo"
    assert cap["choices"] == ["256", "512", "1024", "1536", "2048", "3072"]
    assert cap["default"] == "512"
    assert "Other" in cap["tip"]
    vals = form.apply_preset(desc,{},{"OPTIMIZER_TYPE":"puresoap"})
    assert vals["OPTIMIZER_ARGS"] == PURESOAP_DEFAULT_ARGS
    assert vals["LEARNING_RATE"] == "0.00025"


def test_public_trainer_save_stop(tiny,tmp_path):
    T,cfg = tiny
    out = tmp_path / "pure-public"
    kw = dict(optimizer_type="puresoap",learning_rate=.00025,lr_scheduler="constant",ema_decay=.98)
    assert _run(T,cfg,out,press_at=SPE+2,**kw) == "stopped"
    state = out / "t-000002-state"
    (out / ".pause_requested").unlink()
    assert _run(T,cfg,out,resume=str(state),**kw) == "done"
    assert [r["s"] for r in _losses(out)] == list(range(1,3*SPE+1))


def test_bound_field_and_args_share_one_source():
    from fizgig.families import form
    from fizgig.families.registry import get
    desc = get("krea2")
    vals = {"OPTIMIZER_TYPE":"puresoap", "OPTIMIZER_ARGS":"max_precond_dim=128",
            "PURESOAP_BOUND":"512","LEARNING_RATE":"0.00025"}
    state = form.state(desc,vals)
    assert "PURESOAP_BOUND" not in state["hidden"]
    assert state["force"]["PURESOAP_BOUND"] == "128"
    custom = form.state(desc,{**vals,"OPTIMIZER_ARGS":"max_precond_dim=96"})
    assert custom["force"]["PURESOAP_BOUND"] == "96"
    assert "refresh" in state["notes"]["OPTIMIZER_ARGS"]
    assert "PURESOAP_BOUND" in form.state(desc,{**vals,"OPTIMIZER_TYPE":"soap"})["hidden"]
    state = form.state(desc,{**vals,"OPTIMIZER_ARGS":"max_precond_dim=3073"})
    assert "1 to 3072" in state["notes"]["OPTIMIZER_ARGS"]


def test_public_optimizer_switch_and_bound_js():
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("node"):
        pytest.skip("node not installed")
    app = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    helpers = app[app.index("const PRODIGY_DEFAULT_ARGS ="):app.index("// The Resume Training box")]
    start = app.index("function onValue(r, val)")
    body = app[start:app.index("  if (!ctxIsLiveRun())",start)] + "\n}"
    harness = """
const S = {values: {OPTIMIZER_TYPE:"soap", OPTIMIZER_ARGS:"memory_mode=compact compact_rank=32 max_precond_dim=10000", LEARNING_RATE:"0.005"}};
const syncInputs = () => {};
const assert = require("node:assert/strict");
onValue({key:"OPTIMIZER_TYPE"},"puresoap");
assert.equal(S.values.LEARNING_RATE,"0.00025");
assert.equal(S.values.PURESOAP_BOUND,"512");
assert.equal(S.values.OPTIMIZER_ARGS,"max_precond_dim=512 precondition_frequency=10 weight_decay=0.01");
onValue({key:"PURESOAP_BOUND"},"64");
assert.equal(S.values.OPTIMIZER_ARGS,"max_precond_dim=64 precondition_frequency=10 weight_decay=0.01");
onValue({key:"PURESOAP_BOUND"},"96");
assert.equal(S.values.OPTIMIZER_ARGS,"max_precond_dim=96 precondition_frequency=10 weight_decay=0.01");
onValue({key:"OPTIMIZER_TYPE"},"adamw");
assert.equal(S.values.OPTIMIZER_ARGS,"");
"""
    bucket_helpers = app[app.index("const BUCKET_MODE_KEYS="):start]
    subprocess.run(["node","-e",helpers+"\n"+bucket_helpers+"\n"+body+"\n"+harness],check=True)


def test_public_vram_estimate_tracks_eligible_axes(monkeypatch):
    from types import SimpleNamespace
    from fizgig.families import vram_plan
    shapes = [(3072, 1536), (4096, 512)]
    rank = 32
    def estimate(cap):
        return vram_plan.adapter_gb(shapes, rank, "puresoap", optimizer_args=f"max_precond_dim={cap}")
    assert estimate(512) == estimate(1024)
    assert estimate(1536) - estimate(512) == 8 * 1536**2 / 1024**3
    assert estimate(3072) - estimate(1536) == 8 * 3072**2 / 1024**3
    assert vram_plan.adapter_gb(shapes, rank, "puresoap") == estimate(512)
    monkeypatch.setattr(vram_plan, "linear_shapes", lambda path: shapes)
    desc = SimpleNamespace(train_memory_recipe=None)
    low = vram_plan.extra_gb(desc, "mock", "lora", rank, "puresoap")[0]
    high = vram_plan.extra_gb(desc, "mock", "lora", rank, "puresoap", optimizer_args="max_precond_dim=3072")[0]
    assert high - low == estimate(3072) - estimate(512) + (
        vram_plan.step_gb(shapes, rank, "puresoap", optimizer_args="max_precond_dim=3072")
        - vram_plan.step_gb(shapes, rank, "puresoap"))


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_public_checkpoint_rejects_invalid_second_moment(bad):
    p = torch.nn.Parameter(torch.ones(4, 16))
    opt, _ = create_optimizer("puresoap", [p], .00025)
    p.grad = torch.ones_like(p)
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    sd["state"][0]["exp_avg_sq"][0, 0] = bad
    buffer = io.BytesIO()
    torch.save(sd, buffer)
    buffer.seek(0)
    sd = torch.load(buffer, weights_only=True)
    before = copy.deepcopy(opt.state_dict())
    with pytest.raises((ValueError, RuntimeError)):
        validate_optimizer_layout(opt, sd)
    with pytest.raises(ValueError, match="nonnegative second moment"):
        opt.load_state_dict(sd)
    equal(before, opt.state_dict())
    opt.step()
    assert torch.isfinite(p).all()

def test_puresoap_bf16_factor_fp32_covariance_and_resume():
    import io
    torch.manual_seed(91)
    a = torch.nn.Parameter(torch.randn(4, 17).bfloat16())
    b = torch.nn.Parameter(a.detach().float())
    opt, _ = create_optimizer("puresoap", [a], .01)
    ref, _ = create_optimizer("puresoap", [b], .01)
    for step in range(7):
        b.data.copy_(a)
        a.grad = None if step == 2 else torch.randn_like(a)
        b.grad = None if a.grad is None else a.grad.float()
        opt.step()
        ref.step()
        assert torch.equal(a, b.bfloat16())
        for k in ("exp_avg", "exp_avg_sq"):
            assert opt.state[a][k].dtype == torch.float32
            assert torch.equal(opt.state[a][k], ref.state[b][k])
        for k in ("GG", "Q"):
            for x, y in zip(opt.state[a][k], ref.state[b][k]):
                assert x.dtype == torch.float32
                assert torch.equal(x, y)
        if step == 3:
            c = torch.nn.Parameter(a.detach().clone())
            resumed, _ = create_optimizer("puresoap", [c], .01)
            stream = io.BytesIO()
            torch.save(opt.state_dict(), stream)
            stream.seek(0)
            resumed.load_state_dict(torch.load(stream, weights_only=True))
            a, opt = c, resumed


def test_bound_visible_for_puresoap_across_families():
    from fizgig.families import form
    from fizgig.families.registry import training_families
    for desc in training_families():
        vals = {**form.DEFAULTS, "OPTIMIZER_TYPE":"puresoap",
                "OPTIMIZER_ARGS":"max_precond_dim=1024", "PURESOAP_BOUND":"512"}
        state = form.state(desc, vals)
        assert "PURESOAP_BOUND" not in state["hidden"], desc.key
        assert state["force"]["PURESOAP_BOUND"] == "1024", desc.key
        assert "PURESOAP_BOUND" in form.state(desc, {**vals,"OPTIMIZER_TYPE":"adamw"})["hidden"], desc.key


@pytest.mark.parametrize("width", [1536, 2048])
@pytest.mark.parametrize("transpose", [False, True])
def test_public_wide_axes_rank_deficient_updates(width, transpose):
    # Krea2 K/V LoRA shape: narrow factor paired with a wide enabled axis.
    # Sparse, correlated, tiny gradients model early LoRA updates and the
    # rank-deficient initial covariance. Run through a QR refresh and resume.
    g = torch.Generator().manual_seed(8919)
    shape = (width, 32) if transpose else (32, width)
    p = torch.nn.Parameter(torch.zeros(shape))
    opt, _ = create_optimizer("puresoap", [p], .00025,
        f"max_precond_dim={width} precondition_frequency=10 weight_decay=0")
    calls = [0]
    original = opt.project_back
    def counted(*a, **kw):
        calls[0] += 1
        return original(*a, **kw)
    opt.project_back = counted
    for i in range(14):
        left = torch.randn(32, 1, generator=g) * 1e-4
        right = torch.zeros(1, width)
        right[:, :32] = torch.randn(1, 32, generator=g)
        grad = left @ right
        if i % 3 == 0:
            grad[:, 32:64] = left * 1e-3
        p.grad = (grad.T if transpose else grad).contiguous()
        old = p.detach().clone()
        opt.step()
        assert torch.isfinite(p).all()
        assert (p.detach()-old).square().mean().sqrt() <= .0002501
        state = opt.state[p]
        assert torch.isfinite(state["exp_avg_sq"]).all()
        assert (state["exp_avg_sq"] >= 0).all()
        if i == 5:
            # 5 update-direction rotations, no unnecessary moment round trips.
            assert calls[0] == 5
    other = torch.nn.Parameter(p.detach().clone())
    resumed, _ = create_optimizer("puresoap", [other], .00025,
        f"max_precond_dim={width} precondition_frequency=10 weight_decay=0")
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    other.grad = p.grad.clone()
    opt.step()
    resumed.step()
    torch.testing.assert_close(other, p, atol=0, rtol=0)
