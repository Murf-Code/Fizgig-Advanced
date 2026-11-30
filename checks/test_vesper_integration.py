import json
import pytest
from fizgig.training import vesper
from fizgig.web import optimizer_match as match

def test_four_matched_recipes(tmp_path):
    rows = match.vesper_settings(tmp_path/"run", "fixed prompt")
    assert [r["__optimizer_match"] for r in rows] == list(vesper.CASES)
    assert [match.expected_updates(r["__optimizer_match"]) for r in rows] == [None]*4
    assert [r["KREA2_SELECTIVE_BLOCK_CHECK"] for r in rows] == [True,False,True,True]
    assert all(r["MAX_TRAIN_EPOCHS"] == "6" and not r["KREA2_SELECTIVE_COMPENSATION"] for r in rows)
    assert [r["MAX_GRAD_NORM"] for r in rows] == ["1.0","0","0","0"]
    assert all(r["OPTIMIZER_ARGS"] == vesper.COMPACT_ARGS for r in rows[1:])
    assert all(r["OPTIMIZER_TYPE"] == "lora_tsd" and float(r["LEARNING_RATE"]) == .005 for r in rows)

def shadow_rows(count=78):
    rows = []
    previous = set(range(28))
    for i in range(1,count+1):
        active = set(range(28)) if i <= 8 or i % 8 == 0 else set(range(27))
        rows.append(dict(update=i, input_hash=f"input-{i}", norm=.01,
                         active_blocks=sorted(active), reactivated_blocks=sorted(active-previous),
                         blocks={str(j):.01 for j in active}, inactive_state_unchanged=True))
        previous = active
    for step in (8,16,24):
        rows[step-1]["selective_probe"] = {"speed_shadow": dict(step=step,pairs=224,
            blocks={i:dict(matched=True,missing=False) for i in range(28)},
            valid_reference_blocks=28, invalid_pairs=0, pair_mismatches=0,
            mask_match=True, reference_active=list(range(27)), candidate_active=list(range(27)),
            fallbacks=1,reference_pair_seconds=2.,candidate_pair_seconds=1.)}
    return rows

def test_gate_requires_complete_paired_controls_and_actual_selection(tmp_path):
    folder = tmp_path/vesper.REFERENCE
    folder.mkdir()
    p = folder/match.AUDIT
    output = tmp_path/vesper.FAST
    with pytest.raises(RuntimeError):
        vesper.require_fast_gate(output)
    contract = {"steps_per_epoch":29,"holdout_paths":["a","b","c"],"holdout_keys":["a","b","c"],"epochs":6}
    (tmp_path/match.MANIFEST).write_text(json.dumps(dict(dataset_contract=contract, expected_updates=174)))
    rows = shadow_rows(174)
    full_rows = [dict(r,active_blocks=list(range(28)),reactivated_blocks=[]) for r in rows]
    full = tmp_path/vesper.FULL
    full.mkdir()
    def save():
        common = dict(status="measured",dataset_contract=contract,initial_fingerprint="initial")
        p.write_text(json.dumps(dict(case=vesper.REFERENCE,steps=rows,**common)))
        (full/match.AUDIT).write_text(json.dumps(dict(case=vesper.FULL,steps=full_rows,**common)))
    assert vesper.shadow_gate(rows)["passed"]
    assert vesper.shadow_gate(rows)["pair_speedup"] == 2
    save()
    assert vesper.require_fast_gate(output)["case"] == vesper.REFERENCE
    rows[7]["selective_probe"]["speed_shadow"]["mask_match"] = False
    save()
    with pytest.raises(RuntimeError,match="coverage"):
        vesper.require_fast_gate(output)
    rows[7]["selective_probe"]["speed_shadow"]["mask_match"] = True
    rows[8]["inactive_state_unchanged"] = False
    save()
    with pytest.raises(RuntimeError,match="unpaired"):
        vesper.require_fast_gate(output)
    rows[8]["inactive_state_unchanged"] = True
    full_rows[8]["input_hash"] = "mismatch"
    save()
    with pytest.raises(RuntimeError,match="unpaired"):
        vesper.require_fast_gate(output)
    full_rows[8]["input_hash"] = rows[8]["input_hash"]
    for i in (7,15,23):
        rows[i]["selective_probe"]["speed_shadow"]["fallbacks"] = 224
    save()
    with pytest.raises(RuntimeError,match="fallback"):
        vesper.require_fast_gate(output)
    for i in (7,15,23):
        rows[i]["selective_probe"]["speed_shadow"]["fallbacks"] = 1
    for r in rows:
        r["active_blocks"] = list(range(28))
        r["reactivated_blocks"] = []
    save()
    with pytest.raises(RuntimeError,match="coverage"):
        vesper.require_fast_gate(output)

def test_missing_compact_fails_closed(monkeypatch,tmp_path):
    monkeypatch.setattr(vesper,"__file__",str(tmp_path/"vesper.py"))
    with pytest.raises(ValueError, match="exact compact"):
        vesper.verify_sources()

@pytest.mark.parametrize("n,held_count", [(13,2),(29,3),(17,1)])
def test_dataset_contract_resolves_actual_steps(tmp_path,n,held_count):
    root = tmp_path/"run"
    match.initialize(root,"dataset",match.vesper_settings(root,"prompt"))
    paths = [f"image{i}" for i in range(held_count)]
    held = {p:None for p in paths}
    for case in vesper.CASES:
        out = root/case
        out.mkdir()
        assert match.register_vesper_dataset(out,case,{"paths":paths},held,n,1) == n*6
    manifest = json.loads((root/match.MANIFEST).read_text())
    assert manifest["expected_updates"] == n*6
    assert manifest["dataset_contract"]["steps_per_epoch"] == n
    with pytest.raises(RuntimeError,match="changed"):
        match.register_vesper_dataset(root/vesper.REFERENCE,vesper.REFERENCE,{"paths":paths},held,n+1,1)
    with pytest.raises(RuntimeError,match="cached"):
        match.register_vesper_dataset(root/vesper.REFERENCE,vesper.REFERENCE,{"paths":paths},{},n,1)
    with pytest.raises(RuntimeError,match="changed"):
        match.register_vesper_dataset(root/vesper.REFERENCE,vesper.REFERENCE,{"paths":paths}, {"different"+p:None for p in paths},n,1)

def test_failed_report(tmp_path):
    root = tmp_path/"run"
    match.initialize(root,"dataset",match.vesper_settings(root,"prompt"))
    out = root/vesper.LEGACY
    out.mkdir()
    match.record_terminal(out,vesper.LEGACY,"failed","actual error")
    report = json.loads((root/match.REPORT).read_text())
    assert report["runs"][0]["status"] == "failed"
    assert report["runs"][0]["reason"] == "actual error"

@pytest.mark.parametrize("batches,epochs",[(29,2),(13,3),(4,9),(1,33),(100,1)])
def test_short_profile_resolves_whole_epochs(tmp_path,batches,epochs):
    root=tmp_path/"short"
    settings=match.vesper_settings(root,"prompt",short=True)
    assert [r["__optimizer_match"] for r in settings] == list(vesper.COMPACT_CASES)
    assert all(r["__vesper_short"] is True for r in settings)
    match.initialize(root,"dataset",settings)
    for case in vesper.COMPACT_CASES:
        assert match.register_vesper_dataset(root/case,case,{"paths":["a"]},{"a":None},batches,1,short=True)==batches*epochs
    manifest=json.loads((root/match.MANIFEST).read_text())
    assert manifest["dataset_contract"]["epochs"]==epochs
    assert manifest["dataset_contract"]["short"] is True
    assert manifest["expected_updates"]>=33

def test_short_gate_requires_late_probes(tmp_path):
    count=39
    root=tmp_path/"short"
    match.initialize(root,"dataset",match.vesper_settings(root,"prompt",short=True))
    for case in (vesper.FULL,vesper.REFERENCE):
        match.register_vesper_dataset(root/case,case,{"paths":["a"]},{"a":None},13,1,short=True)
    contract=json.loads((root/match.MANIFEST).read_text())["dataset_contract"]
    rows=shadow_rows(count)
    full_rows=[dict(r,active_blocks=list(range(28)),reactivated_blocks=[]) for r in rows]
    common=dict(status="measured",dataset_contract=contract,initial_fingerprint="same")
    def save():
        (root/vesper.FULL/match.AUDIT).write_text(json.dumps(dict(case=vesper.FULL,steps=full_rows,**common)))
        (root/vesper.REFERENCE/match.AUDIT).write_text(json.dumps(dict(case=vesper.REFERENCE,steps=rows,**common)))
    save()
    with pytest.raises(RuntimeError,match="coverage"):
        vesper.require_fast_gate(root/vesper.FAST)
    from copy import deepcopy
    rows[31]["selective_probe"]=deepcopy(rows[23]["selective_probe"])
    rows[31]["selective_probe"]["speed_shadow"]["step"]=32
    save()
    assert vesper.require_fast_gate(root/vesper.FAST)["case"]==vesper.REFERENCE


def test_resume_sidecar_refuses_incomplete_or_wrong_arm(tmp_path):
    from fizgig.training.vesper_checkpoint import read, NAME
    import torch
    arm=tmp_path/vesper.REFERENCE
    state=arm/"test-000001-state"
    state.mkdir(parents=True)
    with pytest.raises(ValueError,match="same comparison"):
        read(state,tmp_path/vesper.FAST,vesper.FAST,"short")
    with pytest.raises(ValueError,match="sidecar"):
        read(state,arm,vesper.REFERENCE,"short")
    for file in ("optimizer.pt","ema.pt","rng.pt","lora.safetensors"):
        (state/file).touch()
    (state/"training_state.json").write_text(json.dumps({"epoch":1,"global_step":13}))
    torch.save({"version":1,"case":vesper.REFERENCE,"profile":"short","epoch":1,"step":13},state/NAME)
    assert read(state,arm,vesper.REFERENCE,"short")["step"]==13
    with pytest.raises(ValueError,match="recipe"):
        read(state,arm,vesper.REFERENCE,"full")
    (state/"training_state.json").write_text(json.dumps({"epoch":1,"global_step":13,"mid_epoch":{}}))
    with pytest.raises(ValueError,match="epoch boundary"):
        read(state,arm,vesper.REFERENCE,"short")


def test_clean_timing_capture_replay(tmp_path):
    import torch
    from fizgig.training.vesper_timing import write_capture,benchmark,score
    from fizgig.training.selective_effective_score import pair_terms
    g=torch.Generator().manual_seed(2)
    a,b=torch.randn(2,5,generator=g),torch.randn(6,2,generator=g)
    a0,b0=a+.04,b-.03
    G=torch.randn(6,5,generator=g)
    args=(a,b,a0,b0,b.T@G,G@a.T,1.)
    pairs={i:[args]*8 for i in range(28)}
    data={"pairs":pairs,"ema":[None]*28,"decay":.5}
    active=score(data,pair_terms)[1]
    p=tmp_path/"probe.pt"
    write_capture(p,8,pairs,data["ema"],.5,{"reference_active":active,"candidate_active":active})
    result=benchmark(p,repeats=3,warmup=1)
    assert result["active"]==active and len(result["fast_seconds"])==3 and result["speedup"]>0
    with pytest.raises(FileExistsError):
        write_capture(p,8,pairs,data["ema"],.5,{"reference_active":active,"candidate_active":active})



def test_canonical_bucket_shuffle_independent_of_enumeration():
    import random
    from types import SimpleNamespace
    from fizgig.dataset.image_dataset import BucketBatchManager
    def group(reverse):
        items=[SimpleNamespace(item_key=str(k),latent_cache_path=f"{k}.st",
                               text_encoder_output_cache_path=f"{k}_te.st") for k in range(7)]
        entries=[((32,48),items[:3]),((48,32),items[3:])]
        if reverse:
            entries=[(r,list(reversed(x))) for r,x in reversed(entries)]
        ds=SimpleNamespace(seed=random.randint(1,100000), current_epoch=0,
                           batch_manager=BucketBatchManager(dict(entries),1))
        return SimpleNamespace(datasets=[ds])
    a,b=group(False),group(True)
    assert vesper.canonicalize_dataset(a,42)==vesper.canonicalize_dataset(b,42)
    for epoch in (1,2,3):
        for group_ in (a,b):
            ds=group_.datasets[0]
            ds.batch_manager.shuffle(random.Random(ds.seed+epoch))
        aa,bb=a.datasets[0].batch_manager,b.datasets[0].batch_manager
        assert aa.bucket_batch_indices==bb.bucket_batch_indices
        assert [[i.item_key for i in x] for x in aa.buckets.values()]==[[i.item_key for i in x] for x in bb.buckets.values()]


def test_first_mismatch_names_component_before_step():
    control={"initial_fingerprint":"init","steps":[{"input_hash":"digest",
             "input_components":{"items":"a","noise":"b"},"active_blocks":[0,1]}]}
    vesper.check_input(control,0,"init","digest",{"items":"a","noise":"b"})
    with pytest.raises(RuntimeError,match="changed components: .*noise"):
        vesper.check_input(control,0,"init","other",{"items":"a","noise":"x"})
    assert vesper.check_input(control,0,"init","digest",{"items":"a","noise":"b"},[0]) == [1]
    with pytest.raises(RuntimeError,match="initialization"):
        vesper.check_input(control,0,"different","digest",{"items":"a","noise":"b"})


def test_input_control_requires_completed_current_schema(tmp_path):
    root=tmp_path/"short"
    settings=match.vesper_settings(root,"prompt",short=True)
    assert [r["SAVE_STATE"] for r in settings]==[False,True,True]
    assert all(not r["SAMPLE_ENABLED"] and not r["SAMPLE_AT_FIRST"] for r in settings)
    match.initialize(root,"dataset",settings)
    layout=[{"seed":1051,"buckets":[{"resolution":[32,48],"items":[["image","cache","te"]]}]}]
    for case in (vesper.FULL,vesper.REFERENCE):
        match.register_vesper_dataset(root/case,case,{"paths":["a"]},{"a":None},29,1,short=True,layout=layout)
    assert vesper.require_input_control(root/vesper.FULL,vesper.FULL) is None
    with pytest.raises(RuntimeError,match="incomplete"):
        vesper.require_input_control(root/vesper.REFERENCE,vesper.REFERENCE)
    manifest=json.loads((root/match.MANIFEST).read_text())
    rows=[dict(update=i,input_hash=str(i),norm=.01,inactive_state_unchanged=True)
          for i in range(1,manifest["expected_updates"]+1)]
    audit=dict(case=vesper.FULL,status="measured",dataset_contract=manifest["dataset_contract"],
               initial_fingerprint="init",steps=rows)
    path=root/vesper.FULL/match.AUDIT
    path.write_text(json.dumps(audit))
    with pytest.raises(RuntimeError,match="component-hash"):
        vesper.require_input_control(root/vesper.REFERENCE,vesper.REFERENCE)
    for r in rows: r["input_components"]={"items":"a","noise":"b"}
    path.write_text(json.dumps(audit))
    assert vesper.require_input_control(root/vesper.REFERENCE,vesper.REFERENCE)["case"]==vesper.FULL
    with pytest.raises(RuntimeError,match="changed"):
        match.register_vesper_dataset(root/vesper.FAST,vesper.FAST,{"paths":["a"]},{"a":None},29,1,short=True,layout=[])


def test_trajectory_factor_hashes_localize_mutation():
    import torch
    from types import SimpleNamespace
    from fizgig.families.lora import TRAINABLE
    from fizgig.training.vesper_trajectory import factor_hashes
    a,b=torch.nn.Linear(3,2,bias=False),torch.nn.Linear(2,4,bias=False)
    net=SimpleNamespace(wrapped={"blocks.0.attn.wq":SimpleNamespace(adapters={TRAINABLE:(a,b)},scales={TRAINABLE:1.})})
    opt=torch.optim.SGD([a.weight,b.weight],lr=.01,momentum=.9)
    a.weight.grad=torch.ones_like(a.weight); b.weight.grad=torch.ones_like(b.weight)
    before=factor_hashes(net,opt,gradients=True)["blocks.0.attn.wq"]
    b.weight.grad.add_(1)
    changed=factor_hashes(net,opt,gradients=True)["blocks.0.attn.wq"]
    assert before["gradients"]!=changed["gradients"]
    assert before["weights"]==changed["weights"] and before["state"]==changed["state"]
    opt.step()
    after=factor_hashes(net,opt,gradients=False)["blocks.0.attn.wq"]
    assert after["weights"]!=before["weights"] and after["state"]!=before["state"]
    assert "gradients" not in after


def test_block27_real_tiny_int8_gqa_diagnostic(monkeypatch):
    # Adapted from Sol's independently validated small actual Krea 2 block.
    import torch
    from types import SimpleNamespace
    from torch import nn
    from fizgig.krea2.model import SingleStreamBlock,PositionalEncoding
    from fizgig.krea2.attention import AttentionParams
    from fizgig.modules.int8_train import int8_train_forward
    from fizgig.families.lora import LoRALinear,TRAINABLE
    from fizgig.training.vesper_block27 import diagnose
    monkeypatch.setenv("FIZGIG_SDPA_BACKEND","default")
    torch.manual_seed(13)
    b=SingleStreamBlock(features=64,heads=4,multiplier=2,kvheads=1)
    b.to(dtype=torch.bfloat16).requires_grad_(False).train()
    for prefix,names in {"attn":("wq","wk","wv","gate","wo"),"mlp":("up","gate","down")}.items():
        parent=getattr(b,prefix)
        for name in names:
            base=getattr(parent,name)
            w=base.weight.detach().float()
            s=w.abs().amax(dim=1,keepdim=True)/127.
            base.weight=nn.Parameter((w/s).round().to(torch.int8),requires_grad=False)
            base.register_buffer("_int8_wscale",s.T.contiguous())
            base._is_int8=True
            base.forward=int8_train_forward.__get__(base,type(base))
            proj=LoRALinear(base)
            proj.add(TRAINABLE,rank=4,alpha=4,trainable=True)
            setattr(parent,name,proj)
    x=torch.randn(1,24,64,dtype=torch.bfloat16)
    dy=torch.randn_like(x)
    v=torch.randn(1,1,384,dtype=torch.bfloat16)
    pos=torch.arange(24).reshape(1,24)
    freqs=PositionalEncoding(16,[4,6,6])(torch.stack((pos*0,pos//6,pos%6),dim=-1))
    attn=AttentionParams.create_attention_params("torch",False)
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.MATH),torch.autocast("cpu",dtype=torch.bfloat16):
        orig=b(x,v,freqs,attn).detach()
    state=dict(device=torch.device("cpu"),block_inputs=[x]*28,final_hidden=orig,tvec=v,freqs=freqs,attn_params=attn)
    dit=SimpleNamespace(blocks=[b]*28,blocks_to_swap=0)
    with sdpa_kernel(SDPBackend.MATH):
        result=diagnose(dit,state,dy,torch.bfloat16)
    assert result["optimizer_updates"]==0 and len(result["repeats"])==3
    assert not result["configured_repeats_diverge"]
    for row in result["repeats"]:
        assert len([k for k in row["within_backend"] if k.startswith("factor.")])==16
        assert len(row["int8_fallback"])==8
        assert all(x["finite"] and x["exact"] for x in row["within_backend"].values())
    assert all(p.grad is None for p in b.parameters())


def test_fast_own_probe_gate_and_applied_mask():
    import copy
    rows=shadow_rows(25)
    import math
    for row in rows:
        row["blocks"]={str(i): .01 if i in row["active_blocks"] else 0. for i in range(28)}
        row["norm"]=math.hypot(*row["blocks"].values())
        probe=row.get("selective_probe")
        if probe:
            probe["same_state_fast_gate"]=True
            for i,b in probe["speed_shadow"]["blocks"].items():
                b["candidate"]={"score":.1 if i<27 else -.1,"reason":None,"observability":.5}
                b["reference"]=dict(b["candidate"])
            probe["cosines"]={i:b["candidate"]["score"] for i,b in probe["speed_shadow"]["blocks"].items()}
            probe["same_state_prior_ema"]=[None]*28 if row["update"]==8 else [.1]*27+[-.1]
            probe["same_state_decay"]=.5
            probe["speed_shadow"]["valid_candidate_blocks"]=28
            probe["speed_shadow"]["max_term_relative_error"]=0.
            probe["speed_shadow"]["reference_ema"]=probe["speed_shadow"]["candidate_ema"]=[.1]*27+[-.1]
    # Cross-run disagreements are explicitly allowed.
    rows[8]["independent_reference_mask_difference"]=[27]
    assert vesper.fast_gate_result(rows)["passed"]
    assert vesper.expected_fast_active(rows,8)==list(range(27))
    assert vesper.expected_fast_active(rows,15)==list(range(28))
    # Serialization turns dict keys into strings.
    assert vesper.fast_gate_result(json.loads(json.dumps(rows)))["passed"]
    for failure in ("missing","mask","score","applied","pairs","forged_ema","wrong_prior","nan_score","wrong_row","inactive","bad_timing","missing_block","duplicate_key","bad_count","extra_probe","inactive_movement","bad_movement","wrong_norm","bad_reactivation"):
        bad=copy.deepcopy(rows)
        p=bad[7]["selective_probe"]
        if failure=="missing": del p["same_state_fast_gate"]
        if failure=="mask": p["speed_shadow"]["mask_match"]=False
        if failure=="score": p["cosines"][0]=.2
        if failure=="applied": bad[8]["active_blocks"]=list(range(28))
        if failure=="pairs": p["speed_shadow"]["pair_mismatches"]=1
        if failure=="forged_ema":
            p["speed_shadow"]["reference_ema"]=p["speed_shadow"]["candidate_ema"]=[.9]*27+[-.9]
        if failure=="wrong_prior": bad[15]["selective_probe"]["same_state_prior_ema"]=[.2]*28
        if failure=="nan_score": p["speed_shadow"]["blocks"][0]["candidate"]["score"]=float("nan")
        if failure=="wrong_row": bad[6]["selective_probe"]=bad[7].pop("selective_probe")
        if failure=="inactive": bad[8]["inactive_state_unchanged"]=False
        if failure=="bad_timing": p["speed_shadow"]["candidate_pair_seconds"]=float("inf")
        if failure=="missing_block": del p["speed_shadow"]["blocks"][0]
        if failure=="duplicate_key": p["speed_shadow"]["blocks"]["0"]=p["speed_shadow"]["blocks"][0]
        if failure=="bad_count": p["speed_shadow"]["valid_candidate_blocks"]=27
        if failure=="extra_probe": bad[6]["selective_probe"]={}
        if failure=="inactive_movement": bad[8]["blocks"]["27"]=.01
        if failure=="bad_movement": bad[8]["blocks"]["1"]=float("inf")
        if failure=="wrong_norm": bad[8]["norm"]=2.
        if failure=="bad_reactivation": bad[15]["reactivated_blocks"]=[]
        assert not vesper.fast_gate_result(bad)["passed"]


def test_finite_optimizer_state_gate():
    import torch
    from types import SimpleNamespace
    p=torch.nn.Parameter(torch.ones(2))
    opt=SimpleNamespace(state={p:{"m":torch.ones(2),"step":1.}})
    vesper.require_finite_optimizer(opt,"before")
    opt.state[p]["m"][1]=float("nan")
    with pytest.raises(RuntimeError,match="nonfinite"):
        vesper.require_finite_optimizer(opt,"before")
    opt.state[p]["m"].fill_(1.)
    opt.state[p]["step"]=float("inf")
    with pytest.raises(RuntimeError,match="Nonfinite"):
        vesper.require_finite_optimizer(opt,"after")


def test_fast_driver_probe_uses_actual_shared_ema_and_candidate(monkeypatch):
    import torch
    from fizgig.krea2.driver import Krea2Driver
    from fizgig.training import selective_effective_shadow as shadow
    d=Krea2Driver()
    d.set_options({"training_method":"selective_global_replay"})
    d._selective_optimizer_steps=15
    d._selective_warmup_updates=8
    d._selective_reactivate_every=8
    d._selective_score_decay=.5
    d._selective_block_count=28
    d._selective_effective_score=True
    d._selective_scores=[.2]*28
    d._effective_shadow_ema=[-.9]*28
    d._selective_active=set(range(28))
    d._selective_params_by_block={}
    d._selective_pair_specs={}
    d._selective_anchor={}
    d._vesper_fast=True
    d._vesper_shadow=True
    d._vesper_same_state_gate=True
    d._vesper_shadow_limit=None
    # Small real factor shapes with controlled effective gradients.
    gen=torch.Generator().manual_seed(89)
    for i in range(28):
        ps=[]
        anchors=[]
        for j in range(8):
            a=torch.nn.Parameter(torch.randn(2,4,generator=gen,dtype=torch.float32))
            b=torch.nn.Parameter(torch.randn(5,2,generator=gen,dtype=torch.float32))
            a0=a.detach()+.1
            b0=b.detach()-.1
            g=b.detach()@a.detach()-b0@a0
            if i<27: g=-g
            a.grad=b.detach().T@g
            b.grad=g@a.detach().T
            ps.extend([a,b]); anchors.extend([a0.flatten(),b0.flatten()])
        d._selective_params_by_block[i]=ps
        d._selective_pair_specs[i]=[(j,1.) for j in range(0,16,2)]
        d._selective_anchor[i]=torch.cat(anchors)
    snap=d.selective_snapshot_before_step()
    result=vesper.validate_fast_probe(snap,16,prior=d._selective_scores)
    assert result["reference_active"]==result["candidate_active"]==list(range(27))
    assert result["reference_ema"]==pytest.approx(result["candidate_ema"],abs=1e-9)
    d.finish_selective_optimizer_step(snap)
    assert d.selective_active_blocks()==list(range(27))
    # A candidate arithmetic error on identical inputs must be caught.
    original=shadow.candidate
    def bad(*args,**kwargs):
        r=original(*args,**kwargs)
        return dict(r,dot=-r["dot"]) if r is not None else r
    monkeypatch.setattr(shadow,"candidate",bad)
    d._selective_optimizer_steps=23
    d._selective_active=set(range(28))
    d._set_selective_active_parameters()
    for i,ps in d._selective_params_by_block.items():
        # Fresh nonzero displacement; gradients remain compatible with factors.
        d._selective_anchor[i]=d._selective_flat(ps)+.01
    snap=d.selective_snapshot_before_step()
    with pytest.raises(RuntimeError,match="same-state Astra mismatch"):
        vesper.validate_fast_probe(snap,24,prior=d._selective_scores)


def _adversarial_probe(step, prior, ref, candidate):
    """Construct a real ProbeAudit block/mask report with controlled boundary scores."""
    from fizgig.training.selective_effective_shadow import ProbeAudit
    audit=ProbeAudit(step)
    audit.pairs=224
    for i,(a,b) in enumerate(zip(ref,candidate)):
        audit.blocks[i]={"reference":{"score":a,"reason":None if a is not None else "unresolved_signal","observability":.5},
                         "candidate":{"score":b,"reason":None if b is not None else "unresolved_signal","observability":.5},
                         "matched":True,"missing":False}
    report,_=audit.finish(prior,prior,.5,0.)
    return {"same_state_fast_gate":True,"same_state_prior_ema":list(prior),"same_state_decay":.5,
            "cosines":{i:x for i,x in enumerate(candidate) if x is not None},"speed_shadow":report}


def test_adversarial_near_zero_ema_decisions():
    import random
    rng=random.Random(991)
    passed=blocked=0
    for _ in range(512):
        # Make one block near cancellation; other blocks stay active.
        prior=[.5]*28
        ref=[.5]*28
        candidate=ref[:]
        prior[0]=rng.uniform(1e-11,3e-10)
        ref[0]=-prior[0]+rng.uniform(-.5,.5)*prior[0]
        candidate[0]=-prior[0]+rng.uniform(-.5,.5)*prior[0]
        snap=_adversarial_probe(16,prior,ref,candidate)
        # Independent sign oracle, no reuse of advance or reported mask.
        agrees=(prior[0]+ref[0]>0)==(prior[0]+candidate[0]>0)
        if agrees:
            vesper.validate_fast_probe(snap,16,prior=prior)
            passed+=1
        else:
            with pytest.raises(RuntimeError,match="same-state Astra mismatch"):
                vesper.validate_fast_probe(snap,16,prior=prior)
            blocked+=1
    assert passed>100 and blocked>100
    # Unknown is active, zero is not; all nonpositive uses the highest score,
    # with the highest block index as the exact-tie fallback.
    prior=[None]*28
    for values,expected in [([-.1]*28,[27]),([0.]*28,[27]),
                            ([None]+[-.1]*27,[0]),([-.1]*27+[0.],[27])]:
        snap=_adversarial_probe(8,prior,values,values)
        assert vesper.validate_fast_probe(snap,8,prior=prior)["candidate_active"]==expected


def test_fast_resume_serialized_history_rejects_corruption_before_restore():
    import copy, io, math, torch
    from types import SimpleNamespace
    from fizgig.krea2.driver import Krea2Driver
    from fizgig.training.vesper_checkpoint import pack,restore
    def make():
        d=Krea2Driver()
        d.set_options({"training_method":"selective_global_replay"})
        d._selective_optimizer_steps=0
        d._selective_warmup_updates=8
        d._selective_reactivate_every=8
        d._selective_score_decay=.5
        d._selective_block_count=28
        d._selective_effective_score=True
        d._selective_scores=[None]*28
        d._selective_active=set(range(28))
        d._selective_params_by_block={i:[torch.nn.Parameter(torch.ones(2))] for i in range(28)}
        d._selective_pair_specs={i:[] for i in range(28)}
        d._selective_anchor={i:torch.ones(2) for i in range(28)}
        d._vesper_fast=d._vesper_shadow=d._vesper_same_state_gate=True
        return d
    driver=make()
    opt=SimpleNamespace(_adapter_scales=[1.],_step_count=0)
    n,l=torch.Generator().manual_seed(1),torch.Generator().manual_seed(2)
    ds=[SimpleNamespace(seed=1051)]
    rows=[]
    previous=list(range(28))
    for step in range(1,14):
        active=driver.selective_active_blocks()
        block={str(i):.01 if i in active else 0. for i in range(28)}
        row=dict(update=step,active_blocks=active,reactivated_blocks=sorted(set(active)-set(previous)),
                 inactive_state_unchanged=True,input_hash=str(step),blocks=block,norm=math.hypot(*block.values()))
        snap=None
        if step==8:
            scores=[.1]*27+[-.1]
            snap=_adversarial_probe(step,driver._selective_scores,scores,scores)
            row["selective_probe"]=snap
        driver.finish_selective_optimizer_step(snap)
        rows.append(row)
        previous=active
    opt._step_count=13
    contract={"steps_per_epoch":13,"epochs":3}
    state=pack(driver,opt,n,l,ds,case=vesper.FAST,profile="short",epoch=1,step=13,
               contract=contract,rows=rows,validation=[],initial="initial",previous=previous)
    buf=io.BytesIO(); torch.save(state,buf);buf.seek(0)
    state=torch.load(buf,map_location="cpu",weights_only=True)
    fresh=make()
    restore(state,fresh,opt,n,l,ds,epoch=1,step=13,contract=contract)
    assert fresh.selective_state_dict()==driver.selective_state_dict()
    assert all(torch.equal(fresh._selective_anchor[i],driver._selective_anchor[i]) for i in range(28))
    for step in range(14,26):
        assert fresh.selective_active_blocks()==driver.selective_active_blocks()
        snap=None
        if step%8==0:
            scores=[-.1]+[.3]*27
            snap=_adversarial_probe(step,driver._selective_scores,scores,scores)
            vesper.validate_fast_probe(snap,step,prior=fresh._selective_scores)
        fresh.finish_selective_optimizer_step(snap)
        driver.finish_selective_optimizer_step(snap)
        assert fresh.selective_state_dict()==driver.selective_state_dict()
    for kind in ("mask","ema","prior","inactive","anchor_nan"):
        bad=copy.deepcopy(state)
        if kind=="mask": bad["selector"]["meta"]["active_blocks"]=list(range(28))
        if kind=="ema": bad["selector"]["meta"]["scores"]=[.9]*28
        if kind=="prior": bad["rows"][7]["selective_probe"]["same_state_prior_ema"]=[.1]*28
        if kind=="inactive": bad["rows"][8]["inactive_state_unchanged"]=False
        if kind=="anchor_nan": bad["selector"]["anchors"][27][0]=float("nan")
        fresh=make()
        old=fresh.selective_state_dict()
        with pytest.raises((RuntimeError,ValueError)):
            restore(bad,fresh,opt,n,l,ds,epoch=1,step=13,contract=contract)
        assert fresh.selective_state_dict()==old


def test_adversarial_rank_sweep_dense_oracle():
    """Independent dense projection oracle; deliberately adversarial, not a speed benchmark."""
    import math
    import torch
    from fizgig.training.selective_effective_score import pair_terms as reference
    from fizgig.training.selective_effective_fast import pair_terms as candidate
    rng=torch.Generator().manual_seed(71239)
    def rand(*shape): return torch.randn(*shape,generator=rng,dtype=torch.float64)
    def basis(x):
        # Direct full-input SVD, independent of the scorers' QR/SVD basis.
        u,s,_=torch.linalg.svd(x,full_matrices=False)
        return u[:,s>s.max()*1e-12]
    def project(x,u,v):
        return u@(u.T@x)+(x@v)@v.T-u@((u.T@x)@v)@v.T
    metrics={}
    tested=0
    for r in (1,2,4,8,16,32,64):
        m,n=r+9,r+13
        for mode in ("normal","rank_deficient","gauge","tiny","zero_grad","orthogonal"):
            for rep in range(24):
                a,b=rand(r,n),rand(m,r)
                if mode=="rank_deficient":
                    a[r//2:]=0
                    b[:,r//2:]=0
                a0,b0=a+rand(r,n)*.03,b+rand(m,r)*.03
                if mode=="gauge":
                    gauge=torch.exp(rand(r).clamp(-2,2))
                    a0,b0=a/gauge[:,None],b*gauge[None,:]
                if mode=="tiny":
                    a0,b0=a+rand(r,n)*1e-8,b+rand(m,r)*1e-8
                g=rand(m,n)
                scale=(.125,.5,1.,2.)[rep%4]
                if mode=="zero_grad": g.zero_()
                u,v=basis(b),basis(a.T)
                delta=scale*((b-b0)@a0+b@(a-a0))
                if mode=="orthogonal":
                    pd=project(delta,u,v)
                    g=g-(g*pd).sum()/pd.square().sum()*pd
                ga,gb=scale*(b.T@g),scale*(g@a.T)
                args=(a,b,a0,b0,ga,gb,scale)
                x,y=reference(*args),candidate(*args,metrics=metrics)
                assert x is not None and y is not None and x["compatible"]==y["compatible"]
                z,pd=project(g,u,v),project(delta,u,v)
                dense=dict(dot=float((z*delta).sum()),d2=float(delta.square().sum()),
                           z2=float(z.square().sum()),p2=float(pd.square().sum()))
                if mode=="gauge":
                    dense.update(dot=0.,d2=0.,p2=0.) # documented unresolved-displacement floor
                for key in ("dot","d2","z2","p2","consistency_error"):
                    assert math.isclose(x[key],y[key],rel_tol=1e-7,abs_tol=1e-12), (r,mode,key,x[key],y[key])
                for key,value in dense.items():
                    assert math.isclose(x[key],value,rel_tol=1e-7,abs_tol=1e-9), (r,mode,key,x[key],value)
                tested+=1
    assert tested==1008 and 0<metrics.get("fallbacks",0)<tested


def test_vesper_history_recipe_keeps_arm_and_actual_target(tmp_path):
    from fizgig.training.state_safety import R13_IMPLEMENTATIONS
    group = tmp_path / "run"
    rows = match.vesper_settings(group, "prompt", short=True)
    match.initialize(group, "dataset", rows)
    path = group / vesper.FAST / "arm-000001-state"
    path.mkdir(parents=True)
    manifest_path = group / match.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset_contract"] = {"short": True, "epochs": 2, "steps_per_epoch": 29}
    manifest_path.write_text(json.dumps(manifest))
    meta = {"vesper_checkpoint": True, "vesper_case": vesper.FAST, "vesper_profile": "short",
            "optimizer_implementation": R13_IMPLEMENTATIONS["compact"], "epoch": 1, "global_step": 29}
    (path / "training_state.json").write_text(json.dumps(meta))
    for name in ("vesper-resume.pt", "optimizer.pt", "ema.pt", "rng.pt", "lora.safetensors"):
        (path / name).write_bytes(b"fixture")
    saved = rows[-1]
    resumed, target = match.vesper_continue_recipe(saved, path, {**saved, "__continue": "id"})
    assert resumed == saved and target == 2
    from fizgig.web.server import _resume_values
    # Live Resume receives ordinary Training form values even if the user did not edit them.
    request = {"DATASET_MEGAPIXELS": "1.0", "CLIP_MEGAPIXELS": "1.0",
               "samples": {"LEARNING_RATE": "0.00025", "BLOCKS_SWAP": "16",
                           "SAMPLE_PROMPT": "other", "SAVE_EVERY_N_EPOCHS": "5"}}
    assert _resume_values(saved, request, path) == saved
    assert _resume_values({"LEARNING_RATE": ".005"}, request, path)["LEARNING_RATE"] == "0.00025"
    assert _resume_values({"LEARNING_RATE": ".005"}, request, path)["DATASET_MEGAPIXELS"] == "1.0"
    with pytest.raises(ValueError, match="edit"):
        match.vesper_continue_recipe(saved, path, {**saved, "LEARNING_RATE": ".01"})
    with pytest.raises(ValueError, match="epoch target"):
        match.vesper_continue_recipe(saved, path, more="3")
    meta.update(epoch=2, global_step=58)
    (path / "training_state.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="intermediate"):
        match.vesper_continue_recipe(saved, path)
