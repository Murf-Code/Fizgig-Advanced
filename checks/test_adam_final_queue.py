"""CPU-only Adam research queue launch and evidence contract."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from PIL import Image
from fizgig.families import form, launch, vram_plan
from fizgig.families.registry import get
from fizgig.web import geometry_benchmark as g, geometry_report as r


def test_eight_matched_arms(tmp_path):
    rows=g.adam_settings("adam",str(tmp_path))
    assert len(rows)==8 and len({v["LORA_OUTPUT_DIR"] for v in rows})==8
    assert sum(int(v["MAX_TRAIN_EPOCHS"]) for v in rows)==24
    for a,b in zip(rows[::2],rows[1::2]):
        exclude={"__geometry_compare","OPTIMIZER_TYPE","LORA_NAME","LORA_OUTPUT_DIR"}
        assert {k:v for k,v in a.items() if k not in exclude}=={k:v for k,v in b.items() if k not in exclude}
        assert a["OPTIMIZER_TYPE"].endswith("32") and b["OPTIMIZER_TYPE"].endswith("_me")
        assert a["NETWORK_DIM"]==a["NETWORK_ALPHA"] in ("32","64")
        assert a["BLOCKS_SWAP"]=="26" and a["DATASET_MEGAPIXELS"]=="1.00"
        assert a["__geometry_park_vae"] is True and a["VALIDATION_HOLDOUT"]
        assert a["FAMILY_EMA"]=="0.98 (recommended)" and a["SAMPLE_ENABLED"]


def test_real_launch_and_planner(tmp_path,monkeypatch):
    from fizgig.families import train
    from fizgig.web.adam_contract import freeze,plan_inputs,plan_recipe
    class ReachedStartupBoundary(Exception):
        pass
    def stop_before_model(name):
        raise ReachedStartupBoundary(name)
    monkeypatch.setattr(train,"validate_output_name",stop_before_model)
    frozen=None
    desc=get("krea2")
    models={}
    for f in desc.model_files:
        p=tmp_path/(f.pref_key+".safetensors")
        save_file({"blocks.0.linear.weight":torch.zeros(64,32)},str(p))
        models[f.pref_key]=str(p)
    data=tmp_path/"images"
    data.mkdir()
    for i in range(12):
        Image.new("RGB",(96,96),(i,0,0)).save(data/f"{i}.png")
        (data/f"{i}.txt").write_text("example image",encoding="utf8")
    cache=tmp_path/"cache"
    cache.mkdir()
    for v in g.adam_settings("adam",str(tmp_path)):
        vals={**v,"DATASET_CONFIG":str(tmp_path/(v["LORA_NAME"]+".toml"))}
        inputs=form.inputs(desc,vals,models=models,python=sys.executable,
            repo_dir=str(Path(__file__).resolve().parents[1]),image_folder=str(data),
            cache_root=str(cache),samples_dir=str(Path(v["LORA_OUTPUT_DIR"])/"sample"))
        plan=launch.plan(desc,inputs)
        assert not plan.problems, plan.problems
        g.adjust_plan(desc,vals,plan)
        assert not plan.problems,plan.problems
        cmd=next(s.cmd for s in plan.stages if s.name=="Training")
        for flag,value in (("--optimizer_type",v["OPTIMIZER_TYPE"]),("--network_dim",v["NETWORK_DIM"]),
                           ("--blocks_to_swap","26"),("--compile_blocks","off"),
                           ("--gradient_checkpointing","on"),("--optimizer_args","weight_decay=0.01")):
            assert cmd[cmd.index(flag)+1]==value
        assert "--no-auto_reclaim_vram" in cmd and "--batch_size_auto" not in cmd
        assert "geometry_park_vae=1" in cmd and "geometry_optimizer_timing=1" in cmd
        assert "geometry_adam_final="+v["__geometry_compare"] in cmd
        assert plan.adam_memory_estimate==vram_plan.adam_header_payload(
            cmd[cmd.index("--dit")+1],int(v["NETWORK_DIM"]),v["OPTIMIZER_TYPE"])
        assert plan.adam_memory_estimate is not None
        model_paths, held = plan_inputs(plan)
        assert model_paths["dit"] and held
        assert "--validation_holdout" in cmd
        current=freeze(data,model_paths,held,recipe=plan_recipe(plan))
        if frozen is None:
            frozen=current
            r.create(tmp_path/"adam",data,g.adam_settings("adam",str(tmp_path)),adam_contract=frozen)
        assert current==frozen
        for folder in plan.dirs:
            Path(folder).mkdir(parents=True,exist_ok=True)
        for filename,body in plan.files:
            path=Path(filename)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(body,encoding="utf8")
        def start(command):
            # train_family gives back holdout on every exit, including our sentinel.
            for filename,body in plan.files:
                Path(filename).write_text(body,encoding="utf8")
            monkeypatch.setattr(sys,"argv",command[1:])
            train.main()
        # Exercise the real CLI parser, argument forwarding and trainer startup;
        # terminate at the first post-guard boundary without loading any model.
        with pytest.raises(ReachedStartupBoundary,match=v["LORA_NAME"]):
            start(cmd)
        for flag,value in (("--validation_seed","173"),("--validation_timesteps","5"),
                           ("--validation_groups","2"),("--sample_seed","173"),
                           ("--sample_steps","21"),("--sample_width","640"),
                           ("--sample_every_n_epochs","2"),("--seed","173")):
            with pytest.raises(RuntimeError,match="frozen effective validation or preview recipe changed"):
                start([*cmd,flag,value])
        with pytest.raises(ValueError,match="exact fixed queue recipe"):
            start([x for x in cmd if x!="--validation_holdout"])
        source=data/"0.txt"
        source.write_text("modified",encoding="utf8")
        with pytest.raises(RuntimeError,match="frozen dataset, caption, model or holdout changed"):
            start(cmd)
        source.write_text("example image",encoding="utf8")
        with pytest.raises(ValueError,match="recipe changed"):
            g.adjust_plan(desc,{**vals,"LEARNING_RATE":"0.1"},plan)


def test_report_evidence(tmp_path):
    from fizgig.web.adam_contract import digest,validation_digest
    from fizgig.training.val_loss import FixedValidation
    configs=g.adam_settings("adam",str(tmp_path))
    root=tmp_path/"adam"
    contract={"version":1,"test":True}
    r.create(root,"dataset",configs,adam_contract=contract)
    for index,v in enumerate(configs):
        case=v["__geometry_compare"]
        out=Path(v["LORA_OUTPUT_DIR"])
        (out/"sample").mkdir(parents=True)
        prompts=v["SAMPLE_PROMPT"].splitlines()
        for e in range(4):
            for i in range(len(prompts)):
                Image.new("RGB",(512,512)).save(out/"sample"/f"{v['LORA_NAME']}_e{e:06d}_{i:02d}_20261202120000_{1234+i}.png")
        log=out/"run.log"
        inp=dict(steps_per_epoch=2,holdout_keys=["a"],holdout_paths=["a.png"],buckets=[[1024,1024]],
                 training_item_manifest="a"*64,frozen_contract=digest(contract),prompts=prompts,sample_seed=1234)
        identity=dict(case=case,recipe={"id":v["OPTIMIZER_TYPE"],"bnb":"0.50.2"},
                      initial_fingerprint="d"*64,optimizer_class="BoundedOptimizer" if index%2 else "Lion" if "lion" in case else "AdEMAMix")
        epochs=[dict(epoch=e,updates=e*2,training_seconds=2.,cuda_peaks_bytes=[3,4],realized_input_digest="b"*64) for e in range(1,4)]
        validation=[f"[validation] step {i*2} ({'baseline' if i==0 else 'epoch '+str(i)}): loss 0.5" for i in range(4)]
        if index==2: epochs[0]["training_seconds"]=-1
        if index==3: validation=[validation[0]]*4
        if index==4: inp.pop("holdout_paths")
        if index==5: next((out/"sample").glob("*.png")).write_bytes(b"invalid png")
        if index==7: epochs[1]["realized_input_digest"]="c"*64
        validator=FixedValidation(["a"],images=1)
        validator.offer({"item_keys":["a"],"latents":torch.ones(1,1),"caption":"fixed"})
        val_digest=validation_digest(validator)
        checks=[dict(epoch=e,digest=val_digest) for e in range(4)]
        lines=["[adam-final-input] "+json.dumps(inp),"[adam-final-identity] "+json.dumps(identity)]
        lines += ["[adam-final-epoch] "+json.dumps(e) for e in epochs]
        lines += ["[adam-final-validation] "+json.dumps(e) for e in checks]
        lines += [f"[geometry-opt] update={i} ms=5 allocated_bytes=10 reserved_bytes=12 alloc_retries=0" for i in range(1,7)]
        log.write_text("\n".join(lines+validation),encoding="utf8")
        r.update(out,case,"finished",log_path=log,wall_seconds=10)
    runs=json.loads((root/r.REPORT).read_text())["runs"]
    assert runs[0]["status"]==runs[1]["status"]=="finished"
    assert runs[0]["adam_pair"]==runs[1]["adam_pair"]=="matched frozen inputs, realized order and initialization"
    assert runs[0]["optimizer_ms_mean_after_warmup"]==5
    assert all(x["status"]=="failed" for x in runs[2:6])
    assert runs[6]["adam_pair"]==runs[7]["adam_pair"]=="MISMATCH: do not compare"
    assert runs[6]["status"]==runs[7]["status"]=="failed"


def test_frozen_content_and_realized_order(tmp_path):
    from fizgig.web.adam_contract import freeze, update_batch_digest
    import hashlib
    data=tmp_path/"data"
    data.mkdir()
    (data/"a.png").write_bytes(b"image")
    caption=data/"a.txt"
    caption.write_text("first")
    model=tmp_path/"base.safetensors"
    model.write_bytes(b"base")
    args=(data,{"dit":str(model)},[data/"a.png"])
    original=freeze(*args)
    caption.write_text("other")
    assert freeze(*args)!=original
    caption.write_text("first")
    assert freeze(*args)==original
    model.write_bytes(b"else")
    assert freeze(*args)!=original
    def seq(values):
        h=hashlib.sha256()
        for v in values:
            update_batch_digest(h,{"latents":torch.tensor([v],dtype=torch.bfloat16),"item_keys":[str(v)]})
        return h.hexdigest()
    assert seq([1,2])==seq([1,2])!=seq([2,1])


def test_ui_and_log_wiring():
    root=Path(__file__).resolve().parents[1]/"src/fizgig/web"
    html=(root/"static/index.html").read_text(encoding="utf8")
    server=(root/"server.py").read_text(encoding="utf8")
    assert html.count('id="btnGeometryAdam"')==1
    assert "adamButton.addEventListener" in html
    assert "/api/queue/geometry-adam-final" in html and "/api/queue/geometry-adam-final" in server
    assert '"[adam-final-"' in server


def test_research_clip_rejects_nonfinite_before_mutation():
    import ast
    path=Path(__file__).resolve().parents[1]/"src/fizgig/families/train.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    update,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_update"
             and any(isinstance(x,ast.Call) and ast.unparse(x.func)=="optimizer.step" for x in ast.walk(n))]
    clip,=[n for n in ast.walk(update) if isinstance(n,ast.Assign)
           and any(isinstance(t,ast.Name) and t.id=="pre" for t in n.targets)
           and any(isinstance(x,ast.Call) and ast.unparse(x.func)=="torch.nn.utils.clip_grad_norm_" for x in ast.walk(n))]
    code=compile(ast.Module(body=[clip],type_ignores=[]),str(path),"exec")
    for value in (float("nan"),float("inf")):
        p=torch.nn.Parameter(torch.ones(2,2))
        q=torch.nn.Parameter(torch.ones(2,2))
        p.grad=torch.ones_like(p)
        q.grad=torch.full_like(q,value)
        before=p.grad.clone()
        env=dict(torch=torch,params=[p,q],max_grad_norm=1.,_adam_research=True)
        with pytest.raises(RuntimeError,match="non-finite"):
            exec(code,env)
        assert torch.equal(p.grad,before)
    p=torch.nn.Parameter(torch.ones(2,2))
    p.grad=torch.full_like(p,3.)
    env=dict(torch=torch,params=[p],max_grad_norm=1.,_adam_research=True)
    exec(code,env)
    assert env["pre"].item()==6.
    assert abs(p.grad.norm().item()-1.)<1e-6

@pytest.mark.parametrize("family",["lion","ademamix"])
def test_invalid_live_moment_and_checkpoint(family):
    from fizgig.training.adam_bounded_optimizer import BoundedOptimizer
    from fizgig.training.optimizers import create_optimizer
    from fizgig.training.state_safety import validate_optimizer_layout
    import copy
    p,q=[torch.nn.Parameter(torch.ones(3,4)) for _ in range(2)]
    a=BoundedOptimizer([p,q],family)
    p.grad=q.grad=torch.ones_like(p)
    a.step()
    clean=a.state_dict()
    original=a.state[q]["state1"]
    a.state[q]["state1"]=original.clone()
    before=p.detach().clone()
    with pytest.raises(ValueError,match="moment storage"):
        a.step()
    assert torch.equal(p,before)
    with pytest.raises(ValueError,match="moment storage"):
        a.state_dict()
    a.state[q]["state1"]=original
    for fault in ("age","negative") if family=="ademamix" else ("age",):
        bad=copy.deepcopy(clean)
        if fault=="age": bad["state"][1]["step"]=2**31-1
        else: bad["state"][1]["state2"].fill_(-1)
        with pytest.raises(ValueError):
            a.load_state_dict(bad)
        assert torch.equal(a.state_dict()["state"][0]["state1"],clean["state"][0]["state1"])
        native,_=create_optimizer("research_"+family+"32",[torch.nn.Parameter(torch.ones(3,4)) for _ in range(2)],.00025)
        with pytest.raises(RuntimeError):
            validate_optimizer_layout(native,bad)


def test_native_serialized_negative_second_moment():
    from fizgig.training.optimizers import create_optimizer
    from fizgig.training.state_safety import validate_optimizer_layout
    p=torch.nn.Parameter(torch.ones(3,4))
    opt,_=create_optimizer("research_ademamix32",[p],.00025)
    p.grad=torch.ones_like(p)
    opt.step()
    sd=opt.state_dict()
    validate_optimizer_layout(opt,sd)
    entry=sd["state"][0]
    moments=entry.get(opt._FSDP_WRAPPED_QUANT_STATE_KEY,entry)
    moments["state2"]=torch.full_like(moments["state2"],-1)
    with pytest.raises(RuntimeError,match="second moment"):
        validate_optimizer_layout(opt,sd)


@pytest.mark.parametrize("fault",["ema_entry","vae_cleanup","decode"])
def test_actual_strict_preview_restores_or_aborts(tmp_path,fault):
    from unittest.mock import patch
    from fizgig.families import train
    from fizgig.training.epoch_safety import TransactionalEMA
    net=torch.nn.Sequential(torch.nn.Linear(2,2,bias=False),torch.nn.Linear(2,2,bias=False))
    raw=[p.detach().clone() for p in net.parameters()]
    ema=TransactionalEMA(net,.98)
    ema.shadow=[p.detach().clone()+1 for p in net.parameters()]
    flags={"adapter":True,"inference":False,"fenced":0}
    net.set_enabled=lambda name,on:flags.update(adapter=on)
    dit=torch.nn.Linear(2,2)
    dit.offloader=SimpleNamespace(fence_epoch_ring=lambda:flags.update(fenced=flags["fenced"]+1))
    class VAE(torch.nn.Module):
        def clear_cache(self):
            if fault=="vae_cleanup":
                raise RuntimeError("injected cache cleanup")
    vae=VAE()
    def decode(*args):
        if fault=="decode":
            raise RuntimeError("injected decode")
        return None
    driver=SimpleNamespace(block_swap_mode=lambda model,inference:flags.update(inference=inference),
        generate=lambda *a,**k:torch.zeros(1), park_for=lambda *a:None, decode=decode,
        save_preview=lambda image,path:[path])
    copy=torch.Tensor.copy_
    calls=[0]
    def injected(p,*args,**kwargs):
        if fault=="ema_entry" and any(p is q for q in ema.params):
            calls[0]+=1
            if calls[0]==2:
                raise RuntimeError("injected EMA entry")
        return copy(p,*args,**kwargs)
    with patch.object(torch.Tensor,"copy_",injected), patch.object(train,"_preview_vram",lambda *a,**k:None):
        with pytest.raises(RuntimeError,match="injected|boundary restoration failed"):
            train._render_previews(driver,dit,net,vae,[{}],str(tmp_path),0,
                output_name="test",steps=1,cfg=1.,neg=None,width=32,height=32,seed=1234,
                ema=ema,swapped=True,park_vae=True,boundary=lambda *a:None)
    ema.assert_raw()
    assert all(torch.equal(p,b) for p,b in zip(net.parameters(),raw))
    assert dit.training and flags["adapter"] and not flags["inference"] and flags["fenced"]>0


def test_strict_research_preview_failure_propagates():
    import ast,random
    from unittest.mock import patch
    from fizgig.training.epoch_safety import restore_all
    path=Path(__file__).resolve().parents[1]/"src/fizgig/families/train.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_run_memory_preview")
    def broken(*args):
        raise RuntimeError("injected preview failure")
    env=dict(strict_epoch=True,optimizer_stamp=lambda x:None,optimizer=None,
             dit=SimpleNamespace(training=True),torch=torch,device="cpu",random=random,
             _previews=broken,boundary=lambda *a,**k:None,restore_all=restore_all)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    with patch.object(torch.cuda,"get_rng_state",return_value=torch.get_rng_state()), patch.object(torch.cuda,"set_rng_state",lambda *a:None):
        with pytest.raises(RuntimeError,match="injected preview failure"):
            env["_run_memory_preview"](1)


def test_real_retained_holdout_mismatch_rejects_pair(tmp_path):
    from fizgig.training.val_loss import FixedValidation
    from fizgig.web.adam_contract import digest,validation_digest
    arms=g.adam_settings("holdout",str(tmp_path))
    root=tmp_path/"holdout"
    frozen={"version":1,"test_fixture":True}
    r.create(root,tmp_path,arms,adam_contract=frozen)
    for arm,latent in zip(arms[:2],(1.,2.)):
        out=Path(arm["LORA_OUTPUT_DIR"])
        (out/"sample").mkdir(parents=True)
        prompts=arm["SAMPLE_PROMPT"].splitlines()
        for epoch in range(4):
            for i in range(len(prompts)):
                Image.new("RGB",(512,512)).save(out/"sample"/f"{arm['LORA_NAME']}_e{epoch:06d}_{i:02d}_20261202120000_{1234+i}.png")
        v=FixedValidation(["same"],images=1)
        v.offer({"item_keys":["same"],"latents":torch.tensor([[latent]]),"caption":"fixed"})
        driver=SimpleNamespace(batch_cond=lambda *a:None,training_loss=lambda _,x,*a,**k:(x.square().mean(),None))
        before=validation_digest(v)
        loss=v.run(driver,torch.nn.Linear(1,1),"cpu",strict=True)[0]
        assert loss==latent**2 and validation_digest(v)==before
        case=arm["__geometry_compare"]
        inp=dict(steps_per_epoch=2,holdout_keys=["same"],holdout_paths=["same.png"],buckets=[[1024,1024]],
                 training_item_manifest="a"*64,frozen_contract=digest(frozen),prompts=prompts,sample_seed=1234)
        identity=dict(case=case,recipe={"id":arm["OPTIMIZER_TYPE"],"bnb":"0.50.2"},initial_fingerprint="d"*64,
                      optimizer_class="BoundedOptimizer" if "-me-" in case else "Lion")
        rows=[("input",inp),("identity",identity)]+[
            ("epoch",dict(epoch=e,updates=e*2,training_seconds=2.,cuda_peaks_bytes=[3,4],
                          realized_input_digest="b"*64)) for e in range(1,4)]
        rows += [("validation",dict(epoch=e,digest=before)) for e in range(4)]
        lines=["[adam-final-"+key+"] "+json.dumps(obj) for key,obj in rows]
        lines += [f"[geometry-opt] update={i} ms=5 allocated_bytes=10 reserved_bytes=12 alloc_retries=0" for i in range(1,7)]
        lines += [f"[validation] step {i*2} ({'baseline' if i==0 else 'epoch '+str(i)}): loss {loss}" for i in range(4)]
        log=out/"run.log"
        log.write_text("\n".join(lines),encoding="utf8")
        r.update(out,case,"finished",log_path=log,wall_seconds=10)
    runs=json.loads((root/r.REPORT).read_text())["runs"][:2]
    assert [x["validation"][0]["loss"] for x in runs]==[1.,4.]
    assert all(x["status"]=="failed" and x["adam_pair"]=="MISMATCH: do not compare" for x in runs)


def test_validation_digest_includes_settings_order_and_payload():
    from fizgig.training.val_loss import FixedValidation
    from fizgig.web.adam_contract import validation_digest
    v=FixedValidation(["a","b"],images=2)
    v.offer({"item_keys":["a"],"latents":torch.ones(1,1),"caption":"first"})
    with pytest.raises(RuntimeError,match="incomplete"):
        validation_digest(v)
    v.offer({"item_keys":["b"],"latents":torch.ones(1,1),"caption":"second"})
    ref=validation_digest(v)
    v.seed+=1
    assert validation_digest(v)!=ref
    v.seed-=1
    v.ts.reverse()
    assert validation_digest(v)!=ref
    v.ts.reverse()
    v.groups=[["b"],["a"]]
    assert validation_digest(v)!=ref
    v.groups=[["a","b"]]
    v.wanted.reverse()
    assert validation_digest(v)!=ref
    v.wanted.reverse()
    assert validation_digest(v)==ref
    v.batches["a"]["latents"].fill_(2)
    assert validation_digest(v)!=ref


def test_actual_strict_validation_logs_retained_digest_and_rejects_mutation(caplog):
    import ast,logging,math
    from fizgig.training.val_loss import FixedValidation
    from fizgig.web.adam_contract import validation_digest
    path=Path(__file__).resolve().parents[1]/"src/fizgig/families/train.py"
    tree=ast.parse(path.read_text(encoding="utf8"))
    node,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_strict_validation"]
    validator=FixedValidation(["a"],images=1)
    validator.offer({"item_keys":["a"],"latents":torch.ones(1,1)})
    driver=SimpleNamespace(batch_cond=lambda *a:None,training_loss=lambda _,x,*a,**k:(x.square().mean(),None))
    env=dict(optimizer=None,optimizer_stamp=lambda opt:None,dit=torch.nn.Linear(1,1),
             net=None,validator=validator,driver=driver,device="cpu",swapped=False,
             adam_final="adam-lion-native-r32",validation_digest=validation_digest,
             boundary=lambda *a,**k:None,math=math,json=json,logger=logging.getLogger("adam-validation-test"))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    with caplog.at_level(logging.INFO,logger="adam-validation-test"):
        for epoch in range(4):
            result,failed=env["_strict_validation"](epoch)
            assert result[0]==1. and not failed
    prefix="[adam-final-validation] "
    rows=[json.loads(x.message.split(prefix,1)[1]) for x in caplog.records if prefix in x.message]
    assert rows==[dict(epoch=e,digest=validation_digest(validator)) for e in range(4)]
    def mutate(*args):
        validator.batches["a"]["latents"].fill_(2)
    driver.batch_cond=mutate
    with pytest.raises(RuntimeError,match="retained validation inputs changed"):
        env["_strict_validation"](4)
