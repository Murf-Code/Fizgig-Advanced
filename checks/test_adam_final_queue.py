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


def test_real_launch_and_planner(tmp_path):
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
        with pytest.raises(ValueError,match="recipe changed"):
            g.adjust_plan(desc,{**vals,"LEARNING_RATE":"0.1"},plan)


def test_report_evidence(tmp_path):
    configs=g.adam_settings("adam",str(tmp_path))
    root=tmp_path/"adam"
    r.create(root,"dataset",configs)
    for index,v in enumerate(configs[:3]):
        case=v["__geometry_compare"]
        out=Path(v["LORA_OUTPUT_DIR"])
        (out/"sample").mkdir(parents=True)
        (out/"sample"/"one.png").write_bytes(b"test")
        log=out/"run.log"
        lines=["[adam-final-input] "+json.dumps({"steps_per_epoch":2,"holdout_keys":["a"]}),
               "[adam-final-identity] "+json.dumps({"case":case,"recipe":{"id":v["OPTIMIZER_TYPE"]},"initial_fingerprint":"same"})]
        for e in range(1,4):
            lines.append("[adam-final-epoch] "+json.dumps(dict(epoch=e,updates=e*2,training_seconds=2.,cuda_peaks_bytes=[3,4])))
        lines += [f"[geometry-opt] update={i} ms=5 allocated_bytes=10 reserved_bytes=12 alloc_retries=0" for i in range(1,7)]
        lines += [f"[validation] step {i*2} (epoch): loss 0.5" for i in range(4)]
        if index==2:
            lines=lines[:2]
        log.write_text("\n".join(lines),encoding="utf8")
        r.update(out,case,"finished",log_path=log,wall_seconds=10)
    runs=json.loads((root/r.REPORT).read_text())["runs"]
    assert runs[0]["status"]==runs[1]["status"]=="finished"
    assert runs[0]["adam_pair"]==runs[1]["adam_pair"]=="matched holdout, buckets and initialization"
    assert runs[0]["optimizer_ms_mean_after_warmup"]==5
    assert runs[2]["status"]=="failed"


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
