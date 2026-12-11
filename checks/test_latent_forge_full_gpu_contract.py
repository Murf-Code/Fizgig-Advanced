"""CPU contract tests for full GPU qualification inputs; no CUDA claim."""
from pathlib import Path

import pytest
from run_latent_forge_full_gpu import validate_config


def test_full_gpu_config_validates_and_never_chooses_auto():
    c=validate_config({"raw":"model.safetensors","output":"results"})
    assert c["precision"]=="int8" and c["swap"]==26 and c["pixels"]==512
    assert c["cycles"]==1 and c["rank"]==4
    for patch in ({"precision":"auto"},{"precision":"refined_int4"},{"swap":0},
                  {"pixels":1536},{"vram_gib":float("nan")},{"cycles":True},
                  {"block":28},{"rank":65},{"extra":"unsupported"}):
        with pytest.raises(ValueError):
            validate_config({"raw":"model.safetensors","output":"results",**patch})
    q=validate_config({"raw":"raw.safetensors","archive":"refined.safetensors",
                       "output":"results","precision":"refined_int4","resume":"state.safetensors",
                       "pixels":1024,"cycles":3})
    assert q["archive"]=="refined.safetensors" and q["resume"]=="state.safetensors"


def test_no_hardware_is_not_qualified(monkeypatch):
    import torch
    from run_latent_forge_full_gpu import qualify
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError,match="CUDA"):
        qualify({"raw":"missing.safetensors","output":"unused"})


def test_native_mp_grid_and_optional_limit():
    from fizgig.families.launch import train_side
    for mp in (0.25,0.5,0.75,1.0,1.5):
        c=validate_config({"raw":"model","output":"results","pixels":train_side(mp),"rank":16,"alpha":8,"vram_gib":None})
        assert c["pixels"]==train_side(mp) and c["alpha"]==8 and c["vram_gib"] is None


def test_qualification_suite_native_queue_plan(tmp_path):
    import json
    from fizgig.training.latent_forge.qualification_config import suite_values, qualification_plan, is_qualification
    from fizgig.families.krea2 import KREA2
    raw=tmp_path/"raw"; raw.touch()
    packed=tmp_path/"packed"; packed.touch()
    files={"dit":str(raw),"refined_int4_archive":str(packed)}
    draft={"KREA2_TRAINING_METHOD":"Latent Forge","LORA_NAME":"original"}
    vals=suite_values(draft,tmp_path,"test")
    assert len(vals)==11 and len({v["LORA_NAME"] for v in vals})==11
    assert draft["LORA_NAME"]=="original" and not is_qualification("krea2",draft)
    assert all(is_qualification("krea2",v) for v in vals)
    assert not is_qualification("anima",vals[0])
    assert vals[7]["NETWORK_DIM"]=="64" and vals[8]["LF_REUSE"]=="0" and vals[9]["LF_REUSE"]=="1"
    for i,v in enumerate(vals):
        p=qualification_plan(KREA2,v,files,"python","repo",tmp_path)
        assert not p.problems and len(p.stages)==(2 if i==10 else 1)
        c=json.loads(p.files[0][1])
        assert c["vram_gib"] is None and c["swap"]==26
        assert Path(c["output"]).parent == tmp_path / "test"
        assert p.stages[0].name=="Latent Forge GPU qualification"
        if i==10:
            resume=json.loads(p.files[1][1])
            assert resume["resume"].endswith("latent-forge-resume.safetensors")
    (tmp_path/"test"/vals[0]["LORA_NAME"]).mkdir(parents=True)
    assert qualification_plan(KREA2,vals[0],files,"python","repo",tmp_path).problems


def test_synthetic_suite_uses_native_queue_and_no_dataset(tmp_path, monkeypatch):
    from fizgig.web import queue
    from fizgig.training.latent_forge.qualification_config import suite_values
    monkeypatch.setattr(queue, "_q", {"items": [], "held": False, "reason": "",
                        "waiting": "", "timer": None, "for_pause": False, "failed": [], "batch": False})
    monkeypatch.setattr(queue, "_save", lambda: None)
    vals = suite_values({}, tmp_path, "native")
    entries = [("krea2", v, v["LORA_NAME"], str(Path(v["LORA_OUTPUT_DIR"])/v["LORA_NAME"])) for v in vals]
    items = queue.add_qualification_batch(entries)
    assert len(items) == 11 and queue.status()["held"]
    with pytest.raises(ValueError, match="existing queue"):
        queue.add_qualification_batch(entries)
    launched = []
    starter = lambda item: (launched.append(item) or True, "")
    queue.start_next(starter)
    assert not launched
    queue.release(starter)
    assert len(launched) == 1 and launched[0]["image_folder"] == ""
    assert len(queue.status()["items"]) == 10
    queue.start_next(starter)
    assert len(launched) == 2 and len(queue.status()["items"]) == 9
    # Normal jobs still require a real dataset.
    queue._q["items"] = [{"id": "ordinary", "family": "krea2", "values": {}, "image_folder": ""}]
    queue.start_next(starter)
    assert len(launched) == 2 and queue.status()["held"]



def test_rank64_qualification_group_uses_direction_budget():
    import torch
    from types import SimpleNamespace
    from fizgig.training.latent_forge.family_backend import FactorTarget
    from fizgig.training.latent_forge.session import SessionConfig
    from fizgig.web import oom
    from run_latent_forge_full_gpu import _qualification_group

    # Representative full-width MLP: joint A/B exceeds the old 1M limit.
    name = "blocks.24.mlp.down"
    targets = (FactorTarget((name,"A"), (64,24576), torch.float32, "24", 1.),
               FactorTarget(name, (6144,64), torch.float32, "24", 1.))
    backend = SimpleNamespace(targets=lambda **kw: targets)
    cfg = SessionConfig(directions=2, reuse=1, max_basis_elements=8_000_000)
    group = _qualification_group(backend, name, cfg)
    assert sum(group.sizes) == 1_966_080
    assert sum(group.sizes)*cfg.directions <= cfg.max_basis_elements
    with pytest.raises(ValueError, match="solver element budget") as error:
        _qualification_group(backend, name, SessionConfig(directions=8, reuse=1,
                             max_basis_elements=8_000_000))
    watch = oom.Watch()
    watch.feed("ValueError: " + str(error.value))
    assert oom.classify(1, watch) is None



def test_overnight_learning_plan_and_target_controls(tmp_path):
    import json
    from fizgig.training.latent_forge.qualification_config import learning_suite_values, qualification_plan
    from fizgig.families.krea2 import KREA2
    raw=tmp_path/"raw"; raw.touch()
    packed=tmp_path/"packed"; packed.touch()
    files={"dit":str(raw),"refined_int4_archive":str(packed)}
    vals=learning_suite_values({},tmp_path,"night")
    assert len(vals)==24 and len({v["LORA_NAME"] for v in vals})==24
    assert vals[0]["NETWORK_DIM"]=="64"
    configs=[]
    for v in vals:
        plan=qualification_plan(KREA2,v,files,"python","repo",tmp_path)
        assert not plan.problems, plan.problems
        c=json.loads(plan.files[0][1])
        configs.append(c)
        assert c["vram_gib"] is None and c["swap"]==26
        assert Path(c["output"]).parent == tmp_path / "night"
        assert len(plan.stages)==(2 if v["LF_RESUME_TEST"] else 1)
        if v["LF_RESUME_TEST"]:
            resumed=json.loads(plan.files[1][1])
            assert {k:x for k,x in resumed.items() if k!="resume"}=={k:x for k,x in c.items() if k!="resume"}
    assert sum(c["cycles"] for c in configs)>=150
    assert {c["experiment"] for c in configs}=={"execution","readout","oracle","random","adaptive","activation"}
    assert {c["target"] for c in configs}=={"flow","teacher"}
    with pytest.raises(ValueError,match="target"):
        validate_config({"raw":"model","output":"results","experiment":"oracle"})


def test_teacher_generation_is_independent_and_oracle_is_explicit():
    import torch
    from dataclasses import dataclass
    from fizgig.training.latent_forge.learning_qualification import known_teacher,teacher_cases,loss_mean,probe_signal,learning_solver
    @dataclass
    class Case:
        target: torch.Tensor
        objective: str="flow"
        loss_weight: float=1.
    original=torch.zeros(8)
    teacher=known_teacher(original,42,4.)
    assert torch.isclose(teacher.norm(),torch.tensor(4.))
    assert torch.equal(teacher,known_teacher(original,42,4.))
    assert not torch.equal(teacher,known_teacher(original,43,4.))
    cases=[Case(torch.ones(8))]
    predict=lambda b,c:b.clone()
    labeled=teacher_cases(predict,cases,teacher)
    assert torch.equal(cases[0].target,torch.ones(8))
    assert loss_mean(predict,teacher,labeled)==0
    assert loss_mean(predict,original,labeled)>0
    probe=probe_signal(predict,original,teacher.double()/teacher.norm(),labeled[0])
    assert probe["repeat_rms"]==0 and all(r["rms"]>0 for r in probe["probes"])
    with pytest.raises(ValueError,match="oracle"):
        learning_solver({"experiment":"random"},"x",oracle_direction=teacher)
    with pytest.raises(ValueError,match="oracle"):
        learning_solver({"experiment":"oracle"},"x")



def test_real_probe_fixed_settings_and_split(tmp_path):
    from fizgig.training.latent_forge.real_probe import probe_values,MARKER,PROMPTS
    from run_latent_forge_real_data import split_indices
    vals=probe_values({"MASKED_TRAINING":True,"OPTIMIZER_TYPE":"other"},tmp_path,"test")
    assert [v[MARKER] for v in vals]==["readout","muon"]
    assert [Path(v["LORA_OUTPUT_DIR"]) for v in vals] == [tmp_path/"test"/"readout", tmp_path/"test"/"muon"]
    for v in vals:
        assert v["SAMPLE_PROMPT"].splitlines()==list(PROMPTS)
        assert v["NETWORK_DIM"]=="32" and v["DATASET_MEGAPIXELS"]=="0.5"
        assert v["OPTIMIZER_TYPE"]=="muon_me" and not v["MASKED_TRAINING"]
        assert v["SAMPLE_AT_FIRST"] and v["SAMPLE_EVERY_N_EPOCHS"]=="1"
        assert v["VALIDATION_HOLDOUT"] and v["VALIDATION_GROUPS"]=="2"
    d,s,c=split_indices(20,42,1)
    assert len(d)==12 and len(s)==len(c)==4
    assert sorted(d+s+c)==list(range(20))
    assert (d,s,c)==split_indices(20,42,1)
    assert (d,s,c)!=split_indices(20,42,2)
    with pytest.raises(ValueError,match="12"):
        split_indices(11,42,1)



def test_real_probe_adapts_native_cache_plan_and_keeps_control(tmp_path):
    import json
    from fizgig.families.launch import Stage,LaunchPlan
    from fizgig.training.latent_forge.real_probe import adapt_plan,MARKER,HOLDOUT
    paths=[str(tmp_path/f"image{i}.png") for i in range(4)]
    models={k:str(tmp_path/k) for k in ("raw","archive","vae","te")}
    for path in models.values():
        from pathlib import Path
        Path(path).touch()
    def plan():
        return LaunchPlan(files=[("run_holdout.json",json.dumps({"paths":paths,"names":[f"image{i}.png" for i in range(4)]}))],
            stages=[Stage("Cache Preparation",["cache"]),Stage("Training",["python","train",
                "--dit",models["raw"],"--refined_int4_archive",models["archive"],
                "--vae",models["vae"],"--text_encoder",models["te"],
                "--dataset_config","dataset.toml","--output_dir",str(tmp_path),
                "--output_name","test","--speed_lora","turbo","--speed_lora_strength","0"])])
    inputs={"repo_dir":".","python":"python"}
    p=adapt_plan(inputs,plan(),{MARKER:"readout",HOLDOUT:paths})
    assert not p.problems and p.stages[0].name=="Cache Preparation"
    assert p.stages[-1].name=="Latent Forge real dataset"
    c=json.loads(p.files[-1][1])
    assert c["holdout_paths"]==paths and c["rank"]==32 and c["steps"]==32
    p=adapt_plan(inputs,plan(),{MARKER:"muon",HOLDOUT:paths})
    assert not p.problems and p.stages[-1].name=="Training"
    assert "--speed_lora" not in p.stages[-1].cmd
    assert adapt_plan(inputs,plan(),{MARKER:"muon",HOLDOUT:paths[::-1]}).problems


def test_real_probe_disables_krea2_turbo_with_preferences_model(tmp_path):
    from fizgig.families import form, launch
    from fizgig.families.krea2 import KREA2
    from fizgig.training.latent_forge.real_probe import probe_values
    speed=KREA2.preview_speed()
    turbo=tmp_path/"turbo.safetensors"; turbo.touch()
    for values in probe_values({"FAMILY_TURBO_ON":True,"FAMILY_TURBO_STRENGTH":"0.7"},tmp_path,"test"):
        inputs=form.inputs(KREA2,values,models={speed.pref_key:str(turbo)},python="python",
                          repo_dir=".",image_folder=str(tmp_path),cache_root=str(tmp_path),
                          samples_dir=str(tmp_path/"sample"))
        assert inputs["FAMILY_TURBO_STRENGTH"]=="0"
        flags=launch._preview_flags(KREA2,inputs,launch.LaunchPlan(),[])
        assert "--speed_lora" not in flags or flags[flags.index("--speed_lora_strength")+1]=="0"


def test_real_probe_normalizes_active_preview_flags(tmp_path):
    import json
    from fizgig.families.launch import Stage,LaunchPlan
    from fizgig.training.latent_forge.real_probe import adapt_plan,MARKER,HOLDOUT
    paths=[str(tmp_path/f"image{i}.png") for i in range(4)]
    cmd=["python","train","--speed_lora","turbo","--speed_lora_strength","0.7",
         "--preview_checkpoint","alternate","--preview_checkpoint_cache","auto","--preview_int8",
         "--preview_lora=look","--preview_lora_strength","0.8","--sample_steps","8",
         "--sample_cfg_scale","2","--sample_width","768"]
    plan=LaunchPlan(files=[("test_holdout.json",json.dumps({"paths":paths,"names":paths}))],
                    stages=[Stage("Training",cmd)])
    p=adapt_plan({"repo_dir":".","python":"python"},plan,{MARKER:"muon",HOLDOUT:paths})
    assert not p.problems
    assert not any(x.startswith(("--speed_lora","--preview_checkpoint","--preview_int8","--preview_lora")) for x in cmd)
    assert cmd[cmd.index("--sample_steps")+1]=="32"
    assert cmd[cmd.index("--sample_cfg_scale")+1]=="1"
    assert cmd[cmd.index("--sample_width")+1]=="768"



@pytest.mark.parametrize("free_gib,oom,expected",[(8,False,["cuda","cpu"]),(1,False,[]),(8,True,["cuda","cpu"])])
def test_real_preview_gpu_decode_and_cpu_fallback(monkeypatch,free_gib,oom,expected):
    import torch
    from run_latent_forge_real_data import decode_preview
    class VAE:
        device="cpu"
        moves=[]
        def parameters(self): return iter([torch.zeros(1)])
        def buffers(self): return iter([])
        def to(self,dev):
            self.device=str(dev)
            self.moves.append(self.device)
            return self
    vae=VAE()
    seen=[]
    class Driver:
        def decode(self,model,lat,w,h):
            seen.append(model.device)
            if oom and model.device=="cuda":
                raise torch.cuda.OutOfMemoryError("fixture")
            return "image"
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda device:(free_gib*2**30,12*2**30))
    monkeypatch.setattr(torch.cuda,"empty_cache",lambda:None)
    monkeypatch.setattr(torch.cuda,"synchronize",lambda device:None)
    assert decode_preview(Driver(),vae,torch.zeros(1),512,512,"cuda")== "image"
    assert vae.moves==expected and vae.device=="cpu"
    assert seen==(["cuda","cpu"] if oom else ["cuda"] if free_gib==8 else ["cpu"])


def test_real_preview_unrelated_decode_error_is_not_swallowed(monkeypatch):
    import torch
    from run_latent_forge_real_data import decode_preview
    from types import SimpleNamespace
    moves=[]
    vae=SimpleNamespace(parameters=lambda:iter([]),buffers=lambda:iter([]),
                        to=lambda d:moves.append(str(d)))
    def decode(*args): raise ValueError("decode defect")
    monkeypatch.setattr(torch.cuda,"mem_get_info",lambda device:(8*2**30,12*2**30))
    monkeypatch.setattr(torch.cuda,"empty_cache",lambda:None)
    with pytest.raises(ValueError,match="decode defect"):
        decode_preview(SimpleNamespace(decode=decode),vae,torch.zeros(1),512,512,"cuda")
    assert moves==["cuda","cpu"]



def test_sampling_smoke_has_two_matched_jobs_with_no_learning_epochs(tmp_path):
    import json
    from fizgig.training.latent_forge.real_probe import probe_values,adapt_plan,MARKER,PROMPTS
    from fizgig.families.launch import LaunchPlan,Stage
    vals=probe_values({},tmp_path,"smoke",smoke=True)
    assert [v[MARKER] for v in vals]==["smoke","native-smoke"]
    assert vals[0]["SAMPLE_PROMPT"]==vals[1]["SAMPLE_PROMPT"]
    assert vals[0]["SAMPLE_WIDTH"]==vals[1]["SAMPLE_WIDTH"]=="768"
    assert vals[0]["SAMPLE_STEPS"]==vals[1]["SAMPLE_STEPS"]=="32"
    assert vals[0]["SAMPLE_PROMPT"].splitlines()==list(PROMPTS[:2])
    models=[tmp_path/k for k in ("raw","archive","vae","te")]
    for x in models: x.touch()
    held=[str(tmp_path/f"{i}.png") for i in range(4)]
    cmd=["python","train","--dataset_config","data.toml","--output_dir",str(tmp_path),"--output_name","smoke"]
    for flag,path in zip(("--dit","--refined_int4_archive","--vae","--text_encoder"),models):
        cmd.extend([flag,str(path)])
    plan=LaunchPlan(files=[("data_holdout.json",json.dumps({"paths":held,"names":held}))],
                    stages=[Stage("Training",cmd)])
    plan=adapt_plan({"repo_dir":".","python":"python"},plan,vals[0])
    assert not plan.problems
    assert plan.stages[-1].name=="Latent Forge sampling qualification"
    c=json.loads(plan.files[-1][1])
    assert c["epochs"]==0 and c["smoke"] and not c["native_control"] and c["steps"]==32 and c["width"]==768 and len(c["prompts"])==2
    # Reuse the same ordinary cache plan, but select the native control.
    plan=LaunchPlan(files=[("data_holdout.json",json.dumps({"paths":held,"names":held}))],
                    stages=[Stage("Training",cmd)])
    plan=adapt_plan({"repo_dir":".","python":"python"},plan,vals[1])
    assert not plan.problems and plan.stages[-1].name=="Native sampling control"
    native=json.loads(plan.files[-1][1])
    assert native["native_control"] and native["epochs"]==0
    assert all(native[k]==c[k] for k in ("prompts","sample_seed","width","height","steps","swap","raw","archive","vae","te"))


def test_sampling_watchdog_only_arms_for_diagnostic(monkeypatch):
    import faulthandler
    from run_latent_forge_real_data import smoke_progress
    calls=[]
    monkeypatch.setattr(faulthandler,"dump_traceback_later",lambda *a,**kw:calls.append((a,kw)))
    smoke_progress({"smoke":False},"normal")
    assert not calls
    smoke_progress({"smoke":True},"diagnostic")
    assert calls==[((300,),{"repeat":False,"exit":True})]


def test_capacity_queue_is_one_grouped_no_preview_job(tmp_path, monkeypatch):
    import json
    from fizgig.training.latent_forge.real_probe import probe_values, adapt_plan, MARKER
    from fizgig.families import launch
    from fizgig.families.launch import LaunchPlan, Stage
    vals=probe_values({},tmp_path,"capacity-test",capacity=True)
    assert len(vals)==1 and vals[0][MARKER]=="capacity"
    assert not vals[0]["SAMPLE_ENABLED"] and not vals[0]["SAMPLE_AT_FIRST"]
    out=tmp_path/"capacity-test"/"capacity"
    assert Path(vals[0]["LORA_OUTPUT_DIR"])==out
    with pytest.raises(ValueError,match="Choose one research qualification"):
        probe_values({},tmp_path,"bad",capacity=True,smoke=True)
    models={k:tmp_path/k for k in ("raw","archive","vae","text_encoder")}
    for p in models.values(): p.touch()
    # Ordinary launch omits VAE/TE training flags when sampling is off.
    monkeypatch.setattr(launch,"_model",lambda inputs,desc,role:str(models[role]))
    held=[str(tmp_path/f"{i}.png") for i in range(4)]
    plan=LaunchPlan(files=[("data_holdout.json",json.dumps({"paths":held,"names":held}))],
         stages=[Stage("Cache Preparation",["cache"]),Stage("Training",["python","train",
          "--dit",str(models["raw"]),"--refined_int4_archive",str(models["archive"]),
          "--dataset_config",str(out/"data.toml"),"--output_dir",str(out),"--output_name","capacity"])])
    plan=adapt_plan({"repo_dir":".","python":"python"},plan,vals[0])
    assert not plan.problems
    assert plan.stages[0].name=="Cache Preparation"
    assert plan.stages[-1].name=="Latent Forge head capacity diagnostic"
    assert Path(plan.stages[-1].cmd[-2]).name=="run_latent_forge_capacity.py"
    assert Path(plan.files[-1][0]).parent==out
    config=json.loads(plan.files[-1][1])
    assert config["holdout_paths"]==held and config["rank"]==32
    assert config["vae"]==str(models["vae"]) and config["te"]==str(models["text_encoder"])
    assert "prompts" not in config


def test_capacity_development_banks_are_source_disjoint_and_balanced():
    from run_latent_forge_capacity import split_sources, inputs
    rows=[(str(i),(None,None)) for i in range(28)]
    splits=split_sources(rows,42)
    assert [len(splits[k]) for k in ("discovery","selection","confirmation")]==[16,6,6]
    assert sorted(k for bank in splits.values() for k,_ in bank)==sorted(k for k,_ in rows)
    assert splits==split_sources(rows,42)
    draws=list(inputs(splits["selection"],42))
    assert len(draws)==12 and len({s for _,_,_,s,_ in draws})==12
    assert {round(t,3) for _,_,_,_,t in draws}=={.125,.375,.625,.875}
    assert all(sum(key==x[0] for x in draws)==2 for key,_ in splits["selection"])


def test_accumulation_queue_is_one_grouped_job_with_endpoint_prompts(tmp_path, monkeypatch):
    import json
    from fizgig.training.latent_forge.real_probe import probe_values, adapt_plan, MARKER
    from fizgig.families import launch
    from fizgig.families.launch import LaunchPlan, Stage
    vals=probe_values({},tmp_path,"acc-test",accumulation=True)
    assert len(vals)==1 and vals[0][MARKER]=="accumulation"
    assert not vals[0]["SAMPLE_ENABLED"]
    out=tmp_path/"acc-test"/"accumulation"
    assert Path(vals[0]["LORA_OUTPUT_DIR"])==out
    models={k:tmp_path/k for k in ("raw","archive","vae","text_encoder")}
    for p in models.values(): p.touch()
    monkeypatch.setattr(launch,"_model",lambda inputs,desc,role:str(models[role]))
    held=[str(tmp_path/f"{i}.png") for i in range(4)]
    plan=LaunchPlan(files=[("data_holdout.json",json.dumps({"paths":held,"names":held}))],
         stages=[Stage("Cache Preparation",["cache"]),Stage("Training",["python","train",
          "--dit",str(models["raw"]),"--refined_int4_archive",str(models["archive"]),
          "--dataset_config",str(out/"data.toml"),"--output_dir",str(out),"--output_name","accumulation"])])
    plan=adapt_plan({"repo_dir":".","python":"python"},plan,vals[0])
    assert not plan.problems and plan.stages[0].name=="Cache Preparation"
    assert plan.stages[-1].name=="Latent Forge cumulative supervised head"
    assert Path(plan.stages[-1].cmd[-2]).name=="run_latent_forge_accumulation.py"
    assert Path(plan.files[-1][0]).parent==out
    config=json.loads(plan.files[-1][1])
    assert config["holdout_paths"]==held and config["rank"]==32
    assert len(config["prompts"])==3 and "Ferwildir" not in config["prompts"][-1]
    assert config["steps"]==32 and config["width"]==768


def test_directional_queue_grouped_single_job_no_previews(tmp_path,monkeypatch):
    import json
    from fizgig.training.latent_forge.real_probe import probe_values,adapt_plan,MARKER
    from fizgig.families import launch
    from fizgig.families.launch import LaunchPlan,Stage
    values=probe_values({},tmp_path,"dir-test",directional=True)
    assert len(values)==1
    v=values[0]
    assert v[MARKER]=="directional" and not v["SAMPLE_ENABLED"] and not v["SAMPLE_AT_FIRST"]
    assert v["NETWORK_DIM"]==v["NETWORK_ALPHA"]=="1"
    out=tmp_path/"dir-test"/"directional"
    assert Path(v["LORA_OUTPUT_DIR"])==out
    models={k:tmp_path/k for k in ("raw","archive","vae","text_encoder")}
    for p in models.values(): p.touch()
    monkeypatch.setattr(launch,"_model",lambda inputs,desc,role:str(models[role]))
    held=[str(tmp_path/f"{i}.png") for i in range(4)]
    plan=LaunchPlan(files=[("data_holdout.json",json.dumps({"paths":held,"names":held}))],
        stages=[Stage("Cache Preparation",["cache"]),Stage("Training",["python","train",
          "--dit",str(models["raw"]),"--refined_int4_archive",str(models["archive"]),
          "--dataset_config",str(out/"data.toml"),"--output_dir",str(out),"--output_name","directional"])])
    plan=adapt_plan({"repo_dir":".","python":"python"},plan,v)
    assert not plan.problems and plan.stages[0].name=="Cache Preparation"
    assert plan.stages[-1].name=="Latent Forge native directional qualification"
    assert Path(plan.stages[-1].cmd[-2]).name=="run_latent_forge_directional_gpu.py"
    assert Path(plan.files[-1][0]).parent==out
    c=json.loads(plan.files[-1][1])
    assert c["rank"]==c["alpha"]==1 and c["swap"]==26 and c["holdout_paths"]==held
    assert "prompts" not in c
    with pytest.raises(ValueError,match="one research"):
        probe_values({},tmp_path,"bad",capacity=True,directional=True)


def test_directional_response_metrics_reject_noop_and_prefix_or_reload_mismatch():
    import torch
    from run_latent_forge_directional_gpu import response_metrics
    base=torch.zeros(4)
    edited=torch.ones(4)*.1
    assert response_metrics(base,base,edited,edited,edited,edited)["passed"]
    assert not response_metrics(base,base,base,base,base,base)["passed"]
    assert not response_metrics(base,base,edited,base,base,base)["passed"]
    assert not response_metrics(base,base,edited,edited,base,edited)["passed"]
    assert not response_metrics(base,base,edited,edited,edited,base)["passed"]
    assert not response_metrics(base,edited,edited,edited,edited,edited)["passed"]
