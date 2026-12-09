"""Native preparation using real browser planner output; no subprocess in materialization."""
import hashlib
import json
import subprocess
import sys
import toml
from unittest.mock import patch
from fizgig.families import form, launch
from fizgig.families.registry import get
from pathlib import Path
import tempfile
from PIL import Image
from fizgig.web.dataset_balance import prepare, busy, preview_augmentation, validated_settings

repo = Path(__file__).resolve().parents[3]
with tempfile.TemporaryDirectory(prefix="balance test ") as tmp:
    root = Path(tmp)
    source = root / "source images"
    source.mkdir()
    rows = []
    for i in range(20):
        name = f"image{i}.png"
        Image.new("RGB", (32, 32), (80, 100, 120)).save(source / name)
        tags = ["trigger", "rare" if i < 4 else "common", "background"]
        (source / f"image{i}.txt").write_text(", ".join(tags) + "\n", encoding="utf-8")
        rows.append(dict(id=name, tags=tags, optionalTags=["background"], eligible=True, group=name))
    messy="trigger,trigger,rare,\n background, background,"
    (source/"image0.txt").write_text(messy+"\n",encoding="utf-8")
    rows[0]["sourceCaption"]=messy
    (source/"image1.txt").write_bytes("trigger, rare, background\r\n".encode("utf-16"))
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    body = {"schema": "tcr-workbench-recipe-v2", "sourceFolder": str(source),
            "input": {"images": rows}, "options": {"mode": "control", "epochs": 3,
            "plan": {"strength": 100, "targetTags": ["rare"], "budgetMode": "max-tag"},
            "suppression": {"strength": 30, "tags": ["background"], "scope": "prepared-all",
                            "maxVariants": 4, "reserveEmpty": False}}}
    # Node is used ONLY in CI to simulate the browser worker.
    script = """import {planTCR} from './scripts/research/tcr/planner.mjs';
import {unifiedSchedule} from './scripts/research/tcr/unified.mjs';
import {captionSchedule} from './scripts/research/tcr/schedule.mjs';
import fs from 'node:fs';
const r=JSON.parse(fs.readFileSync(0,'utf8'));
const plan=planTCR(r.input,r.options.plan);
const schedule=unifiedSchedule(r.input,plan,{...r.options.suppression,epochs:r.options.epochs});
const legacy=captionSchedule(r.input,plan,{epochs:schedule.epochs,seed:schedule.seed});
console.log(JSON.stringify({plan,schedule,legacy}));"""
    body.update(json.loads(subprocess.check_output(["node","--input-type=module","-e",script],
                            input=json.dumps(body),text=True,cwd=repo)))
    with patch("subprocess.Popen", side_effect=AssertionError("No runtime subprocess permitted")):
        result = prepare(body, repo)
    assert result["ok"] and result["baseline"] == 20 and result["epochs"] == 3
    assert result["added"] == 20
    prepared = Path(result["root"])
    assert prepared.parent == source.parent and prepared != source
    assert Path(result["train"]) == prepared / "train"
    assert (prepared/"train"/"image0.txt").read_text().strip()=="trigger, rare, background"
    assert (prepared/"train"/"image1.txt").read_text(encoding="utf-8").strip()=="trigger, rare, background"
    assert result["readySha256"] == hashlib.sha256((prepared / "READY.json").read_bytes()).hexdigest()
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()} == before
    assert not busy()
    key,settings=validated_settings("dataset|.txt",dict(rep=60,sup=30,epochs=20,slots=4,exposure=True,contrast=False,crop=True,rotation=False,jitter=False,flip=False,marks=[["Rare","boost"]]))
    assert settings["marks"]==[["rare","boost"]] and settings["crop"] is True
    _, manual_settings=validated_settings(key,{**settings,"overrides":[["Rare",8]]})
    assert manual_settings["overrides"]==[["rare",8]]
    # Prepare the exact equalizer schedule, including a released first tag.
    from copy import deepcopy
    manual=deepcopy(body)
    manual["options"]["plan"].update(strength=0,boostTargets=[["rare",8]],releaseFirstTags=["trigger"])
    manual["options"]["suppression"].update(tags=["trigger"],finalExposure=True,
        exposureTargets=[["trigger",8]],releaseFirstTags=["trigger"])
    for row in manual["input"]["images"]:
        row["optionalTags"]=["trigger"]
    manual.update(json.loads(subprocess.check_output(["node","--input-type=module","-e",script],
                            input=json.dumps(manual),text=True,cwd=repo)))
    for epoch in manual["schedule"]["snapshots"]:
        captions=[e["variants"][k]["tags"] for e,k in zip(manual["schedule"]["entries"],epoch["assignment"])]
        assert sum("rare" in c for c in captions)==8
        assert sum("trigger" in c for c in captions)==8
    with patch("subprocess.Popen",side_effect=AssertionError("No runtime subprocess permitted")):
        manual_result=prepare(manual,repo)
    assert manual_result["added"]==4
    from contextlib import nullcontext
    from fizgig.web import dataset_balance as db
    old = manual_result
    old_root = Path(old["root"])
    (old_root/"cache").mkdir()
    (old_root/"cache"/"old.bin").write_bytes(b"stale")
    # Protected copies are never modified.
    protected = prepare({**body,"replacePrepared":old},repo,replacement_guard=lambda _:nullcontext("queued job"))
    assert protected["root"] != old["root"] and protected["preservedReason"] == "queued job"
    assert (old_root/"cache"/"old.bin").is_file()
    # Failure during staging must retain the previous copy and its READY pin.
    with patch.object(db,"_json",side_effect=OSError("disk full")):
        try:
            prepare({**body,"replacePrepared":old},repo,replacement_guard=lambda _:nullcontext(None))
        except OSError:
            pass
        else:
            raise AssertionError("Staging failure not reported")
    assert hashlib.sha256((old_root/"READY.json").read_bytes()).hexdigest()==old["readySha256"]
    replaced = prepare({**body,"replacePrepared":old},repo,replacement_guard=lambda _:nullcontext(None))
    assert replaced["replaced"] and replaced["root"] == old["root"] and replaced["added"] == 20
    assert replaced["readySha256"] != old["readySha256"]
    assert not (old_root/"cache"/"old.bin").exists()
    assert not list(source.parent.glob(".balance-retired-*"))
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()} == before
    # Actual native image preview and immutable proof through Apply.
    from copy import deepcopy
    from PIL import ImageDraw
    for i in range(20):
        p=source/f"image{i}.png"
        im=Image.new("RGB",(192,160),(80,100,120))
        ImageDraw.Draw(im).rectangle((70,56,120,104),fill=(170,60,90))
        im.save(p)
    combined=deepcopy(body)
    combined["options"].update(mode="combined",photometric={"exposure":True,"contrast":True},
                               geometry={"crop":True,"rotation":True,"jitter":True},flip=False)
    for row in combined["input"]["images"]:
        row.update(photometricApproved=True,centerSafe=True)
    with patch("subprocess.Popen",side_effect=AssertionError("No runtime subprocess permitted")):
        unreviewed=deepcopy(combined)
        for row in unreviewed["input"]["images"]:
            row["centerSafe"]=False
        proposed=preview_augmentation(unreviewed,repo)
        assert "crop" not in proposed["sample"]["applied"]
        assert "crop" in proposed["sample"]["proposal"]["applied"]
        assert proposed["sample"]["proposal"]["after"]!=proposed["sample"]["after"]
        assert proposed["digest"]==preview_augmentation(unreviewed,repo)["digest"]
        unreviewed["previewProofs"]={"0":proposed["digest"]}
        unreviewed_export=prepare(unreviewed,repo)
        actual=json.loads((Path(unreviewed_export["root"])/"tcr"/"manifest.json").read_text())
        assert all("crop" not in v["augmentation"]["applied"] for v in actual["variants"])
        preview=preview_augmentation(combined,repo)
        assert preview["digest"]!=proposed["digest"]
        assert "proposal" not in preview["sample"]
        assert preview["planned"] and preview["total"]==result["added"]
        assert "crop" in preview["sample"]["applied"] and "rotation" in preview["sample"]["applied"]
        assert preview["sample"]["before"].startswith("data:image/jpeg;base64,")
        assert preview["digest"]==preview_augmentation(combined,repo)["digest"]
        combined["previewProofs"]={"0":preview["digest"]}
        if preview["total"]>1:
            second=preview_augmentation({**combined,"previewIndex":1},repo)
            assert second["index"]==1 and second["digest"]!=preview["digest"]
            combined["previewProofs"]["1"]=second["digest"]
        prepared_aug=prepare(combined,repo)
        manifest=json.loads((Path(prepared_aug["root"])/"tcr"/"manifest.json").read_text())
        assert all("rotation" in v["augmentation"]["applied"] for v in manifest["variants"])
        combined["previewProofs"]["0"]="0"*64
        try:
            prepare(combined,repo)
        except ValueError as e:
            assert "preview changed" in str(e)
        else:
            raise AssertionError("Stale image proof admitted")
    # Zero allocation still permits one clearly marked demonstration, but
    # does not add images or require any fabricated proof on Apply.
    zero=deepcopy(combined)
    zero["options"]["plan"]["strength"]=0
    zero.pop("previewProofs",None)
    zero.update(json.loads(subprocess.check_output(["node","--input-type=module","-e",script],
                            input=json.dumps(zero),text=True,cwd=repo)))
    with patch("subprocess.Popen",side_effect=AssertionError("No runtime subprocess permitted")):
        demo=preview_augmentation(zero,repo)
        assert not demo["planned"] and demo["digest"] is None and demo["total"]>0
        assert "exposure" in demo["sample"]["applied"]
        assert prepare(zero,repo)["added"]==0
    assert not busy()
    # Same form/launch path as Start, queue and resume; model files here
    # are placeholders, so mock only external start admission checks.
    for family in ("anima", "krea2"):
        desc = get(family)
        values = {"DATASET_BALANCE_ENABLED": True,
                  "DATASET_BALANCE_PLAN": {"root": result["root"], "readySha256": result["readySha256"]},
                  "MAX_TRAIN_EPOCHS": "3", "VALIDATION_HOLDOUT": False,
                  "SAMPLE_ENABLED": False, "LORA_NAME": "testbalance",
                  "LORA_OUTPUT_DIR": str(root), "DATASET_CONFIG": str(root / "dataset.toml"),
                  "FAMILY_PRECISION": "BF16"}
        models = {m.pref_key: str(root / (m.pref_key + ".safetensors")) for m in desc.model_files}
        for p in models.values():
            Path(p).touch()
        inputs = form.inputs(desc, values, models=models, python=sys.executable,
                             repo_dir=str(repo), image_folder=result["train"],
                             cache_root=str(root), samples_dir=str(root))
        with patch.object(launch, "start_problems", return_value=[]):
            plan = launch.plan(desc, inputs)
        assert not plan.problems, plan.problems
        assert [s.name for s in plan.stages] == ["Cache Preparation", "Text Encoder Caching", "Training"]
        cfg = toml.loads(plan.dataset_toml)
        assert cfg["general"]["caption_variants"] == cfg["general"]["caption_variant_cap"] == 4
        assert Path(cfg["datasets"][0]["cache_directory"]) == prepared / "cache"
        for stage in plan.stages:
            assert stage.cmd[stage.cmd.index("--tcr_prepared") + 1] == str(prepared)
            assert stage.cmd[stage.cmd.index("--tcr_ready_sha256") + 1] == result["readySha256"]
        cmd = plan.stages[-1].cmd
        assert cmd[cmd.index("--text_encoder") + 1] == desc.model_path("text_encoder", models.get)
        for change in ({"image_folder": str(source)}, {"TAG_SHUFFLE": True},
                       {"MAX_TRAIN_EPOCHS": 4}, {"DATASET_BALANCE_PLAN": {"root": str(prepared), "readySha256": "0"*64}}):
            with patch.object(launch, "start_problems", return_value=[]):
                rejected = launch.plan(desc, {**inputs, **change})
            assert rejected.problems and not rejected.stages, change
        # Name exactly the enabled conflicting controls, not the entire
        # category. Monitoring loss alone remains compatible.
        labels = {"per_image_lr": "Per-image adaptive LR",
                  "warmup": "Warm up look outliers",
                  "recaption": "Auto-recaption stuck images"}
        for enabled in [set(), {"per_image_lr"}, {"warmup"}, {"recaption"}, set(labels)]:
            watch = {"detect": True, **{k: k in enabled for k in labels}}
            with patch.object(launch, "start_problems", return_value=[]):
                checked = launch.plan(desc, {**inputs, "loss_watch": watch})
            if not enabled:
                assert not checked.problems, checked.problems
                continue
            assert checked.problems and not checked.stages
            message = checked.problems[0]
            for key, label in labels.items():
                assert (label in message) == (key in enabled), message
            assert "Training settings" in message
            assert "per-image loss) enabled" in message
            assert "No need to reapply" in message
        with patch.object(launch, "start_problems", return_value=[]):
            ordinary = launch.plan(desc, {**inputs, "DATASET_BALANCE_ENABLED": False})
        assert not ordinary.problems
        assert all("--tcr_prepared" not in stage.cmd for stage in ordinary.stages)
        with patch.object(launch, "start_problems", return_value=[]):
            missing = launch.plan(desc, {**inputs, "DATASET_BALANCE_ENABLED": False, "DATASET_BALANCE_PLAN": None})
        assert missing.problems and not missing.stages
        assert "no matching schedule" in missing.problems[0]
        changed = form.apply_preset(desc, values, {"DATASET_BALANCE_ENABLED": False, "DATASET_BALANCE_PLAN": None,
                  "VALIDATION_HOLDOUT": True, "MAX_TRAIN_EPOCHS": 999, "ENABLE_CACHE": False})
        for key in ("DATASET_BALANCE_ENABLED", "DATASET_BALANCE_PLAN", "VALIDATION_HOLDOUT", "MAX_TRAIN_EPOCHS", "ENABLE_CACHE"):
            assert changed.get(key) == values.get(key), key
        assert "DATASET_BALANCE_PLAN" not in form.to_preset(desc, values)
        assert "DATASET_BALANCE_ENABLED" not in form.to_preset(desc, values)
        # Serialize the exact selected prepared identity through the real queue file.
        from fizgig.web import queue
        with patch.object(queue,"QUEUE_FILE",str(root/f"queue-{family}.json")):
            queue.load()
            item=queue.add(family,values,result["train"],"testbalance",str(root))
            queue.load()
            restored=queue.get(item["id"])
            assert restored["values"]["DATASET_BALANCE_PLAN"]==values["DATASET_BALANCE_PLAN"]
            assert restored["image_folder"]==result["train"]
            queue.remove(item["id"])
        resume=root/f"resume-{family}";resume.mkdir()
        state=resume/"training_state.json"
        state.write_text(json.dumps({"tcr_caption_contract":{"readySha256":result["readySha256"],"architecture":desc.arch_id,"batchSize":launch.batch_size(desc,inputs)}}))
        pinned=dict(inputs,RESUME_TRAINING=str(resume))
        launch._balance_context(desc,pinned)
        launch._balance_resume_admission(desc,pinned)
        for changed in ({**pinned,"_tcr_root":None},{**pinned,"_tcr_sha":"0"*64}):
            try:
                launch._balance_resume_admission(desc,changed)
            except ValueError:
                pass
            else:
                raise AssertionError("Changed resume identity admitted")
    try:
        prepare({**body,"sourceFolder":result["train"]},repo)
    except ValueError as e:
        assert "original dataset" in str(e)
    else:
        raise AssertionError("Prepared copy must not be recursively balanced")
    bad = {**body, "input": {"images": rows[:-1]}}
    try:
        prepare(bad, repo)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing reviewed image must fail")
    assert not busy()
print("In-app preparation bridge, source preservation, READY identity and incomplete-review rejection passed")
