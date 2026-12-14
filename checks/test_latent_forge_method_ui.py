"""Native Latent Forge method selection: visibility, saved values and launch isolation."""
from copy import deepcopy
import pytest
from fizgig.families.krea2 import KREA2
from fizgig.families import form,launch
from fizgig.training.latent_forge.qualification_config import from_form,validate_config


def test_method_visibility_and_no_conventional_value_coercion():
    options={o.key:o for o in KREA2.options}
    assert options["KREA2_TRAINING_METHOD"].choice_labels()==["Standard","Global replay","Latent Forge"] or tuple(options["KREA2_TRAINING_METHOD"].choice_labels())==("Standard","Global replay","Latent Forge")
    keys={o.key for o in KREA2.options if o.key.startswith("LF_")}
    values={"KREA2_TRAINING_METHOD":"Latent Forge","OPTIMIZER_TYPE":"muon_me",
            "LEARNING_RATE":".00045","FAMILY_EMA":".98","GRADIENT_ACCUMULATION":"4",
            "BLOCKS_SWAP":"25","LF_DIRECTIONS":"8","LF_REUSE":"3"}
    before=deepcopy(values)
    state=form.state(KREA2,{**form.DEFAULTS,**values})
    hidden=set(state["hidden"])
    assert keys.isdisjoint(hidden)
    assert {"OPTIMIZER_TYPE","LEARNING_RATE","FAMILY_EMA","GRADIENT_ACCUMULATION","MAX_GRAD_NORM"}<=hidden
    assert {"KREA2_TRAINING_METHOD","LORA_OUTPUT_DIR","LORA_NAME","DATASET_MEGAPIXELS","NETWORK_DIM","NETWORK_ALPHA","FAMILY_PRECISION","BLOCKS_SWAP","SEED","MAX_TRAIN_EPOCHS","BATCH_SIZE"}.isdisjoint(hidden)
    marked = {r["key"] for section in form.form(KREA2)["sections"] for r in section["rows"]
              if r and r.get("gradient_only")}
    assert {"FAMILY_EMA", "FAMILY_EMA_CPU", "OPTIMIZER_TYPE", "ADAPTIVE_LR",
            "KREA2_DIRECTION_EDIT", "KREA2_DIRECTION_TARGET_TAGS"} <= marked <= hidden
    assert state["force"]=={} and state["latent_forge"] and values==before
    assert state["vram_plan"]["unavailable"]
    for mode in ("Standard","Global replay"):
        restored={**values,"KREA2_TRAINING_METHOD":mode}
        old=deepcopy(restored)
        ordinary=form.state(KREA2,{**form.DEFAULTS,**restored})
        assert keys<=set(ordinary["hidden"])
        assert not ordinary.get("latent_forge")
        assert restored==old


@pytest.mark.parametrize("inputs",[{"KREA2_TRAINING_METHOD":"Latent Forge"},
                               {"FAMILY_OPTIONS":{"KREA2_TRAINING_METHOD":"Latent Forge"}},
                               {"FAMILY_OPTIONS":{"training_method":"latent_forge"}}])
def test_ordinary_launch_and_queue_fail_closed(inputs):
    p=launch.plan(KREA2,inputs)
    assert not p.stages and p.problems==[launch.LATENT_FORGE_RESEARCH_ONLY]
    with pytest.raises(ValueError,match="not qualified"):
        launch.train_command(KREA2,inputs,p)


def test_native_config_matches_launcher_and_ignores_optimizer(tmp_path):
    raw=tmp_path/"raw.safetensors";raw.touch()
    archive=tmp_path/"packed.safetensors";archive.touch()
    vals={"LORA_NAME":"run","LORA_OUTPUT_DIR":str(tmp_path),"FAMILY_PRECISION":"Refined INT4",
          "LF_DIRECTIONS":"8","LF_REUSE":"3","NETWORK_DIM":"16","NETWORK_ALPHA":"8","DATASET_MEGAPIXELS":"0.75",
          "BLOCKS_SWAP":"25","SEED":"17","LF_BLOCK":"23","OPTIMIZER_TYPE":"ignored","LEARNING_RATE":"invalid"}
    cfg=from_form(vals,{"dit":str(raw),"refined_int4_archive":str(archive)},str(tmp_path))
    assert cfg==validate_config(cfg)
    assert cfg["precision"]=="refined_int4" and cfg["directions"]==8 and cfg["reuse"]==3
    assert cfg["rank"]==16 and cfg["alpha"]==8 and cfg["pixels"]==864 and cfg["swap"]==25 and cfg["block"]==23
    assert cfg["seed"]==17 and cfg["vram_gib"] is None
    assert cfg["output"]==str(tmp_path/"run") and "OPTIMIZER_TYPE" not in cfg
    with pytest.raises(ValueError,match="adaptive"):
        from_form({**vals,"LF_REUSE":"8"},{"dit":str(raw),"refined_int4_archive":str(archive)},str(tmp_path))
    with pytest.raises(ValueError,match="valid qualification"):
        from_form({**vals,"LORA_NAME":"../elsewhere"},{"dit":str(raw)},str(tmp_path))

    with pytest.raises(ValueError,match="explicit"):
        from_form({**vals,"BLOCKS_SWAP":"Auto (detect from GPU)"},{"dit":str(raw),"refined_int4_archive":str(archive)},str(tmp_path))
    with pytest.raises(ValueError,match="explicit"):
        from_form({**vals,"FAMILY_PRECISION":"Auto (fits your free VRAM)"},{"dit":str(raw)},str(tmp_path))
    assert not {"LF_PIXELS","LF_RANK","LF_PRECISION","LF_SWAP","LF_SEED","LF_VRAM"} & {o.key for o in KREA2.options}
