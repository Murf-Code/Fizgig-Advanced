from pathlib import Path
import sys
import json
from types import SimpleNamespace
import pytest
from fizgig.web import littlebit_benchmark as lb
from fizgig.web.combined_compression_plan import adjust,OPT_ARGS


def fixture(tmp_path):
    root=tmp_path/"run"
    v=lb.settings(root,combined=True)[0]
    raw=tmp_path/"raw.safetensors"; raw.touch()
    archive=tmp_path/"output_loras/qh-models-q4"
    archive.mkdir(parents=True)
    (archive/"q4-had.safetensors").touch(); (archive/"prepare-report.json").touch()
    target=tmp_path/"output_loras/qh-q4-overlay"
    target.mkdir(); (target/"report.json").touch()
    cmd=["python","train.py","--family","krea2","--precision","int8",
         "--network_dim","32","--network_alpha","32.0","--seed","42",
         "--max_train_epochs","2","--optimizer_type","muon","--dit",str(raw),
         "--output_dir",v["LORA_OUTPUT_DIR"],"--output_name",v["LORA_NAME"],
         "--dataset_config",str(tmp_path/"dataset.toml"),"--validation_loss",
         "--family_option","training_method=global_replay"]
    stage=SimpleNamespace(name="Training",cmd=cmd)
    plan=SimpleNamespace(stages=[stage],problems=[],dataset_toml='[general]\nholdout_file="holdout.json"\n',console=[])
    return v,plan


def test_fixed_combined_plan(tmp_path):
    v,p=fixture(tmp_path)
    got=adjust(SimpleNamespace(key="krea2"),v,p,tmp_path,False)
    assert not got.problems
    assert len(got.stages)==3
    assert got.stages[0].cmd[1].endswith("compression_prepare.py")
    assert got.stages[1].cmd[1].endswith("compression_preflight.py")
    cmd=got.stages[2].cmd
    assert cmd[1].endswith("compression_suite.py")
    tail=cmd[cmd.index("--")+1:]
    assert lb.arg(tail,"--blocks_to_swap")=="26"
    assert lb.arg(tail,"--optimizer_args")==OPT_ARGS
    assert lb.arg(tail,"--ema_decay")=="0.98"
    assert "--send_only_force" in tail
    assert "--no-auto_reclaim_vram" in tail


@pytest.mark.parametrize("bad",["--finetune","--resume","--adaptive_lr"])
def test_reject_conflicting_flags(tmp_path,bad):
    v,p=fixture(tmp_path)
    p.stages[0].cmd.append(bad)
    assert adjust(SimpleNamespace(key="krea2"),v,p,tmp_path,False).problems


def test_reject_selective(tmp_path):
    v,p=fixture(tmp_path)
    p.stages[0].cmd.extend(["--family_option","selective_block_check=1"])
    assert adjust(SimpleNamespace(key="krea2"),v,p,tmp_path,False).problems
