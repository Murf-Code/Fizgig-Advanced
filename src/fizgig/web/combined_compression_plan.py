"""Fixed UI launch adapter for the isolated compression/ME suite."""
from pathlib import Path
import tomllib

OPT_ARGS="adjust_lr_fn=match_rms_adamw weight_decay=0.01 momentum=0.95 nesterov=True ns_steps=5"


def adjust(desc,values,plan,repo,resume):
    from fizgig.web.littlebit_benchmark import arg,require_resolved,settings,COMBINED_CASE
    from fizgig.families.launch import Stage
    try:
        if resume or desc.key!="krea2" or values.get("__littlebit_case")!=COMBINED_CASE:
            raise ValueError("Combined compression is a fresh Krea2-only research suite")
        out=Path(values["LORA_OUTPUT_DIR"]).resolve()
        fixed=settings(out.parent,combined=True)[0]
        if any(values.get(k)!=v for k,v in fixed.items()):
            raise ValueError("Fixed suite settings changed; remove and requeue")
        stages=[s for s in plan.stages if s.name=="Training"]
        if len(stages)!=1: raise ValueError("Expected exactly one native Training stage")
        stage=stages[0]; cmd=list(stage.cmd)
        for flag,expected in (("--family","krea2"),("--precision","int8"),("--network_dim","32"),
                              ("--network_alpha","32"),("--seed","42"),("--max_train_epochs","2"),
                              ("--optimizer_type","muon")):
            require_resolved(cmd,flag,expected)
        bad=("--resume","--finetune","--training_adapter","--context_lora_path","--sample_prompts",
             "--adaptive_lr","--batch_size_auto","--train_blocks","--stage_dataset_config","--share_worker",
             "--slider_pairs","--slider_prompts","--save_state","--save_state_on_train_end","--masked_training",
             "--int8_rotated_backward","--validation_early_stop")
        if any(x in cmd for x in bad):
            raise ValueError("Unexpected feature enabled in fixed compression suite")
        if [cmd[i+1] for i,x in enumerate(cmd) if x=="--family_option"]!=["training_method=global_replay"]:
            raise ValueError("Expected Global Replay only, Selective off")
        if not tomllib.loads(plan.dataset_toml).get("general",{}).get("holdout_file"):
            raise ValueError("Actual holdout required")
        if "--validation_loss" not in cmd: raise ValueError("Validation loss must be enabled")
        for flag,value in (("--blocks_to_swap","26"),("--learning_rate","0.00045"),("--ema_decay","0.98"),
                           ("--optimizer_args",OPT_ARGS),("--gradient_checkpointing","on")):
            if flag in cmd:
                if cmd.count(flag)!=1: raise ValueError("duplicate "+flag)
                cmd[cmd.index(flag)+1]=value
            else:
                cmd.extend([flag,value])
        if "--gradient_accumulation_steps" in cmd and arg(cmd,"--gradient_accumulation_steps")!="1":
            raise ValueError("Accumulation must be one")
        if "--network_type" in cmd and arg(cmd,"--network_type")!="lora":
            raise ValueError("Standard LoRA only")
        cmd=[x for x in cmd if x not in ("--send_only_force","--send_only_swap","--no-send_only_swap",
                 "--auto_reclaim_vram","--no-auto_reclaim_vram","--background_loading","--no-background_loading")]
        cmd.extend(["--send_only_force","--send_only_swap","--no-auto_reclaim_vram","--no-background_loading"])
        repo=Path(repo).resolve()
        archives=repo/"output_loras"
        raw=Path(arg(cmd,"--dit")).resolve()
        q4=archives/"qh-models-q4"/"q4-had.safetensors"
        overlay_report=archives/"qh-q4-overlay"/"report.json"
        prepared=archives/"compression-closeout-models"
        for file in (raw,q4,q4.parent/"prepare-report.json",overlay_report):
            if not file.is_file(): raise ValueError("Required source missing: "+str(file))
        scripts=repo/"scripts/research/krea2_littlebit"
        plan.stages.insert(0,Stage("Prepare/reuse Q4 and 3-bit hybrid",[
            cmd[0],str(scripts/"compression_prepare.py"),"--raw",str(raw),"--q4",str(q4),
            "--overlay-report",str(overlay_report),"--out",str(prepared)]))
        plan.stages.insert(plan.stages.index(stage),Stage("Prepare/reuse lossless Q4 execution archive",[cmd[0],str(scripts/"q4_execution_prepare.py"),"--prepared",str(prepared/"prepare-report.json"),"--out",str(archives/"q4-execution-v2")]))
        stage.cmd=[cmd[0],str(scripts/"speed_suite.py"),"--repo",str(repo),
                   "--prepared",str(prepared/"prepare-report.json"),"--execution",str(archives/"q4-execution-v2"),"--out",str(out),"--",*cmd[2:]]
        plan.console.append("[Compression speed gate] Reuse saved Q4; 10-update native probe (2 warmup + 8 measured), projection speed screen, only qualifying packed candidates get short full-model probes. Results: compression-suite-results.zip.")
    except (OSError,ValueError,TypeError,KeyError) as exc:
        plan.problems.append(str(exc))
    return plan
