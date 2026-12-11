"""Short real-data capacity audit; no learning commits, no previews.

Uses identical development inputs for the ordinary and research loaders.
Final external holdout is excluded from all forwards and fitting.
"""
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from run_latent_forge_real_data import (
    atomic_json, cached_rows, get, holdout, load_user_config, load_refined_base,
    LoRALinear, FamilyBackend, _give_back_holdout, torch)
from fizgig.training.latent_forge.head_capacity import HeadStats, supervised_basis, native_metrics
from fizgig.training.val_loss import fixed_timesteps

NAME = "last.linear"
AKEY = (NAME, "A")


def fingerprint(value):
    h = hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, dict):
            for k in sorted(v):
                h.update(str(k).encode())
                visit(v[k])
        elif isinstance(v, (tuple, list)):
            for x in v:
                visit(x)
        else:
            h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def split_sources(rows, seed):
    if not 20 <= len(rows) <= 60:
        raise ValueError("Capacity probe needs 20–60 training images after holdout")
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n = max(4, round(len(rows)*.22))
    return {"discovery": rows[2*n:], "selection": rows[:n], "confirmation": rows[n:2*n]}


def inputs(rows, seed, draws=2):
    """Balanced fixed validator bins and its noise-seed convention.

    Position is canonical within this development bank, not the old holdout
    ordering. The precise case tensors are hashed, not inferred from seeds.
    """
    ts = fixed_timesteps(4)
    for j, (key, (latent, cond)) in enumerate(rows):
        for i in range(draws):
            k = (j+i*2) % 4
            yield key, latent, cond, seed*1000003+j*1009+k, ts[k]


def make_bank(backend, rows, seed, draws=2):
    return [(key, backend.make_case(latent, cond, source_id=key, seed=s,
                 min_t=t, max_t=t)) for key, latent, cond, s, t in inputs(rows, seed, draws)]


def case_record(key, case):
    return {"source": key, "seed": case.seed, "t": case.state["t"].tolist(),
            "state_sha256": fingerprint(case.state), "target_sha256": fingerprint(case.target),
            "conditioning_sha256": fingerprint(case.conditioning),
            "objective": case.objective, "weight": case.loss_weight}


def mse(pred, target):
    return float((pred.double()-target.double()).square().mean())


def rms(x):
    return float(x.double().square().mean().sqrt())


def native_audit(c, driver, rows, device):
    print("[capacity] ordinary loader: fixed input and native loss audit", flush=True)
    model, _ = load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                                 supports_backward=True,send_only=True)
    records = []
    try:
        driver.block_swap_mode(model,inference=True)
        for j,(key, latent, cond, seed, t) in enumerate(inputs(rows,c["seed"],draws=1)):
            g = torch.Generator(device="cpu").manual_seed(seed)
            state,target,objective,weight = driver.latent_forge_case(model,latent,g,min_t=t,max_t=t)
            def predict():
                return driver.predict(model,{k:v.to(device) for k,v in state.items()},cond).cpu()
            pred = predict()
            repeat = rms(predict().double()-pred.double()) if j==0 else 0.
            g = torch.Generator(device="cpu").manual_seed(seed)
            loss,_ = driver.training_loss(model,latent.to(device),cond,g,min_t=t,max_t=t)
            records.append(dict(key=key,state=state,target=target,pred=pred,repeat=repeat,
                native_loss=float(loss),seed=seed,t=t,conditioning_sha256=fingerprint(cond),
                objective=objective,weight=weight))
    finally:
        model.offloader.retire()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return records


def capture(backend, layer, case, edits=None):
    seen = []
    def hook(_module,args,output):
        seen.append((args[0].detach().cpu().clone(),output.detach().cpu().clone()))
    handle = layer.register_forward_hook(hook)
    try:
        pred = backend.predict_many(case, edits) if edits else backend.predict(case)
    finally:
        handle.remove()
    if len(seen)!=1:
        raise ValueError("head must execute exactly once")
    h, aligned = backend.driver.latent_forge_readout_rows(backend.model,NAME,*seen[0],pred)
    if not torch.equal(aligned,pred):
        raise ValueError("head alignment mismatch")
    # Keep native shape for the projection GEMM, including text/padding rows,
    # so different GEMM shapes cannot silently affect the BF16 comparison.
    return seen[0][0], pred


def project(h,a,pred,device,scale):
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16):
        x=h.to(device)
        q=torch.nn.functional.linear(x,a.to(device,dtype=x.dtype))
    return q[:,:pred.shape[1]].cpu().double()*scale


def per_case_stats(q,pred,case):
    s=HeadStats(q.shape[-1],pred.shape[-1])
    s.add(q,case.target.double()-pred.double(),case.loss_weight)
    return s


def aggregate(records):
    first=records[0][2]
    result=HeadStats(first.g.shape[0],first.c.shape[1])
    # All sources in a split have the same number of draws by construction.
    for _,_,s in records:
        result.merge(s)
    return result


def teacher_audit(backend,layer,a,b,bank,device,scale):
    g=torch.Generator().manual_seed(191)
    teacher=torch.randn(b.shape,generator=g,dtype=b.dtype)
    records=[]
    for key,case in bank:
        h,pred=capture(backend,layer,case)
        q=project(h,a,pred,device,scale)
        records.append((key,case,q,pred))
    response=records[0][2]@teacher.double().T
    teacher*=.03/max(rms(response),1e-12)
    stats=HeadStats(b.shape[1],b.shape[0])
    targets=[]
    for j,(key,case,q,pred) in enumerate(records):
        target=backend.predict_many(case,{AKEY:a,NAME:teacher})
        targets.append(target)
        if j<2:
            stats.add(q,target.double()-pred.double())
    fit,_=stats.solve()
    scores=[]
    for (key,case,q,pred),target in zip(records[2:],targets[2:]):
        actual=backend.predict_many(case,{AKEY:a,NAME:fit.to(b.dtype)})
        scores.append(dict(source=key,**native_metrics(pred,actual,target)))
    return {"scores":scores,"passed":all(x["baseline"]>1e-7 and x["relative_gain"]>.8 for x in scores)}


def evaluate_arm(backend,a,b,records):
    split_result={}
    for split,items in records.items():
        scores=[]
        for i,(key,case,stats,baseline) in enumerate(items):
            if i%4==0:
                print(f"[capacity] native evaluation {split} {i+1}/{len(items)}",flush=True)
            actual=backend.predict_many(case,{AKEY:a,NAME:b}) if torch.count_nonzero(b) else baseline
            scores.append(dict(source=key,seed=case.seed,t=case.state["t"].tolist(),
                predicted_relative_gain=stats.gain(b),
                **native_metrics(baseline,actual,case.target)))
        before=sum(x["baseline"] for x in scores)
        after=sum(x["edited"] for x in scores)
        predicted=sum(x["baseline"]*x["predicted_relative_gain"] for x in scores)/max(before,1e-30)
        split_result[split]=dict(predicted_relative_gain=predicted,
            native_relative_gain=(before-after)/max(before,1e-30),cases=scores)
    return split_result


@torch.no_grad()
def run(c):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.version.hip is not None:
        raise RuntimeError("Capacity audit requires NVIDIA CUDA BF16")
    device=torch.device("cuda",torch.cuda.current_device())
    desc=get("krea2")
    driver=desc.load_driver()
    user=load_user_config(c["dataset_config"])
    held=holdout.read((user.get("general") or {}).get("holdout_file"))
    if held.get("paths")!=c["holdout_paths"] or len(held["paths"])!=4:
        raise ValueError("Holdout manifest changed")
    rows=cached_rows(c,desc,driver)
    validation=cached_rows(c,desc,driver,held=True)
    if len(validation)!=4 or set(k for k,_ in rows)&set(k for k,_ in validation):
        raise ValueError("Missing holdout caches or source overlap")
    splits=split_sources(rows,c["seed"])
    audit_rows=splits["discovery"][:4]
    output=Path(c["output"])
    path=output/"latent-forge-capacity-report.json"
    if path.exists():
        raise FileExistsError("Choose a new capacity output folder")
    report=dict(status="running",scope="read-only development capacity audit; no final holdout scoring",
        config=c, splits={k:[x[0] for x in v] for k,v in splits.items()},
        holdout_sources=[x[0] for x in validation],manifest=[],arms={})
    start=time.perf_counter()
    def save():
        report["elapsed_seconds"]=time.perf_counter()-start
        atomic_json(path,report)
    save()
    model=None
    try:
        native=native_audit(c,driver,audit_rows,device)
        print("[capacity] research loader: checking exact input parity",flush=True)
        driver=desc.load_driver()
        model,_=load_refined_base(driver,c["raw"],c["archive"],device,c["swap"],
                             supports_backward=False,send_only=True,research_forward_only=True)
        layer=LoRALinear(model.last.linear)
        layer.home=device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c["seed"])
            layer.add("lora",c["rank"],c["alpha"],True)
        model.last.linear=layer
        model.eval()
        backend=FamilyBackend(SimpleNamespace(dit=model,driver=driver,wrapped={NAME:layer}),device=device)
        a=backend.read_factor(AKEY)
        b=backend.read_factor(NAME)
        scale=layer.scales["lora"]
        if torch.count_nonzero(b):
            raise ValueError("expected zero starting B")
        audit=make_bank(backend,audit_rows,c["seed"],draws=1)
        parity=[]
        for (key,case),ref in zip(audit,native):
            pred=backend.predict(case)
            repeat=rms(backend.predict(case).double()-pred.double())
            input_match=(key==ref["key"] and case.seed==ref["seed"]
                and fingerprint(case.state)==fingerprint(ref["state"])
                and torch.equal(case.target,ref["target"])
                and fingerprint(case.conditioning)==ref["conditioning_sha256"]
                and case.objective==ref["objective"] and case.loss_weight==ref["weight"])
            error=rms(pred.double()-ref["pred"].double())
            loss=mse(pred,case.target)
            loss_error=abs(loss-ref["native_loss"])/max(loss,1e-30)
            # Deliberately tight diagnostic stop; don't mistake loader noise for gain.
            limit=max(1e-6,2*repeat,2*ref["repeat"])
            parity.append(dict(**case_record(key,case),input_match=input_match,
                prediction_difference_rms=error,research_repeat_rms=repeat,
                ordinary_repeat_rms=ref["repeat"],native_loss=ref["native_loss"],
                research_loss=loss,relative_loss_difference=loss_error,
                passed=input_match and error<=limit and loss_error<=1e-5
                       and max(repeat,ref["repeat"])<=1e-5))
        report["parity"]=parity
        save()
        if not all(x["passed"] for x in parity):
            raise RuntimeError("Native input/prediction/loss parity failed; inspect report before fitting")
        print("[capacity] planted fixed-A native teacher",flush=True)
        report["teacher"]=teacher_audit(backend,layer,a,b,audit,device,scale)
        save()
        if not report["teacher"]["passed"]:
            raise RuntimeError("Planted native head edit not recovered; inspect report before fitting")
        print("[capacity] collecting discovery residual covariance",flush=True)
        banks={k:make_bank(backend,v,c["seed"]+100+i,draws=2)
               for i,(k,v) in enumerate(splits.items())}
        latent_hashes={key:fingerprint(latent) for key,(latent,_) in rows}
        report["manifest"]=[dict(split=k,latent_sha256=latent_hashes[key],**case_record(key,case))
                            for k,bank in banks.items() for key,case in bank]
        save()
        cross=torch.zeros(a.shape[1],b.shape[0],dtype=torch.float64)
        for i,(key,case) in enumerate(banks["discovery"]):
            h,pred=capture(backend,layer,case)
            x=h[:,:pred.shape[1]].reshape(-1,a.shape[1]).double()
            e=(case.target.double()-pred.double()).reshape(-1,b.shape[0])
            cross.addmm_(x.T,e,alpha=case.loss_weight/e.numel())
            print(f"[capacity] discovery covariance {i+1}/{len(banks['discovery'])}",flush=True)
        bases={"fixed_random_A":a,"supervised_A":supervised_basis(cross,a)}
        # Re-capture rather than retain a full-model activation bank in RAM.
        # Both bases use the same captured H/target on every case.
        records={label:{k:[] for k in banks} for label in bases}
        for split,bank in banks.items():
            for i,(key,case) in enumerate(bank):
                h,pred=capture(backend,layer,case)
                for label,basis in bases.items():
                    q=project(h,basis,pred,device,scale)
                    stats=per_case_stats(q,pred,case)
                    records[label][split].append((key,case,stats,pred))
                print(f"[capacity] shared features {split} {i+1}/{len(bank)}",flush=True)
        for label,basis in bases.items():
            print("[capacity] fitting "+label,flush=True)
            items=records[label]
            discovery=aggregate([(k,c,s) for k,c,s,_ in items["discovery"]])
            selection=aggregate([(k,c,s) for k,c,s,_ in items["selection"]])
            direction,diagnostics=discovery.solve()
            oracle,_=discovery.solve(relative_damping=0.)
            oracle=oracle.to(b.dtype)
            # Discovery-only oracle: never used for selection or confirmation.
            # Avoid casting an ill-conditioned nonfinite oracle into native execution.
            if not torch.isfinite(oracle).all():
                raise ValueError("nonfinite discovery oracle")
            oracle_native=evaluate_arm(backend,basis,oracle,{"discovery_oracle":items["discovery"]})
            # Bound the whole permitted line by response RMS, including 2x.
            direction,clip=discovery.bounded(direction,residual_fraction=.125)
            fraction,grid=selection.choose_fraction(direction,max_fraction=2.)
            candidate=(direction*fraction).to(b.dtype)
            report["arms"][label]=dict(**diagnostics,clip_fraction=clip,
                chosen_fraction=fraction,candidate_grid=grid,basis_sha256=fingerprint(basis),
                candidate_sha256=fingerprint(candidate),factor_norm=float(candidate.norm()),
                effective_update_norm=float((candidate.double()@basis.double()).norm()*scale),
                discovery_oracle_native=oracle_native["discovery_oracle"],
                scores=evaluate_arm(backend,basis,candidate,items))
            save()
        if not torch.equal(backend.read_factor(AKEY),a) or not torch.equal(backend.read_factor(NAME),b):
            raise RuntimeError("Diagnostic mutated original adapter")
        report["status"]="completed"
    except Exception as exc:
        report["status"]="failed"
        report["error"]=str(exc)
        save()
        raise
    finally:
        if model is not None:
            model.offloader.retire()
        report["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device)
        report["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved(device)
        save()
    print("[capacity] completed; no factors committed and no previews generated",flush=True)


if __name__=="__main__":
    config=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    try:
        run(config)
    finally:
        _give_back_holdout(config["dataset_config"])
