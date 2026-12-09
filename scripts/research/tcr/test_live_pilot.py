"""Real native CPU batch loader + prepared contract; synthetic Anima conditioning."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import save_file
from fizgig.dataset import tag_variants as tv
from fizgig.dataset.image_dataset import BucketBatchManager, ItemInfo
from fizgig.dataset.planned_captions import PreparedPilot, require_resume, ENV_ROOT, ENV_HASH

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data):p.write_text(json.dumps(data),encoding="utf-8");return sha(p)
def reject(fn):
    try:fn()
    except (ValueError,RuntimeError,KeyError):return
    raise AssertionError("expected rejection")

with tempfile.TemporaryDirectory() as d:
    root=Path(d);train=root/"train";meta=root/"tcr";cache=root/"cache"
    for p in (train,meta,cache):p.mkdir()
    base="trigger, wolf, anthro";variant="trigger, wolf"
    records=[];entries=[]
    for i in range(2):
        name=f"img{i}.png";Image.new("RGB",(64,64),(20+i,30,40)).save(train/name)
        cp=train/f"img{i}.txt";cp.write_text(base+"\n",encoding="utf-8")
        records.append({"source":name,"split":"train","imageSha256":sha(train/name),"captionSha256":sha(cp),"mask":None})
        entries.append({"id":"original:"+name,"variants":[{"caption":base},{"caption":variant}]})
    schedule={"schema":"tcr-unified-pool-v1","reserveEmpty":0,"epochs":3,"entries":entries,
              "snapshots":[{"epoch":1,"assignment":[0,1]},{"epoch":2,"assignment":[1,0]},{"epoch":3,"assignment":[0,1]}]}
    ready={"schema":"tcr-ready-v1","manifestSha256":dump(meta/"manifest.json",{"unifiedPool":"unified-pool.json","originals":records,"variants":[]}),
           "planSha256":dump(meta/"plan.json",{}),"scheduleSha256":dump(meta/"caption-schedule.json",{}),
           "unifiedSha256":dump(meta/"unified-pool.json",schedule)}
    identity=dump(root/"READY.json",ready)
    model=root/"encoder.safetensors";model.write_bytes(b"synthetic encoder");stamp="sha256:"+sha(model)
    settings=tv.TagSettings.from_params(variants=4,cap=4)
    ds=SimpleNamespace(image_directory=str(train),cache_directory=str(cache),num_repeats=1,balance_buckets=False,has_control=False,
                       is_reg=False,holdout_only=False,holdout_stems=set(),item_prefix="",caption_extension=".txt",
                       datasource=SimpleNamespace(caption_replace=[]),tag_settings=settings,mask_directory=None,
                       smart_bucket_plan=None,batch_size=2)
    def encode(caps):
        return [{"qwen":torch.full((3,1024),1. if t==base else 2.),"t5_ids":torch.tensor([2,3,1])} for t in caps]
    items=[]
    for i in range(2):
        latent=cache/f"img{i}_0064x0064_anima.safetensors"
        te=cache/f"img{i}_anima_te.safetensors"
        save_file({"latent_8x8":torch.zeros(16,8,8)},str(latent))
        save_file({"cond__"+k:v for k,v in encode([base])[0].items()},str(te),metadata={"architecture":"anima","caption1":base,"text_encoder":stamp})
        it=ItemInfo(f"img{i}",base,(64,64),(64,64),latent_cache_path=str(latent));it.text_encoder_output_cache_path=str(te);items.append(it)
    with patch.dict(os.environ,{ENV_ROOT:str(root),ENV_HASH:identity}):
        pilot=PreparedPilot([ds],model,"anima")
        assert pilot.build(items,encode)==2
        assert pilot.build(items,encode)==0
        bm=BucketBatchManager({(64,64):items},2);ds.batch_manager=bm;picker=pilot.install()
        for e,expected in ((1,[1.,2.]),(2,[2.,1.]),(3,[1.,2.])):
            bm.epoch=e;batch=bm[0];assert batch["cond__qwen"][:,0,0].tolist()==expected
            assert batch["caption_pick"]==["orig" if x==1 else 1 for x in expected]
        resumed=PreparedPilot([ds],model,"anima",prepared=str(root),ready_hash=identity);require_resume(resumed.contract,pilot.contract,True);resumed.install()
        bm.epoch=2;assert bm[0]["cond__qwen"][:,0,0].tolist()==[2.,1.]
        reject(lambda:require_resume(None,pilot.contract,True))
        reject(lambda:require_resume({**pilot.contract,"epochs":4},pilot.contract,True))
        bm.epoch=4;reject(lambda:bm[0])
        bm.epoch=2
        # A failed variant tensor read must not silently train on original text.
        with patch.object(tv.VariantPicker,"load",side_effect=RuntimeError("bad variant")):
            reject(lambda:bm[0])
        path=train/"img0.txt";old=path.read_bytes();path.write_bytes(b"changed")
        reject(pilot.verify_files);path.write_bytes(old);pilot.verify_files()
        (train/"extra.png").write_bytes(b"new")
        reject(pilot.verify_files);(train/"extra.png").unlink()
        ds.num_repeats=2;reject(lambda:PreparedPilot([ds],model,"anima"));ds.num_repeats=1
        reject(lambda:PreparedPilot([ds],model,"sdxl"))
        reject(lambda:PreparedPilot([ds],model,"anima",prepared=str(root),ready_hash="0"*64))
        assert pilot.contract==resumed.contract

    # Krea 2 native strict cache admission, actual batch loader, explicit
    # per-job parameters and compact variable-length conditioning.
    def krea_encode(caps):
        out=[]
        for text in caps:
            n=4 if text==base else 3
            h=torch.zeros(n,12,2560)
            h[:2]=1. if text==base else 2.
            m=torch.zeros(n,dtype=torch.bool);m[:2]=True
            out.append({"hidden_states":h,"attention_mask":m})
        return out
    from fizgig.dataset import compact_text
    kitems=[]
    for i in range(2):
        latent=cache/f"img{i}_0064x0064_krea2drv.safetensors"
        te=cache/f"img{i}_krea2drv_te.safetensors"
        save_file({"latent_8x8":torch.zeros(16,8,8)},str(latent),metadata={"architecture":"krea2drv","vae_encoder":stamp})
        compact_text.save({"cond__"+k:v for k,v in krea_encode([base])[0].items()},str(te),
                          {"architecture":"krea2drv","caption1":base,"text_encoder":stamp},True)
        it=ItemInfo(f"img{i}",base,(64,64),(64,64),latent_cache_path=str(latent))
        it.text_encoder_output_cache_path=str(te);kitems.append(it)
    kpilot=PreparedPilot([ds],model,"krea2drv",prepared=str(root),ready_hash=identity)
    assert kpilot.build(kitems,krea_encode,compact=True)==2
    assert kpilot.build(kitems,krea_encode,compact=True)==0
    kb=BucketBatchManager({(64,64):kitems},2);ds.batch_manager=kb
    kb.krea2_text_stamp=kb.krea2_vae_stamp=stamp
    kpilot.install()
    for epoch,want in ((1,[1.,2.]),(2,[2.,1.]),(3,[1.,2.])):
        kb.epoch=epoch
        batch=kb[0]
        assert [float(t[0,0,0]) for t in batch["cond__hidden_states"]]==want
        assert batch["caption_pick"]==["orig" if v==1. else 1 for v in want]
    kresume=PreparedPilot([ds],model,"krea2drv",prepared=str(root),ready_hash=identity)
    require_resume(kresume.contract,kpilot.contract,True)
    kresume.install();kb.epoch=2
    assert [float(t[0,0,0]) for t in kb[0]["cond__hidden_states"]]==[2.,1.]
    reject(lambda:require_resume(kresume.contract,pilot.contract,True))
print("Prepared pilot: native batch caption selection, reuse, resume contract, inventory, and strict load rejection passed")
