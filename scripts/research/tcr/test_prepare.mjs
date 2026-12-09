import * as fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { prepareDataset, previewRefresh } from "./prepare.mjs";
const dir=await fs.mkdtemp(path.join(os.tmpdir(),"tcr-test-"));
const python=process.env.TCR_PYTHON||"python";
try{
  const src=path.join(dir,"source");await fs.mkdir(src);
  const rows=[];
  for(let i=0;i<100;i++){
    const id="img"+String(i).padStart(3,"0")+".png";
    const tags=["trigger",i<80?"wolf":"fox",i<8?"feral":"anthro",i%9===0?"blue eyes":"brown eyes","forest"];
    rows.push({id,tags,optionalTags:tags.slice(1),eligible:true,photometricApproved:true});
    await fs.writeFile(path.join(src,path.parse(id).name+".txt"),tags.join(", ")+"\n");
  }
  const hold={id:"held.png",split:"holdout"};rows.push(hold);
  await fs.writeFile(path.join(src,"held.txt"),"holdout caption\n");
  // Deliberately varied nonclipping RGB fixtures, with a matching mask.
  const made=spawnSync(python,["-c",
    "from PIL import Image; from pathlib import Path; import sys; p=Path(sys.argv[1]);\nfor i in range(100):\n im=Image.new('RGB',(32,24)); im.putdata([(70+(x+i)%80,90+(x*3+i)%60,110+(x*5+i)%70) for x in range(32*24)]); im.save(p/f'img{i:03}.png')\nImage.new('RGB',(32,24),(100,120,140)).save(p/'held.png')\nImage.new('L',(32,24),255).save(p/'img000-masklabel.png')",src],{encoding:"utf8"});
  assert.equal(made.status,0,made.stderr);
  const input={images:rows,conjunctions:[["wolf","feral"]]},dest=path.join(dir,"prepared");
  const before=await fs.readFile(path.join(src,"img000.txt"));
  const m=await prepareDataset(src,input,dest,{plan:{strength:100},epochs:4,python});
  assert.equal(m.baseline,100);assert.equal(m.holdout,1);assert.ok(m.added>0);
  assert.deepEqual(await fs.readFile(path.join(src,"img000.txt")),before);
  assert.deepEqual(await fs.readFile(path.join(dest,"train","img000.txt")),before);
  assert.deepEqual(await fs.readFile(path.join(src,"img000.png")),await fs.readFile(path.join(dest,"train","img000.png")));
  assert.deepEqual(await fs.readFile(path.join(src,"img000-masklabel.png")),await fs.readFile(path.join(dest,"train","img000-masklabel.png")));
  assert.ok(await fs.stat(path.join(dest,"holdout","held.png")));
  await assert.rejects(fs.stat(path.join(dest,"train","held.png")));
  for(const v of m.variants){
    const a=await fs.readFile(path.join(dest,"train",v.image)),b=await fs.readFile(path.join(src,v.source));
    assert.notDeepEqual(a,b);
    assert.equal(v.image.endsWith(".png"),true);
  }
  for(const [exposure,contrast] of [[true,false],[false,true]]){
    const alone=await prepareDataset(src,input,path.join(dir,exposure?"exposure-only":"contrast-only"),{plan:{strength:100},epochs:2,python,photometric:{exposure,contrast}});
    assert.ok(alone.added>0);
    for(const v of alone.variants){
      assert.equal(v.augmentation.ev!==0,exposure);
      assert.equal(v.augmentation.contrast!==1,contrast);
    }
  }
  await assert.rejects(prepareDataset(src,input,path.join(dir,"no-photo"),{photometric:{exposure:false,contrast:false}}),/at least one/);
  const patch=await previewRefresh(dest,1,path.join(dir,"refresh.json"));
  assert.ok(patch.changes.length>0);
  const v=m.variants[0],c=path.join(dest,"train",v.caption),saved=await fs.readFile(c);
  await fs.writeFile(c,"tampered");
  await assert.rejects(previewRefresh(dest,1,path.join(dir,"bad-patch.json")),/does not match/);
  await fs.writeFile(c,saved);
  await assert.rejects(prepareDataset(src,input,dest),/already exists/);
  await assert.rejects(prepareDataset(src,input,path.join(src,"nested")),/separate/);
  const stale={...input,images:input.images.map((r,i)=>i===0?{...r,tags:["wrong"]}:r)};
  await assert.rejects(prepareDataset(src,stale,path.join(dir,"stale")),/no longer match/);
  const zero=await prepareDataset(src,input,path.join(dir,"zero"),{plan:{strength:0},epochs:2,python});
  assert.equal(zero.added,0);
  const unapproved=await prepareDataset(src,{...input,images:rows.map(r=>({...r,photometricApproved:false}))},path.join(dir,"unapproved"),{plan:{strength:100},epochs:2,python});
  assert.equal(unapproved.added,0);
  const control=await prepareDataset(src,input,path.join(dir,"control"),{mode:"control",plan:{strength:100},epochs:2,python});
  assert.ok(control.added>0);
  for(const v of control.variants)assert.deepEqual(await fs.readFile(path.join(dir,"control","train",v.image)),await fs.readFile(path.join(src,v.source)));
  // Separate fixture at sufficient resolution for geometric review.
  const geo=path.join(dir,"geo");await fs.mkdir(geo);
  const imageFixture=spawnSync(python,["-c",
    "from PIL import Image, ImageDraw; from pathlib import Path; import sys; p=Path(sys.argv[1]); im=Image.new('RGB',(192,160),(35,45,65)); ImageDraw.Draw(im).rectangle((64,48,125,112),fill=(240,20,20)); im.save(p/'fixture.png'); m=Image.new('L',im.size,0); ImageDraw.Draw(m).rectangle((64,48,125,112),fill=255); m.save(p/'fixture-mask.png')",geo],{encoding:"utf8"});
  assert.equal(imageFixture.status,0,imageFixture.stderr);
  const imageBytes=await fs.readFile(path.join(geo,"fixture.png")),maskBytes=await fs.readFile(path.join(geo,"fixture-mask.png"));
  await fs.unlink(path.join(geo,"fixture.png"));await fs.unlink(path.join(geo,"fixture-mask.png"));
  const hash=b=>createHash("sha256").update(b).digest("hex");
  const gRows=[];
  for(const r of rows.filter(x=>x.split!=="holdout")){
    await fs.writeFile(path.join(geo,r.id),imageBytes);
    await fs.writeFile(path.join(geo,path.parse(r.id).name+".txt"),r.tags.join(", ")+"\n");
    await fs.writeFile(path.join(geo,path.parse(r.id).name+"-masklabel.png"),maskBytes);
    gRows.push({...r,geometryApproved:{imageSha256:hash(imageBytes),maskSha256:hash(maskBytes),regions:[[.33,.3,.66,.71]],operations:["crop","rotation","jitter"]}});
  }
  const gDest=path.join(dir,"geometry-export");
  const gm=await prepareDataset(geo,{images:gRows,conjunctions:input.conjunctions},gDest,{mode:"geometric",plan:{strength:100},epochs:4,python,suppression:{tags:["anthro"],strength:30,scope:"prepared-all",maxVariants:4}});
  assert.ok(gm.added>0);assert.ok(gm.variants.every(v=>v.augmentation.maskTransformed&&!v.augmentation.flip));
  const ready=JSON.parse(await fs.readFile(path.join(gDest,"READY.json"),"utf8"));
  const pool=await fs.readFile(path.join(gDest,"tcr","unified-pool.json"));
  assert.equal(ready.unifiedSha256,hash(pool));
  assert.equal(JSON.parse(pool).entries.length,gm.baseline+gm.added);
  const bad=gRows.map(r=>({...r,geometryApproved:{...r.geometryApproved,imageSha256:"bad"}}));
  const badDest=path.join(dir,"stale-geometry");
  await assert.rejects(prepareDataset(geo,{images:bad},badDest,{mode:"geometric",plan:{strength:100},python}),/stale geometry review/);
  await assert.rejects(fs.stat(badDest));
  const exp=path.join(dir,"experiment");
  const ctrl=spawnSync(python,[fileURLToPath(new URL("./experiment_controls.py",import.meta.url)),dest,exp],{encoding:"utf8"});
  assert.equal(ctrl.status,0,ctrl.stderr);
  const e=JSON.parse(ctrl.stdout);assert.equal(e.matchedAdditions,m.added);
  assert.equal(e.arms["A-baseline"],100);assert.equal(e.arms["D-augmented-targeted"],100+m.added);
  assert.equal(e.trainingExecuted,false);
  const v0=m.variants[0],src0=path.join(src,v0.source),dName=path.parse(v0.image).name+path.extname(v0.source);
  assert.deepEqual(await fs.readFile(path.join(exp,"B-full-caption-repeats",dName)),await fs.readFile(src0));
  assert.deepEqual(await fs.readFile(path.join(exp,"C-targeted-caption-repeats",v0.caption)),await fs.readFile(path.join(dest,"train",v0.caption)));
  assert.deepEqual(await fs.readFile(path.join(exp,"D-augmented-targeted",v0.image)),await fs.readFile(path.join(dest,"train",v0.image)));
  console.log(JSON.stringify({experimentControls:e.arms,geometryAdded:gm.added,unifiedEntries:JSON.parse(pool).entries.length,baseline:m.baseline,added:m.added,holdout:m.holdout,changes:patch.changes.length,controlAdded:control.added,checks:"export, source preservation, holdout/mask, photometric output, preview-only, stale caption, no overwrite, zero, approval and control"}));
}finally{await fs.rm(dir,{recursive:true,force:true})}
