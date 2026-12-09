import * as fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import assert from "node:assert/strict";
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
  console.log(JSON.stringify({baseline:m.baseline,added:m.added,holdout:m.holdout,changes:patch.changes.length,controlAdded:control.added,checks:"export, source preservation, holdout/mask, photometric output, preview-only, stale caption, no overwrite, zero, approval and control"}));
}finally{await fs.rm(dir,{recursive:true,force:true})}
