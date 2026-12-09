// Offline TCR export. Never imported by the trainer.
import * as fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { planTCR } from "./planner.mjs";
import { captionSchedule } from "./schedule.mjs";
import { unifiedSchedule } from "./unified.mjs";

const IMAGE_EXT=new Set([".png",".jpg",".jpeg",".webp",".bmp",".avif",".jxl"]);
const stem=x=>path.parse(x).name;
const maskName=x=>stem(x)+"-masklabel.png";
const sha=b=>createHash("sha256").update(b).digest("hex");
const norm=x=>x.trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ");
const decoder=new TextDecoder("utf-8",{fatal:true});
const json=x=>JSON.stringify(x,null,2)+"\n";
const exists=async p=>{try{await fs.lstat(p);return true}catch(e){if(e.code==="ENOENT")return false;throw e}};
const inside=(a,b)=>{const p=path.relative(a,b);return p===""||(!p.startsWith(".."+path.sep)&&p!==".."&&!path.isAbsolute(p))};
function name(x){
  if(typeof x!=="string"||!x||x==="."||x===".."||/[<>:"/\\|?*\x00-\x1f]/.test(x)||/[. ]$/.test(x)||/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i.test(x))throw Error("Unsafe flat filename: "+x);
  return x;
}
async function regular(p){
  const s=await fs.lstat(p);
  if(!s.isFile()||s.isSymbolicLink())throw Error("Expected regular file: "+p);
  return s;
}
async function readStable(p){
  const a=await regular(p),b=await fs.readFile(p),c=await regular(p);
  if(a.size!==b.length||a.size!==c.size||a.mtimeMs!==c.mtimeMs||a.ctimeMs!==c.ctimeMs||a.ino!==c.ino)throw Error("Source changed during read: "+p);
  return b;
}
async function write(p,b){await fs.writeFile(p,b,{flag:"wx"})}
async function list(dir){
  const items=await fs.readdir(dir,{withFileTypes:true}),map=new Map();
  for(const e of items){
    const key=e.name.toLowerCase();
    if(map.has(key))throw Error("Case-insensitive name collision: "+e.name);
    map.set(key,e);
  }
  return map;
}
function findFile(map,dir,n){
  const e=map.get(n.toLowerCase());
  if(!e)return null;
  if(!e.isFile()||e.isSymbolicLink())throw Error("Not a regular file: "+e.name);
  return path.join(dir,e.name);
}
function readTags(bytes){
  const text=decoder.decode(bytes).trim();
  if(/[\r\n]/.test(text))throw Error("Multiline captions need separate review");
  return text.split(",").map(norm).filter(Boolean);
}
function helper(python,args){
  const p=spawnSync(python,[fileURLToPath(new URL("./augment.py",import.meta.url)),...args],{encoding:"utf8",windowsHide:true,maxBuffer:8*1024*1024});
  if(p.error)throw p.error;
  if(p.status!==0)throw Error("Image preparation failed: "+(p.stderr||p.stdout||String(p.status)).trim());
  return JSON.parse(p.stdout);
}
export async function prepareDataset(sourceDir,input,outputDir,options={}){
  const mode=options.mode??"photometric",python=options.python??"python";
  if(!["photometric","geometric","flip","control"].includes(mode))throw Error("Mode must be photometric, geometric, reviewed flip, or explicit control");
  const photometric=options.photometric??{exposure:true,contrast:true};
  if(mode==="photometric"&&(!photometric||typeof photometric.exposure!=="boolean"||typeof photometric.contrast!=="boolean"||(!photometric.exposure&&!photometric.contrast)))throw Error("Select at least one photometric operation");
  const autoProtect=mode==="geometric"&&options.autoProtect===true;
  if((mode==="flip"||autoProtect)&&!options.textModel)throw Error("Reviewed flip or automatic region protection requires explicit pinned text model");
  const textModel=(mode==="flip"||autoProtect)?await fs.realpath(options.textModel):null;
  const samModel=autoProtect&&options.samModel?await fs.realpath(options.samModel):null;
  const src=await fs.realpath(sourceDir),parent=await fs.realpath(path.dirname(path.resolve(outputDir))),dest=path.join(parent,name(path.basename(path.resolve(outputDir))));
  if(inside(src,dest)||inside(dest,src))throw Error("Output must be separate from source");
  if(await exists(dest))throw Error("Output already exists");
  if(!Array.isArray(input.images))throw Error("Reviewed images array required");
  const root=await list(src),maskDir=path.join(src,"masks"),hasMasks=await exists(maskDir);
  if(hasMasks&&(!(await fs.lstat(maskDir)).isDirectory()||(await fs.lstat(maskDir)).isSymbolicLink()))throw Error("Invalid masks directory");
  const masks=hasMasks?await list(maskDir):new Map();
  // This prototype accepts a single flat image folder, not paired/reference datasets.
  // Reject nested training folders rather than silently dropping their images.
  for(const e of root.values())if(e.isSymbolicLink()||e.isDirectory()&&e.name!=="masks")throw Error("Unsupported nested directory or symlink: "+e.name);
  const actual=[...root.values()].filter(e=>IMAGE_EXT.has(path.extname(e.name).toLowerCase())&&!/-masklabel$/i.test(stem(e.name)));
  const seen=new Set(),seenStem=new Set(),sources=new Map();
  for(const r of input.images){
    const id=name(r.id),key=id.toLowerCase(),base=stem(id).toLowerCase();
    if(!IMAGE_EXT.has(path.extname(id).toLowerCase())||/-masklabel$/i.test(stem(id)))throw Error("Not a source image: "+id);
    if(seen.has(key)||seenStem.has(base))throw Error("Duplicate image/stem: "+id);
    seen.add(key);seenStem.add(base);
    const image=findFile(root,src,id);
    if(!image||path.basename(image)!==id)throw Error("Manifest image missing or casing differs: "+id);
    const split=r.split??"train";
    if(!["train","holdout","excluded"].includes(split))throw Error("Invalid split");
    if(split==="excluded"){sources.set(id,{r,split,image});continue}
    const caption=findFile(root,src,stem(id)+".txt");
    if(!caption)throw Error("Missing caption: "+id);
    const bytes=await readStable(caption);
    if(split==="train"){
      if(!Array.isArray(r.tags)||JSON.stringify(readTags(bytes))!==JSON.stringify(r.tags.map(norm)))throw Error("Reviewed tags no longer match caption: "+id);
    }
    const a=findFile(root,src,maskName(id)),b=findFile(masks,maskDir,maskName(id));
    if(a&&b)throw Error("Ambiguous mask: "+id);
    sources.set(id,{r,split,image,caption,captionBytes:bytes,mask:a??b});
  }
  for(const e of actual)if(!seen.has(e.name.toLowerCase()))throw Error("Image missing from reviewed manifest: "+e.name);
  // No unapproved photometric transform; ordinary control is explicit.
  const effective={...input,images:input.images.map(r=>({...r,eligible:r.eligible===true&&(mode==="control"||(mode==="geometric"?!!r.geometryApproved:mode==="flip"?!!r.flipApproved&&r.flipApproved.textFreeReviewed===true&&r.flipApproved.mirrorSafeReviewed===true&&!r.tags.some(t=>/\b(text|signature|watermark|logo|lettering|left|right|asymmetr\w*|writing|speech bubble)\b/i.test(norm(t))):r.photometricApproved===true))}))};
  // Scan before allocation: reject text-positive/unknown flip sources rather
  // than abort the whole export after selecting them. Revalidate selected
  // copied images at materialization. Geometry adds automatic regions to
  // the reviewer-approved set, never removes one.
  const reviewEvidence=new Map();
  if(textModel){
    const eligible=effective.images.filter(r=>r.eligible&&(r.split??"train")==="train");
    if(eligible.length){
      const jobs=eligible.map(r=>({id:r.id,source:sources.get(r.id).image,mask:sources.get(r.id).mask,
          targetPrompts:autoProtect?(r.geometryApproved.targetPrompts??[]):[]}));
      const call=spawnSync(python,[fileURLToPath(new URL("./text_detector.py",import.meta.url)),textModel,"-","-",...(samModel?[samModel]:[])],
        {input:JSON.stringify(jobs),encoding:"utf8",windowsHide:true,maxBuffer:64*1024*1024});
      if(call.error)throw call.error;
      if(call.status!==0)throw Error("Text/region scan failed: "+(call.stderr||call.stdout));
      const scanned=JSON.parse(call.stdout);
      if(scanned.schema!=="tcr-text-region-review-v1"||scanned.records.length!==jobs.length)throw Error("Incomplete scan");
      for(const r of scanned.records){if(reviewEvidence.has(r.id)||!sources.has(r.id))throw Error("Invalid scan identity");reviewEvidence.set(r.id,r)}
      for(const r of eligible){
        const e=reviewEvidence.get(r.id),approval=mode==="flip"?r.flipApproved:r.geometryApproved;
        if(!e||e.text.imageSha256!==approval.imageSha256||e.maskSha256!==(approval.maskSha256??null))throw Error("Stale or missing augmentation approval: "+r.id);
        if(mode==="flip"){
          if(e.text.status!=="clear"||e.text.regions.length){r.eligible=false;e.decision="flip-blocked"}
          else e.decision="reviewed-flip-eligible";
        }else{
          if(!["clear","text"].includes(e.text.status)||e.suggestedRegions.some(b=>b[0]===0&&b[1]===0&&b[2]===1&&b[3]===1)){
            r.eligible=false;e.decision="geometry-blocked";
          }else{
            e.decision="geometry-regions-protected";
            r.geometryApproved={...approval,regions:[...approval.regions,...e.suggestedRegions]};
          }
        }
      }
    }
  }
  const effectiveById=new Map(effective.images.map(r=>[r.id,r]));
  const plan=planTCR(effective,options.plan??{});
  const schedule=captionSchedule(effective,plan,{epochs:options.epochs??8,seed:options.seed??42});
  const unified=options.suppression===undefined?null:unifiedSchedule(effective,plan,{
    ...options.suppression,epochs:schedule.epochs,seed:schedule.seed});
  // The unified pool's base text must agree with the ordinary caption file.
  // Don't silently canonicalize original text (which can change conditioning).
  if(unified)for(const e of unified.entries)if(e.kind==="original"){
    const source=sources.get(e.source);
    if(decoder.decode(source.captionBytes).trim()!==e.variants[0].caption)
      throw Error("Unified pool requires exact reviewed caption text: "+e.source);
  }
  const filenames=new Map(),variants=[];
  for(const [i,a] of plan.additions.entries()){
    const id=schedule.snapshots[0].entries[i].id,orig=sources.get(a.source);
    const base="__"+id;
    if(seenStem.has(base.toLowerCase()))throw Error("Variant name collides with source: "+base);
    seenStem.add(base.toLowerCase());
    const image=base+(mode==="control"?path.extname(orig.r.id).toLowerCase():".png");
    filenames.set(id,{image,caption:base+".txt",source:a.source});
    variants.push({id,source:a.source,target:a.target,image,caption:base+".txt",mask:orig.mask?base+"-masklabel.png":null});
  }
  await fs.mkdir(dest); // Exclusive reservation. No overwrites, READY only after successful completion.
  try{
    const train=path.join(dest,"train"),held=path.join(dest,"holdout"),meta=path.join(dest,"tcr");
    await fs.mkdir(train);await fs.mkdir(meta);
    if([...sources.values()].some(x=>x.split==="holdout"))await fs.mkdir(held);
    const originals=[],jobs=[];
    for(const [id,x] of sources){
      if(x.split==="excluded")continue;
      const folder=x.split==="holdout"?held:train;
      const ib=await readStable(x.image),cb=await readStable(x.caption);
      if(!cb.equals(x.captionBytes))throw Error("Caption changed after review: "+id);
      await write(path.join(folder,id),ib);await write(path.join(folder,stem(id)+".txt"),cb);
      let mask=null;
      if(x.mask){const mb=await readStable(x.mask);await write(path.join(folder,maskName(id)),mb);mask={file:maskName(id),sha256:sha(mb)}}
      originals.push({source:id,split:x.split,group:x.r.group??id,imageSha256:sha(ib),captionSha256:sha(cb),mask});
    }
    for(const [i,v] of variants.entries()){
      const a=schedule.snapshots[0].entries[i],x=sources.get(v.source);
      const source=path.join(train,v.source),target=path.join(train,v.image);
      if(mode==="control")await fs.copyFile(source,target,1); // COPYFILE_EXCL
      else {
        const job={source,target,index:i,seed:options.seed??42,mode};
        if(mode==="photometric")job.photometric=photometric;
        if(mode==="geometric"||mode==="flip"){
          const reviewed=effectiveById.get(v.source);
          job.approval=mode==="flip"?reviewed.flipApproved:reviewed.geometryApproved;
          if(mode==="flip")job.textModel=textModel;
          if(v.mask){job.maskSource=path.join(train,maskName(v.source));job.maskTarget=path.join(train,v.mask)}
        }
        jobs.push(job);
      }
      await write(path.join(train,v.caption),a.caption+"\n");
      if(v.mask&&mode!=="geometric"&&mode!=="flip")await fs.copyFile(path.join(train,maskName(v.source)),path.join(train,v.mask),1);
      if(mode==="control")v.augmentation={mode:"control",flip:false};
    }
    if(jobs.length){
      const jobfile=path.join(meta,"augmentation-jobs.json");
      await write(jobfile,json(jobs));
      const outcomes=helper(python,[jobfile]);
      if(!Array.isArray(outcomes)||outcomes.length!==jobs.length)throw Error("Incomplete augmentation results");
      for(const x of outcomes){if(!variants[x.index]||variants[x.index].augmentation||x.mode!==mode||x.flip!==(mode==="flip"))throw Error("Invalid augmentation result");variants[x.index].augmentation=x;}
      // Absolute temporary paths are not needed in the portable review manifest.
      await fs.unlink(jobfile);
    }
    for(const v of variants){
      if(!v.augmentation)throw Error("Missing augmentation provenance");
      v.imageSha256=sha(await readStable(path.join(train,v.image)));
      v.captionSha256=sha(await readStable(path.join(train,v.caption)));
      if(v.mask)v.maskSha256=sha(await readStable(path.join(train,v.mask)));
    }
    await write(path.join(meta,"plan.json"),json(plan));
    await write(path.join(meta,"caption-schedule.json"),json(schedule));
    if(unified)await write(path.join(meta,"unified-pool.json"),json(unified));
    if(reviewEvidence.size)await write(path.join(meta,"augmentation-review.json"),json({schema:"tcr-augmentation-review-v1",records:[...reviewEvidence.values()]}));
    const manifest={schema:"tcr-prepared-v1",mode,automaticProtection:autoProtect,
      augmentationReview:reviewEvidence.size?{file:"augmentation-review.json",sha256:sha(await readStable(path.join(meta,"augmentation-review.json"))),blocked:[...reviewEvidence.values()].filter(e=>e.decision.endsWith("-blocked")).length}:null,unifiedPool:unified?"unified-pool.json":null,baseline:originals.filter(x=>x.split==="train").length,holdout:originals.filter(x=>x.split==="holdout").length,added:variants.length,epochs:schedule.epochs,seed:schedule.seed,originals,variants,limitations:["Select train folder as ordinary dataset, or opt into the separately qualified exact-schedule research pilot.","Prepared counts are not measured runtime sampling.","Photometric mode uses approved mild brightness/contrast. Geometry mode requires content-hash-bound reviewer regions, valid-content crop and aligned mask transforms. Reviewed flip requires fresh negative detection and explicit mirror-safety review.","Control mode copies original pixels intentionally for ablation.","Schedule is a review plan, not a live update mechanism.","No duplicate detector or paired/reference dataset support; detector recall not yet qualified; geometry supports reviewed aligned grayscale masks only."]};
    await write(path.join(meta,"manifest.json"),json(manifest));
    await write(path.join(dest,"READY.json"),json({schema:"tcr-ready-v1",manifestSha256:sha(await readStable(path.join(meta,"manifest.json"))),planSha256:sha(await readStable(path.join(meta,"plan.json"))),scheduleSha256:sha(await readStable(path.join(meta,"caption-schedule.json"))),...(unified?{unifiedSha256:sha(await readStable(path.join(meta,"unified-pool.json")))}:{})}));
    return manifest;
  }catch(e){await fs.rm(dest,{recursive:true,force:true});throw e}
}
// Preview a single boundary. No mutation of the prepared or active training dataset.
export async function previewRefresh(preparedDir,fromEpoch,outputFile){
  const root=await fs.realpath(preparedDir),meta=path.join(root,"tcr"),train=path.join(root,"train");
  const ready=JSON.parse(await readStable(path.join(root,"READY.json")));
  if(ready.schema!=="tcr-ready-v1")throw Error("Incomplete or unsupported export");
  const mb=await readStable(path.join(meta,"manifest.json")),sb=await readStable(path.join(meta,"caption-schedule.json")),pb=await readStable(path.join(meta,"plan.json"));
  if(sha(mb)!==ready.manifestSha256||sha(sb)!==ready.scheduleSha256||sha(pb)!==ready.planSha256)throw Error("Prepared metadata changed");
  const m=JSON.parse(mb),s=JSON.parse(sb);
  if(!Number.isSafeInteger(fromEpoch)||fromEpoch<1||fromEpoch>=s.epochs)throw Error("Invalid epoch boundary");
  const prev=s.snapshots[fromEpoch-1],next=s.snapshots[fromEpoch],byId=new Map(m.variants.map(x=>[x.id,x]));
  const changes=[];
  for(const [i,a] of prev.entries.entries()){
    const b=next.entries[i],v=byId.get(a.id);
    if(!v||a.id!==b.id||a.source!==v.source||b.source!==v.source||a.target!==b.target)throw Error("Inconsistent schedule");
    const file=name(v.caption);
    if(file!=="__"+a.id+".txt")throw Error("Unexpected derived caption name");
    const current=await readStable(path.join(train,file)),before=Buffer.from(a.caption+"\n"),after=Buffer.from(b.caption+"\n");
    if(!current.equals(before))throw Error("Current caption does not match expected epoch: "+file);
    if(!before.equals(after))changes.push({file,beforeSha256:sha(before),afterSha256:sha(after),before:a.caption,after:b.caption});
  }
  const out=path.resolve(outputFile),outParent=await fs.realpath(path.dirname(out)),safeOut=path.join(outParent,name(path.basename(out)));
  if(inside(root,safeOut))throw Error("Review patch must be outside prepared dataset");
  const patch={schema:"tcr-refresh-preview-v1",mode:"review-only",fromEpoch,toEpoch:fromEpoch+1,manifestSha256:ready.manifestSha256,changes};
  await write(safeOut,json(patch));
  return patch;
}
