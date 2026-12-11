const assert = require("node:assert/strict"), fs = require("node:fs"), path=require("node:path");
const dir=path.join(__dirname,"../src/fizgig/web/static");
const html=fs.readFileSync(path.join(dir,"index.html"),"utf8");
const input=html.match(/<input [^>]*id="stCompactMix"[^>]*>/)[0];
assert.match(input,/type="checkbox"/);
assert.doesNotMatch(input,/\bchecked\b/);
const js=fs.readFileSync(path.join(dir,"app.js"),"utf8");
const starts=js.indexOf("function studioSavedSay("), ends=js.indexOf("// ---- the preview kept in view",starts);
const el=(tag, props, ...children)=>({tag,props,children});
const nodes={stOut:{value:"target.safetensors"}, stCompactMix:{checked:false},
  stSaveMsg:{replaceChildren(n){this.child=n;}}};
const $=id=>nodes[id], calls=[];
const api=async (route,body)=>{calls.push({route,body});return {};};
const {studioSave,studioSavedSay}=new Function("S","$","api","el","studioState","studioSession","studioPoll",
  js.slice(starts,ends)+"; return {studioSave,studioSavedSay};")({st:{blocks:{}}},$,api,el,()=>({}),()=>42,()=>{});
(async()=>{
  await studioSave(false);
  nodes.stCompactMix.checked=true;
  await studioSave(true);
  assert.equal(calls[0].route,"/api/studio/save");
  assert.equal(calls[0].body.compact_mix,false);
  assert.equal(calls[1].body.compact_mix,true);
  assert.equal(calls[1].body.overwrite,true);
  studioSavedSay({out:"test.safetensors",summary:{mix_rank:{groups:2, from_max:8,to_max:4,min_energy:.9998}}});
  assert.match(nodes.stSaveMsg.child.props.text,/8 → 4.*99\.980%/);
  studioSavedSay({out:"test.safetensors",summary:{mix_rank:{}}});
  assert.match(nodes.stSaveMsg.child.props.text,/No eligible mix rank was reduced/);
  studioSavedSay({out:"test.safetensors",summary:{}});
  assert.doesNotMatch(nodes.stSaveMsg.child.props.text,/mix rank/);
})().catch(e=>{console.error(e); process.exitCode=1;});
