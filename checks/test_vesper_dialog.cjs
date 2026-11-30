"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync("src/fizgig/web/static/index.html","utf8");
 // Check the shipped page, not just the dialog extracted below. A missing
 // script or syntax error must fail CI before the desktop can load it.
 for (const [i, match] of [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)].entries()) {
   const src = match[1].match(/\bsrc="\/([^"?]+)"/);
   const code = src ? fs.readFileSync("src/fizgig/web/static/" + src[1], "utf8") : match[2];
   assert(code.trim().length, "empty page script: " + (src?.[1] || i));
   new vm.Script(code, {filename: src?.[1] || "index.html:inline:" + i});
 }
 console.log("All shipped page scripts exist and parse");

const source = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(s=>s.includes("const queueBackwardSuite"));
assert(source, "matrix dialog script exists");
const els = new Map(), requests = [];
let dialog, response, focused;
class Element {
  constructor() { this.style={}; this.listeners={}; this.children=new Map(); }
  addEventListener(k,v) {this.listeners[k]=v;}
  setAttribute(k,v) {this[k]=v;}
  querySelector(k) {
    if (k.includes("data-closeout-remaining")) return null;
    if (!this.children.has(k)) {
      const child = new Element();
      if (k === "[data-vesper-short]") child.checked = true;
      this.children.set(k,child);
    }
    return this.children.get(k);
  }
  focus(){focused=this;}
  showModal(){this.open=true;}
  close(){this.open=false;this.listeners.close?.();}
  remove(){this.removed=true;}
}
const document={
  getElementById(id){if (!els.has(id)) els.set(id,new Element());return els.get(id);},
  createElement(tag){assert.equal(tag,"dialog");return new Element();},
  querySelector(){return {content:"test-token"};},
  body:{appendChild(el){dialog=el;}}
};
vm.runInNewContext(source,{
  document,
  alert(){throw Error("Native alert must not be used by Vesper");},
  confirm(){throw Error("Native confirm must not be used by Vesper");},
  fetch:async (url,options)=>{requests.push({url,...options});return response;}
});
const button=document.getElementById("btnGeometryVesper");
const folder=document.getElementById("imageFolder");
const open=()=>{button.listeners.click();assert(dialog.open);return dialog;};
(async()=>{
  folder.value="";
  let d=open();
  assert(d.className.includes("research-test"));
  assert(d.querySelector("[data-start]").disabled);
  assert(d.querySelector('[role="alert"]').textContent.includes("dataset"));
  d.querySelector("[data-cancel]").onclick();
  assert.equal(requests.length,0);
  assert.equal(focused,button);
  folder.value="different dataset";
  d=open();
  assert(d.innerHTML.includes("Vesper-ME — optimizer validation"));
  assert.equal(d.querySelector("[data-vesper-folder]").textContent,"Dataset: different dataset");
  assert.equal(d.style.background,"var(--bg-deep)");
  assert.equal(requests.length,0,"opening is not consent to queue");
  response={ok:false,json:async()=>({error:"missing validation cache"})};
  await d.querySelector("[data-start]").onclick();
  assert.equal(d.querySelector('[role="alert"]').textContent,"missing validation cache");
  assert.equal(d.querySelector("[data-start]").disabled,false);
  response={ok:true,json:async()=>({ok:true,count:3,output_dir:"new-report"})};
  await d.querySelector("[data-start]").onclick();
  assert.equal(requests.length,2);
  assert.equal(requests[1].url,"/api/queue/geometry-vesper");
  assert.equal(JSON.parse(requests[1].body).image_folder,"different dataset");
  assert.equal(JSON.parse(requests[1].body).short,true);
  assert(d.querySelector('[role="status"]').textContent.includes("3 arms queued"));
  assert(d.querySelector('[role="status"]').textContent.includes("new-report"));
  assert(d.querySelector("[data-start]").disabled);
  d.querySelector("[data-cancel]").onclick();
  assert.equal(focused,button);
  d=open();
  d.querySelector("[data-vesper-short]").checked=false;
  d.querySelector("[data-vesper-short]").listeners.change();
  response={ok:true,json:async()=>({ok:true,count:4,output_dir:"full-report"})};
  await d.querySelector("[data-start]").onclick();
  assert.equal(JSON.parse(requests[2].body).short,false);
  assert(d.querySelector('[role="status"]').textContent.includes("4 arms queued"));
  d.querySelector("[data-cancel]").onclick();
  d=open();
  d.querySelector("[data-vesper-trace]").checked=true;
  d.querySelector("[data-vesper-trace]").listeners.change();
  assert(d.querySelector("[data-suite-summary]").textContent.includes("24 total updates"));
  response={ok:true,json:async()=>({ok:true,count:3,output_dir:"trace-report"})};
  await d.querySelector("[data-start]").onclick();
  assert.equal(JSON.parse(requests[3].body).trace,true);
  assert.equal(JSON.parse(requests[3].body).short,true);
  d.querySelector("[data-cancel]").onclick();
  d=open();
  d.querySelector("[data-vesper-block27]").checked=true;
  d.querySelector("[data-vesper-block27]").listeners.change();
  assert(d.querySelector("[data-suite-summary]").textContent.includes("0 optimizer updates"));
  assert(d.querySelector("[data-vesper-trace]").disabled);
  response={ok:true,json:async()=>({ok:true,count:1,output_dir:"block27-report"})};
  await d.querySelector("[data-start]").onclick();
  assert.equal(JSON.parse(requests[4].body).block27,true);
  assert(d.querySelector('[role="status"]').textContent.includes("1 arms queued"));
  d.querySelector("[data-cancel]").onclick();
  console.log("Vesper themed dialog: cancel, missing dataset, error, retry, success, focus and duplicate submission guards passed");
})().catch(e=>{console.error(e);process.exitCode=1;});
