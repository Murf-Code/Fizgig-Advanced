"use strict";
// Chromium MemoryInfra reports nested allocator sizes. Parent and child rows
// overlap; never sum them or equate allocator size with resident process bytes.
const assert = require("node:assert/strict");
function bytes(attr) {
  if (!attr || attr.units !== "bytes") return null;
  const v = attr.value;
  if (typeof v === "number") return Number.isSafeInteger(v) && v >= 0 ? v : null;
  if (typeof v !== "string" || !/^(?:0x)?[0-9a-f]+$/i.test(v)) return null;
  const n = Number.parseInt(v,16); // MemoryInfra scalar strings are hexadecimal
  return Number.isSafeInteger(n) && n >= 0 ? n : null;
}
const mib = n => n === null ? null : Math.round(n/1048576*100)/100;
function guid(v) {
  if (typeof v !== "string" && typeof v !== "number") return null;
  if (!/^(?:0x)?[0-9a-f]+$/i.test(String(v))) return null;
  try {return BigInt("0x"+String(v).replace(/^0x/i,"")).toString(16);} catch {return null;}
}
function summarize(events, samples) {
  const rows = [];
  for (const s of samples) {
    const id = guid(s.memoryDump?.dumpGuid);
    const pids = new Set(s.processes?.renderer?.pids || []);
    if (!id || !s.memoryDump?.success || !pids.size) continue;
    const matching = events.filter(e=>pids.has(e.pid) &&
      guid(e.id ?? e.id2?.global ?? e.id2?.local)===id &&
      e.args?.dumps?.allocators && typeof e.args.dumps.allocators==="object");
    for (const e of matching) {
      const allocators = Object.entries(e.args.dumps.allocators).map(([name,node])=>({
        name,sizeMiB:mib(bytes(node?.attrs?.size)),effectiveMiB:mib(bytes(node?.attrs?.effective_size)),
        allocatedObjectsMiB:mib(bytes(node?.attrs?.allocated_objects_size)),
      })).filter(x=>x.sizeMiB!==null||x.effectiveMiB!==null||x.allocatedObjectsMiB!==null);
      if (!allocators.length) continue;
      const order = x=>x.effectiveMiB??x.sizeMiB??x.allocatedObjectsMiB??0;
      const roots = allocators.filter(x=>!x.name.includes("/")).sort((a,b)=>order(b)-order(a));
      const details = allocators.filter(x=>/partition_alloc|blink|skia|discardable|image|v8|malloc|gpu|cc\//i.test(x.name))
        .sort((a,b)=>order(b)-order(a)).slice(0,35);
      rows.push({phase:s.phase,tick:s.tick,pid:e.pid,dumpGuid:id,rssMiB:s.processes.renderer.rssMiB,
        allocatorCount:allocators.length,roots,details});
    }
  }
  return {sampleCount:samples.length,matchedSamples:new Set(rows.map(r=>r.dumpGuid)).size,
    rows,note:"Allocator rows overlap and are not additive. Missing categories are not zero; live object sizes, committed slots and RSS have different meanings."};
}
module.exports={summarize};
if(require.main===module){
  const e={pid:123,id:"0xa",args:{dumps:{allocators:{"partition_alloc":{attrs:{size:{units:"bytes",value:"100000"}}},"partition_alloc/x":{attrs:{effective_size:{units:"bytes",value:"200000"},allocated_objects_size:{units:"bytes",value:"80000"}}}}}}};
  const s={phase:"x",tick:1,memoryDump:{success:true,dumpGuid:"0x0a"},processes:{renderer:{pids:[123],rssMiB:100}}};
  const r=summarize([e,{...e,pid:321},{...e,id:"0xb"}],[s]);
  assert.equal(r.matchedSamples,1);assert.equal(r.rows[0].roots[0].sizeMiB,1);
  assert.equal(r.rows[0].details.find(x=>x.name.endsWith("/x")).effectiveMiB,2);
  assert.equal(r.rows[0].details.find(x=>x.name.endsWith("/x")).allocatedObjectsMiB,.5);
  assert.equal(summarize([],[s]).matchedSamples,0);
  console.log("Native trace attribution parser checks passed");
}
