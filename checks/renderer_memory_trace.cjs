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
  if (typeof v === "number") return Number.isSafeInteger(v) && v >= 0 ? v.toString(16) : null;
  if (typeof v !== "string" || !/^(?:0x)?[0-9a-f]+$/i.test(v)) return null;
  try {return BigInt("0x"+v.replace(/^0x/i,"")).toString(16);} catch {return null;}
}
const scopeId = e => guid(e.id2?.local ?? e.id2?.global ?? e.id);
const allocatorEvent = e => e.ph === "v" && e.args?.dumps?.level_of_detail === "detailed" &&
  Number.isFinite(e.ts) && e.args.dumps.allocators && typeof e.args.dumps.allocators === "object";
function isMemoryTraceEvent(e) {
  return e.args?.dumps || ["GlobalMemoryDump","ProcessMemoryDump"].includes(e.name);
}
function spans(events, name) {
  const groups = new Map();
  for (const e of events) {
    if (e.name !== name || !Number.isSafeInteger(e.pid) || !Number.isFinite(e.ts) || !["b","e"].includes(e.ph)) continue;
    const id = scopeId(e);
    if (id === null || (e.ph === "b" && guid(e.args?.dump_guid) !== id)) continue;
    const k = e.pid + ":" + id;
    if (!groups.has(k)) groups.set(k,{id,pid:e.pid,b:[],e:[]});
    groups.get(k)[e.ph].push(e);
  }
  return [...groups.values()].filter(g=>g.b.length===1 && g.e.length===1 && g.b[0].ts<=g.e[0].ts)
    .map(g=>({id:g.id,pid:g.pid,start:g.b[0].ts,end:g.e[0].ts,args:g.b[0].args}));
}
function summarize(events, samples) {
  const globalSpans = spans(events,"GlobalMemoryDump");
  const processSpans = spans(events,"ProcessMemoryDump");
  const detailed = events.filter(allocatorEvent);
  const sampleIds = new Map();
  for (const s of samples) {
    const id = guid(s.memoryDump?.dumpGuid);
    if (id !== null) sampleIds.set(id,(sampleIds.get(id)||0)+1);
  }
  const rows = [], unmatched = [];
  let matchedSamples = 0;
  for (const s of samples) {
    const id = guid(s.memoryDump?.dumpGuid);
    const pids = new Set(s.processes?.renderer?.pids || []);
    const browser = new Set(s.processes?.browser?.pids || []);
    const fail = (reason,pid=null)=>unmatched.push({phase:s.phase,tick:s.tick,dumpGuid:id,pid,reason});
    if (id === null || !s.memoryDump?.success || !pids.size || browser.size!==1) {
      fail("missing accepted dump or unique browser/renderer identity");
      continue;
    }
    if (sampleIds.get(id)!==1) { fail("duplicate CDP dump GUID across snapshots"); continue; }
    const windows = globalSpans.filter(g=>g.id===id && browser.has(g.pid) &&
      g.args.dump_type==="explicitly_triggered" && g.args.level_of_detail==="detailed" && g.args.success===true);
    if (windows.length!==1) { fail("missing or ambiguous explicit detailed global dump span"); continue; }
    const [window] = windows;
    // Exported Perfetto per-process allocator event IDs can be synthetic
    // sequence numbers, unlike the exact CDP GUID on the explicit global and
    // process spans. The events are emitted after the process dump ends,
    // but before its global aggregation ends. Never join by the event ID or
    // guess by sample order: background dumps may consume extra CDP GUIDs.
    const sampleRows = [];
    for (const pid of pids) {
      const process = processSpans.filter(g=>g.id===id && g.pid===pid && g.start>=window.start && g.end<=window.end);
      if (process.length!==1) { fail("missing or ambiguous renderer process dump span",pid); continue; }
      const matching = detailed.filter(e=>e.pid===pid && e.ts>=process[0].end && e.ts<=window.end &&
        !globalSpans.some(g=>g!==window && g.args.level_of_detail==="detailed" && e.ts>=g.start && e.ts<=g.end));
      if (matching.length!==1) { fail("missing or ambiguous detailed renderer allocator event",pid); continue; }
      const [e] = matching;
      const allocators = Object.entries(e.args.dumps.allocators).map(([name,node])=>({
        name,sizeMiB:mib(bytes(node?.attrs?.size)),effectiveMiB:mib(bytes(node?.attrs?.effective_size)),
        allocatedObjectsMiB:mib(bytes(node?.attrs?.allocated_objects_size)),
      })).filter(x=>x.sizeMiB!==null||x.effectiveMiB!==null||x.allocatedObjectsMiB!==null);
      if (!allocators.length) { fail("renderer event had no usable byte counters",pid); continue; }
      const order = x=>x.effectiveMiB??x.sizeMiB??x.allocatedObjectsMiB??0;
      const roots = allocators.filter(x=>!x.name.includes("/")).sort((a,b)=>order(b)-order(a));
      const details = allocators.filter(x=>/partition_alloc|blink|skia|discardable|image|v8|malloc|gpu|cc\//i.test(x.name))
        .sort((a,b)=>order(b)-order(a)).slice(0,35);
      sampleRows.push({phase:s.phase,tick:s.tick,pid:e.pid,dumpGuid:id,traceId:scopeId(e),traceTimestamp:e.ts,
        rssMiB:s.processes.renderer.rssMiB,allocatorCount:allocators.length,roots,details});
    }
    rows.push(...sampleRows);
    if (sampleRows.length===pids.size) matchedSamples++;
  }
  return {sampleCount:samples.length,matchedSamples,unmatched,rows,
    note:"Allocator rows overlap and are not additive. Missing categories are not zero; live object sizes, committed slots and RSS have different meanings."};
}
module.exports={summarize,isMemoryTraceEvent};
if(require.main===module){
  const span=(name,pid,id,start,end,args)=>[
    {name,pid,id2:{local:id},ph:"b",ts:start,args:{dump_guid:id,...args}},
    {name,pid,id2:{local:id},ph:"e",ts:end,args:{}}
  ];
  const alloc={pid:123,id:"0x0",ts:140,ph:"v",args:{dumps:{level_of_detail:"detailed",allocators:{"partition_alloc":{attrs:{size:{units:"bytes",value:"100000"}}},"partition_alloc/x":{attrs:{effective_size:{units:"bytes",value:"200000"},allocated_objects_size:{units:"bytes",value:"80000"}}}}}}};
  const s={phase:"x",tick:1,memoryDump:{success:true,dumpGuid:"0x0a"},processes:{browser:{pids:[321]},renderer:{pids:[123],rssMiB:100}}};
  const g=span("GlobalMemoryDump",321,"0xa",100,150,{dump_type:"explicitly_triggered",level_of_detail:"detailed",success:true});
  const p=span("ProcessMemoryDump",123,"0xa",110,130);
  const all=[alloc,...g,...p,{...alloc,id:"0xa",ts:180},{...alloc,pid:654}];
  const r=summarize(all,[s]);
  assert.equal(r.matchedSamples,1);assert.equal(r.unmatched.length,0);
  assert.equal(r.rows[0].traceId,"0");assert.equal(r.rows[0].roots[0].sizeMiB,1);
  assert.equal(r.rows[0].details.find(x=>x.name.endsWith("/x")).effectiveMiB,2);
  assert.equal(r.rows[0].details.find(x=>x.name.endsWith("/x")).allocatedObjectsMiB,.5);
  assert.equal(summarize([alloc,...p],[s]).matchedSamples,0);
  assert.equal(summarize(all,[s,{...s,phase:"y"}]).matchedSamples,0);
  assert.equal(summarize([alloc,...g],[s]).matchedSamples,0);
  assert.equal(summarize([...all,{...alloc,ts:142}],[s]).matchedSamples,0);
  assert.equal(summarize(all,[{...s,memoryDump:{...s.memoryDump,success:false}}]).matchedSamples,0);
  assert.equal(summarize(all,[{...s,processes:{...s.processes,renderer:{pids:[123,789]}}}]).matchedSamples,0);
  assert.equal(summarize([...all,...span("GlobalMemoryDump",321,"0x99",135,145,{level_of_detail:"detailed"})],[s]).matchedSamples,0);
  console.log("Native trace attribution parser checks passed");
}
