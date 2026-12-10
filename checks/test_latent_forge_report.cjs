const assert=require("node:assert/strict");
const {describe}=require("../src/fizgig/web/static/latent_forge_research.js");
const report={version:1,scope:"full-size synthetic execution only",status:"completed",
 device:"<test GPU>",precision:"int8",pixels:512,rank:4,block:24,streamed_blocks:28,ring_slots:2,
 load_peak_allocated:2**30,load_peak_reserved:2**31,
 cycles:[{cycle:1,accepted:false,seconds:2,peak_allocated:2**30,peak_reserved:2**31,
 transfers:{h2d_bytes:2**30,d2h_bytes:0}}]};
assert.match(describe(report),/correction rejected/);
assert.match(describe(report),/GPU: <test GPU>/);
assert.match(describe(report),/1\.00 GiB \/ 2\.00 GiB/);
assert.throws(()=>describe({...report,status:"failed"}));
assert.throws(()=>describe({...report,cycles:[]}));
assert.throws(()=>describe({...report,pixels:NaN}));
assert.throws(()=>describe({...report,cycles:[{...report.cycles[0],transfers:null}]}));
console.log("Latent Forge report viewer contract passed");
