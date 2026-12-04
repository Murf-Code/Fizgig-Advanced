// Read the actual browser math; no external dependencies, no training or GPU.
const assert = require("node:assert/strict");
const fs = require("node:fs"), vm = require("node:vm"), path = require("node:path");
const source = fs.readFileSync(path.join(__dirname, "../src/fizgig/web/static/app.js"), "utf8");
const math = source.split("// TIMESTEP_MAP_MATH_BEGIN")[1].split("// TIMESTEP_MAP_MATH_END")[0];
const draw = vm.runInNewContext(math + "\ntimestepMapDistribution");
const base = {kind:"flow", window:true, native_shift:1, bucket_step:16,
  shift:{default:1, detail:.4, balanced:1, composition:2.5}, width:{default:1, detail:1, balanced:1.6, composition:1}};
const check = r => {
  assert.equal(r.error, undefined);
  for (const a of [r.selected,r.baseline,r.shares]) {
    assert.ok(a.every(x=>Number.isFinite(x)&&x>=0));
    assert.ok(Math.abs(a.reduce((x,y)=>x+y,0)-1)<1e-10);
  }
};
const mean = a=>a.reduce((s,v,i)=>s+v*(i+.5)/20,0);
const run=(spec,focus,v={})=>draw(spec,{TIMESTEP_SPREAD:focus,...v});
for (const spec of [base,{...base,native_shift:6.93},{...base,kind:"ddpm"},
  {...base,dynamic:{base_tokens:256,base_mu:.5,max_tokens:6400,max_mu:1.15,pixels_per_token_side:16}}]) {
  const d=run(spec,"Model default"), l=run(spec,"Detail (clean end)"), r=run(spec,"Composition (noisy end)");
  [d,l,r].forEach(check);
  assert.ok(mean(l.selected)<mean(d.selected)&&mean(d.selected)<mean(r.selected));
  assert.deepEqual(d.selected,d.baseline);
  const narrow=run(spec,"Detail",{MIN_TIMESTEP:200,MAX_TIMESTEP:600}); check(narrow);
  assert.ok(narrow.selected.slice(0,4).every(v=>v===0));
  assert.ok(narrow.selected.slice(12).every(v=>v===0));
}
const uniform=run({...base,kind:"ddpm"},"default"); check(uniform);
assert.ok(uniform.selected.every(v=>Math.abs(v-.05)<1e-10));
const b=run(base,"balanced"), d=run(base,"default");
assert.ok(b.selected[0]>d.selected[0]&&b.selected[19]>d.selected[19]);
assert.ok(run(base,"detail",{MIN_TIMESTEP:900,MAX_TIMESTEP:100}).error);
assert.ok(run(base,"detail",{MIN_TIMESTEP:"x"}).error);
const ft=run({...base,finetune_label:"Fine-tune"},"default",{FAMILY_KIND:"Fine-tune",MIN_TIMESTEP:900});
assert.equal(ft.lo,0);
const dyn={...base,dynamic:{base_tokens:256,base_mu:.5,max_tokens:6400,max_mu:1.15,pixels_per_token_side:16}};
assert.ok(mean(run(dyn,"default",{DATASET_MEGAPIXELS:1}).selected)>mean(run(dyn,"default",{DATASET_MEGAPIXELS:.25}).selected));
assert.ok(source.includes('buildTimestepMap(r.timestep_map)'));
assert.ok(source.includes('timestepMapKeys.includes(r.key)'));
assert.ok(source.includes('keys.some(k => timestepMapKeys.includes(k))'));
console.log("Timestep map: sampling distributions, windows, resolution, invalid inputs and UI wiring passed.");
