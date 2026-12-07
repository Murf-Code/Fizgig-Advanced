const assert = require("node:assert/strict");
const fs = require("node:fs"), path=require("node:path");
const root=path.resolve(__dirname,"../src/fizgig/web/static");
const app=fs.readFileSync(path.join(root,"app.js"),"utf8");
const html=fs.readFileSync(path.join(root,"index.html"),"utf8");
const css=fs.readFileSync(path.join(root,"style.css"),"utf8");
new Function(app);
assert.ok(!html.includes('id="trainingProgressRing"'));
assert.ok(html.includes('id="trainingFlatProgress" role="progressbar"'));
assert.ok(html.includes('id="trainingProgressPercent"'));
assert.ok(html.includes('id="runBar"'));
assert.ok(app.includes('flat.setAttribute("aria-valuenow",String(percent))'));
assert.ok(css.includes('.training-flat-progress-row .run-bar > span { transform-origin:left center; }'));
assert.ok(!app.includes('class:"lg-compact-sub"'));
assert.ok(css.includes('transition:y 420ms'));
assert.ok(css.includes('prefers-reduced-motion:reduce'));
assert.ok(app.includes("graph?._disposeLoss?.()"));
assert.ok(app.includes("host._lossSignature === signature && graph"));
assert.ok(app.includes("host._lossData === d && graph"));
assert.ok(app.includes("box._perfChips || (box._perfChips = new Map())"));
const leaf={inert:false}, active={classList:{contains:()=>true}};
const document={hidden:false};
let reduced=false, calls=[];
const window={innerHeight:900,innerWidth:1200,matchMedia:()=>({matches:reduced})};
const node=(name)=>({name,isConnected:true,dataset:{},children:[],textContent:"",style:{},closest:()=>leaf,
  getClientRects:()=>[1],getBoundingClientRect:()=>({top:10,bottom:200,left:10,right:300}),
  animate(frames,options){calls.push({name,frames,options});return{cancel(){}}},querySelector:()=>null,querySelectorAll:()=>[]});
const start=app.indexOf("/* TRAINING_MOTION_BEGIN"),end=app.indexOf("/* TRAINING_MOTION_END");
let clock=0, frameId=0; const frames=new Map();
const raf=fn=>{frames.set(++frameId,fn);return frameId;};
const caf=id=>frames.delete(id);
const clip=svg=>svg._fgRevealRect;
const api=new Function("$","document","window","IntersectionObserver","performance","requestAnimationFrame","cancelAnimationFrame","trainingLossClip",app.slice(start,end)+"\nreturn {trainingMotionEntrance,trainingAnimate,trainingValue,trainingKeyedTiles,trainingMotionReset};")(()=>active,document,window,undefined,{now:()=>clock},raf,caf,clip);
const plot=node("plot"),bars=[node("bar0"),node("bar1"),node("bar2")];
plot.querySelector=()=>bars[0];plot.querySelectorAll=()=>bars;
leaf.inert=true;
assert.equal(api.trainingMotionEntrance(plot,"timestep"),false); assert.equal(calls.length,0);
leaf.inert=false;
assert.equal(api.trainingMotionEntrance(plot,"timestep"),true);
assert.deepEqual(calls.map(c=>c.options.delay),[0,12,24]);
assert.equal(api.trainingMotionEntrance(plot,"timestep"),false);
assert.equal(calls.length,3);
// Returning to the page replays the same mounted graph exactly once for this visit.
const lossHost={_lossRevealed:true,_categoryState:{seen:new Set(["Validation loss"])}};
const front={querySelectorAll:()=>[plot],querySelector:()=>lossHost};
api.trainingMotionReset(front);
assert.equal(plot._trainingEntered,false);
assert.equal(lossHost._lossRevealed,false);
assert.equal(lossHost._categoryState.seen.size,0);
assert.equal(api.trainingMotionEntrance(plot,"timestep"),true);
assert.equal(calls.length,6);
assert.equal(api.trainingMotionEntrance(plot,"timestep"),false);
assert.equal(calls.length,6);
// A previously drawn SVG reuses its original clip and restarts its CSS animation.
const clipEvents=[];
const classes={add(c){clipEvents.push("+"+c)},remove(c){clipEvents.push("-"+c)}};
let clipWidth;
const svg={_fgRevealRect:{setAttribute(k,v){assert.equal(k,"width");clipWidth=v;}},viewBox:{baseVal:{width:420}},classList:classes,getBoundingClientRect(){clipEvents.push("layout")}};
const chart=node("chart");chart.querySelector=()=>svg;
assert.equal(api.trainingMotionEntrance(chart,"loss"),true);
assert.deepEqual(clipEvents,["-fg-series-reveal","layout","+fg-series-reveal"]);
assert.equal(clipWidth,0);
const advance=ms=>{clock=ms;const pending=[...frames.values()];frames.clear();pending.forEach(f=>f(clock));};
advance(285);assert.ok(clipWidth>0&&clipWidth<420);
advance(525);assert.equal(clipWidth,420);assert.equal(chart._trainingReveal,null);
assert.equal(api.trainingMotionEntrance(chart,"loss"),false);
const memory=node("memory");memory._valid=false;
assert.equal(api.trainingMotionEntrance(memory,"memory"),false);
const progress=node("flat"),fill=node("fill");
fill.style.width="73%";progress.dataset.percent="73";progress.querySelector=()=>fill;
assert.equal(api.trainingMotionEntrance(progress,"progress"),true);
assert.equal(calls.at(-1).frames[1].transform,"scaleX(1)");
assert.equal(fill.style.width,"73%");
// Live values remain fully opaque and stationary even during simultaneous updates.
const before=calls.length;
for (const label of ["Epoch","Step","Steps left","Speed","Loss","Time left"]) {
  const metric=node(label);let text="1", writes=0;
  Object.defineProperty(metric,"textContent",{get:()=>text,set:v=>{text=v;writes++;}});
  assert.equal(api.trainingValue(metric,"1"),false);
  assert.equal(writes,0);
  assert.equal(api.trainingValue(metric,"2"),true);
  assert.equal(metric.textContent,"2");
  assert.equal(writes,1);
  assert.equal(api.trainingValue(metric,"2"),false);
  assert.equal(writes,1);
}
assert.equal(calls.length,before);
const value=node("loss");value.textContent="0.0939";
reduced=true;
api.trainingValue(value,"0.0888"); assert.equal(value.textContent,"0.0888"); assert.equal(calls.length,before);
assert.equal(api.trainingMotionEntrance(node("reduced"),"card"),false);
console.log("Training motion: visible-only entrances, stagger, per-visit replay guard, stable live values, progress and reduced-motion checks passed.");

assert.ok(css.includes(".tab-panel.active { animation:fg-page-enter 150ms ease-out; }"));
assert.ok(css.includes("--leaf-motion: 220ms"));
assert.ok(css.includes("animation:fg-leaf-enter 200ms"));
assert.ok(css.includes(".training-monitor-detail:not([hidden]) { animation:fg-detail-enter 150ms"));
assert.match(css,/prefers-reduced-motion:reduce\)\s*\{\s*\.tab-panel\.active,[\s\S]*?animation:none;/);

assert.ok(app.includes('if (was?.id !== "tab-training") trainingMotionVisit();'));
assert.ok(app.includes('if (typeof trainingMotionVisit === "function") trainingMotionVisit();'));
assert.ok(app.includes('svgHost._trainingEntered=true;'));

// Name, progress and status share one header instead of separate vertical rows.
{
 const header=html.slice(html.indexOf('class="card-title training-run-heading"'),html.indexOf('<div class="card-content">',html.indexOf('class="card-title training-run-heading"')));
 for(const id of ["runName","trainingFlatProgress","runBar","trainingProgressPercent","runCardBadge"])assert.ok(header.includes('id="'+id+'"'),id);
 assert.ok(css.includes('.training-flat-progress-row { display:flex; flex:1 1 140px;'));
 assert.ok(css.includes('@container training-leaf (max-width:480px)'));
}

// Only the waterfall is vertically mirrored; glyphs and the shared clock remain intact.
assert.match(css,/\.fg-signal-field\[data-signal-style="digital-waterfall"\] \.fg-signal-column\s*\{[^}]*flex-direction:column-reverse/);
assert.match(css,/\.fg-signal-field\.is-live \.fg-signal-column > span\s*\{[^}]*animation-direction:reverse/);
assert.match(css,/\.fg-signal-column\s*\{[^}]*flex-direction:column;/);

// The main waiting graph gives the mascot the full plot height and its own
// right-hand grid cell; status stays centered in the left cell.
assert.match(css,/\.fg-startup-combined \.fg-wait-content:has\(> \.fg-wait-pigeon\)\s*\{[^}]*inset:0;[^}]*grid-template-columns:repeat\(2,minmax\(0,1fr\)\)/);
assert.match(css,/\.fg-startup-combined \.fg-wait-pigeon\s*\{[^}]*grid-column:2;[^}]*height:100%; max-height:none/);
assert.match(css,/\.fg-startup-combined \.fg-wait-content:has\(> \.fg-wait-pigeon\) > \.fg-wait-message\s*\{[^}]*grid-column:1;[^}]*text-align:center/);
assert.match(css,/\.fg-pigeon-frame\s*\{[^}]*object-fit:contain/);

// The coffee is painted with ASCII glyphs on the existing pigeon frames,
// not a raster overlay or independently scheduled animation.
{
  const data=JSON.parse(fs.readFileSync(path.join(root,"pigeon-frames.json"),"utf8"));
  const source=app.slice(app.indexOf("const PIGEON_COFFEE_COLS="),app.indexOf("function trainingWaitingContent("));
  const coffee=new Function(source+"\nreturn {trainingCoffeeGlyphs,PIGEON_COFFEE_COLS};")();
  const frames=Array.from({length:8},(_,i)=>coffee.trainingCoffeeGlyphs(i,data.rows));
  const rim=data.rows-6;
  const stable=frames[0].filter(g=>g.y>=rim&&g.y!==rim+1);
  for(const glyphs of frames){
    assert.ok(glyphs.every(g=>g.x>=0&&g.x<coffee.PIGEON_COFFEE_COLS&&g.y>=0&&g.y<data.rows&&/^[\x20-\x7e]$/.test(g.ch)));
    assert.deepEqual(glyphs.filter(g=>g.y>=rim&&g.y!==rim+1),stable);
    assert.equal(glyphs.filter(g=>g.y===rim+3&&"#1".includes(g.ch)).map(g=>g.ch).join(""),"#1");
    assert.equal(Math.max(...glyphs.map(g=>g.y)),data.rows-1);
    assert.equal(glyphs.filter(g=>g.y<rim).length,6);
  }
  assert.equal(new Set(frames.map(g=>JSON.stringify(g.filter(p=>p.y<rim)))).size,8);
  assert.deepEqual(coffee.trainingCoffeeGlyphs(8,data.rows),frames[0]);
  assert.ok(app.includes("width:(cols+PIGEON_COFFEE_COLS)*12,height:rows*18"));
  assert.ok(app.includes("ctx.fillText(glyph.ch,glyph.x*12+6,glyph.y*18+9)"));
  console.log("ASCII coffee: grounded mug, #1, six rising steam glyphs and seamless eight-frame loop passed.");
}



// Every runtime startup route uses text frames. Preserve inline text before JS loads.
{
  const renderer=fs.readFileSync(path.join(root,"startup-pigeon.js"),"utf8");
  const startupCss=fs.readFileSync(path.join(root,"startup-pigeon.css"),"utf8");
  new Function(renderer);
  assert.ok(!fs.existsSync(path.join(root,"startup-pigeon.gif")));
  assert.ok(!html.includes("/startup-pigeon.gif"));
  assert.ok(html.includes('id="startupPigeon"'));
  assert.ok(!html.includes('class="boot-pigeon-fallback"'));
  assert.ok(html.includes('id="bootCoverText"'));
  assert.ok(html.includes('src="/startup-pigeon.js" async'));
  assert.ok(renderer.includes("ctx.fillText(ch,x*12+6,y*18+9)"));
  assert.ok(renderer.includes("prefers-reduced-motion") && startupCss.includes(".boot-pigeon-frame"));
}
