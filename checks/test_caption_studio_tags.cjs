const assert = require("node:assert/strict");
const T = require("../src/fizgig/web/static/caption_studio_tags.js");

assert.equal(T.kind("ohwx, portrait, long hair"), "tags");
// Single sentences can be prose, even without punctuation.
assert.equal(T.kind("A curious lion poses for a photograph at sunset."), "prose");
assert.equal(T.kind("A very long sentence without punctuation that describes a complex scene"), "prose");
assert.deepEqual(T.tags("A person smiles, while sitting in a café."), []);
assert.equal(T.kind("A curious lion poses for a photograph at sunset.","prose"), "prose");
assert.equal(T.kind("The bird rests in a tree. Then it flies into the garden."), "prose");
assert.equal(T.kind("The bird rests in a tree.\nThen it flies into the garden."), "prose");
assert.deepEqual(T.tags("The bird rests in a tree. Then it flies into the garden."),[]);
assert.equal(T.compose("First sentence, second sentence.", ["wrong"]), "wrong");
assert.equal(T.compose("First sentence, second sentence.", ["wrong"],"prose"), "First sentence, second sentence.");
const blueJayTags="digital art, bird, blue jay, standing, grass, flowers, green leaves, sunlight, forest, detailed, "+
  "realistic style, blue feathers, white feathers, black feathers, purple feathers, blue wings, white tail, "+
  "pink flowers, yellow flowers, white flowers, green grass, leaves in foreground, light from top right, "+
  'artist signature "MURF" in bottom right, colorful, nature, outdoors, daytime, bird looking to the right, '+
  "small bird, detailed feathers, blue and white pattern, blue and purple pattern, realistic texture, "+
  "soft light, floral background, forest floor, small flowers, green leaves, bird standing on grass.";
assert.equal(T.kind(blueJayTags),"tags");
assert.equal(T.tags(blueJayTags).length,40);
assert.equal(T.kind("bird, blue wings, grass., flowers, sunshine."),"tags");
assert.deepEqual(T.tags("lion; cosmic mane; blue", "tags", ";"), ["lion", "cosmic mane", "blue"]);
assert.equal(T.compose("lion; blue\nBright sunset", ["blue", "lion"], "tags", ";"), "blue; lion\nBright sunset");
assert.equal(T.search(["red hair", "blue eyes"], '"red hair" AND NOT "green eyes"'), true);
// Compiled filter must behave exactly like one-off evaluation while reusing the
// parsed query across thousands of images in the same dataset.
const compiled=T.compileSearch('("red hair" OR lion) AND NOT "green eyes"');
assert.equal(compiled(["red hair","blue eyes"]),true);
assert.equal(compiled(["lion","green eyes"]),false);
assert.equal(compiled(["Lion","blue eyes"]),true);
assert.equal(compiled(["pink hair"]),false);
assert.throws(()=>T.compileSearch("wolf AND ("),/Expected a tag|Missing closing parenthesis/);
assert.equal(T.search(["red hair", "blue eyes"], '("red hair" OR "black hair") AND blue'), false);
assert.equal(T.search(["red hair", "blue eyes"], '("red hair" OR "black hair") AND "blue eyes"'), true);
assert.equal(T.search(["red hair"], 'NOT missing AND red'), false);
assert.equal(T.search(["red hair"], 'NOT missing AND "red hair"'), true);
assert.equal(T.search(["red hair"], '"red hair" -green'), true);
assert.equal(T.search(["red hair"], '"red hair" AND (green OR blue)'), false);
assert.equal(T.search(["red hair"], 'RED'), false); // exact tags, not substrings
assert.throws(() => T.search([], 'red AND (blue'), /Missing closing parenthesis/);
assert.throws(() => T.search([], 'red OR'), /Expected a tag/);
assert.deepEqual(T.unique(["cat", "Cat", "lion"]), ["cat", "lion"]);
assert.equal(T.wildcards(["lion", "cat", "cat"]), "cat\nlion\n");
assert.deepEqual(T.order(["z", "a", "b"], {rule:"alpha"}), ["a", "b", "z"]);
assert.deepEqual(T.order(["z", "a", "b"], {rule:"reverse"}), ["b", "a", "z"]);
assert.deepEqual(T.order(["z", "a", "b"], {rule:"frequency",
  counts:new Map([["a",10],["z",1],["b",5]])}), ["a", "b", "z"]);
assert.deepEqual(T.order(["z", "a", "b"], {rule:"token-asc",
  tokens:new Map([["a",4],["z",1],["b",2]])}), ["z", "b", "a"]);
assert.deepEqual(T.order(["z", "a", "b"], {rule:"alpha",front:["b"],back:["z"]}),
  ["b", "a", "z"]);
assert.deepEqual(T.order(["z", "a", "b", "A"], {rule:"alpha"}), ["a", "b", "z"]);

assert.equal(T.captionWildcards(["lion, blue mane\nAt sunset", "lion, blue mane", ""]),
  "lion, blue mane At sunset\nlion, blue mane\n");
assert.equal(T.captionWildcards([]), "");


// Search index rows normalize once, then stop after the first eight ranked
// suggestions; this must preserve frequency ordering and exclusion of tags
// already assigned to the active image.
const rows=[
  ["Lion",42,"lion"],["fur",38,"fur"],["Blue fur",31,"blue fur"],
  ["feline",25,"feline"],["lioness",13,"lioness"],["lion cub",9,"lion cub"]
];
assert.deepEqual(T.findTagMatches(rows,"Li"),[
  rows[0],rows[3],rows[4],rows[5]]);
assert.deepEqual(T.findTagMatches(rows,"",null),rows);
assert.deepEqual(T.findTagMatches(rows,"fur",new Set(["fur"])),[rows[2]]);
assert.deepEqual(T.findTagMatches(rows,"lion",new Set(["lion"]),1),[rows[4]]);
const large=Array.from({length:10000},(_,i)=>["tag"+i,i,"tag"+i]);
assert.equal(T.findTagMatches(large,"tag",null,8).length,8);
assert.equal(T.findTagMatches(large,"tag9999",null,8)[0][0],"tag9999");
console.log("Caption Studio tag parsing and Boolean filter checks passed");

assert.equal(T.addFilter("", "red hair", "and"), '"red hair"');
assert.equal(T.addFilter("", "red hair", "not"), 'NOT "red hair"');
assert.equal(T.addFilter("", "red hair", "or"), '"red hair"');
const conjunct=T.addFilter('blue OR black', "red hair", "and");
assert.equal(T.search(["blue"],conjunct),false);
assert.equal(T.search(["blue","red hair"],conjunct),true);
assert.equal(T.search(["black","red hair"],conjunct),true);
const excluded=T.addFilter('blue OR black', "red hair", "not");
assert.equal(T.search(["blue"],excluded),true);
assert.equal(T.search(["blue","red hair"],excluded),false);
const disjunct=T.addFilter('blue AND black', "red hair", "or");
assert.equal(T.search(["red hair"],disjunct),true);
assert.equal(T.search(["blue"],disjunct),false);
assert.equal(T.search(["blue","black"],disjunct),true);
assert.throws(()=>T.addFilter("blue","red","invalid"),/Unknown filter mode/);


// Click-away and cross-list focus must never leave two tag sets armed for
// a later Delete action. The menu is exempt until its own action executes.
const mockTarget=klass=>({
  closest(selector) {
    return selector.split(",").some(s=>s.trim()==="."+klass)?this:null;
  },
});
assert.equal(T.tagSelectionScope(mockTarget("studio-image-tag")),"image");
assert.equal(T.tagSelectionScope(mockTarget("studio-inline-image-tag")),"image");
assert.equal(T.tagSelectionScope(mockTarget("studio-index-tag")),"all");
assert.equal(T.tagSelectionScope(mockTarget("studio-inline-tag-edit")),"all");
assert.equal(T.tagSelectionScope(mockTarget("studio-tag-context-menu")),"menu");
assert.equal(T.tagSelectionScope(mockTarget("studio-image-context-menu")),"menu");
assert.equal(T.tagSelectionScope(mockTarget("studio-tag-list")) ,null);
assert.equal(T.tagSelectionScope(null),null);
const imagePicked=new Set(["image tag"]);
const allPicked=new Set(["dataset tag"]);
assert.deepEqual(T.scopeTagSelections(imagePicked,allPicked,"menu"),
  {image:false,all:false});
assert.equal(imagePicked.size,1);
assert.equal(allPicked.size,1);
assert.deepEqual(T.scopeTagSelections(imagePicked,allPicked,"image"),
  {image:false,all:true});
assert.deepEqual([...imagePicked],["image tag"]);
assert.equal(allPicked.size,0,"selecting an image tag disarms All Tags Delete");
allPicked.add("dataset tag");
assert.deepEqual(T.scopeTagSelections(imagePicked,allPicked,"all"),
  {image:true,all:false});
assert.equal(imagePicked.size,0,"selecting All Tags disarms Image Tags Delete");
assert.deepEqual([...allPicked],["dataset tag"]);
imagePicked.add("another image tag");
assert.deepEqual(T.scopeTagSelections(imagePicked,allPicked,null),
  {image:true,all:true});
assert.equal(imagePicked.size,0,"clicking outside clears Image Tags");
assert.equal(allPicked.size,0,"clicking outside clears All Tags");

const vocab=new Set(["cute","lion","blue eyes","red hair"]);
assert.equal(T.naturalSearch("cute and lion",vocab),'"cute" AND "lion"');
assert.equal(T.naturalSearch("cute not blue eyes",vocab),'"cute" NOT "blue eyes"');
assert.equal(T.displaySearch('("cute") AND NOT "blue eyes"',vocab),"(cute) AND NOT blue eyes");
assert.equal(T.search(["cute","lion"],T.naturalSearch("cute and not blue eyes",vocab)),true);
assert.equal(T.search(["cute","blue eyes"],T.naturalSearch("cute and not blue eyes",vocab)),false);
assert.equal(T.search(["lion"],T.naturalSearch("cute or lion",vocab)),true);

assert.equal(T.kind("cat, blue eyes\nA cat sits. It looks left."),"tags");
assert.deepEqual(T.tags("cat, blue eyes\nA cat sits. It looks left."),["cat","blue eyes"]);

const indexed=T.datasetIndex(";");
indexed.add([["lion; blue; LION","tags"],["Lion; blue","auto"]]);
indexed.add([["First sentence. Second sentence.","auto"],["ignored; tags","prose"],["fox; watercolor","tags"]]);
assert.deepEqual(indexed.finish(),{sorted:[["lion",2],["blue",2],["fox",1],["watercolor",1]],vocabulary:["lion","blue","fox","watercolor"]});
console.log("Background dataset index uses exact existing tag parsing and per-image deduplication");

// All Tags follows the filtered rail by default; Dataset mode retains the
// release branch behavior. Exercise the actual renderer and cached index.
{
  const source=require("node:fs").readFileSync("src/fizgig/web/static/app.js","utf8");
  const start=source.indexOf("function studioTokens("),end=source.indexOf("function studioLiveSummary(",start);
  const sortStart=source.indexOf("  const sorted=[...",source.indexOf("const tokenNumber=tag=>"));
  const sortEnd=source.indexOf("  const searchableSorted=",sortStart);
  assert(start>=0&&end>start&&sortStart>=0&&sortEnd>sortStart);
  const S={cap:{items:Array.from({length:285},(_,i)=>({path:`${i}.jpg`,
    caption:i<22?"subject, Subject, worth checking":"subject, outside filter"}))}};
  const {studioTagFrequencies,studioAllTagsForImages,allTags}=new Function("S","CaptionStudioTags",
    source.slice(start,end)+"\nreturn {studioTagFrequencies,studioAllTagsForImages,allTags:(items,tagIndex,sorting,tokenNumber)=>{"+
    source.slice(sortStart,sortEnd)+"\nreturn sorted;}};")(S,T);
  const all=S.cap.items, full=studioTagFrequencies(all), tagIndex={sorted:full};
  const expected=[["subject",285],["outside filter",263],["worth checking",22]];
  const limited=all.filter(it=>T.compileSearch('"worth checking"')(T.tags(it.caption)));
  assert.equal(limited.length,22);
  const other=all.filter(it=>T.compileSearch('"outside filter"')(T.tags(it.caption)));
  assert.equal(other.length,263);
  assert.deepEqual(allTags(limited,tagIndex,"frequency"),[["subject",22],["worth checking",22]]);
  assert.deepEqual(allTags(other,tagIndex,"frequency"),[["outside filter",263],["subject",263]]);
  assert.deepEqual(allTags([],tagIndex,"frequency"),[]);
  const scoped=studioAllTagsForImages(limited,full);
  assert.equal(studioAllTagsForImages([...limited].reverse(),full),scoped);
  const changed=[...limited.slice(0,21),all[22]];
  assert.deepEqual(allTags(changed,tagIndex,"frequency"),[["subject",22],["worth checking",21],["outside filter",1]]);
  assert.deepEqual(allTags(all,tagIndex,"frequency"),expected);
  // Explicit Dataset scope preserves the release behavior and all sort modes.
  S.cap.studioAllTagsDataset=true;
  for(const items of [all,limited,[...limited].reverse(),other,all]){
    assert.deepEqual(allTags(items,tagIndex,"frequency"),expected);
    assert.deepEqual(allTags(items,tagIndex,"frequency-asc"),[...expected].reverse());
    assert.deepEqual(allTags(items,tagIndex,"alpha"),[expected[1],expected[0],expected[2]]);
  }
  const rows=allTags(limited,tagIndex,"frequency").map(([tag,count])=>[tag,count,tag.toLocaleLowerCase()]);
  assert.deepEqual(T.findTagMatches(rows,"outside"),[["outside filter",263,"outside filter"]]);
  assert.equal(T.findTagMatches(rows,"").length,3);
  // Actual caption edits still change the dataset index, unlike image filters.
  limited[0].caption="subject, just edited";
  S.cap.studioRevision=1;
  assert.deepEqual(allTags(limited,{sorted:studioTagFrequencies(all)},"frequency"),
    [["subject",285],["outside filter",263],["worth checking",21],["just edited",1]]);
  S.cap.studioAllTagsDataset=false;
  assert.deepEqual(allTags(limited,{sorted:studioTagFrequencies(all)},"frequency"),
    [["subject",22],["worth checking",21],["just edited",1]]);
  assert.deepEqual(full,expected,"sorting must not mutate the cached dataset index");
}

// All Tags virtual scroll must survive filter-driven rebuilds and gallery
// navigation. Exercise the real scroll capture, search and paint functions
// against a simulated viewport (including hidden/detached states).
{
  const fs=require("node:fs");
  const source=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
  const slice=(a,b)=>{const start=source.indexOf(a),end=source.indexOf(b,start);
    assert(start>=0&&end>start);return source.slice(start,end);};
  const state=slice("  let displayedTagQuery=null", "  const mountedTags=new Map();");
  const paint=slice("  const paintTagWindow=()=>", "  const queueTagWindow=()=>");
  const query=slice("  const tagRows=()=>", "  const scheduleTagRows=()=>");
  const rail=require("../src/fizgig/web/static/caption_thumb_rail.js");
  const make=new Function("S","ext","sorting","captionMapKey","CaptionStudioTags","CaptionThumbRail",
    "index","indexSearch","searchableSorted","getComputedStyle","window",
    'let matchedTagRows=[],tagRowHeight=29,tagEditing=null;'+state+
    'const mountedTags=new Map(),tagTop={style:{}},tagBottom={style:{}},tagCount={};'+
    'const createTagRow=position=>({position,style:{},remove(){}});const sorted=searchableSorted;'+
    paint+query+'return {tagRows,paintTagWindow,rememberTagScroll,tagCount,tagBottom,tagTop};');
  const S={cap:{}},rows=Array.from({length:1438},(_,i)=>["tag"+i,1,"tag"+i]);
  const mount=(folder="A",search="",sorting="frequency")=>{
    const index={isConnected:false,clientWidth:0,clientHeight:0,scrollTop:0,dataset:{}};
    const input={value:search},ranges=[];
    const viewport=make(S,".txt",sorting,ext=>folder+"|"+ext,T,
      {fixedWindow:rail.fixedWindow,reconcile:(host,mounted,start,end)=>ranges.push([start,end])},
      index,input,rows,()=>({getPropertyValue:()=>"13"}),{innerHeight:900});
    viewport.tagRows();
    const show=()=>{index.isConnected=true;index.clientWidth=300;index.clientHeight=300;viewport.paintTagWindow();};
    return {...viewport,index,input,ranges,show};
  };
  const first=mount();first.show();first.index.scrollTop=8700;first.rememberTagScroll();
  assert.equal(S.cap.studioAllTagScroll.row,300);
  const rebuilt=mount();rebuilt.rememberTagScroll(); // detached must not overwrite saved scroll
  assert.equal(S.cap.studioAllTagScroll.row,300);
  rebuilt.show();assert.equal(rebuilt.index.scrollTop,8700);
  assert.equal(rebuilt.ranges.at(-1)[0],292);
  assert.equal(rebuilt.tagCount.textContent,"1438 / 1438 Tags");
  rebuilt.index.clientHeight=0;rebuilt.index.scrollTop=0;rebuilt.rememberTagScroll();
  assert.equal(S.cap.studioAllTagScroll.row,300);
  const returning=mount();returning.show();assert.equal(returning.index.scrollTop,8700);
  const otherDataset=mount("B");otherDataset.show();assert.equal(otherDataset.index.scrollTop,0);
  const otherSort=mount("A","","alpha");otherSort.show();assert.equal(otherSort.index.scrollTop,0);
  S.cap.studioAllTagsDataset=true;
  const datasetScope=mount();datasetScope.show();assert.equal(datasetScope.index.scrollTop,0);
  S.cap.studioAllTagsDataset=false;
  returning.input.value="tag12";returning.tagRows();assert.equal(returning.index.scrollTop,0);
  returning.rememberTagScroll();
  assert.equal(S.cap.studioAllTagScroll.row,0);
  assert(source.includes("S.cap.studioStageDispose=()=>{\\n    rememberTagScroll();".replace("\\n","\n")));
  assert(source.includes("rememberTagScroll();\n    rememberConstellation();"));
}

// Shared Python/JavaScript classification contract and verbatim hybrid suffix.
for(const [raw,mode,delimiter,format,tags] of require("./annotation_format_cases.json")){
  assert.equal(T.format(raw,mode,delimiter),format,raw);
  assert.deepEqual(T.tags(raw,mode,delimiter),tags,raw);
  if(format==="hybrid")assert.equal(T.compose(raw,["new"],mode,delimiter),"new"+raw.match(/\r?\n[\s\S]*$/)[0]);
}
