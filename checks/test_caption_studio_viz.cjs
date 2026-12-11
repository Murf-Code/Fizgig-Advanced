const assert = require("node:assert/strict");
const Viz = require("../src/fizgig/web/static/caption_studio_viz.js");

assert.equal(Viz.waterfallScale(null),100);
assert.equal(Viz.waterfallScale(""),100);
assert.equal(Viz.waterfallScale("invalid"),100);
assert.equal(Viz.waterfallScale("111"),110);
assert.equal(Viz.waterfallScale(2),50);
assert.equal(Viz.waterfallScale(500),150);
assert.ok(Viz.waterfallColumns(1200,50)>Viz.waterfallColumns(1200,100));
assert.ok(Viz.waterfallColumns(1200,100)>Viz.waterfallColumns(1200,150));
assert.equal(Viz.waterfallColumns(250,150),1);
assert.deepEqual(Viz.constellationPrefs(),{elasticity:20,glassNodes:false,celestial:true});
assert.deepEqual(Viz.constellationPrefs({elasticity:0,glassNodes:true,celestial:false}),{elasticity:0,glassNodes:true,celestial:false});
assert.deepEqual(Viz.elasticOffset(1000,0,1,20),{x:5,y:0});
assert.deepEqual(Viz.elasticOffset(1000,0,.2,20),{x:1,y:0});
assert.deepEqual(Viz.elasticOffset(1000,0,1,0),{x:0,y:0});
const index = [["lion", 4], ["blue", 3], ["red", 2]];
const captions = [["Lion", "blue"], ["lion", "blue", "red"], ["lion", "blue"],
  ["lion", "red"], ["red"]];
const graph = Viz.buildGraph(index, captions);
assert.equal(graph.nodes.length, 3);
assert.equal(graph.edges.find(e=>e.a==="blue"&&e.b==="lion").count, 3);
assert.equal(graph.edges.find(e=>e.a==="lion"&&e.b==="red").count, 2);
assert.ok(graph.nodes.every(n=>Number.isFinite(n.x)&&Number.isFinite(n.y)));
assert.deepEqual(Viz.buildGraph(index, captions), graph);
assert.equal(Viz.buildGraph([], []).nodes.length, 0);
assert.ok(Viz.buildGraph(index, captions, 2).edges.every(e=>e.a!=="red"&&e.b!=="red"));
// The TagBench constellation uses the same exact visible co-occurrence
// weights after the two-pass memory optimization, including duplicate tags.
const captions2=[
  {tags:["lion","blue","lion","smiling"]},
  {tags:["LION","blue","sunset"]},
  {tags:["lion","smiling"]},
  {tags:["blue","sunset"]}
];
const model=Viz.tagbenchModel(captions2);
assert.equal(model.all.find(t=>t.tag==="lion").count,3);
assert.equal(model.edges.find(e=>e.a==="blue"&&e.b==="lion").w,2);
assert.equal(model.edges.find(e=>e.a==="lion"&&e.b==="smiling").w,2);
assert.equal(model.edges.find(e=>e.a==="blue"&&e.b==="sunset").w,2);
assert.equal(model.nodes.length,4);
assert.ok(model.nodes.every(n=>Number.isFinite(n.x)&&Number.isFinite(n.y)));

// Large sparse tag vocabularies must not increase the constellation's 120-node
// graph limit or create edges outside that set.
const sparse=Array.from({length:260},(_,i)=>({tags:["common","label_"+i,"rare_"+i]}));
const sparseModel=Viz.tagbenchModel(sparse);
const known=new Set(sparseModel.top.map(t=>t.tag));
assert.equal(sparseModel.top.length,120);
assert.ok(sparseModel.edges.every(e=>known.has(e.a)&&known.has(e.b)));
assert.ok(sparseModel.edges.length<=120*119/2);

// Waterfall tiles preserve ordinary single-click selection. Double-click is
// a distinct action that opens the exact tile in the Tags editor.
const savedDoc=global.document, savedWin=global.window;
const savedResize=global.ResizeObserver,savedMutation=global.MutationObserver,savedMotion=global.matchMedia;
try {
  const fakeElement=()=>{
    const children=[],handlers={},classes=new Set(),attrs={};
    return {children,handlers,dataset:{},classes,attrs,classList:{add(name){classes.add(name);},toggle(){}},
      style:{},isConnected:false,getContext(){return null;},contains(node){return this===node||children.some(child=>child.contains(node));},
      getBoundingClientRect(){return {top:0,left:0,width:100,height:100};},
      focus(){global.document.activeElement=this;},
      querySelector(selector){return descendants(this).find(node=>node.className===selector.slice(1));},
      getScreenCTM(){return {a:1,inverse(){return this;}};},
      createSVGPoint(){return {matrixTransform(){return {x:this.x,y:this.y};}};},
      append(...elements){children.push(...elements);for(const element of elements)element.parent=this;},
      setAttribute(name,value){attrs[name]=value;},addEventListener(name,fn){handlers[name]=fn;},
      setPointerCapture(id){this.capturedPointer=id;},
      remove(){const siblings=this.parent?.children;if(siblings)siblings.splice(siblings.indexOf(this),1);},
      replaceChildren(...elements){children.length=0;this.append(...elements);}
    };
  };
  global.document={createElement:()=>fakeElement(),createElementNS:()=>fakeElement()};
  global.window={innerWidth:850};
  const picked=[],opened=[];
  const it={path:"/dataset/portrait.webp",name:"portrait.webp",size:[512,768]};
  const stage=Viz.tagbenchWaterfall([it],item=>picked.push(item.path),
    ()=>{},null,new Set(),"",null,item=>opened.push(item.path));
  const tile=stage.children[0].children[0].children[0];
  const focused=Viz.tagbenchWaterfall([it],()=>{},()=>{},it.path,new Set(),"");
  const activeTile=focused.children[0].children[0].children[0];
  assert.equal(activeTile.classes.has("active"),true);
  assert.equal(activeTile.classes.has("is-picked"),false);
  assert.equal(activeTile.attrs["aria-pressed"],"false");
  assert.ok(tile.handlers.click);
  assert.ok(tile.handlers.dblclick);
  tile.handlers.click({detail:1});
  assert.deepEqual(picked,[it.path]);
  assert.deepEqual(opened,[]);
  let prevented=false;
  tile.handlers.dblclick({preventDefault(){prevented=true;}});
  assert.equal(prevented,true);
  assert.deepEqual(opened,[it.path]);

  // A focused relationship can include a tag omitted from the overview.
  global.ResizeObserver=global.MutationObserver=class {observe(){} disconnect(){}};
  const graph=Viz.tagbenchModel([
    {tags:["paws","white fur","digital art"],coverIndex:0},
    {tags:["digital art"]},
    {tags:["digital art"]}
  ]);
  graph.nodes=graph.nodes.filter(node=>node.tag!=="white fur");
  graph.chosen=[];graph.edges=[];
  global.matchMedia=()=>({matches:true});
  const pairCalls=[];
  const network=Viz.tagbenchConstellation(graph,()=>{},null,{
    relationsForTag:()=>new Map([["digital art",1],["white fur",1]]),
    previewPair:(...pair)=>{pairCalls.push(pair);return [{src:"/thumb",name:"sample.png"}];},
    openPair:(...pair)=>pairCalls.push(pair)
  });
  const descendants=node=>[node,...node.children.flatMap(descendants)];
  const paws=descendants(network).find(node=>node.attrs["data-tag"]==="paws");
  const art=descendants(network).find(node=>node.attrs["data-tag"]==="digital art");
  const before=[paws.attrs.transform,art.attrs.transform];
  paws.handlers.keydown({key:"Enter",preventDefault(){},stopPropagation(){}});
  assert.equal(paws.attrs.transform,before[0]); // focus anchor stays pinned
  assert.deepEqual(network.snapshotMap().positions.filter(([tag])=>tag==="digital art"||tag==="paws"),graph.nodes.filter(n=>n.tag==="digital art"||n.tag==="paws").map(n=>[n.tag,n.x,n.y]));
  const edges=descendants(network).filter(node=>node.attrs.class==="studio-tb-pair-edge");
  assert.equal(edges.length,1);
  assert.equal(edges[0].attrs["aria-label"],"paws and digital art, 1 shared image");
  assert.ok(!descendants(network).some(node=>node.attrs["data-tag"]==="white fur"));
  descendants(network).find(node=>node.attrs["aria-label"]==="Preview 1 shared images with white fur").handlers.click();
  assert.ok(descendants(network).some(node=>node.src==="/thumb"));
  descendants(network).find(node=>node.textContent==="Open in Waterfall").handlers.click();
  assert.deepEqual(pairCalls,[["paws","white fur"],["paws","white fur"]]);

  assert.equal(graph.covers.get("paws"),0);
  const pictures=Array.from({length:50},(_,index)=>({...it,name:"paws "+index,path:"/dataset/"+index+".webp"}));
  let edit=null,editedImage=null;
  const options={
    coverForTag:tag=>tag==="paws"?"/cover":null,
    collectionItems:(tag,peer)=>tag==="paws"?pictures.slice(0,peer?6:50):[],
    editCollectionImage:(image,state)=>{editedImage=image;edit=state;}
  };
  const atlas=Viz.tagbenchConstellation(graph,()=>{},"paws",options);
  const allIn=root=>descendants(root);
  const byLabel=(root,label)=>allIn(root).find(node=>node.attrs["aria-label"]===label);
  const gallery=root=>allIn(root).find(node=>node.className==="studio-tb-collection");
  const tiles=root=>allIn(root).filter(node=>node.className==="studio-tb-flow-tile");
  const map=atlas.children[1],mapView=map.attrs.viewBox;
  const focusFit=atlas.snapshotMap().overviewZoom;
  const focusStart=Viz.coverZoomLevels(focusFit,true).start;
  atlas.resumeMap({...atlas.snapshotMap(),zoom:focusStart});
  assert.ok(allIn(atlas).filter(node=>node.attrs.href==="/cover").every(n=>Number(n.parent.attrs.opacity)===0),"No visible previews below focused fade threshold");
  atlas.resumeMap({...atlas.snapshotMap(),zoom:focusFit});
  assert.ok(allIn(atlas).some(node=>node.attrs.href==="/cover"&&Number(node.parent.attrs.opacity)>0),"Focused previews start earlier");
  byLabel(atlas,"View images tagged paws").handlers.click();
  assert.equal(tiles(gallery(atlas)).length,50);
  assert.equal(map.inert,true);
  const target=tiles(gallery(atlas)).find(tile=>tile.dataset.path===pictures[12].path);
  target.handlers.click({currentTarget:target});
  assert.equal(editedImage,pictures[12]);
  assert.equal(edit.tag,"paws");
  assert.equal(edit.path,pictures[12].path);
  atlas.handlers.keydown({key:"Escape",preventDefault(){},stopPropagation(){}});
  assert.equal(gallery(atlas),undefined);
  assert.equal(map.attrs.viewBox,mapView);
  assert.equal(map.inert,false);

  const resumed=Viz.tagbenchConstellation(graph,()=>{},"paws",options);
  resumed.resumeCollection(edit);
  assert.equal(tiles(gallery(resumed)).length,50);
  assert.equal(global.document.activeElement.dataset.path,pictures[12].path);
  assert.equal(resumed.children[1].attrs.viewBox,mapView);

  const sharedAtlas=Viz.tagbenchConstellation(graph,()=>{},"paws",{
    ...options,relationsForTag:()=>new Map([["white fur",6]])
  });
  byLabel(sharedAtlas,"Preview 6 shared images with white fur").handlers.click();
  byLabel(sharedAtlas,"View shared images in Constellation").handlers.click();
  assert.equal(tiles(gallery(sharedAtlas)).length,6);
  const filter=byLabel(sharedAtlas,"Filter by related tag");
  filter.value="";filter.handlers.change();
  assert.equal(tiles(gallery(sharedAtlas)).length,50);
  const afterEdit=Viz.tagbenchConstellation(graph,()=>{},"paws",{
    ...options,collectionItems:()=>pictures.filter(picture=>picture!==editedImage)
  });
  afterEdit.resumeCollection(edit);
  assert.equal(tiles(gallery(afterEdit)).length,49);
  assert.equal(global.document.activeElement.dataset.path,pictures[13].path);

  const wheelAtlas=Viz.tagbenchConstellation(graph,()=>{},"paws",options);
  const wheelTarget=allIn(wheelAtlas).find(node=>node.attrs["data-tag"]==="paws");
  const wheel=target=>wheelAtlas.children[1].handlers.wheel({
    deltaY:-1,timeStamp:100,clientX:0,clientY:0,target:{closest:()=>target},preventDefault(){}
  });
  for(let i=0;i<12;i++)wheel(wheelTarget);
  assert.equal(gallery(wheelAtlas),undefined,"Close-up zoom remains in the map");
  for(let i=0;i<30;i++)wheel(null);
  assert.equal(gallery(wheelAtlas),undefined);
  wheel(wheelTarget);
  assert.equal(tiles(gallery(wheelAtlas)).length,50);

  function scroll(root,target,deltaY,timeStamp,extra={}){
    let prevented=false,stopped=false;
    root.handlers.wheel({
      deltaX:0,deltaY,deltaMode:0,timeStamp,target,...extra,
      preventDefault(){prevented=true;},stopPropagation(){stopped=true;}
    });
    return {prevented,stopped};
  }

  const wheelFlow=gallery(wheelAtlas).children[1];
  wheelFlow.scrollTop=0;
  scroll(wheelAtlas,wheelFlow,-80,120);
  assert.ok(gallery(wheelAtlas),"Momentum from zooming in leaves the collection open");
  const beforeReturn=wheelAtlas.children[1].attrs.viewBox;
  scroll(wheelAtlas,wheelFlow,-20,350);
  assert.ok(gallery(wheelAtlas),"A small trackpad movement stays in the collection");
  scroll(wheelAtlas,wheelFlow,-25,380);
  assert.equal(gallery(wheelAtlas),undefined);
  assert.equal(wheelAtlas.children[1].attrs.viewBox,beforeReturn);
  assert.deepEqual(scroll(wheelAtlas,wheelAtlas.children[1],-16,420),{prevented:true,stopped:true});
  assert.deepEqual(scroll(wheelAtlas,wheelAtlas.children[1],-16,650),{prevented:false,stopped:false});

  // Production routes directly into the real Waterfall workspace rather
  // than creating an embedded second gallery in Constellation.
  let directState=null;
  const direct=Viz.tagbenchConstellation(graph,()=>{},"paws",{
    ...options,directWaterfall:true,openWaterfall:(tag,peer,state)=>{directState=state;}
  });
  assert.ok(byLabel(direct,"View images tagged paws"));
  assert.ok(!byLabel(direct,"Open paws in Waterfall"));
  byLabel(direct,"View images tagged paws").handlers.click();
  assert.equal(directState.tag,"paws");
  const directTarget=allIn(direct).find(n=>n.attrs["data-tag"]==="paws");
  const directSvg=direct.children[1];
  for(let i=0;i<45;i++)directSvg.handlers.wheel({
    deltaY:-1,timeStamp:100,clientX:0,clientY:0,target:{closest:()=>null},preventDefault(){}
  });
  directSvg.handlers.wheel({deltaY:-1,timeStamp:120,clientX:0,clientY:0,
    target:{closest:()=>directTarget},preventDefault(){}});
  assert.equal(directState.tag,"paws");assert.equal(directState.wheelAt,120);
  assert.equal(gallery(direct),undefined);
  const directView=directSvg.attrs.viewBox;
  const directReturn=Viz.tagbenchConstellation(graph,()=>{},"paws",options);
  directReturn.resumeMap(directState);
  assert.equal(directReturn.children[1].attrs.viewBox,directView);
  assert.equal(gallery(directReturn),undefined);
  {
    const modest=Viz.tagbenchConstellation(graph,()=>{},"paws",options);
    const modestSvg=modest.children[1];
    const beforeWidth=Number(modestSvg.attrs.viewBox.split(" ")[2]);
    modest.resumeMap({...directState,focusOnOpen:true});
    const [mx,my,mw,mh]=modestSvg.attrs.viewBox.split(" ").map(Number);
    const focusedNode=graph.nodes.find(n=>n.tag==="paws");
    assert.ok(mw<beforeWidth,"zoom in modestly");
    assert.ok(mw>Number(directView.split(" ")[2]),"do not restore maximum zoom");
    assert.ok(Math.abs(mx+mw/2-focusedNode.x)<1e-6);
    assert.ok(Math.abs(my+mh/2-focusedNode.y)<1e-6);
    assert.ok(allIn(modest).some(n=>n.attrs["aria-label"]==="View images tagged paws"));
    modest.dispose();
  }
  direct.dispose();directReturn.dispose();

  const largeAtlas=Viz.tagbenchConstellation(graph,()=>{},"paws",{
    ...options,relationsForTag:()=>new Map([["white fur",6]]),
    collectionItems:()=>Array.from({length:400},(_,index)=>
      ({...it,name:"paws "+index,path:"/dataset/large-"+index+".webp"}))
  });
  byLabel(largeAtlas,"View images tagged paws").handlers.click();
  const largeFlow=gallery(largeAtlas).children[1];
  assert.equal(tiles(largeFlow).length,120);
  largeFlow.scrollTop=600;
  assert.equal(scroll(largeAtlas,largeFlow,100,100).prevented,false);
  assert.equal(scroll(largeAtlas,largeFlow,-100,320).prevented,false);
  largeFlow.scrollTop=0;
  scroll(largeAtlas,largeFlow,-100,350);
  assert.ok(gallery(largeAtlas),"Scrolling to the top keeps the gallery open until a new gesture");
  scroll(largeAtlas,largeFlow,-3,600,{deltaMode:1});
  assert.equal(gallery(largeAtlas),undefined);

  byLabel(largeAtlas,"View images tagged paws").handlers.click();
  const [newHeader,newFlow]=gallery(largeAtlas).children;
  newFlow.scrollTop=600;
  const filterControl=byLabel(largeAtlas,"Filter by related tag");
  filterControl.closest=selector=>selector==="select"?filterControl:null;
  assert.equal(scroll(largeAtlas,filterControl,100,800).prevented,false);
  scroll(largeAtlas,newHeader,100,1020);
  assert.equal(gallery(largeAtlas),undefined,"Reverse scroll over the header works even deep in the gallery");

  // Every primary neighbor gets an edge; all related tags remain in the
  // continuous scroll list without pagination or additional graph nodes.
  const many=Viz.tagbenchModel(Array.from({length:155},(_,i)=>({tags:["anchor","peer_"+i]})));
  const manyRelations=new Map(many.all.filter(n=>n.tag!=="anchor").map(n=>[n.tag,1]));
  const manyMap=Viz.tagbenchConstellation(many,()=>{},"anchor",{
    relationsForTag:()=>manyRelations
  });
  const pairNodes=()=>allIn(manyMap).filter(n=>n.attrs.class==="studio-tb-pair-edge");
  const visibleNodes=()=>allIn(manyMap).filter(n=>n.attrs["data-tag"]&&n.style.display!=="none");
  assert.equal(pairNodes().length,119);
  assert.equal(visibleNodes().length,pairNodes().length+1);
  const list=allIn(manyMap).find(n=>n.className==="studio-tb-related-list");
  assert.equal(list.children.length,155);
  assert.ok(!byLabel(manyMap,"Next additional connections"));
  const offMap=many.all.find(n=>n.tag!=="anchor"&&!many.nodes.some(p=>p.tag===n.tag));
  assert.ok(byLabel(manyMap,"Focus "+offMap.tag));
  assert.ok(byLabel(manyMap,"Preview 1 shared images with "+offMap.tag));
  assert.equal(pairNodes().length,119);
  assert.equal(visibleNodes().length,pairNodes().length+1);
  assert.ok(many.all.every(n=>many.colors.has(n.tag)));
  manyMap.dispose();

  // Both graph and packed circles expose actual measured loss; toggling
  // never changes topology or the selected tag.
  const diagnosticModel=Viz.tagbenchModel([
    {tags:["lion","lion","mane"]},{tags:["lion","mane"]},{tags:["lion","mane"]},
    {tags:["fox","tail"]},{tags:["fox","tail"]},{tags:["fox","tail"]}
  ]);
  const diag=Viz.tagbenchConstellation(diagnosticModel,()=>{},"lion");
  const lossSummary=Viz.summarizeAtlasLoss([
    ...Array.from({length:3},()=>({tags:["lion","mane"],recent:2,verdict:"stuck"})),
    ...Array.from({length:3},()=>({tags:["fox","tail"],recent:-1}))
  ],diagnosticModel.atlas.clusters);
  diag.setLearning(lossSummary,true);
  const lionNode=allIn(diag).find(n=>n.attrs["data-tag"]==="lion");
  assert.ok(allIn(lionNode).some(n=>n.attrs.stroke==="var(--danger)"&&n.attrs.opacity==="1"));
  assert.ok(allIn(diag).some(n=>n.textContent==="Mean relative loss 2.000 · 3/3 measured"));
  assert.ok(allIn(diag).some(n=>n.textContent==="3 stuck · 0 suspect (Loss Watch)"));
  const legend=allIn(diag).find(n=>n.className==="studio-tb-loss-legend");
  assert.equal(legend.hidden,true);
  const checkKey=key=>{
    assert.deepEqual(key.children.map(n=>n.children[0].style.borderColor),["var(--danger)","var(--success)","var(--text-muted)"]);
    assert.deepEqual(key.children.map(n=>n.children[1].textContent),["Higher loss","Lower loss","Similar / limited"]);
  };
  checkKey(allIn(diag).find(n=>n.className==="studio-tb-inline-legend"));
  lionNode.handlers.keydown({key:"Enter",preventDefault(){},stopPropagation(){}});
  assert.equal(legend.hidden,false);
  assert.ok(!allIn(diag).some(n=>n.className==="studio-tb-inline-legend"));
  checkKey(allIn(legend).find(n=>n.className.includes("studio-tb-overview-ring-key")));
  assert.ok(allIn(diag).some(n=>n.textContent==="6 measured tagged images"));
  const foxNode=allIn(diag).find(n=>n.attrs["data-tag"]==="fox");
  assert.ok(allIn(foxNode).some(n=>n.attrs.stroke==="var(--success)"&&n.attrs.opacity==="1"));
  lionNode.handlers.keydown({key:"Enter",preventDefault(){},stopPropagation(){}});
  assert.equal(legend.hidden,true);
  assert.ok(allIn(diag).some(n=>String(n.textContent||"").includes("mean relative loss 2.000 · 3/3 measured")));
  byLabel(diag,"Toggle caption quality warnings").handlers.click();
  assert.ok(allIn(diag).some(n=>n.textContent==="Repeated tag in 1 captions"));
  diag.setLearning(null,false);
  assert.equal(legend.hidden,true);
  assert.ok(!allIn(diag).some(n=>n.className==="studio-tb-inline-legend"));
  assert.ok(!allIn(diag).some(n=>n.textContent==="Mean relative loss 2.000 · 3/3 measured"));
  diag.dispose();

  const branchRows=[
    ...Array.from({length:12},()=>({tags:["feline","lion","mane"]})),
    ...Array.from({length:8},()=>({tags:["feline","lion"]})),
    ...Array.from({length:40},()=>({tags:["feline","tiger"]})),
    ...Array.from({length:4},()=>({tags:["lion","mane"]}))
  ];
  const branchModel=Viz.tagbenchModel(branchRows);
  const matching=(tag,trail=[])=>branchRows.filter(r=>r.tags.includes(tag)&&trail.every(t=>r.tags.includes(t)));
  let handed=null;
  const branch=Viz.tagbenchConstellation(branchModel,()=>{},"feline",{
    branching:true,
    relationsForTag:(tag,trail=[])=>{
      const found=new Map();
      for(const row of matching(tag,trail))for(const peer of row.tags)
        if(peer!==tag)found.set(peer,(found.get(peer)||0)+1);
      return found;
    },
    collectionItems:(tag,peer,trail=[])=>matching(tag,trail).filter(r=>!peer||r.tags.includes(peer)),
    openWaterfall:(tag,peer,state)=>{handed=state;}
  });
  byLabel(branch,"Follow branch to lion").handlers.click({stopPropagation(){}});
  assert.ok(allIn(branch).some(n=>n.textContent==="20 images matching the entire branch"));
  byLabel(branch,"Open lion in Waterfall").handlers.click();
  assert.deepEqual(handed.branchTrail,["feline","lion"]);
  byLabel(branch,"Back one branch level").handlers.click();
  assert.ok(!allIn(branch).some(n=>n.textContent==="20 images matching the entire branch"));
  branch.dispose();

  // Ctrl-selection uses AND over actual caption rows, not pairwise overlap.
  {
    const deleted=[],multiPicks=[];
    const multi=Viz.tagbenchConstellation(branchModel,(tag,selected)=>multiPicks.push([tag,selected]),"feline",{
      branching:true,
      relationsForTag:(tag,trail=[])=>{
        const counts=new Map();
        for(const row of matching(tag,trail))for(const peer of row.tags)
          if(peer!==tag)counts.set(peer,(counts.get(peer)||0)+1);
        return counts;
      },
      collectionItems:(tag,peer,trail=[])=>matching(tag,trail).filter(r=>!peer||r.tags.includes(peer)),
      openWaterfall:(tag,peer,state)=>{handed=state;},
      removeTags:tags=>deleted.push(tags)
    });
    const orb=tag=>allIn(multi).find(n=>n.attrs["data-tag"]===tag);
    const key=(tag,ctrlKey=true)=>orb(tag).handlers.keydown({key:"Enter",ctrlKey,preventDefault(){},stopPropagation(){}});
    key("lion");
    assert.deepEqual(multiPicks.at(-1),["lion",["feline","lion"]]);
    assert.equal(orb("feline").attrs["aria-pressed"],"true");
    assert.equal(orb("lion").attrs["aria-pressed"],"true");
    assert.equal(orb("tiger").style.display,"none");
    assert.ok(allIn(multi).some(n=>n.textContent==="20 images containing every selected tag"));
    assert.ok(byLabel(multi,"feline + lion + mane, 12 shared images"));
    byLabel(multi,"Open lion in Waterfall").handlers.click();
    assert.deepEqual(handed.branchTrail,["feline","lion"]);
    assert.equal(handed.multiSelecting,true);
    key("mane");
    assert.ok(allIn(multi).some(n=>n.textContent==="12 images containing every selected tag"));
    key("mane");
    assert.ok(allIn(multi).some(n=>n.textContent==="20 images containing every selected tag"));
    let stopped=false;
    multi.handlers.keydown({key:"Delete",target:{closest:()=>true},preventDefault(){},stopPropagation(){}});
    assert.equal(deleted.length,0);
    multi.handlers.keydown({key:"Delete",target:orb("lion"),preventDefault(){},stopPropagation(){stopped=true;}});
    assert.equal(stopped,true);
    assert.deepEqual(deleted,[["feline","lion"]]);
    key("feline");
    assert.equal(orb("lion").attrs["aria-pressed"],"true");
    assert.equal(orb("feline").attrs["aria-pressed"],"false");
    multi.dispose();
  }

  // No overview connection paths, even with many observed pairs.
  const oldCreate=global.document.createElement,oldCreateNS=global.document.createElementNS,oldStyle=global.getComputedStyle;
  let curveCalls=0,clearCalls=0;
  const ctx={setTransform(){},clearRect(){clearCalls++;},beginPath(){},moveTo(){},
    quadraticCurveTo(){curveCalls++;},lineTo(){},closePath(){},stroke(){},fill(){}};
  try{
    global.getComputedStyle=()=>({color:"#888",fill:"#888"});
    global.document.createElement=tag=>{
      const el=oldCreate(tag);if(tag==="canvas")el.getContext=()=>ctx;return el;
    };
    global.document.createElementNS=(ns,tag)=>{
      const el=oldCreateNS(ns,tag);if(tag==="svg"){el.clientWidth=800;el.clientHeight=600;}return el;
    };
    const quietModel=Viz.tagbenchModel(Array.from({length:20},()=>({tags:["lion","mane","fur","feline"]})));
    const quiet=Viz.tagbenchConstellation(quietModel,()=>{},null,{preferences:{celestial:false,elasticity:0}});
    const edgeCount=()=>allIn(quiet).filter(n=>n.attrs.class==="studio-tb-pair-edge").length;
    assert.ok(clearCalls>0);assert.equal(curveCalls,0);assert.equal(edgeCount(),0);
    const lion=allIn(quiet).find(n=>n.attrs["data-tag"]==="lion");
    lion.handlers.keydown({key:"Enter",preventDefault(){},stopPropagation(){}});
    assert.equal(edgeCount(),3);assert.equal(curveCalls,0);
    lion.handlers.keydown({key:"Enter",preventDefault(){},stopPropagation(){}});
    assert.equal(edgeCount(),0);quiet.dispose();
  }finally{
    global.document.createElement=oldCreate;global.document.createElementNS=oldCreateNS;
    global.getComputedStyle=oldStyle;
  }

  // Both zoom levels share the very same nodes, colors and world positions.
  const alignedModel=Viz.tagbenchModel([
    ...Array.from({length:10},()=>({tags:["lion","mane"]})),
    ...Array.from({length:12},()=>({tags:["fox","tail"]}))
  ]);
  const aligned=Viz.tagbenchConstellation(alignedModel,()=>{});
  const alignedSvg=aligned.children[1];
  const snapshotNodes=()=>allIn(aligned).filter(n=>n.attrs["data-tag"]).map(n=>[
    n,n.attrs.transform,allIn(n).find(c=>c.attrs.class==="studio-tb-orb-core").attrs.fill
  ]);
  const originals=snapshotNodes();
  const [ax,ay,aw,ah]=alignedSvg.attrs.viewBox.split(" ").map(Number);
  const alignedWheel=direction=>{
    alignedSvg.handlers.wheel({deltaY:direction,clientX:ax+aw/2,clientY:ay+ah/2,
      target:{closest:()=>null},preventDefault(){}});
  };
  for(let i=0;i<3;i++)alignedWheel(1);
  const [bx,by,bw,bh]=alignedSvg.attrs.viewBox.split(" ").map(Number);
  assert.ok(bw>aw);
  assert.ok(Math.abs(bx+bw/2-(ax+aw/2))<1e-6);
  assert.ok(Math.abs(by+bh/2-(ay+ah/2))<1e-6);
  assert.ok(allIn(aligned).some(n=>n.attrs["data-community"]!==undefined&&n.children[0].attrs.d));
  const after=snapshotNodes();
  assert.equal(after.length,originals.length);
  for(let i=0;i<after.length;i++){
    assert.equal(after[i][0],originals[i][0]);
    assert.equal(after[i][1],originals[i][1]);assert.equal(after[i][2],originals[i][2]);
  }
  for(let i=0;i<3;i++)alignedWheel(-1);
  assert.ok(Math.abs(Number(alignedSvg.attrs.viewBox.split(" ")[2])-aw)<1e-6);
  aligned.dispose();

  const zoomModel=Viz.tagbenchModel([{tags:["anchor","peer"]},{tags:["anchor"]}]);
  const zoomMap=Viz.tagbenchConstellation(zoomModel,()=>{});
  const zoomSvg=zoomMap.children[1];
  const orb=allIn(zoomMap).find(n=>n.attrs["data-tag"]==="anchor");
  const core=allIn(orb).find(n=>n.attrs.class==="studio-tb-orb-core");
  const originalRadius=Number(core.attrs.r),originalPosition=orb.attrs.transform;
  const widthBefore=Number(zoomSvg.attrs.viewBox.split(" ")[2]);
  const [zx,zy,zw,zh]=zoomSvg.attrs.viewBox.split(" ").map(Number);
  zoomSvg.handlers.wheel({deltaY:-1,clientX:zx+zw/2,clientY:zy+zh/2,
    target:{closest:()=>null},preventDefault(){}});
  assert.equal(Number(core.attrs.r),originalRadius);
  assert.equal(orb.attrs.transform,originalPosition);
  assert.ok(Number(zoomSvg.attrs.viewBox.split(" ")[2])<widthBefore);
  zoomMap.dispose();

  // Local anchor clearance tapers with distance, while the whole-network
  // expansion adds cumulative spacing to every peer, even far away.
  const nearOffset=Viz.focusSpreadOffset(50,0,25,25,1,1);
  const midOffset=Viz.focusSpreadOffset(140,0,25,25,1,1);
  const distantOffset=Viz.focusSpreadOffset(250,0,25,25,1,1);
  assert.ok(Math.abs(nearOffset.x-76.8)<1e-9);
  assert.ok(Math.abs(midOffset.x-38.4)<1e-9);
  assert.ok(Math.abs(Viz.focusSpreadOffset(10,0,25,25,1,1).x-120)<1e-9);
  assert.ok(midOffset.x>0&&midOffset.x<nearOffset.x);
  assert.deepEqual(distantOffset,{x:0,y:0});
  assert.deepEqual(Viz.focusSpreadOffset(50,0,25,25,1,0),{x:0,y:0});
  const outerDiscs=[{tag:"anchor",x:0,y:0,r:25},
    {tag:"outer-a",x:300,y:0,r:25},{tag:"outer-b",x:350,y:0,r:25}];
  const spaced=Viz.separateFocusPeers(outerDiscs,new Map(),1,1);
  assert.equal(spaced.has("anchor"),false);
  assert.equal(spaced.get("outer-a").x,-9);
  assert.equal(spaced.get("outer-b").x,9);
  assert.equal(Viz.separateFocusPeers(outerDiscs,new Map(),1,0).size,0);
  assert.deepEqual(outerDiscs.map(n=>n.x),[0,300,350]);
  // Every interval contributes additional distance, even beyond the
  // local anchor influence. The fifth successive peer moves much farther
  // than the first; no collision rerun or changes to stored coordinates.
  const chain=Array.from({length:6},(_,i)=>({tag:"chain"+i,x:i*250,y:0,r:25}));
  const chainOriginal=chain.map(n=>({...n}));
  const chainOffsets=Viz.focusLayoutOffsets(chain);
  assert.equal(chainOffsets.has("chain0"),false);
  let priorDisplacement=0,priorGap=Infinity;
  for(let i=1;i<chain.length;i++){
    const offset=chainOffsets.get("chain"+i);
    const gap=offset.x-priorDisplacement;
    assert.ok(Math.abs(offset.x-i*250*(.30-.11*i/5))<1e-8);
    assert.ok(gap>20&&gap<priorGap);
    assert.equal(offset.y,0);
    priorGap=gap;priorDisplacement=offset.x;
  }
  assert.deepEqual(chain,chainOriginal);
  const zoomedOut=Viz.scaleFocusLayout(chain,chainOffsets,1.6);
  assert.ok(zoomedOut.get("chain5").x>chainOffsets.get("chain5").x);
  // Spacing grows smoothly at lower zooms, independently of cover opacity.
  for(const overview of [.2,.6,1,1.6]){
    const previousStart=Math.max(1.1,Math.min(2.2,overview*1.45));
    const close=Math.min(3.2,Math.max(previousStart+.6,overview*2));
    assert.equal(Viz.focusSpacingFactor(close,overview),1);
    assert.ok(Viz.focusSpacingFactor(overview,overview)>1);
    let last=1;
    for(let i=0;i<=100;i++){
      const zoom=close-(close-overview*.65)*i/100;
      const factor=Viz.focusSpacingFactor(zoom,overview);
      assert.ok(factor>=last-1e-9&&factor<=1.45+1e-9);
      last=factor;
    }
    assert.ok(Math.abs(last-1.45)<1e-9);
  }
  const wider=Viz.separateFocusPeers(outerDiscs,new Map(),1,1,1.6);
  assert.ok(wider.get("outer-b").x>spaced.get("outer-b").x);
  assert.ok(Viz.focusSpreadOffset(50,0,25,25,1,1,0,1.6).x>nearOffset.x);
  assert.equal(Viz.focusSpreadSpring(0),0);
  assert.ok(Viz.focusSpreadSpring(.28)>1);
  assert.equal(Viz.focusSpreadSpring(1),1);
  {
    const oldRAF=global.requestAnimationFrame,oldCancel=global.cancelAnimationFrame;
    const oldPerformance=global.performance,oldMotion=global.matchMedia;
    let now=0,pending=null,id=0;
    try{
      global.performance={now:()=>now};
      global.matchMedia=()=>({matches:false});
      global.requestAnimationFrame=fn=>{assert.equal(pending,null);pending=fn;return ++id;};
      global.cancelAnimationFrame=()=>{pending=null;};
      const advance=time=>{now=time;const fn=pending;pending=null;assert.ok(fn);fn(time);};
      const m=Viz.tagbenchModel([{tags:["anchor","near","far"]},{tags:["anchor"]}]);
      const radii=Viz.countRadius(2,2)+Viz.countRadius(1,2);
      const positions=[["anchor",500,350],["near",500+radii+4,350],["far",500,350+radii+110]];
      for(const n of m.nodes){const p=positions.find(p=>p[0]===n.tag);n.x=p[1];n.y=p[2];}
      const base=JSON.stringify(m.nodes.map(n=>[n.tag,n.x,n.y]));
      const map=Viz.tagbenchConstellation(m,()=>{},null,{relationsForTag:()=>new Map([["near",1],["far",1]])});
      map.resumeMap({zoom:4,pan:{x:0,y:0},positions});
      const item=tag=>allIn(map).find(n=>n.attrs["data-tag"]===tag);
      const xy=tag=>item(tag).attrs.transform.slice(10,-1).split(" ").map(Number);
      const anchorBefore=xy("anchor"),nearBefore=xy("near"),farBefore=xy("far");
      item("anchor").handlers.keydown({key:"Enter",preventDefault(){},stopPropagation(){}});
      assert.deepEqual(xy("near"),nearBefore);
      advance(180);
      const overshoot=xy("near")[0]-nearBefore[0];
      advance(650);
      const nearGap=xy("near")[0]-nearBefore[0],farGap=xy("far")[1]-farBefore[1];
      assert.ok(nearGap>0&&farGap>0);
      assert.ok(overshoot>nearGap,"spring overshoots before settling");
      assert.deepEqual(xy("anchor"),anchorBefore);
      assert.equal(pending,null);
      assert.equal(JSON.stringify(m.nodes.map(n=>[n.tag,n.x,n.y])),base);
      map.resumeMap({zoom:1,pan:{x:0,y:0},positions});
      assert.ok(xy("near")[0]-nearBefore[0]>nearGap);
      assert.ok(xy("far")[1]-farBefore[1]>farGap);
      assert.deepEqual(xy("anchor"),anchorBefore);
      map.resumeMap({zoom:4,pan:{x:0,y:0},positions});
      assert.ok(Math.abs(xy("near")[0]-nearBefore[0]-nearGap)<1e-9);
      map.handlers.keydown({key:"Escape",preventDefault(){},stopPropagation(){}});
      advance(1300);
      assert.deepEqual(xy("near"),nearBefore);
      assert.deepEqual(xy("far"),farBefore);
      assert.equal(pending,null);
      map.dispose();
    }finally{
      global.requestAnimationFrame=oldRAF;global.cancelAnimationFrame=oldCancel;
      global.performance=oldPerformance;global.matchMedia=oldMotion;
    }
  }

  // Each orb exposes a pointer-transparent, initially hidden, full tag title.
  {
    const tag="a very descriptive tag title with multiple words";
    const m=Viz.tagbenchModel([{tags:[tag,"peer"]}]);
    const map=Viz.tagbenchConstellation(m,()=>{});
    const orb=allIn(map).find(n=>n.attrs["data-tag"]===tag);
    const hover=orb.children.find(n=>n.attrs.class==="studio-tb-orb-hover-title");
    assert.equal(Number(hover.attrs.opacity),0);
    assert.equal(hover.attrs["pointer-events"],"none");
    assert.equal(hover.attrs["aria-hidden"],"true");
    const text=hover.children.find(n=>n.attrs["text-anchor"]==="middle");
    assert.equal(text.children.map(n=>n.textContent).join(" "),tag);
    const before=hover.attrs.transform;
    map.resumeMap({zoom:4,pan:{x:0,y:0}});
    assert.notEqual(hover.attrs.transform,before);
    map.dispose();
  }

  // Brighter resting connections still preserve density and hover contrast.
  for(const count of [1,8,30,80,119]){
    for(const strength of [0,.25,.5,.75,1]){
      const dense=Math.min(1,Math.max(0,(count-8)/72));
      const style=Viz.focusedLineStyle(count,strength);
      assert.equal(style.width,1.25+9.5*strength);
      assert.equal(Viz.focusedLineStyle(count,strength,false,true).width,style.width);
      assert.ok(Math.abs(style.opacity-1.2*(.36+.38*strength)*(1-.45*dense))<1e-9);
      assert.equal(Viz.focusedLineStyle(count,strength,true).opacity,1);
      assert.ok(Math.abs(Viz.focusedLineStyle(count,strength,false,true).opacity-style.opacity*.90)<1e-9);
    }
  }

  // Floating endpoints, route-aligned arrows, adaptive density and hover isolation.
  {
    const m=Viz.tagbenchModel([{tags:["anchor","peer","other"]},{tags:["anchor","peer"]}]);
    const map=Viz.tagbenchConstellation(m,()=>{},"anchor",{relationsForTag:()=>new Map([["peer",2],["other",1]])});
    const root=map.children[1];
    map.resumeMap({...map.snapshotMap(),zoom:4,pan:{x:0,y:0}});
    const edge=allIn(map).find(n=>n.attrs.class==="studio-tb-pair-edge"&&n.attrs["aria-label"].includes("peer"));
    const other=allIn(map).find(n=>n.attrs.class==="studio-tb-pair-edge"&&n!==edge);
    const line=edge.children[0],otherLine=other.children[0];
    const caption=allIn(map).find(n=>n.attrs.class==="studio-tb-edge-caption");
    assert.equal(caption.parent,root);
    assert.equal(caption.attrs["pointer-events"],"none");
    assert.match(line.attrs.d,/^M .* C /);
    assert.equal(caption.attrs.visibility,"hidden");
    const base=Number(otherLine.attrs["stroke-opacity"]);
    const glow=allIn(map).find(n=>n.attrs.class==="studio-tb-edge-glow");
    assert.equal(glow.attrs.visibility,"hidden");
    assert.equal(glow.attrs["pointer-events"],"none");
    const orb=allIn(map).find(n=>n.attrs["data-tag"]==="peer");
    const linked=orb.children.find(n=>n.attrs.class==="studio-tb-linked-ring");
    assert.equal(Number(linked.attrs.opacity),0);
    assert.equal(linked.attrs["pointer-events"],"none");
    orb.handlers.pointerenter();
    assert.equal(Number(line.attrs["stroke-opacity"]),1);
    assert.equal(line.attrs["data-glowing"],"true");
    assert.equal(otherLine.attrs["data-glowing"],"false");
    assert.equal(Number(linked.attrs.opacity),.85);
    assert.ok(Math.abs(Number(otherLine.attrs["stroke-opacity"])-base*.90)<1e-9);
    assert.equal(glow.attrs.visibility,"visible");
    assert.ok(glow.children.every(path=>path.attrs.d===line.attrs.d));
    assert.ok(glow.children.every(path=>Number(path.attrs["stroke-width"])>Number(line.attrs["stroke-width"])));
    // The caption is above the masked edges and orbs, not inside the mask.
    assert.equal(root.children[root.children.length-1],caption);
    assert.equal(caption.attrs.visibility,"visible");
    assert.equal(caption.children[1].children[0].textContent,"2");
    const readCenter=()=>caption.attrs.transform.slice(10,-1).split(" ").map(Number);
    const beforeCursor=caption.attrs.transform;
    orb.handlers.pointermove({clientX:480,clientY:330});
    assert.notEqual(caption.attrs.transform,beforeCursor);
    const firstCenter=readCenter(),box=caption.children[0],hw=Number(box.attrs.width)/2,hh=Number(box.attrs.height)/2;
    assert.ok(firstCenter[0]-hw>=480+14-1e-8);
    assert.ok(firstCenter[1]-hh>=330+14-1e-8);
    let movementWrites=[];
    for(const node of [line,otherLine,...glow.children]){
      const original=node.setAttribute;
      node.setAttribute=function(...args){movementWrites.push(args);return original.apply(this,args);};
    }
    orb.handlers.pointermove({clientX:500,clientY:350});
    assert.deepEqual(readCenter(),firstCenter.map(n=>n+20));
    assert.equal(movementWrites.length,0);
    orb.handlers.pointermove({clientX:620,clientY:430});
    const corner=readCenter();
    assert.ok(corner[0]+hw<=625&&corner[1]+hh<=437.5);
    assert.ok(corner[0]+hw<=620-14+1e-8||corner[1]+hh<=430-14+1e-8);
    let repeatedWrites=0;
    for(const node of allIn(map)){
      const original=node.setAttribute;
      node.setAttribute=function(...args){repeatedWrites++;return original.apply(this,args);};
    }
    orb.handlers.pointerenter();
    assert.equal(repeatedWrites,0);
    // Moving straight onto the same relationship must not reset or repaint.
    orb.handlers.pointerleave({relatedTarget:edge.children[1]});
    edge.handlers.pointerenter();
    assert.equal(repeatedWrites,0);
    // Moving directly to another relationship changes the highlight once,
    // without briefly restoring every unrelated connection.
    edge.handlers.pointerleave({relatedTarget:other.children[1]});
    assert.equal(Number(otherLine.attrs["stroke-opacity"]),1);
    const afterSwitch=repeatedWrites;
    other.handlers.pointerenter();
    assert.equal(repeatedWrites,afterSwitch);
    other.handlers.pointerleave();
    assert.equal(Number(otherLine.attrs["stroke-opacity"]),base);
    assert.equal(line.attrs["data-glowing"],"false");
    assert.equal(Number(linked.attrs.opacity),0);
    assert.equal(glow.attrs.visibility,"hidden");
    edge.handlers.pointerenter();
    assert.equal(Number(line.attrs["stroke-opacity"]),1);
    assert.equal(Number(linked.attrs.opacity),.85);
    edge.handlers.pointerleave();
    assert.equal(Number(linked.attrs.opacity),0);
    edge.handlers.focusin();
    assert.equal(line.attrs["data-glowing"],"true");
    assert.equal(Number(linked.attrs.opacity),.85);
    edge.handlers.focusout({relatedTarget:null});
    assert.equal(line.attrs["data-glowing"],"false");
    assert.equal(Number(linked.attrs.opacity),0);
    const mask=allIn(map).find(n=>String(n.attrs.id||"").startsWith("tb-edge-clearance-"));
    assert.equal(mask.children[1].children.length,3);
    map.dispose();
  }

  // True circle area, not just center position, controls off-screen tags.
  {
    const bounds={left:0,top:0,right:100,bottom:100};
    for(const x of [0,5,50,95,100])for(const y of [0,5,50,95,100]){
      const p=Viz.cursorCaptionPosition({x,y},bounds,30,16,8,2);
      assert.ok(p&&p.x>=17&&p.x<=83&&p.y>=10&&p.y<=90);
      assert.ok(Math.abs(p.x-x)>=23-1e-8||Math.abs(p.y-y)>=16-1e-8);
    }
    assert.equal(Viz.cursorCaptionPosition({x:50,y:50},bounds,100,16,8,2),null);
    assert.equal(Viz.orbOutsideFraction({x:50,y:50},10,bounds),0);
    assert.equal(Viz.orbOutsideFraction({x:0,y:50},10,bounds),.5);
    assert.equal(Viz.orbOutsideFraction({x:-20,y:50},10,bounds),1);
    assert.ok(Viz.orbOutsideFraction({x:6,y:50},10,bounds)<.2);
    assert.ok(Viz.orbOutsideFraction({x:4,y:50},10,bounds)>.2);
    assert.ok(Math.abs(Viz.orbOutsideFraction({x:0,y:0},10,bounds)-.75)<.001);
    const route=Viz.bundledEdgeRoute({x:0,y:50},{x:100,y:50},5,5);
    const disc={x:50,y:50,r:15};
    const p=Viz.edgeCaptionPosition(route,bounds,[disc],20,10,2);
    assert.ok(p&&Math.hypot(Math.max(0,Math.abs(p.x-disc.x)-10),Math.max(0,Math.abs(p.y-disc.y)-5))>=17);
    const crowded=Viz.edgeCaptionPosition(route,bounds,[{x:50,y:50,r:100}],20,10,2);
    assert.ok(crowded&&crowded.x>=12&&crowded.x<=88);
    assert.equal(Viz.edgeCaptionPosition({...route,start:{x:-100,y:-100},end:{x:-80,y:-80},
      c1:{x:-90,y:-100},c2:{x:-85,y:-90}},bounds,[],20,10,2),null);
  }

  // A dense focus retains the same bearings and all pairwise distances
  // up to a single scale factor throughout real camera zoom gestures.
  {
    const m=Viz.tagbenchModel(Array.from({length:119},(_,i)=>({tags:["anchor","peer_"+i]})));
    const map=Viz.tagbenchConstellation(m,()=>{},"anchor",{
      relationsForTag:()=>new Map(m.nodes.filter(n=>n.tag!=="anchor").map(n=>[n.tag,1]))
    });
    const root=map.children[1],saved=map.snapshotMap();
    map.resumeMap({...saved,zoom:3.2,pan:{x:0,y:0}});
    const coords=()=>new Map(allIn(map).filter(n=>n.attrs["data-tag"]).map(n=>[
      n.attrs["data-tag"],n.attrs.transform.slice(10,-1).split(" ").map(Number)]));
    const base=coords(),anchor=base.get("anchor"),initial=map.snapshotMap();
    const wheel=direction=>root.handlers.wheel({deltaY:direction,clientX:500,clientY:350,
      target:{closest:()=>null},preventDefault(){}});
    for(let i=0;i<16;i++){
      wheel(1);
      const current=coords(),factor=Viz.focusSpacingFactor(map.snapshotMap().zoom,saved.overviewZoom)/
        Viz.focusSpacingFactor(initial.zoom,saved.overviewZoom);
      assert.deepEqual(current.get("anchor"),anchor);
      for(const [tag,p] of base){
        const q=current.get(tag);
        assert.ok(Math.abs(q[0]-anchor[0]-(p[0]-anchor[0])*factor)<1e-8);
        assert.ok(Math.abs(q[1]-anchor[1]-(p[1]-anchor[1])*factor)<1e-8);
      }
    }
    map.resumeMap(initial);
    assert.deepEqual([...coords()],[...base]);
    assert.deepEqual(map.snapshotMap().positions,initial.positions);
    map.dispose();
  }

  // Panning reveals the entire existing route, including portions far
  // beyond the original viewport. Neither the mask nor its holes should
  // be rewritten merely because the camera moved.
  {
    const m=Viz.tagbenchModel([{tags:["anchor","peer"]},{tags:["anchor"]}]);
    const map=Viz.tagbenchConstellation(m,()=>{},"anchor",{
      preferences:{celestial:false,elasticity:0},relationsForTag:()=>new Map([["peer",1]])
    });
    map.resumeMap({...map.snapshotMap(),zoom:4,pan:{x:0,y:0},
      positions:[["anchor",480,350],["peer",1700,350]]});
    const root=map.children[1],edge=allIn(map).find(n=>n.attrs.class==="studio-tb-pair-edge");
    const mask=allIn(map).find(n=>String(n.attrs.id||"").startsWith("tb-edge-clearance-"));
    const path=edge.children[0],route=path.attrs.d;
    const points=route.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi).map(Number);
    const xs=points.filter((_,i)=>i%2===0),ys=points.filter((_,i)=>i%2===1);
    const oldView=root.attrs.viewBox.split(" ").map(Number);
    assert.ok(Math.max(...xs)>oldView[0]+oldView[2]+100);
    const checkBounds=()=>{
      const {x,y,width,height}=mask.attrs;
      assert.ok(Math.min(...xs)>Number(x)&&Math.max(...xs)<Number(x)+Number(width));
      assert.ok(Math.min(...ys)>Number(y)&&Math.max(...ys)<Number(y)+Number(height));
      for(const hole of mask.children[1].children){
        const cx=Number(hole.attrs.cx),cy=Number(hole.attrs.cy),r=Number(hole.attrs.r);
        assert.ok(cx-r>=Number(x)&&cx+r<=Number(x)+Number(width));
        assert.ok(cy-r>=Number(y)&&cy+r<=Number(y)+Number(height));
      }
    };
    checkBounds();
    const initialMask=JSON.stringify(mask.attrs),initialHoles=JSON.stringify(mask.children[1].children.map(n=>n.attrs));
    edge.handlers.pointerenter();
    const event=x=>({button:0,pointerId:1,clientX:x,clientY:0,
      target:{closest:()=>null},preventDefault(){},stopPropagation(){}});
    const writes=[];
    for(const el of [mask,mask.children[0],...mask.children[1].children,path]){
      const original=el.setAttribute;
      el.setAttribute=function(...args){writes.push(args);return original.apply(this,args);};
    }
    root.handlers.pointerdown(event(0));
    for(const x of [-100,-400,-800,-1200]){
      root.handlers.pointermove(event(x));
      checkBounds();
      assert.equal(path.attrs.d,route);
      assert.equal(JSON.stringify(mask.attrs),initialMask);
      assert.equal(JSON.stringify(mask.children[1].children.map(n=>n.attrs)),initialHoles);
    }
    root.handlers.pointerup(event(-1200));
    assert.ok(root.attrs.viewBox!==oldView.join(" "));
    assert.equal(writes.length,0);
    map.dispose();
  }

  // Dragging on an orb or relationship pans without selecting or opening it.
  {
    const oldRAF=global.requestAnimationFrame,oldCancel=global.cancelAnimationFrame;
    let pending=null;
    global.requestAnimationFrame=fn=>{pending=fn;return 1;};
    global.cancelAnimationFrame=()=>{pending=null;};
    try{
      const picks=[];
      const m=Viz.tagbenchModel([{tags:["anchor","peer"]},{tags:["anchor"]}]);
      const map=Viz.tagbenchConstellation(m,tag=>picks.push(tag),null,{
        relationsForTag:()=>new Map([["peer",1]])});
      const root=map.children[1],orb=allIn(map).find(n=>n.attrs["data-tag"]==="anchor");
      const event=(x,y,extra={})=>({button:0,pointerId:1,clientX:x,clientY:y,
        target:{closest:()=>null},preventDefault(){},stopPropagation(){},...extra});
      const initial=root.attrs.viewBox,position=orb.attrs.transform;
      orb.handlers.pointerdown(event(10,10));
      root.handlers.pointermove(event(40,30));root.handlers.pointerup(event(40,30));
      assert.notEqual(root.attrs.viewBox,initial);
      assert.equal(orb.attrs.transform,position);assert.deepEqual(picks,[]);
      orb.handlers.pointerdown(event(10,10));root.handlers.pointerup(event(10,10));
      assert.deepEqual(picks,["anchor"]);
      const edge=allIn(map).find(n=>n.attrs.class==="studio-tb-pair-edge");
      const target={closest:s=>s.includes("pair-edge")?edge:null};
      const focused=root.attrs.viewBox;
      root.handlers.pointerdown(event(10,10,{target}));
      root.handlers.pointermove(event(40,30,{target}));
      root.handlers.pointerup(event(40,30,{target}));
      edge.handlers.click({detail:1});
      assert.notEqual(root.attrs.viewBox,focused);assert.deepEqual(picks,["anchor"]);
      const prior=root.attrs.viewBox,old=orb.attrs.transform;
      orb.handlers.pointerdown(event(10,10,{shiftKey:true}));
      root.handlers.pointermove(event(40,30,{shiftKey:true}));
      if(pending){const fn=pending;pending=null;fn(performance.now());}
      root.handlers.pointerup(event(40,30,{shiftKey:true}));
      assert.equal(root.attrs.viewBox,prior);assert.notEqual(orb.attrs.transform,old);
      map.dispose();
    }finally{
      global.requestAnimationFrame=oldRAF;global.cancelAnimationFrame=oldCancel;
    }
  }

  // A disposed map can be restored with the same camera and node layout.
  {
    const m=Viz.tagbenchModel([{tags:["anchor","peer"]},{tags:["anchor"]}]);
    const options={relationsForTag:()=>new Map([["peer",1]])};
    const original=Viz.tagbenchConstellation(m,()=>{},"anchor",options);
    const positions=m.nodes.map(n=>[n.tag,n.x+15,n.y-9]);
    original.resumeMap({zoom:4,pan:{x:123,y:-42},positions,query:"peer",qualityEnabled:true});
    const saved=original.snapshotMap(),before=original.children[1].attrs.viewBox;
    const transforms=allIn(original).filter(n=>n.attrs["data-tag"]).map(n=>n.attrs.transform);
    original.dispose();
    const restored=Viz.tagbenchConstellation(m,()=>{},saved.picked,{...options,resume:saved});
    restored.resumeMap(saved);
    assert.equal(restored.children[1].attrs.viewBox,before);
    assert.deepEqual(allIn(restored).filter(n=>n.attrs["data-tag"]).map(n=>n.attrs.transform),transforms);
    const after=restored.snapshotMap();
    for(const key of ["zoom","pan","positions","picked","query","qualityEnabled","branchTrail","overviewZoom"])
      assert.deepEqual(after[key],saved[key]);
    restored.dispose();
  }

  // A shared threshold reveals all eligible on-screen covers, even small
  // or label-collision-hidden nodes. Zooming out hides them again.
  const previewModel=Viz.tagbenchModel(Array.from({length:10},(_,i)=>({tags:["anchor","peer_"+i],coverIndex:i})));
  let requests=0;
  const previews=Viz.tagbenchConstellation(previewModel,()=>{},null,{
    coverForTag:(tag,frame,size)=>{requests++;return "/preview/"+tag+"?size="+size;}
  });
  const previewSvg=previews.children[1];
  assert.equal(requests,0);
  const anchorNode=previewModel.nodes.find(n=>n.tag==="anchor");
  const wheelPreview=(direction)=>{
    previewSvg.handlers.wheel({deltaY:direction,clientX:anchorNode.x,clientY:anchorNode.y,
      target:{closest:()=>null},preventDefault(){}});
  };
  for(let i=0;i<14;i++)wheelPreview(-1);
  const coversIn=()=>allIn(previews).filter(n=>String(n.attrs.href||"").startsWith("/preview/"));
  assert.ok(coversIn().length>0);
  assert.ok(coversIn().some(n=>Number(n.parent.attrs.opacity)>0&&Number(n.parent.attrs.opacity)<=1));
  assert.ok(coversIn().every(n=>{
    const caption=n.parent.children.find(c=>c.attrs.class==="studio-tb-cover-caption");
    if(!caption||caption.attrs["clip-path"]!==n.attrs["clip-path"])return false;
    const text=caption.children.find(c=>c.attrs["text-anchor"]==="middle");
    const spans=text?.children||[],names=spans.slice(0,-1),count=spans[spans.length-1];
    return names.length>0&&names.every(c=>c.attrs.fill&&c.attrs.fill!=="#fff"&&
      c.attrs.stroke==="#fff"&&Number(c.attrs["stroke-width"])>0)&&
      text.attrs.fill==="#fff"&&count?.attrs.fill===undefined&&
      String(count?.textContent||"").endsWith(" images");
  }));
  assert.ok(coversIn().every(n=>/size=(128|256|512|768)$/.test(n.attrs.href)));
  for(let i=0;i<14;i++)wheelPreview(1);
  assert.ok(coversIn().every(n=>Number(n.parent.attrs.opacity)===0));
  previews.dispose();

  // Exact intersection pools must be rebuilt from the full matching rows,
  // not from a tag's pre-existing eight global samples.
  const scopedRows=[
    ...Array.from({length:20},(_,i)=>({tags:["male"],coverIndex:i})),
    {tags:["male","pink nose"],coverIndex:20},
    {tags:new Set(["male","pink nose","blue eyes"]),coverIndex:21},
    {tags:["pink nose","blue eyes"],coverIndex:22},
    {tags:["male","pink nose"]}, // missing image
    {tags:["male","pink nose extra"],coverIndex:23},
    {tags:["MALE"," Pink Nose "],coverIndex:24}
  ];
  const pink=Viz.scopedCoverSamples(scopedRows,["pink nose"]);
  assert.deepEqual(pink.get("male"),[20,21,24]);
  assert.deepEqual(pink.get("pink nose"),[20,21,22,24]);
  assert.deepEqual(pink.get("blue eyes"),[21,22]);
  const pair=Viz.scopedCoverSamples(scopedRows,["pink nose","male"]);
  assert.deepEqual(pair.get("blue eyes"),[21]);
  assert.equal(Viz.scopedCoverSamples(scopedRows,["absent"]).size,0);
  assert.equal(Viz.scopedCoverSamples(scopedRows).get("male").length,8);

  // One pending timer, capped random batches, actual href advancement,
  // pause while Waterfall is open, and cleanup when the map is disposed.
  const oldTimeout=global.setTimeout,oldClear=global.clearTimeout,oldMatch=global.matchMedia,oldPerformance=global.performance;
  let slideTick=null,starts=0,stops=0,waterfallState=null,clock=0,scheduled=null;
  try{
    global.performance={now:()=>clock};
    global.setTimeout=(fn,ms)=>{
      assert.equal(slideTick,null,"only one preview timeout may be pending");
      assert.ok(ms>0&&ms<=2800);
      scheduled=clock+ms;starts++;
      slideTick=()=>{const at=scheduled;slideTick=null;scheduled=null;clock=at;fn();};
      return starts;
    };
    global.clearTimeout=()=>{slideTick=null;scheduled=null;stops++;};
    const choices=[0,.5,.999,0,.5,.2,.7,.3,0];
    const advanced=[];
    const staggered=Viz.coverSlideClock(tag=>advanced.push([tag,clock]),()=>choices.shift()??.5);
    const eligible=Array.from({length:10},(_,i)=>"orb-"+i);
    staggered.sync(eligible);
    assert.equal(scheduled,1200);
    slideTick();
    assert.equal(advanced.length,3);
    assert.equal(new Set(advanced.map(row=>row[0])).size,3);
    assert.ok(advanced.every(row=>eligible.includes(row[0])));
    const previousBatch=advanced.map(row=>row[0]);
    slideTick();
    assert.equal(advanced.length,6);
    assert.equal(new Set(advanced.slice(3).map(row=>row[0])).size,3);
    assert.ok(advanced.slice(3).some(row=>!previousBatch.includes(row[0])));
    staggered.sync(["second"]); // leaving view removes all other candidates
    slideTick();assert.equal(advanced.at(-1)[0],"second");
    staggered.sync([]);assert.equal(slideTick,null);
    staggered.stop();assert.equal(slideTick,null);
    clock=0;starts=0;stops=0;
    global.matchMedia=()=>({matches:false});
    const rotating=Viz.tagbenchConstellation(graph,()=>{},"paws",{
      ...options,preferences:{elasticity:0},
      coverForTag:(tag,frame=0)=>tag==="paws"?"/slide-"+frame:null,
      coverCountForTag:tag=>tag==="paws"?3:0,
      waterfallScale:()=>80,
      openWaterfall:(tag,peer,state)=>{waterfallState={tag,peer,state};}
    });
    const initial=rotating.snapshotMap();
    rotating.resumeMap({...initial,zoom:Viz.coverZoomLevels(initial.overviewZoom,true).start});
    rotating.isConnected=true;
    rotating.setPreferences({elasticity:0});
    assert.equal(starts,0);
    assert.ok(allIn(rotating).filter(node=>node.attrs.href==="/slide-0").every(n=>Number(n.parent.attrs.opacity)===0));
    // Wheel zoom is immediate even with motion enabled. Keep the pointer at
    // the camera center and outside the selected node to avoid Waterfall.
    const rotSvg=rotating.children[1];
    for(let i=0;i<7;i++){
      const [x,y,w,h]=rotSvg.attrs.viewBox.split(" ").map(Number);
      rotSvg.handlers.wheel({deltaY:-1,clientX:x+w/2,clientY:y+h/2,
        target:{closest:()=>null},preventDefault(){}});
    }
    assert.equal(starts,1);
    const cover=allIn(rotating).find(node=>node.attrs.href==="/slide-0");
    assert.ok(cover);
    slideTick();assert.equal(cover.attrs.href,"/slide-1");
    slideTick();assert.equal(cover.attrs.href,"/slide-2");
    slideTick();assert.equal(cover.attrs.href,"/slide-0");
    const activeStarts=starts;
    rotating.setPreferences({elasticity:0});
    assert.equal(starts,activeStarts,"Repeated appearance updates must not start another timer");
    byLabel(rotating,"Open paws in Waterfall").handlers.click();
    assert.equal(waterfallState.tag,"paws");
    assert.equal(waterfallState.state.picked,"paws");
    byLabel(rotating,"View images tagged paws").handlers.click();
    assert.equal(slideTick,null);
    assert.equal(stops,1);
    byLabel(rotating,"Open this collection in Waterfall").handlers.click();
    assert.equal(waterfallState.state.imageIndex,0);
    rotating.handlers.keydown({key:"Escape",preventDefault(){},stopPropagation(){}});
    assert.equal(starts,activeStarts+1);
    rotating.dispose();
    assert.equal(stops,2);
    assert.equal(slideTick,null);
  } finally {
    global.setTimeout=oldTimeout;global.clearTimeout=oldClear;global.matchMedia=oldMatch;global.performance=oldPerformance;
  }

} finally {
  global.document=savedDoc;
  global.window=savedWin;
  global.ResizeObserver=savedResize;global.MutationObserver=savedMutation;global.matchMedia=savedMotion;
}
// One palette powers Constellation, Image Tags and All Tags. Direct
// right-click colors override automatic and legacy category assignments.
const assigned={tagColors:{lion:"#1357ab"},tags:{lion:"legacy"},
  colors:{legacy:"#ff6600"}};
const colored=Viz.tagbenchModel(captions2,assigned);
assert.equal(colored.nodes.find(n=>n.tag==="lion").color,"#1357ab");
assert.equal(colored.colors.get("lion"),"#1357ab");
assert.equal(Viz.colorForTag("LION",assigned),"#1357ab");
const auto=Viz.tagbenchModel(captions2);
Viz.setTagbenchPalette(auto.colors);
assert.equal(Viz.colorForTag("lion",{tags:{},colors:{}}),
  auto.colors.get("lion"),"Image Tags and All Tags use the same graph hue");
Viz.setTagbenchPalette(null);

console.log("Caption Studio visualization co-occurrence and double-click checks passed");

assert.equal(Viz.constellationPrefs({glass:true}).glassNodes,false,"old default glass preference must not override restored appearance");

const covers=Viz.tagbenchModel(Array.from({length:200},(_,i)=>({tags:["common", "only_"+i],coverIndex:i})));
assert.equal(covers.covers.get("common"),0);
assert.equal(covers.coverSamples.get("common").length,8);
assert.equal(new Set(covers.coverSamples.get("common")).size,8);
assert.equal(covers.coverSamples.get("common")[0],0);
assert.equal(covers.coverSamples.has("only_0"),false);
assert.deepEqual(covers.coverSamples,Viz.tagbenchModel(Array.from({length:200},(_,i)=>({tags:["common","only_"+i],coverIndex:i}))).coverSamples);
console.log("Bounded deterministic slideshow samples passed");

const loss=Viz.summarizeAtlasLoss([
  {tags:["lion","lion","mane"],recent:2,verdict:"stuck"},
  {tags:["lion"],recent:0},
  {tags:["fox"],recent:-1,verdict:"suspect"},
  {tags:["lion"],recent:null},
  {tags:["lion"],recent:NaN}
],[{id:0,memberTags:["lion","mane"]},{id:1,memberTags:["fox"]}]);
assert.equal(loss.tags.get("lion").measured,2);
assert.equal(loss.tags.get("lion").mean,1);
assert.equal(loss.tags.get("lion").stuck,1);
assert.equal(loss.communities.get(0).measured,2);
assert.equal(loss.communities.get(0).mean,1);
assert.equal(loss.baseline.measured,3);
assert.equal(loss.baseline.mean,1/3);
assert.equal(Viz.lossTone(loss.tags.get("lion"),loss.baseline),"var(--text-muted)");
assert.equal(Viz.lossTone({measured:3,mean:2},loss.baseline),"var(--danger)");
assert.equal(Viz.lossTone({measured:3,mean:-1},loss.baseline),"var(--success)");
assert.equal(Viz.lossTone({measured:3,mean:loss.baseline.mean},loss.baseline),"var(--text-muted)");
assert.equal(Viz.lossTone({measured:2,mean:-1},loss.baseline),"var(--text-muted)");
const warningModel=Viz.tagbenchModel([{tags:["blue eyes","blue eyes","blue_eyes","lion"]},{tags:["blue-eyes","lion"]}]);
assert.equal(warningModel.warnings.get("blue eyes").duplicates,1);
assert.equal(warningModel.warnings.get("blue eyes").variantCount,2);
assert.equal(warningModel.warnings.has("lion"),false);
assert.equal(warningModel.atlas.clusters.reduce((sum,c)=>sum+c.imageCount,0)>=2,true);
console.log("Loss aggregation, no double counting, low-sample caution and caption warnings passed");

assert.equal(Viz.tagDirection(760,2400,800),1);
assert.equal(Viz.tagDirection(760,800,2400),-1);
assert.equal(Viz.tagDirection(80,100,100),0);
assert.equal(Viz.tagDirection(2,100,2),0);
assert.equal(Viz.tagDirection(20,100,60),0);
const arrow=Viz.tagArrow({x:0,y:0},{x:100,y:0},20,8,4);
assert.ok(arrow&&Math.abs(Math.hypot(arrow[0].x-100,arrow[0].y)-20)<.1);
assert.equal(Viz.tagArrow({x:0,y:0},{x:10,y:0},20,8,4),null);
console.log("Directional tag associations and arrow geometry passed");

const levels=Viz.coverZoomLevels(1);
assert.equal(Viz.coverZoomOpacity(1,1),0);
assert.equal(Viz.coverZoomOpacity(levels.start,1),0);
assert.ok(Math.abs(Viz.coverZoomOpacity((levels.start+levels.end)/2,1)-.5)<1e-9);
assert.equal(Viz.coverZoomOpacity(levels.end,1),1);
assert.equal(Viz.coverZoomOpacity(5,1),1);
for(const fit of [.2,.35,.7,1,1.6]){
  const prior=Math.max(1.1,Math.min(2.2,fit*1.45));
  const next=Viz.coverZoomLevels(fit);
  assert.equal(next.start,fit);
  assert.ok(Math.abs(next.end-fit-.45*(prior-fit))<1e-9);
  assert.equal(Viz.coverZoomOpacity(fit,fit),0);
  assert.equal(Viz.coverZoomOpacity(fit+.45*(prior-fit),fit),1);
  assert.equal(Viz.coverZoomOpacity(next.end,fit),1);
  assert.equal(Viz.coverZoomOpacity(fit+4*Number.EPSILON,fit),0);
  assert.equal(Viz.coverZoomOpacity(next.end-4*Number.EPSILON,fit),1);
  const focused=Viz.coverZoomLevels(fit,true);
  assert.equal(focused.start,fit*.94);
  assert.equal(Viz.coverZoomOpacity(focused.start,fit,true),0);
  assert.ok(Viz.coverZoomOpacity(fit,fit,true)>0);
  assert.equal(Viz.coverZoomOpacity(next.end,fit,true),1);
}
console.log("Consistent zoom-gated image previews and opacity fade passed");
for(const fit of [.2,.35,.7,1,1.6]){
  const {start,end}=Viz.coverZoomLevels(fit);
  assert.deepEqual(Viz.nebulaStyle(start,fit),{intensity:1,contours:1});
  assert.deepEqual(Viz.nebulaStyle(end,fit),{intensity:.25,contours:.25});
  assert.deepEqual(Viz.nebulaStyle(start,fit,true),{intensity:.15,contours:.25});
  let previous=1;
  for(let i=0;i<=100;i++){
    const style=Viz.nebulaStyle(start+(end-start)*i/100,fit);
    assert.ok(style.intensity<=previous+1e-9&&style.intensity>=.25);
    previous=style.intensity;
  }
}
const nebulaAnchor={x:400,y:300},nebulaPoint={x:560,y:190};
for(const factor of [1,1.1,1.25,1.45]){
  const expanded={x:nebulaAnchor.x+(nebulaPoint.x-nebulaAnchor.x)*factor,
    y:nebulaAnchor.y+(nebulaPoint.y-nebulaAnchor.y)*factor};
  const fixed=Viz.nebulaFocusPoint(expanded,nebulaAnchor,factor);
  assert.ok(Math.hypot(fixed.x-nebulaPoint.x,fixed.y-nebulaPoint.y)<1e-9);
}
console.log("Nebula intensity and fixed-layout texture coordinates passed");

assert.equal(Viz.coverResolution(80),128);
assert.equal(Viz.coverResolution(180),256);
assert.equal(Viz.coverResolution(300),512);
assert.equal(Viz.coverResolution(220,2),512);
assert.equal(Viz.coverResolution(2000),768);
assert.deepEqual(Viz.coverLabelLines("green leaves",7),["green","leaves"]);
assert.deepEqual(Viz.coverLabelLines("a very long descriptive tag",8),["a very","long de…"]);
assert.ok(Viz.coverLabelLines("averylongunbrokenword",6).every(line=>Array.from(line).length<=6));
console.log("Adaptive thumbnail tiers and bounded in-circle label wrapping passed");
