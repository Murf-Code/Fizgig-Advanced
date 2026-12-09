/* TagBench-inspired frequency waterfall and interactive tag constellation.
 * Analysis uses local captions only; no API or GPU required.
 */
const CaptionStudioViz = (() => {
  const lower = tag => String(tag).trim().toLocaleLowerCase();
  // Stable, theme-derived tag hues. Category assignments can override these.
  const tagPalette = ["--accent","--data-teal","--data-blue","--special",
    "--data-green","--data-orange","--accent-hover","--special-soft"];
  let generatedTagColors=new Map();
  const setTagbenchPalette=palette=>{
    generatedTagColors=palette instanceof Map?palette:new Map();
  };
  function colorForTag(tag, categories) {
    const key=lower(tag);
    if(/^#[0-9a-f]{6}$/i.test(categories?.tagColors?.[key]||""))
      return categories.tagColors[key];
    const category=categories?.tags?.[key];
    if(category&&categories?.colors?.[category])return categories.colors[category];
    if(categories?.generatedColors?.has(key))return categories.generatedColors.get(key);
    if(generatedTagColors.has(key))return generatedTagColors.get(key);
    let hash=2166136261;
    for(const character of key)hash=Math.imul(hash^character.codePointAt(0),16777619)>>>0;
    return "var("+tagPalette[hash%tagPalette.length]+")";
  }


  function buildGraph(index, captions, maxTags = 48) {
    const top = index.slice(0, Math.min(maxTags, index.length));
    const selected = new Set(top.map(x => x[0]));
    const links = new Map();
    for (const tags of captions) {
      const present = [...new Set(tags.map(lower).filter(tag => selected.has(tag)))];
      for (let a = 0; a < present.length; a++)
        for (let b = a + 1; b < present.length; b++) {
          const pair = [present[a], present[b]].sort();
          const key = pair.join("\u0000");
          links.set(key, (links.get(key) || 0) + 1);
        }
    }
    // Rank links by how much more often two tags occur together than chance.
    // Raw co-occurrence counts would connect virtually every common tag.
    const frequencies=new Map(top.map(([tag,count])=>[lower(tag),count]));
    const total=Math.max(1,captions.length);
    const edges = [...links].map(([pair,count]) => {
      const [a,b] = pair.split("\u0000");
      const expected=(frequencies.get(a)||0)*(frequencies.get(b)||0)/total;
      return {a,b,count,strength:count/Math.max(1,expected)};
    }).filter(x=>x.count>=2&&x.strength>1.05)
      .sort((a,b)=>b.strength-a.strength||b.count-a.count).slice(0,90);
    const nodes = top.map(([tag,count],i) => {
      const angle = i * 2.399963229728653;
      const radius = 46 + 235 * Math.sqrt((i+1)/Math.max(top.length,1));
      return {tag,count,x:400+radius*Math.cos(angle),y:280+radius*Math.sin(angle)};
    });
    // Relax linked tags closer and unrelated tags apart, deterministically.
    const lookup = new Map(nodes.map((n,i) => [n.tag,i]));
    for(let tick=0; tick<48; tick++) {
      const fx=nodes.map(()=>0),fy=nodes.map(()=>0);
      for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){
        const dx=nodes[j].x-nodes[i].x,dy=nodes[j].y-nodes[i].y,d2=Math.max(100,dx*dx+dy*dy);
        const push=34000/d2;
        fx[i]-=dx*push/Math.sqrt(d2);fy[i]-=dy*push/Math.sqrt(d2);
        fx[j]+=dx*push/Math.sqrt(d2);fy[j]+=dy*push/Math.sqrt(d2);
      }
      for(const edge of edges){
        const a=lookup.get(edge.a),b=lookup.get(edge.b);
        const dx=nodes[b].x-nodes[a].x,dy=nodes[b].y-nodes[a].y;
        const pull=Math.min(0.015,0.003+Math.log1p(edge.count)*0.0015);
        fx[a]+=dx*pull;fy[a]+=dy*pull;fx[b]-=dx*pull;fy[b]-=dy*pull;
      }
      nodes.forEach((n,i)=>{n.x=Math.max(42,Math.min(758,n.x+fx[i]*0.7));
        n.y=Math.max(37,Math.min(523,n.y+fy[i]*0.7));});
    }
    return {nodes,edges};
  }

  function waterfall(index, onPick, categories) {
    const root = document.createElement("div");
    root.className = "studio-waterfall";
    root.setAttribute("aria-label","Tag frequency waterfall");
    if(!index.length){
      const empty=document.createElement("p");
      empty.className="field-hint";
      empty.textContent="No matching tags. Clear Search Tags to see frequencies.";
      root.append(empty);
      return root;
    }
    const max = Math.max(1,...index.slice(0,75).map(x=>x[1]));
    for(const [tag,count] of index.slice(0,75)) {
      const btn=document.createElement("button");
      btn.type="button";btn.className="studio-waterfall-row";
      btn.style.setProperty("--studio-tag-color",colorForTag(tag,categories));
      const label=document.createElement("span");
      label.textContent=tag;label.className="studio-waterfall-label";
      const track=document.createElement("span");
      track.className="studio-waterfall-track";
      const bar=document.createElement("span");
      bar.className="studio-waterfall-bar";
      bar.style.width=Math.max(1,(count/max)*100)+"%";
      track.append(bar);
      const value=document.createElement("span");
      value.textContent=String(count);value.className="studio-waterfall-count";
      btn.append(label,track,value);
      btn.title=tag+": "+count+" images · filter by exact tag";
      btn.addEventListener("click",()=>onPick(tag));
      root.append(btn);
    }
    return root;
  }

  function constellation(index, captions, onPick, categories) {
    const graph=buildGraph(index,captions);
    const holder=document.createElement("div");
    holder.className="studio-constellation";
    if(!graph.nodes.length){
      const empty=document.createElement("p");
      empty.className="field-hint";
      empty.textContent="No matching tags. Clear Search Tags to view the constellation.";
      holder.append(empty);
      return holder;
    }
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("role","group");svg.setAttribute("aria-label","Interactive tag co-occurrence constellation");
    const ns="http://www.w3.org/2000/svg";
    const make=(name,attrs={},parent=svg)=>{
      const el=document.createElementNS(ns,name);
      for(const [key,value] of Object.entries(attrs))el.setAttribute(key,String(value));
      parent.append(el);return el;
    };
    const lookup=new Map(graph.nodes.map(node=>[node.tag,node]));
    let box={x:0,y:0,w:800,h:560};
    const view=()=>svg.setAttribute("viewBox",[box.x,box.y,box.w,box.h].join(" "));
    view();
    for(const edge of graph.edges){
      const a=lookup.get(edge.a),b=lookup.get(edge.b);
      const line=make("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,
        "stroke-width":Math.min(4,0.5+Math.sqrt(edge.count)/2),class:"studio-star-edge"});
      make("title",{},line).textContent=edge.a+" + "+edge.b+" · "+edge.count+" images";
    }
    for(const node of graph.nodes) {
      const g=make("g",{class:"studio-star-node",role:"button",tabindex:"0"});
      const r=Math.min(18,6+Math.sqrt(node.count)*0.85);
      const circle=make("circle",{cx:node.x,cy:node.y,r},g);
      circle.style.fill=colorForTag(node.tag,categories);
      make("text",{x:node.x+Math.min(r+4,23),y:node.y+4},g).textContent=node.tag;
      make("title",{},g).textContent=node.tag+" · "+node.count+" images";
      g.addEventListener("click",()=>onPick(node.tag));
      g.addEventListener("keydown",e=>{
        if(e.key==="Enter"||e.key===" "){e.preventDefault();onPick(node.tag);}
      });
    }
    let drag=null;
    svg.addEventListener("pointerdown",e=>{
      if(e.target.closest(".studio-star-node"))return;
      drag={x:e.clientX,y:e.clientY,ox:box.x,oy:box.y};
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove",e=>{
      if(!drag)return;
      const rect=svg.getBoundingClientRect();
      box.x=drag.ox-(e.clientX-drag.x)*box.w/rect.width;
      box.y=drag.oy-(e.clientY-drag.y)*box.h/rect.height;view();
    });
    svg.addEventListener("pointerup",()=>drag=null);
    svg.addEventListener("pointercancel",()=>drag=null);
    svg.addEventListener("wheel",e=>{
      e.preventDefault();
      const next=Math.max(250,Math.min(1600,box.w*(e.deltaY>0?1.12:0.89)));
      const rect=svg.getBoundingClientRect(),fractionX=(e.clientX-rect.left)/rect.width,
        fractionY=(e.clientY-rect.top)/rect.height;
      box.x+=(box.w-next)*fractionX;
      box.y+=(box.h-next*0.7)*fractionY;
      box.w=next;box.h=next*0.7;view();
    },{passive:false});
    const hint=document.createElement("div");
    hint.className="field-hint";
    hint.textContent=graph.nodes.length+" tags · "+graph.edges.length+
      " above-chance connections · drag to pan, scroll to zoom, click tag to filter";
    holder.append(svg,hint);return holder;
  }

  // Adapted from the user-supplied TagBench 1.2 Explore.tsx. TagBench's
  // "Waterfall" is a picture masonry gallery, not a frequency bar chart.
  // Constellation uses its 120-node, link-weighted cluster/physics arrangement,
  // count-bearing orbs, label colors, focus relationships and pan/zoom controls.
  const TB_HUES=["#ff4d6d","#ff7a59","#f0b429","#d6e15a","#3ddc97",
    "#2ee6c7","#3ec6ff","#5b8cff","#9b6bff","#ff7ab6"];
  const TB_SPECIES=/wolf|fox|lion|feline|cat|dragon|horse|avian|bird|shark|rabbit|deer|tiger|leopard|anthro|feral|kobold|bear|otter|sergal/i;
  const TB_FAMILIES=[
    /\b(solo|duo|trio|group|multiple|couple|pair)\b/i,
    /\bfur\b|\beyes?\b|sclera|pupil|iris|\bskin\b|marking|\b(black|brown|white|grey|gray|tan|pale|pink|red|blue|green|yellow|orange|purple|dark|light)\s+body\b/i,
    /jewelry|piercing|bracelet|earring|anklet|necklace|\bring\b/i,
    /cloth|shirt|dress|\bwear\b|loincloth|glove|topless|nude|\bpant|skirt|jacket|collar|outfit|clothed/i,
    TB_SPECIES,
    /look|smile|\bmouth\b|standing|sitting|holding|blush|gaze/i,
    /\bmale\b|\bfemale\b|gender|\bboy\b|\bgirl\b/i,
    /outdoor|indoor|\bnight\b|background|\bsky\b|outside|\blight\b/i,
    /\b(book|bottle|cup|lamp|plant|container|fire|candle|box|bag|phone|camera|sword|spear|weapon|food|drink|chair|table|bed)\b/i,
    /\bfull body\b|\bupper body\b|\blower body\b|\bbust\b|\bportrait\b|\bclose[- ]?up\b|\bcowboy shot\b/i,
    /paw|claw|tail|whisker|fang|\bear\b|finger|toe|\bfeet\b|\bfoot\b|nipple|breast|pectoral|\babs\b|muscular|tuft|\bnose\b|muzzle|horn|wing|thigh|biped|\bbody\b|digitigrade|\bhair\b|navel|collarbone|eyebrow/i
  ];
  const tbFamily=tag=>{
    const name=lower(tag).replace(/_/g," ");
    const species=TB_SPECIES.test(name);
    if(species&&name.includes("character"))return 11;
    const i=TB_FAMILIES.findIndex(test=>test.test(name));
    return i<0?null:i;
  };
  const tbStem=tag=>{
    let w=lower(tag).replace(/[\s_]/g,"");
    if(w.endsWith("ing")&&w.length>6)w=w.slice(0,-3);
    else if(w.endsWith("ed")&&w.length>5)w=w.slice(0,-2);
    else if(w.endsWith("es")&&w.length>4)w=w.slice(0,-2);
    else if(w.endsWith("s")&&w.length>3)w=w.slice(0,-1);
    return w;
  };
  // Stable semantic cluster identity, blended toward the active theme's
  // foreground for readability on both light and dark surfaces.
  const tbHue=(id,colorMix=72)=>{
    const hue=id<TB_HUES.length?TB_HUES[id]:
      "hsl("+Math.round(id*137.508%360)+" 72% 62%)";
    return "color-mix(in srgb, "+hue+" "+colorMix+"%, var(--text-primary))";
  };
  // Caption diagnostics are evidence, never automatic correction.
  function captionWarnings(items,all){
    const warnings=new Map(),forms=new Map();
    for(const item of items){
      const seen=new Set(),duplicates=new Set();
      for(const raw of item.tags||[]){
        const tag=lower(raw);if(!tag)continue;
        if(seen.has(tag))duplicates.add(tag);
        seen.add(tag);
      }
      for(const tag of duplicates){
        const w=warnings.get(tag)||{duplicates:0,variants:[]};
        w.duplicates++;warnings.set(tag,w);
      }
    }
    for(const {tag} of all){
      const key=tag.replace(/[\s_-]+/g,"");
      if(key.length<3)continue;
      if(!forms.has(key))forms.set(key,[]);
      forms.get(key).push(tag);
    }
    for(const tags of forms.values())if(tags.length>1){
      for(const tag of tags){
        const w=warnings.get(tag)||{duplicates:0,variants:[]};
        w.variants=tags.slice(0,6).filter(t=>t!==tag);
        w.variantCount=tags.length-1;warnings.set(tag,w);
      }
    }
    return warnings;
  }
  // One contribution per image per tag and per community, never per
  // occurrence or pair. Missing measurements are not treated as zero.
  function summarizeAtlasLoss(items,groups){
    const groupByTag=new Map();
    for(const g of groups||[])for(const tag of g.memberTags)groupByTag.set(tag,g.id);
    const tags=new Map(),communities=new Map(),baseline={measured:0,sum:0,squares:0};
    const accumulate=(map,key,value,verdict)=>{
      let row=map.get(key);
      if(!row){row={measured:0,sum:0,stuck:0,suspect:0};map.set(key,row);}
      if(value!==null){row.measured++;row.sum+=value;}
      if(verdict==="stuck")row.stuck++;
      if(verdict==="suspect")row.suspect++;
    };
    for(const item of items){
      const unique=new Set((item.tags||[]).map(lower).filter(Boolean));
      if(!unique.size)continue;
      const raw=item.recent;
      const value=raw!=null&&Number.isFinite(Number(raw))?Number(raw):null;
      if(value!==null){
        baseline.measured++;baseline.sum+=value;baseline.squares+=value*value;
      }
      const memberships=new Set();
      for(const tag of unique){
        accumulate(tags,tag,value,item.verdict);
        if(groupByTag.has(tag))memberships.add(groupByTag.get(tag));
      }
      for(const id of memberships)accumulate(communities,id,value,item.verdict);
    }
    const mean=baseline.measured?baseline.sum/baseline.measured:null;
    const deviation=baseline.measured?Math.sqrt(Math.max(0,baseline.squares/baseline.measured-mean*mean)):0;
    for(const map of [tags,communities])for(const row of map.values()){
      row.mean=row.measured?row.sum/row.measured:null;delete row.sum;
    }
    return {tags,communities,baseline:{measured:baseline.measured,mean,deviation}};
  }
  // Reuse the per-image Stuck/Easy theme colors, but retain the
  // independent relative-loss interpretation for aggregate tag rings.
  const LOSS_RING_KEY=[
    ["var(--danger)","Higher loss"],
    ["var(--success)","Lower loss"],
    ["var(--text-muted)","Similar / limited"]
  ];
  function lossTone(row,baseline){
    if(!row||row.measured<3||baseline?.measured<3||!Number.isFinite(baseline?.mean)||!Number.isFinite(row.mean))
      return LOSS_RING_KEY[2][0];
    const delta=row.mean-baseline.mean,threshold=Math.max(.000001,baseline.deviation*.15);
    return delta>threshold?LOSS_RING_KEY[0][0]:delta< -threshold?LOSS_RING_KEY[1][0]:LOSS_RING_KEY[2][0];
  }
  function tagbenchGraph(items) {
    // Bound pair storage by the visible vocabulary. Search still indexes every tag.
    const counts=new Map(),covers=new Map(),coverSamples=new Map();
    for(const it of items){
      const unique=new Set((it.tags||[]).map(lower).filter(Boolean));
      for(const tag of unique){
        counts.set(tag,(counts.get(tag)||0)+1);
        if(Number.isInteger(it.coverIndex)){
          if(!covers.has(tag))covers.set(tag,it.coverIndex);
          else{
            // One fixed first cover and up to seven deterministic reservoir
            // samples. No unbounded per-tag lists, even for common tags.
            let samples=coverSamples.get(tag);
            if(!samples){samples=[covers.get(tag)];coverSamples.set(tag,samples);}
            if(samples.length<8)samples.push(it.coverIndex);
            else{
              const seen=counts.get(tag);
              const slot=(Math.imul(seen,0x9e3779b1)>>>0)%seen;
              if(slot>0&&slot<8)samples[slot]=it.coverIndex;
            }
          }
        }
      }
    }
    const all=[...counts].map(([tag,count])=>({tag,count}))
      .sort((a,b)=>b.count-a.count||a.tag.localeCompare(b.tag));
    const top=all.slice(0,120),width=top.length;
    // At most 120 visible tags: count each unordered pair in a bounded
    // numeric table, avoiding a string allocation and hash lookup per pair.
    // Keep first-seen order for stable sorting even when localeCompare ties.
    const ids=new Map(top.map((row,i)=>[row.tag,i]));
    const pairs=new Float64Array(width*width),used=[];
    const present=new Uint8Array(width),tags=[];
    for(const it of items){
      present.fill(0);tags.length=0;
      for(const raw of it.tags||[]){
        const id=ids.get(lower(raw));
        if(id===undefined||present[id])continue;
        present[id]=1;tags.push(id);
      }
      for(let i=0;i<tags.length;i++)for(let j=i+1;j<tags.length;j++){
        const a=tags[i],b=tags[j];
        const key=a<b?a*width+b:b*width+a;
        if(pairs[key]===0)used.push(key);
        pairs[key]++;
      }
    }
    const edges=used.map(key=>{
      const a=top[Math.floor(key/width)].tag,b=top[key%width].tag,w=pairs[key];
      return a<b?{a,b,w}:{a:b,b:a,w};
    }).sort((a,b)=>b.w-a.w||a.a.localeCompare(b.a)||a.b.localeCompare(b.b));
    const linkCounts=new Map();
    for(const edge of edges){
      linkCounts.set(edge.a,(linkCounts.get(edge.a)||0)+1);
      linkCounts.set(edge.b,(linkCounts.get(edge.b)||0)+1);
    }
    return {all,top,edges,linkCounts,covers,coverSamples,imageCount:items.length};
  }
  // Direction means observed asymmetric containment, not semantic ancestry.
  function tagDirection(shared,a,b){
    if(!Number.isFinite(shared)||shared<5||shared>Math.min(a,b))return 0;
    const left=shared/a,right=shared/b;
    return right>=.72&&right-left>=.25?1:left>=.72&&left-right>=.25?-1:0;
  }
  function tagArrow(from,to,targetRadius,length,width,orientation=1){
    const dx=to.x-from.x,dy=to.y-from.y;
    const cx=(from.x+to.x)/2-dy*.09*orientation,cy=(from.y+to.y)/2+dx*.09*orientation;
    if(Math.hypot(dx,dy)<=targetRadius+length)return null;
    const point=t=>({x:(1-t)**2*from.x+2*(1-t)*t*cx+t*t*to.x,y:(1-t)**2*from.y+2*(1-t)*t*cy+t*t*to.y});
    let lo=0,hi=1;
    for(let i=0;i<12;i++){
      const mid=(lo+hi)/2,p=point(mid);
      if(Math.hypot(p.x-to.x,p.y-to.y)>targetRadius)lo=mid;else hi=mid;
    }
    const t=(lo+hi)/2,tip=point(t);
    const tx=(1-t)*(cx-from.x)+t*(to.x-cx),ty=(1-t)*(cy-from.y)+t*(to.y-cy);
    const norm=Math.hypot(tx,ty)||1,ux=tx/norm,uy=ty/norm;
    return [tip,{x:tip.x-ux*length-uy*width,y:tip.y-uy*length+ux*width},
      {x:tip.x-ux*length+uy*width,y:tip.y-uy*length-ux*width}];
  }
  function bundledEdgeRoute(from,to,sourceRadius,targetRadius,bundle){
    const dx=to.x-from.x,dy=to.y-from.y,d=Math.hypot(dx,dy);
    if(!(d>sourceRadius+targetRadius+1))return null;
    const ux=dx/d,uy=dy/d;
    const bx=bundle?.x??ux,by=bundle?.y??uy;
    const norm=Math.hypot(bx,by)||1;
    // Share a launch direction, but stay within the target's hemisphere.
    let sx=.45*ux+.55*bx/norm,sy=.45*uy+.55*by/norm;
    const sn=Math.hypot(sx,sy)||1;sx/=sn;sy/=sn;
    if(sx*ux+sy*uy<.45){sx=ux;sy=uy;}
    const start={x:from.x+sx*sourceRadius,y:from.y+sy*sourceRadius};
    const end={x:to.x-ux*targetRadius,y:to.y-uy*targetRadius};
    const span=d-sourceRadius-targetRadius;
    const c1={x:start.x+sx*span*.48,y:start.y+sy*span*.48};
    const c2={x:end.x-ux*span*.27,y:end.y-uy*span*.27};
    const label={x:(start.x+3*c1.x+3*c2.x+end.x)/8,y:(start.y+3*c1.y+3*c2.y+end.y)/8};
    return {start,end,c1,c2,label,path:"M "+start.x+" "+start.y+" C "+c1.x+" "+c1.y+" "+c2.x+" "+c2.y+" "+end.x+" "+end.y};
  }
  // Fraction of the actual circular artwork outside the visible rectangle.
  function orbOutsideFraction(p,r,b){
    if(!(r>0))return 0;
    if(p.x-r>=b.left&&p.x+r<=b.right&&p.y-r>=b.top&&p.y+r<=b.bottom)return 0;
    if(p.x+r<=b.left||p.x-r>=b.right||p.y+r<=b.top||p.y-r>=b.bottom)return 1;
    const cdf=x=>{const u=Math.max(-1,Math.min(1,x/r));return .5+(Math.asin(u)+u*Math.sqrt(1-u*u))/Math.PI;};
    if(p.y-r>=b.top&&p.y+r<=b.bottom)return 1-cdf(b.right-p.x)+cdf(b.left-p.x);
    if(p.x-r>=b.left&&p.x+r<=b.right)return 1-cdf(b.bottom-p.y)+cdf(b.top-p.y);
    // At corners, integrate the vertically clipped circular cross-section.
    const lo=Math.max(-r,b.left-p.x),hi=Math.min(r,b.right-p.x),step=(hi-lo)/128;
    let area=0;
    for(let i=0;i<128;i++){
      const x=lo+(i+.5)*step,h=Math.sqrt(Math.max(0,r*r-x*x));
      area+=Math.max(0,Math.min(h,b.bottom-p.y)-Math.max(-h,b.top-p.y))*step;
    }
    return Math.max(0,Math.min(1,1-area/(Math.PI*r*r)));
  }
  function cursorCaptionPosition(p,b,width,height,gap,pad){
    if(!p||!Number.isFinite(p.x)||!Number.isFinite(p.y)||
      width+2*pad>b.right-b.left||height+2*pad>b.bottom-b.top)return null;
    const hw=width/2,hh=height/2;
    const clamp=(n,lo,hi)=>Math.max(lo,Math.min(hi,n));
    const fits=q=>q.x-hw>=b.left+pad&&q.x+hw<=b.right-pad&&q.y-hh>=b.top+pad&&q.y+hh<=b.bottom-pad;
    // Prefer below-right; flip at viewport boundaries. The badge never
    // takes pointer events, and its offset stays in screen pixels.
    const candidates=[
      {x:p.x+gap+hw,y:p.y+gap+hh},{x:p.x-gap-hw,y:p.y+gap+hh},
      {x:p.x+gap+hw,y:p.y-gap-hh},{x:p.x-gap-hw,y:p.y-gap-hh}
    ];
    const direct=candidates.find(fits);
    if(direct)return direct;
    for(const q of candidates){
      const c={x:clamp(q.x,b.left+hw+pad,b.right-hw-pad),y:clamp(q.y,b.top+hh+pad,b.bottom-hh-pad)};
      if(Math.abs(c.x-p.x)>=hw+gap-1e-9||Math.abs(c.y-p.y)>=hh+gap-1e-9)return c;
    }
    return null;
  }
  function edgeCaptionPosition(route,b,discs,width,height,pad){
    if(!route||width+2*pad>b.right-b.left||height+2*pad>b.bottom-b.top)return null;
    const halfW=width/2,halfH=height/2;
    const clamp=(x,min,max)=>Math.max(min,Math.min(max,x));
    const clear=p=>discs.every(n=>Math.hypot(Math.max(0,Math.abs(p.x-n.x)-halfW),
      Math.max(0,Math.abs(p.y-n.y)-halfH))>=n.r+pad);
    let best=null,backup=null;
    for(let i=0;i<=40;i++){
      const u=i/40,s=1-u;
      const p={x:s*s*s*route.start.x+3*s*s*u*route.c1.x+3*s*u*u*route.c2.x+u*u*u*route.end.x,
        y:s*s*s*route.start.y+3*s*s*u*route.c1.y+3*s*u*u*route.c2.y+u*u*u*route.end.y};
      if(p.x<b.left||p.x>b.right||p.y<b.top||p.y>b.bottom)continue;
      for(const offset of [0,-1,1,-2,2]){
        const q={x:clamp(p.x,b.left+halfW+pad,b.right-halfW-pad),
          y:clamp(p.y+offset*(halfH+pad),b.top+halfH+pad,b.bottom-halfH-pad)};
        const score=Math.abs(u-.5)*height*5+Math.hypot(q.x-p.x,q.y-p.y);
        if(!backup||score<backup.score)backup={...q,score};
        if(clear(q)&&(!best||score<best.score))best={...q,score};
      }
    }
    // Extremely crowded maps still get a readable foreground badge.
    return best||backup;
  }
  function routeArrow(route,direction,length,width){
    const tip=direction===1?route.end:route.start,prior=direction===1?route.c2:route.c1;
    const dx=tip.x-prior.x,dy=tip.y-prior.y,d=Math.hypot(dx,dy);
    if(d<length*.5)return null;
    const x=dx/d,y=dy/d;
    return [tip,{x:tip.x-x*length-y*width,y:tip.y-y*length+x*width},
      {x:tip.x-x*length+y*width,y:tip.y-y*length-x*width}];
  }
  function focusedLineStyle(count,strength,highlighted=false,isolated=false){
    const dense=Math.min(1,Math.max(0,(count-8)/72)),s=Math.min(1,Math.max(0,strength));
    // Restore the original association-weighted thickness. Density only affects opacity.
    const width=1.25+9.5*s,opacity=Math.min(.9,1.2*(.36+.38*s)*(1-.45*dense));
    return {width:highlighted?Math.max(2,width*1.3):width,
      opacity:highlighted?1:isolated?opacity*.90:opacity};
  }
  function tagAffinity(shared,leftCount,rightCount){
    return shared/Math.sqrt(leftCount*rightCount)*shared/(shared+2);
  }
  // Multiscale atlas built in the existing bounded graph worker. Community
  // counts are tag occurrences, not unique images across several tags.
  // Pack siblings by placing each disk against an existing disk. The
  // bounded display hierarchy avoids all-pairs work on the full vocabulary.
  function packAtlasDiscs(rows,gap=3){
    const placed=[];
    for(const row of rows){
      const r=row.r;
      let x=0,y=0,best=Infinity;
      if(placed.length){
        for(const anchor of placed)for(let step=0;step<24;step++){
          const angle=step*Math.PI/12,d=anchor.r+r+gap;
          const px=anchor.x+Math.cos(angle)*d,py=anchor.y+Math.sin(angle)*d;
          const score=px*px+py*py;
          if(score>=best)continue;
          if(placed.some(other=>{
            const min=other.r+r+gap-1e-7;
            return (px-other.x)**2+(py-other.y)**2<min*min;
          }))continue;
          x=px;y=py;best=score;
        }
        if(!Number.isFinite(best))x=Math.max(...placed.map(n=>n.x+n.r))+r+gap;
      }
      placed.push({...row,x,y});
    }
    if(!placed.length)return {discs:[],radius:0,width:0,height:0};
    const left=Math.min(...placed.map(n=>n.x-n.r)),right=Math.max(...placed.map(n=>n.x+n.r));
    const top=Math.min(...placed.map(n=>n.y-n.r)),bottom=Math.max(...placed.map(n=>n.y+n.r));
    for(const n of placed){n.x-=(left+right)/2;n.y-=(top+bottom)/2;}
    return {discs:placed,radius:Math.max(...placed.map(n=>Math.hypot(n.x,n.y)+n.r)),width:right-left,height:bottom-top};
  }
  // Long-tail tags vote for a community through captions, not pairwise
  // rare-tag comparisons. Each caption contributes at most one vote per
  // rare tag; ambiguous captions abstain. Sparse evidence is linear in
  // observed caption tokens, and only clear majority assignments are used.
  function atlasAssignments(items,nodes,all){
    const byTag=new Map(nodes.map(n=>[n.tag,n]));
    const votes=new Map(),assignments=new Map();
    for(const item of items){
      const unique=new Set((item.tags||[]).map(lower).filter(Boolean));
      const weights=new Map();
      for(const tag of unique){
        const n=byTag.get(tag);
        if(n)weights.set(n.group,(weights.get(n.group)||0)+1/Math.sqrt(n.count));
      }
      let best=null,high=0,second=0;
      for(const [group,weight] of weights){
        if(weight>high){second=high;high=weight;best=group;}
        else second=Math.max(second,weight);
      }
      if(best===null||high<=second*1.15)continue;
      for(const tag of unique)if(!byTag.has(tag)){
        let row=votes.get(tag);
        if(!row)votes.set(tag,row=new Map());
        row.set(best,(row.get(best)||0)+1);
      }
    }
    for(const n of all){
      if(byTag.has(n.tag))continue;
      let best=null,high=0;
      for(const [id,count] of votes.get(n.tag)||[]){
        if(count>high){best=id;high=count;}
      }
      if(best!==null&&high>n.count/2)assignments.set(n.tag,best);
    }
    return assignments;
  }
  // A compact Gaussian stamp per node instead of checking every node at
  // every grid cell. The worker and live aura use the same geometry.
  function auraContours({left,top,step,nx,ny,grid},levels){
    return levels.map(level=>{
        const segments=[],threshold=level;
        for(let j=0;j<ny-1;j++)for(let i=0;i<nx-1;i++){
          const v=[grid[j*nx+i],grid[j*nx+i+1],grid[(j+1)*nx+i+1],grid[(j+1)*nx+i]];
          const p=[[left+i*step,top+j*step],[left+(i+1)*step,top+j*step],
            [left+(i+1)*step,top+(j+1)*step],[left+i*step,top+(j+1)*step]];
          const crossings=[];
          for(let k=0;k<4;k++){
            const next=(k+1)%4;
            if((v[k]>=threshold)===(v[next]>=threshold))continue;
            const t=(threshold-v[k])/(v[next]-v[k]);
            crossings.push([p[k][0]+t*(p[next][0]-p[k][0]),p[k][1]+t*(p[next][1]-p[k][1])]);
          }
          for(let k=0;k+1<crossings.length;k+=2)segments.push([...crossings[k],...crossings[k+1]]);
        }
        return segments;
      });
  }
  function auraDensity(rows,maxCount){
    if(!rows.length)return {x:0,y:0,spread:0,contours:[[],[],[]]};
    const x=rows.reduce((sum,n)=>sum+n.x,0)/rows.length;
    const y=rows.reduce((sum,n)=>sum+n.y,0)/rows.length;
    const sigma=27,padding=sigma*3;
    const left=Math.min(...rows.map(n=>n.x))-padding;
    const top=Math.min(...rows.map(n=>n.y))-padding;
    const width=Math.max(...rows.map(n=>n.x))+padding-left;
    const height=Math.max(...rows.map(n=>n.y))+padding-top;
    // Bound the grid even after a user drags a node a long distance.
    const step=Math.max(9,width/99,height/99);
    const nx=Math.min(100,Math.max(2,Math.ceil(width/step)+1));
    const ny=Math.min(100,Math.max(2,Math.ceil(height/step)+1));
    const grid=new Float32Array(nx*ny);let peak=0;
    for(const n of rows){
      const weight=Math.sqrt(n.count/Math.max(1,maxCount));
      const i0=Math.max(0,Math.ceil((n.x-padding-left)/step));
      const i1=Math.min(nx-1,Math.floor((n.x+padding-left)/step));
      const j0=Math.max(0,Math.ceil((n.y-padding-top)/step));
      const j1=Math.min(ny-1,Math.floor((n.y+padding-top)/step));
      for(let j=j0;j<=j1;j++)for(let i=i0;i<=i1;i++){
        const dx=left+i*step-n.x,dy=top+j*step-n.y,d2=dx*dx+dy*dy;
        if(d2<9*sigma*sigma){
          const k=j*nx+i;
          grid[k]+=weight*Math.exp(-d2/(2*sigma*sigma));
          peak=Math.max(peak,grid[k]);
        }
      }
    }
    const contours=auraContours({left,top,step,nx,ny,grid},[.16,.34,.60].map(level=>peak*level));
    return {x,y,spread:Math.max(45,...rows.map(n=>Math.hypot(n.x-x,n.y-y)+45)),contours,
      density:{left,top,step,nx,ny,grid,peak}};
  }
  // Event-driven cache: at most two contour rebuilds per second per moving
  // community. A stationary/released community gets one exact final rebuild.
  // Pan, zoom, theme changes and preview slides never invalidate geometry.
  // Smooth, translucent paint sampled from exactly the same field as
  // the contour lines. Keep a soft fringe beyond the outer contour.
  function auraPaintAlpha(value,peak){
    if(!(peak>0)||!(value>0))return 0;
    const t=Math.min(1,value/peak);
    return Math.round(255*Math.pow(t,.70));
  }
  // Merge neighbouring fields into one liquid surface: sum density,
  // average pigment. Separate distant components to preserve resolution.
  function mergeAuraFields(regions){
    const usable=regions.filter(r=>r.density?.peak>0).sort((a,b)=>
      a.density.left-b.density.left||a.density.top-b.density.top||
      a.density.nx-b.density.nx||a.density.ny-b.density.ny||
      a.rgb[0]-b.rgb[0]||a.rgb[1]-b.rgb[1]||a.rgb[2]-b.rgb[2]);
    const boxes=usable.map(({density:d})=>({left:d.left,top:d.top,right:d.left+(d.nx-1)*d.step,bottom:d.top+(d.ny-1)*d.step}));
    const parents=usable.map((_,i)=>i);
    const root=i=>{while(parents[i]!==i){parents[i]=parents[parents[i]];i=parents[i];}return i;};
    for(let i=0;i<boxes.length;i++)for(let j=0;j<i;j++){
      const a=boxes[i],b=boxes[j];
      if(a.left<=b.right&&a.right>=b.left&&a.top<=b.bottom&&a.bottom>=b.top)parents[root(i)]=root(j);
    }
    const groups=new Map();
    for(let i=0;i<usable.length;i++){
      const k=root(i);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(i);
    }
    const sample=(d,x,y)=>{
      const u=(x-d.left)/d.step,v=(y-d.top)/d.step;
      if(u<0||v<0||u>d.nx-1||v>d.ny-1)return 0;
      const i=Math.min(d.nx-2,Math.floor(u)),j=Math.min(d.ny-2,Math.floor(v));
      const fx=u-i,fy=v-j,k=j*d.nx+i;
      return ((d.grid[k]*(1-fx)+d.grid[k+1]*fx)*(1-fy)+
        (d.grid[k+d.nx]*(1-fx)+d.grid[k+d.nx+1]*fx)*fy)/d.peak;
    };
    const surfaces=[];
    for(const ids of groups.values()){
      const left=Math.min(...ids.map(i=>boxes[i].left)),top=Math.min(...ids.map(i=>boxes[i].top));
      const right=Math.max(...ids.map(i=>boxes[i].right)),bottom=Math.max(...ids.map(i=>boxes[i].bottom));
      const step=Math.max(7,(right-left)/159,(bottom-top)/159);
      const nx=Math.min(160,Math.ceil((right-left)/step)+1),ny=Math.min(160,Math.ceil((bottom-top)/step)+1);
      const grid=new Float32Array(nx*ny),pigment=new Float32Array(nx*ny*3);
      for(const id of ids){
        const {density:d,rgb}=usable[id],box=boxes[id];
        const i0=Math.max(0,Math.ceil((box.left-left)/step)),i1=Math.min(nx-1,Math.floor((box.right-left)/step));
        const j0=Math.max(0,Math.ceil((box.top-top)/step)),j1=Math.min(ny-1,Math.floor((box.bottom-top)/step));
        for(let j=j0;j<=j1;j++)for(let i=i0;i<=i1;i++){
          const w=sample(d,left+i*step,top+j*step);if(w<=0)continue;
          const k=j*nx+i;grid[k]+=w;
          for(let c=0;c<3;c++)pigment[3*k+c]+=w*rgb[c];
        }
      }
      const rgba=new Uint8ClampedArray(nx*ny*4);
      for(let k=0;k<grid.length;k++){
        const w=grid[k];if(!w)continue;
        for(let c=0;c<3;c++)rgba[4*k+c]=pigment[3*k+c]/w;
        rgba[4*k+3]=auraPaintAlpha(w,1);
      }
      const surface={left,top,step,nx,ny,grid,rgba};
      surface.contours=auraContours(surface,[.16,.34,.60]);
      surfaces.push(surface);
    }
    return surfaces;
  }
  function auraCache(initial,rows,maxCount,interval=500){
    const capture=nodes=>nodes.map(n=>({tag:n.tag,count:n.count,x:n.x,y:n.y}));
    let previous=capture(rows),field=initial,last=-Infinity;
    return (nodes,now,moving)=>{
      const changed=nodes.length!==previous.length||nodes.some((n,i)=>{
        const p=previous[i];
        return !p||n.tag!==p.tag||n.count!==p.count||Math.abs(n.x-p.x)>.0001||Math.abs(n.y-p.y)>.0001;
      });
      if(!changed||(moving&&now-last<interval))return field;
      previous=capture(nodes);last=now;
      field=auraDensity(nodes,maxCount);
      return field;
    };
  }
  function constellationAtlas(nodes,all,edges,items=[]){
    if(!nodes.length)return {clusters:[],rivers:[],unmapped:0};
    const groups=new Map();
    for(const n of nodes){
      if(!groups.has(n.group))groups.set(n.group,[]);
      groups.get(n.group).push(n);
    }
    const maxCount=Math.max(1,...nodes.map(n=>n.count));
    const clusters=[...groups].map(([id,rows])=>{
      rows.sort((a,b)=>b.count-a.count||a.tag.localeCompare(b.tag));
      const x=rows.reduce((sum,n)=>sum+n.x,0)/rows.length;
      const y=rows.reduce((sum,n)=>sum+n.y,0)/rows.length;
      const count=rows.reduce((sum,n)=>sum+n.count,0);
      const {contours,spread,density}=auraDensity(rows,maxCount);
      return {id,x,y,count,label:rows[0].tag,tags:rows.map(n=>n.tag),color:rows[0].color,
        spread,contours,density};
    });
    const byTag=new Map(nodes.map(n=>[n.tag,n]));
    const unmapped=Math.max(0,all.length-nodes.length);
    const assigned=atlasAssignments(items,nodes,all);
    const byGroup=new Map(clusters.map(c=>[c.id,c]));
    const unresolved=new Map();
    for(const c of clusters)c.members=[];
    for(const row of all){
      const id=byTag.get(row.tag)?.group??assigned.get(row.tag);
      const c=byGroup.get(id);
      if(c){c.members.push(row);continue;}
      // Explicit frequency buckets for genuinely ambiguous/unassociated tags,
      // never presented as learned semantic communities.
      const tier=row.count===1?0:row.count<=4?1:row.count<=15?2:3;
      if(!unresolved.has(tier))unresolved.set(tier,[]);
      unresolved.get(tier).push(row);
    }
    for(const [tier,rows] of unresolved){
      clusters.push({id:"unassigned-"+tier,label:["Single-use","2–4 uses","5–15 uses","16+ uses"][tier],
        tags:[],members:rows,color:"var(--text-muted)",unmapped:rows.length});
    }
    for(const c of clusters)c.count=c.members.reduce((sum,n)=>sum+n.count,0);
    clusters.sort((a,b)=>b.count-a.count||String(a.label).localeCompare(String(b.label)));
    // Circle AREA represents occurrences with a small visual floor. Use a
    // tight, responsive pack instead of a ring of empty outlined nodes.
    const largest=clusters[0].count||1;
    const outer=packAtlasDiscs(clusters.map(c=>({cluster:c,r:Math.sqrt(c.count/largest)*95+9})),3);
    const scale=Math.min(930/outer.width,630/outer.height);
    for(const disk of outer.discs){
      const c=disk.cluster;
      c.px=500+disk.x*scale;c.py=350+disk.y*scale;c.r=disk.r*scale;
      const members=c.members;
      c.memberCount=members.length;
      c.memberTags=members.map(n=>n.tag);
      // Show actual tag circles first, then a few explicitly aggregated
      // remainder circles. This caps SVG nodes independent of dataset size.
      const maxLeaves=Math.min(32,Math.max(5,Math.floor(c.r/3.2)));
      const shown=members.slice(0,maxLeaves);
      const tail=members.slice(maxLeaves);
      const leaves=shown.map(n=>({tag:n.tag,count:n.count,label:n.tag}));
      if(tail.length){
        const bands=Math.min(4,Math.max(1,Math.ceil(tail.length/50)));
        for(let i=0;i<bands;i++){
          const part=tail.slice(Math.floor(i*tail.length/bands),Math.floor((i+1)*tail.length/bands));
          leaves.push({label:"+"+part.length,count:part.reduce((sum,n)=>sum+n.count,0),
            more:part.map(n=>n.tag)});
        }
      }
      const maxLeaf=Math.max(1,...leaves.map(n=>n.count));
      const inner=packAtlasDiscs(leaves.map(n=>({...n,r:Math.sqrt(n.count/maxLeaf)*26+3})),1.3);
      const fit=inner.radius?c.r*.91/inner.radius:0;
      c.children=inner.discs.map(n=>({...n,x:n.x*fit,y:n.y*fit,r:n.r*fit}));
      delete c.members;
    }
    const bridges=new Map();
    for(const edge of edges){
      const a=byTag.get(edge.a),b=byTag.get(edge.b);
      if(!a||!b||a.group===b.group)continue;
      const lo=Math.min(a.group,b.group),hi=Math.max(a.group,b.group),key=lo+":"+hi;
      const old=bridges.get(key)||{a:lo,b:hi,weight:0,count:0};
      old.weight+=tagAffinity(edge.w,a.count,b.count);old.count+=edge.w;bridges.set(key,old);
    }
    const rivers=[...bridges.values()].sort((a,b)=>b.weight-a.weight||a.a-b.a||a.b-b.b).slice(0,14);
    return {clusters,rivers,unmapped};
  }
  // Stable hue buckets for color neighborhoods and connection bundles.
  function tagHueKey(color){
    const value=String(color||"").toLowerCase();
    const hsl=value.match(/hsl\(\s*([\d.]+)/);
    let hue=hsl?Number(hsl[1]):null;
    const hex=value.match(/#([0-9a-f]{6})\b/);
    if(hue===null&&hex){
      const [r,g,b]=[0,2,4].map(i=>parseInt(hex[1].slice(i,i+2),16)/255);
      const max=Math.max(r,g,b),min=Math.min(r,g,b),d=max-min;
      if(d<.08)return "neutral";
      hue=60*(max===r?(g-b)/d:max===g?(b-r)/d+2:(r-g)/d+4);
    }
    return hue===null?value:"h"+Math.round(((hue%360+360)%360)/45)%8;
  }
  // Two-level attribute-constrained layout: compact color neighborhoods,
  // then pack their enclosing disks. Caption affinity supplies the local
  // ordering and the relative placement of the neighborhood centers.
  function clusterColorLayout(nodes,radii,keys,strands){
    const groups=new Map(),membership=[];
    nodes.forEach((n,i)=>{
      const key=keys[i];
      if(!groups.has(key))groups.set(key,{key,rows:[],x:0,y:0});
      const g=groups.get(key);g.rows.push({i,r:radii[i],x:n.x,y:n.y});membership[i]=g;
      g.x+=n.x;g.y+=n.y;
    });
    if(groups.size<2)return;
    const buckets=[...groups.values()];
    // Preserve the within-color ordering of the graph embedding, with
    // a collision relaxation after compressing its original footprint.
    for(const g of buckets){
      g.x/=g.rows.length;g.y/=g.rows.length;
      for(const n of g.rows){n.x=(n.x-g.x)*.55;n.y=(n.y-g.y)*.55;}
      for(let pass=0;pass<96;pass++){
        let worst=0;
        for(let i=0;i<g.rows.length;i++)for(let j=i+1;j<g.rows.length;j++){
          const a=g.rows[i],b=g.rows[j],dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy);
          const overlap=a.r+b.r+16-d;
          if(overlap<=0)continue;
          const ux=d?dx/d:1,uy=d?dy/d:0;
          a.x-=ux*overlap/2;a.y-=uy*overlap/2;b.x+=ux*overlap/2;b.y+=uy*overlap/2;
          worst=Math.max(worst,overlap);
        }
        if(worst<.05)break;
      }
      let stretch=1;
      for(let i=0;i<g.rows.length;i++)for(let j=i+1;j<g.rows.length;j++){
        const a=g.rows[i],b=g.rows[j],d=Math.hypot(a.x-b.x,a.y-b.y);
        if(d>0)stretch=Math.max(stretch,(a.r+b.r+16)/d);
      }
      const left=Math.min(...g.rows.map(n=>n.x*stretch-n.r)),right=Math.max(...g.rows.map(n=>n.x*stretch+n.r));
      const top=Math.min(...g.rows.map(n=>n.y*stretch-n.r)),bottom=Math.max(...g.rows.map(n=>n.y*stretch+n.r));
      for(const n of g.rows){n.x=n.x*stretch-(left+right)/2;n.y=n.y*stretch-(top+bottom)/2;}
      g.r=Math.max(...g.rows.map(n=>Math.hypot(n.x,n.y)+n.r));
    }
    // Place large neighborhoods first. Score tangent candidates by
    // compactness and by the weighted caption links to placed groups.
    const links=new Map(buckets.map(g=>[g,new Map()]));
    for(const {i,j,weight} of strands.values()){
      const a=membership[i],b=membership[j];if(a===b)continue;
      links.get(a).set(b,(links.get(a).get(b)||0)+weight);
      links.get(b).set(a,(links.get(b).get(a)||0)+weight);
    }
    buckets.sort((a,b)=>b.r-a.r||a.key.localeCompare(b.key));
    const placed=[],gap=24;
    for(const g of buckets){
      let x=0,y=0,best=Infinity;
      if(placed.length){
        const sum=placed.reduce((s,p)=>s+(links.get(g).get(p)||0),0);
        for(const a of placed)for(let step=0;step<48;step++){
          const angle=step*Math.PI/24,d=a.r+g.r+gap;
          const px=a.px+Math.cos(angle)*d,py=a.py+Math.sin(angle)*d;
          if(placed.some(p=>Math.hypot(px-p.px,py-p.py)<p.r+g.r+gap-1e-7))continue;
          const affinity=sum?placed.reduce((s,p)=>s+(links.get(g).get(p)||0)*
            (Math.hypot(px-p.px,py-p.py)-p.r-g.r)**2,0)/sum:0;
          const score=px*px+py*py+.8*affinity;
          if(score<best){best=score;x=px;y=py;}
        }
        if(!Number.isFinite(best))x=Math.max(...placed.map(p=>p.px+p.r))+g.r+gap;
      }
      g.px=x;g.py=y;placed.push(g);
    }
    // Enclosing circles are a safe starting layout, not hard borders.
    // Compact whole neighborhoods until their actual orb outlines meet.
    // Irregular edges interlock with a slightly wider gap than the
    // internal 16-unit spacing, retaining identifiable color boundaries.
    const clearance=22;
    for(let pass=0;pass<24;pass++){
      const cx=buckets.reduce((s,g)=>s+g.px*g.rows.length,0)/nodes.length;
      const cy=buckets.reduce((s,g)=>s+g.py*g.rows.length,0)/nodes.length;
      let moved=0;
      for(const g of buckets){
        const dx=cx-g.px,dy=cy-g.py,d=Math.hypot(dx,dy);
        if(d<.05)continue;
        const angle=Math.atan2(dy,dx);
        let best=null,score=0;
        for(const turn of [0,-Math.PI/6,Math.PI/6,-Math.PI/3,Math.PI/3]){
          const ux=Math.cos(angle+turn),uy=Math.sin(angle+turn);
          const projection=dx*ux+dy*uy;
          let travel=projection;
          for(const h of buckets){
            if(h===g)continue;
            for(const a of g.rows)for(const b of h.rows){
              const x=h.px+b.x-g.px-a.x,y=h.py+b.y-g.py-a.y;
              const along=x*ux+y*uy;
              if(along<=0)continue;
              const r=a.r+b.r+clearance,across=x*uy-y*ux;
              if(Math.abs(across)>=r)continue;
              // Swept-circle contact prevents tunneling through neighbors.
              travel=Math.min(travel,Math.max(0,along-Math.sqrt(Math.max(0,r*r-across*across))));
            }
          }
          const gain=travel*(2*projection-travel);
          if(gain>score+1e-9){score=gain;best={x:ux*travel,y:uy*travel,travel};}
        }
        if(best){g.px+=best.x;g.py+=best.y;moved+=best.travel;}
      }
      if(moved<.05)break;
    }
    for(const g of buckets)for(const n of g.rows){
      nodes[n.i].x=g.px+n.x;nodes[n.i].y=g.py+n.y;
    }
    const cx=nodes.reduce((s,n)=>s+n.x,0)/nodes.length,cy=nodes.reduce((s,n)=>s+n.y,0)/nodes.length;
    for(const n of nodes){n.x-=cx;n.y-=cy;}
  }
  function tagbenchModel(items,categories) {
    const graph=tagbenchGraph(items),{all,top,edges,linkCounts}=graph;
    const index=new Map(top.map((row,i)=>[row.tag,i]));
    const neighbors=top.map(()=>[]);
    // Cosine normalization discounts ubiquitous tags; shrink one-off coincidences.
    for(const edge of edges){
      const i=index.get(edge.a),j=index.get(edge.b);
      const weight=tagAffinity(edge.w,top[i].count,top[j].count);
      neighbors[i].push({peer:j,weight,edge});
      neighbors[j].push({peer:i,weight,edge});
    }
    const group=top.map((_,i)=>i);
    const degree=neighbors.map(list=>list.reduce((sum,n)=>sum+n.weight,0));
    const total=degree.reduce((a,b)=>a+b,0),volume=degree.slice();
    // Local modularity moves on observed caption pairs. Isolates stay independent.
    for(let pass=0;pass<24;pass++){
      let moved=false;
      for(let i=0;i<top.length;i++){
        if(!degree[i])continue;
        const old=group[i],weights=new Map();
        for(const {peer,weight} of neighbors[i]){
          const id=group[peer];weights.set(id,(weights.get(id)||0)+weight);
        }
        volume[old]-=degree[i];
        const gain=id=>(weights.get(id)||0)-degree[i]*volume[id]/total;
        let best=old,score=gain(old);
        for(const id of weights.keys()){
          const value=gain(id);
          if(value>score+1e-10){best=id;score=value;}
        }
        volume[best]+=degree[i];group[i]=best;if(best!==old)moved=true;
      }
      if(!moved)break;
    }
    const ids=[...new Set(group)],members=new Map();
    const nodes=top.map((row,i)=>{
      const id=ids.indexOf(group[i]),k=members.get(id)||0;
      members.set(id,k+1);
      const angle=id*2.39996,r=ids.length===1?0:180*Math.sqrt((id+.5)/ids.length);
      return {...row,group:id,links:linkCounts.get(row.tag)||0,
        x:Math.cos(angle)*r+Math.cos(k*2.39996)*10*Math.sqrt(k),
        y:Math.sin(angle)*r+Math.sin(k*2.39996)*10*Math.sqrt(k)};
    });
    const strands=new Map();
    neighbors.forEach((list,i)=>{
      list.sort((a,b)=>b.weight-a.weight||a.peer-b.peer);
      const bridge=list.find(n=>group[n.peer]!==group[i]);
      for(const n of [...list.slice(0,3),...(bridge?[bridge]:[])]){
        strands.set(n.edge,{i,j:n.peer,weight:n.weight});
      }
    });
    const chosen=[...strands.keys()];
    const fx=new Float64Array(nodes.length),fy=new Float64Array(nodes.length);
    const centers=ids.map(()=>({x:0,y:0}));
    // A gentle fixed-layout color bias complements caption affinity.
    const colorGroups=new Map(),colorKeys=nodes.map(n=>{
      const category=categories?.tags?.[n.tag];
      const key=String(categories?.tagColors?.[n.tag]||(category&&categories.colors?.[category])||tbHue(n.group)).toLowerCase();
      if(!colorGroups.has(key))colorGroups.set(key,{x:0,y:0,count:0});
      colorGroups.get(key).count++;return key;
    });
    for(let step=0;step<125;step++){
      for(const center of centers){center.x=0;center.y=0;}
      for(const n of nodes){centers[n.group].x+=n.x;centers[n.group].y+=n.y;}
      centers.forEach((center,id)=>{center.x/=members.get(id);center.y/=members.get(id);});
      for(const c of colorGroups.values()){c.x=0;c.y=0;}
      nodes.forEach((n,i)=>{const c=colorGroups.get(colorKeys[i]);c.x+=n.x/c.count;c.y+=n.y/c.count;});
      fx.fill(0);fy.fill(0);
      for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){
        const dx=nodes[i].x-nodes[j].x,dy=nodes[i].y-nodes[j].y;
        const f=72/(dx*dx+dy*dy+2);
        fx[i]+=dx*f;fy[i]+=dy*f;fx[j]-=dx*f;fy[j]-=dy*f;
      }
      for(const {i,j,weight} of strands.values()){
        const dx=nodes[i].x-nodes[j].x,dy=nodes[i].y-nodes[j].y;
        const f=(.018+.15*weight)*(group[i]===group[j]?1:.55);
        fx[i]-=dx*f;fy[i]-=dy*f;fx[j]+=dx*f;fy[j]+=dy*f;
      }
      nodes.forEach((n,i)=>{
        const center=centers[n.group];
        const colorCenter=colorGroups.get(colorKeys[i]);
        const dx=fx[i]-n.x*.023+(center.x-n.x)*.12+(colorCenter.x-n.x)*.045;
        const dy=fy[i]-n.y*.023+(center.y-n.y)*.12+(colorCenter.y-n.y)*.045;
        const scale=Math.min(.45,(6-step*.035)/Math.max(1,Math.hypot(dx,dy)));
        n.x+=dx*scale;n.y+=dy*scale;
      });
    }
    // Make room for count discs after the community forces have settled.
    const radii=nodes.map(n=>countRadius(n.count,top[0].count));
    for(let pass=0;pass<96;pass++){
      let worst=0;
      for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){
        const a=nodes[i],b=nodes[j],dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy);
        const overlap=radii[i]+radii[j]+16-d;
        if(overlap<=0)continue;
        const x=d?dx/d:1,y=d?dy/d:0;
        a.x-=x*overlap/2;a.y-=y*overlap/2;b.x+=x*overlap/2;b.y+=y*overlap/2;
        worst=Math.max(worst,overlap);
      }
      if(worst<.5)break;
    }
    // Complete collision separation once in the layout, never on selection.
    let expansion=1;
    for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){
      const a=nodes[i],b=nodes[j],d=Math.hypot(a.x-b.x,a.y-b.y);
      if(d>0)expansion=Math.max(expansion,(radii[i]+radii[j]+16)/d);
    }
    if(expansion>1)for(const n of nodes){n.x*=expansion;n.y*=expansion;}
    clusterColorLayout(nodes,radii,colorKeys,strands);
    const colors=new Map();
    nodes.forEach(n=>{
      n.x+=500;n.y+=360;
      const category=categories?.tags?.[n.tag];
      const manual=categories?.tagColors?.[n.tag]||(category&&categories.colors?.[category]);
      n.color=manual||tbHue(n.group);colors.set(n.tag,n.color);
    });
    // Index node colors once; avoid O(all dataset tags × 120) scans.
    const stemColors=new Map(),familyColors=new Map();
    for(const n of nodes){
      const stem=tbStem(n.tag),family=tbFamily(n.tag);
      if(stem.length>=4&&!stemColors.has(stem))stemColors.set(stem,n.color);
      if(family!==null&&!familyColors.has(family))familyColors.set(family,n.color);
    }
    for(const tag of all)if(!colors.has(tag.tag)){
      const family=tbFamily(tag.tag),stem=tbStem(tag.tag);
      const friendColor=(stem.length>=4&&stemColors.get(stem))||
        (family!==null&&familyColors.get(family));
      const category=categories?.tags?.[tag.tag];
      const manual=categories?.tagColors?.[tag.tag]||(category&&categories.colors?.[category]);
      if(manual||friendColor)colors.set(tag.tag,manual||friendColor);
    }
    const atlas=constellationAtlas(nodes,all,edges,items);
    const groupByTag=new Map();
    for(const c of atlas.clusters){c.imageCount=0;for(const tag of c.memberTags)groupByTag.set(tag,c);}
    for(const item of items){
      const groups=new Set();
      for(const raw of item.tags||[]){const c=groupByTag.get(lower(raw));if(c)groups.add(c);}
      for(const c of groups)c.imageCount++;
    }
    // The packed hierarchy and the graph must agree on the color of a
    // long-tail tag. Keep explicit user colors, not arbitrary accent hues.
    for(const c of atlas.clusters)for(const tag of c.memberTags){
      if(index.has(tag))continue;
      const category=categories?.tags?.[tag];
      const manual=categories?.tagColors?.[tag]||(category&&categories.colors?.[category]);
      colors.set(tag,manual||c.color);
    }
    return {...graph,nodes,chosen,colors,atlas,warnings:captionWarnings(items,all)};
  }
  const waterfallScale=value=>{
    const n=Number(value);
    return value==null||value===""||!Number.isFinite(n)?100:Math.max(50,Math.min(150,Math.round(n/10)*10));
  };
  const waterfallColumns=(width,scale=100)=>Math.max(1,
    Math.floor((Math.max(100,width)-16+9)/(228*waterfallScale(scale)/100)));
  function tagbenchWaterfall(items,onSelect,onContextMenu,activePath,selection,token,onDecorate=null,onOpenTags=null,initialScale=100) {
    const stage=document.createElement("div");stage.className="studio-tb-waterfall";
    const flow=document.createElement("div");flow.className="studio-tb-flow";
    const pictures=items.filter(it=>it.size);
    let scale=waterfallScale(initialScale);
    const initialColumns=waterfallColumns(window.innerWidth-60,scale);
    const tiles=[]; // Dataset order, independent of the column DOM order.
    let columns=Array.from({length:initialColumns},()=>{
      const col=document.createElement("div");col.className="studio-tb-flow-column";
      flow.append(col);return col;
    });
    // Decode only the first page of thumbnails. The dataset may have tens of
    // thousands of images; creating every DOM node and image at once is costly.
    const batchSize=120;
    let count=0,disposed=false,resizeObserver=null,loadObserver=null,resizeFrame=null;
    const createTile=it=>{
      const tile=document.createElement("button");
      tile.type="button";tile.className="studio-tb-flow-tile";
      tile.dataset.path=it.path;
      tile.setAttribute("aria-label",it.name);
      tile.setAttribute("aria-pressed",String(!!selection?.has(it.path)));
      if(selection?.has(it.path))tile.classList.add("is-picked");
      if(it.path===activePath)tile.classList.add("active");
      const img=document.createElement("img");
      img.loading="lazy";img.decoding="async";
      img.src="/api/thumb?path="+encodeURIComponent(it.path)+"&t="+encodeURIComponent(token||"");
      img.alt="";
      if(it.size[0]>0&&it.size[1]>0){
        img.width=it.size[0];img.height=it.size[1];
      }
      tile.append(img);
      onDecorate?.(tile,it);
      tile.addEventListener("click",event=>onSelect(it,event));
      tile.addEventListener("dblclick",event=>{
        event.preventDefault();
        onOpenTags?.(it,event);
      });
      tile.addEventListener("contextmenu",event=>onContextMenu(event,it));
      return tile;
    };
    const sentinel=document.createElement("button");
    sentinel.type="button";sentinel.className="studio-tb-load-more btn btn-sm";
    sentinel.textContent="Load more images";sentinel.setAttribute("aria-label","Load more waterfall images");
    const loadMore=()=>{
      if(disposed||count>=pictures.length)return;
      const end=Math.min(pictures.length,count+batchSize);
      for(;count<end;count++){
        const tile=createTile(pictures[count]);
        tiles.push(tile);columns[count%columns.length].append(tile);
      }
      if(count>=pictures.length){
        sentinel.remove();
        loadObserver?.disconnect();
      }else sentinel.textContent="Load more images ("+count+" / "+pictures.length+")";
    };
    sentinel.addEventListener("click",loadMore);
    stage.append(flow);
    if(!pictures.length){
      const hint=document.createElement("p");hint.textContent="No pictures match the current dataset filter.";
      hint.className="field-hint";flow.append(hint);
    }else{
      stage.append(sentinel);
      loadMore();
      if(typeof IntersectionObserver!=="undefined"&&count<pictures.length){
        loadObserver=new IntersectionObserver(entries=>{
          if(entries.some(entry=>entry.isIntersecting))loadMore();
        },{root:stage,rootMargin:"450px 0px"});
        loadObserver.observe(sentinel);
      }
    }
    const resize=()=>{
      if(disposed||!stage.isConnected||!stage.clientWidth||!tiles.length)return;
      const wanted=waterfallColumns(stage.clientWidth,scale);
      if(wanted===columns.length)return;
      // Anchor the first visible image rather than a percentage of scroll
      // height. Binary search each column; no full-dataset layout scan.
      const top=stage.getBoundingClientRect().top;
      let anchor=null,offset=0,best=Infinity;
      for(const col of columns){
        const children=col.children;
        let lo=0,hi=children.length;
        while(lo<hi){
          const mid=(lo+hi)>>1;
          if(children[mid].getBoundingClientRect().bottom<=top)lo=mid+1;
          else hi=mid;
        }
        if(lo===children.length)continue;
        const tile=children[lo],rect=tile.getBoundingClientRect();
        const distance=Math.abs(rect.top-top);
        if(distance<best){best=distance;anchor=tile;offset=rect.top-top;}
      }
      const focused=document.activeElement;
      const nextColumns=Array.from({length:wanted},()=>{
        const col=document.createElement("div");col.className="studio-tb-flow-column";
        return col;
      });
      // Keep the original image nodes, selection classes and event handlers.
      // Use dataset order, not column-major querySelectorAll order.
      tiles.forEach((tile,i)=>nextColumns[i%wanted].append(tile));
      flow.replaceChildren(...nextColumns);columns=nextColumns;
      if(anchor)stage.scrollTop+=anchor.getBoundingClientRect().top-top-offset;
      if(focused&&tiles.includes(focused))focused.focus({preventScroll:true});
    };
    const queueResize=()=>{
      if(disposed||resizeFrame!==null)return;
      if(typeof requestAnimationFrame!=="function"){resize();return;}
      resizeFrame=requestAnimationFrame(()=>{resizeFrame=null;resize();});
    };
    stage.setScale=value=>{scale=waterfallScale(value);queueResize();};
    stage.restoreImage=({path,imageIndex,offset})=>{
      if(!pictures.length)return;
      const match=pictures.findIndex(it=>it.path===path);
      const index=match<0?Math.min(imageIndex,pictures.length-1):match;
      while(count<=index)loadMore();
      resize();
      const tile=tiles[index];
      stage.scrollTop+=tile.getBoundingClientRect().top-stage.getBoundingClientRect().top-offset;
      tile.focus({preventScroll:true});
    };
    if(typeof ResizeObserver!=="undefined"){
      resizeObserver=new ResizeObserver(queueResize);
      resizeObserver.observe(stage);
    }
    stage.dispose=()=>{
      disposed=true;
      if(resizeFrame!==null)cancelAnimationFrame(resizeFrame);
      resizeObserver?.disconnect();
      loadObserver?.disconnect();
    };
    return stage;
  }
  const constellationPrefs=p=>{
    const n=Number(p?.elasticity??20);
    return {elasticity:Number.isFinite(n)?Math.min(100,Math.max(0,n)):20,
      glassNodes:p?.glassNodes===true,celestial:p?.celestial!==false};
  };
  // Bound the tug in screen pixels. It is a transient visual offset, never a
  // change to the stored graph layout or to the co-occurrence data.
  function elasticOffset(dx,dy,weight,elasticity){
    const cap=25*constellationPrefs({elasticity}).elasticity/100;
    const length=Math.hypot(dx,dy);
    const strength=Math.max(0,Math.min(1,weight));
    const amount=Math.min(cap,length*.12)*strength;
    return length?{x:dx/length*amount,y:dy/length*amount}:{x:0,y:0};
  }
  // Screen-space clearance near the selected orb, falling smoothly to zero
  // at the edge of its influence. Stored layout coordinates never change.
  // Independent of thumbnail visibility: open up the focused neighborhood
  // as more of it enters view. The multiplier is bounded and continuous.
  function focusSpacingFactor(zoom,overview){
    // Keep focus spacing independent of the earlier thumbnail fade.
    const previousStart=Math.max(1.1,Math.min(2.2,overview*1.45));
    const close=Math.min(3.2,Math.max(previousStart+.6,overview*2));
    const wide=Math.min(close*.8,Math.max(.001,overview*.65));
    const t=Math.max(0,Math.min(1,(close-zoom)/(close-wide)));
    return 1+.45*t*t*(3-2*t);
  }
  function focusSpreadOffset(dx,dy,anchorRadius,peerRadius,scale,strength,angle=0,spacing=1){
    const d=Math.hypot(dx,dy),gap=(d-anchorRadius-peerRadius)*scale;
    if(!(scale>0)||!(strength>0))return {x:0,y:0};
    const influence=Math.max(180,anchorRadius*scale*1.8);
    const t=Math.max(0,Math.min(1,1-Math.max(0,gap)/influence));
    const falloff=t*t*(3-2*t);
    const pixels=(64*falloff+Math.min(36,Math.max(0,-gap)))*Math.min(1,strength)*1.2*spacing;
    return {x:(d?dx/d:Math.cos(angle))*pixels/scale,y:(d?dy/d:Math.sin(angle))*pixels/scale};
  }
  // Keep neighboring focused orbs apart even outside the anchor's radial influence.
  // Work on transient target coordinates, with the selected orb pinned.
  function separateFocusPeers(discs,offsets,scale,strength,spacing=1){
    if(!(scale>0)||!(strength>0)||discs.length<2)return offsets;
    const gap=Math.max(16,18/scale)*spacing,points=discs.map(n=>{
      const o=offsets.get(n.tag);return {...n,px:n.x+(o?.x||0),py:n.y+(o?.y||0)};
    });
    for(let pass=0;pass<12;pass++){
      let worst=0;
      for(let i=0;i<points.length;i++)for(let j=i+1;j<points.length;j++){
        const a=points[i],b=points[j],dx=b.px-a.px,dy=b.py-a.py,d=Math.hypot(dx,dy);
        const overlap=a.r+b.r+gap-d;
        if(overlap<=.01)continue;
        worst=Math.max(worst,overlap);
        const ux=d?dx/d:1,uy=d?dy/d:0;
        const share=i===0?0:.5;
        a.px-=ux*overlap*share;a.py-=uy*overlap*share;
        b.px+=ux*overlap*(1-share);b.py+=uy*overlap*(1-share);
      }
      if(worst<.05)break;
    }
    const result=new Map(offsets);
    for(const p of points.slice(1)){
      const o=offsets.get(p.tag)||{x:0,y:0};
      const x=o.x+(p.px-p.x-o.x)*strength,y=o.y+(p.py-p.y-o.y)*strength;
      if(x||y)result.set(p.tag,{x,y});
    }
    return result;
  }
  // Solve once at a fixed world-space reference scale. Zoom only expands
  // this solved neighborhood around the pinned anchor, preserving bearings,
  // relative distances, and ordering even in dense focused graphs.
  function focusLayoutOffsets(discs){
    const offsets=new Map(),anchor=discs[0];
    if(!anchor)return offsets;
    for(const n of discs.slice(1)){
      const angle=[...n.tag].reduce((h,c)=>(Math.imul(h,31)+c.codePointAt(0))|0,0)/2147483648*Math.PI;
      const offset=focusSpreadOffset(n.x-anchor.x,n.y-anchor.y,anchor.r,n.r,1,1,angle);
      if(offset.x||offset.y)offsets.set(n.tag,offset);
    }
    const separated=separateFocusPeers(discs,offsets,1,1);
    // Integrate a gradually declining radial gap rate: 30% near the
    // anchor, 8% at the farthest peer. Displacement remains cumulative
    // and strictly increasing, rather than pulling outer orbs inward.
    const farthest=Math.max(1,...discs.slice(1).map(n=>{
      const o=separated.get(n.tag)||{x:0,y:0};
      return Math.hypot(n.x-anchor.x+o.x,n.y-anchor.y+o.y);
    }));
    const target=new Map();
    for(const n of discs.slice(1)){
      const o=separated.get(n.tag)||{x:0,y:0};
      const dx=n.x-anchor.x+o.x,dy=n.y-anchor.y+o.y;
      const t=Math.min(1,Math.hypot(dx,dy)/farthest);
      const extra=.30-.11*t;
      const x=o.x+dx*extra,y=o.y+dy*extra;
      if(x||y)target.set(n.tag,{x,y});
    }
    return target;
  }
  function scaleFocusLayout(discs,offsets,factor){
    const target=new Map(),anchor=discs[0];
    if(!anchor)return target;
    for(const n of discs.slice(1)){
      const o=offsets.get(n.tag)||{x:0,y:0};
      const x=o.x*factor+(n.x-anchor.x)*(factor-1);
      const y=o.y*factor+(n.y-anchor.y)*(factor-1);
      if(x||y)target.set(n.tag,{x,y});
    }
    return target;
  }
  // A short underdamped spring: a small overshoot, rebound, then exact rest.
  function focusSpreadSpring(t){
    if(t<=0)return 0;
    if(t>=1)return 1;
    return 1-Math.exp(-6*t)*Math.cos(11*t);
  }
  // A shared semantic zoom level, independent of node frequency, selection
  // or label priority. Smoothstep cross-fades the count into the thumbnail.
  // Discrete thumbnail sizes reuse the existing persistent thumbnail cache.
  // Cap resolution to avoid fetching full-size images for large close-ups.
  function coverResolution(diameter,dpr=1){
    const pixels=Math.max(0,diameter)*Math.min(2,Math.max(1,dpr||1));
    return [128,256,512,768].find(size=>size>=pixels)||768;
  }
  function coverLabelLines(tag,limit,maxLines=2){
    const chars=Array.from(tag);
    if(limit<2)return ["…"];
    const rows=[];let remaining=chars.join("").trim();
    while(remaining&&rows.length<maxLines){
      const points=Array.from(remaining);
      if(points.length<=limit){rows.push(remaining);break;}
      if(rows.length===maxLines-1){rows.push(points.slice(0,limit-1).join("").trimEnd()+"…");break;}
      let cut=points.slice(0,limit+1).join("").lastIndexOf(" ");
      if(cut<=0)cut=limit;
      else cut=Array.from(remaining.slice(0,cut)).length;
      rows.push(points.slice(0,cut).join("").trimEnd());
      remaining=points.slice(cut).join("").trimStart();
    }
    return rows;
  }
  // Keep one timer and change only a random subset of visible, rotating
  // orbs per cycle. Small groups still progress (minimum one orb).
  function coverSlideClock(advance,random=()=>Math.random()){
    let active=new Set(),timer=null;
    function stop(){
      if(timer!==null)clearTimeout(timer);
      timer=null;active.clear();
    }
    function schedule(){
      if(timer!==null||!active.size)return;
      timer=setTimeout(()=>{
        timer=null;
        const tags=[...active],count=Math.max(1,Math.floor(tags.length*.30));
        // Partial Fisher-Yates shuffle: uniformly choose without replacement.
        for(let i=0;i<count;i++){
          const j=i+Math.floor(random()*(tags.length-i));
          [tags[i],tags[j]]=[tags[j],tags[i]];
          if(active.has(tags[i]))advance(tags[i]);
        }
        schedule();
      },1200+Math.floor(random()*1601));
    }
    function sync(tags){
      active=new Set(tags);
      if(!active.size){stop();return;}
      schedule();
    }
    return {sync,stop};
  }
  // Build bounded cover reservoirs for one exact AND scope, rather than
  // filtering the global eight samples (which may miss valid shared images).
  // Only rows with actual thumbnails enter the pool.
  function scopedCoverSamples(rows,scope=[]){
    const pools=new Map(),seen=new Map();
    const required=scope.map(lower);
    for(const row of rows){
      if(!Number.isInteger(row.coverIndex))continue;
      const tags=new Set(Array.from(row.tags||[],lower).filter(Boolean));
      if(!required.every(tag=>tags.has(tag)))continue;
      for(const tag of tags){
        const n=(seen.get(tag)||0)+1;seen.set(tag,n);
        let pool=pools.get(tag);
        if(!pool){pool=[];pools.set(tag,pool);}
        if(pool.length<8)pool.push(row.coverIndex);
        else{
          const slot=(Math.imul(n,0x9e3779b1)>>>0)%n;
          if(slot>0&&slot<8)pool[slot]=row.coverIndex;
        }
      }
    }
    return pools;
  }
  function coverZoomLevels(overview,focused=false){
    const previousStart=Math.max(1.1,Math.min(2.2,overview*1.45));
    // Preserve the solid unselected overview. A focused map can begin
    // revealing previews slightly before its fitted zoom, and both modes
    // reach full opacity earlier.
    return {start:overview*(focused?.94:1),end:overview+.45*(previousStart-overview)};
  }
  function coverZoomOpacity(zoom,overview,focused=false){
    const {start,end}=coverZoomLevels(overview,focused);
    // Repeated reciprocal wheel steps can land a few ulps above a
    // threshold. Avoid keeping a visually invisible preview active.
    const epsilon=8*Number.EPSILON*Math.max(1,Math.abs(zoom),Math.abs(start),Math.abs(end));
    if(zoom<=start+epsilon)return 0;
    if(zoom>=end-epsilon)return 1;
    const t=Math.max(0,Math.min(1,(zoom-start)/(end-start)));
    return t*t*(3-2*t);
  }
  // Keep the overview's existing nebula strength. As image previews
  // appear, fade the fill and soften the contours independently.
  function nebulaStyle(zoom,overview,focused=false){
    if(focused)return {intensity:.15,contours:.25};
    const fade=coverZoomOpacity(zoom,overview);
    return {intensity:1-.75*fade,contours:1-.75*fade};
  }
  // Express a focused field in fixed-layout coordinates so changing
  // camera zoom only scales its cached texture, not its density grid.
  function nebulaFocusPoint(point,anchor,factor){
    return {x:anchor.x+(point.x-anchor.x)/factor,y:anchor.y+(point.y-anchor.y)/factor};
  }
  // The overview uses the actual graph disks, not a second layout.
  // The padded convex envelope is intentionally lightweight and only
  // updated when the underlying positions change.
  function communityEnvelope(discs,padding=10){
    if(!discs.length)return {path:"",x:0,y:0,width:0};
    const points=[];
    for(const d of discs)for(let i=0;i<16;i++){
      const a=i*Math.PI/8,r=(d.r+padding)/Math.cos(Math.PI/16);
      points.push({x:d.x+Math.cos(a)*r,y:d.y+Math.sin(a)*r});
    }
    points.sort((a,b)=>a.x-b.x||a.y-b.y);
    const cross=(o,a,b)=>(a.x-o.x)*(b.y-o.y)-(a.y-o.y)*(b.x-o.x);
    const half=rows=>{
      const out=[];
      for(const p of rows){
        while(out.length>1&&cross(out[out.length-2],out[out.length-1],p)<=0)out.pop();
        out.push(p);
      }
      return out;
    };
    const lower=half(points),upper=half([...points].reverse());
    const hull=[...lower.slice(0,-1),...upper.slice(0,-1)];
    const left=Math.min(...hull.map(p=>p.x)),right=Math.max(...hull.map(p=>p.x));
    const top=Math.min(...hull.map(p=>p.y));
    return {path:"M "+hull.map(p=>p.x+" "+p.y).join(" L ")+" Z",
      x:(left+right)/2,y:top,width:right-left};
  }
  function overviewBlend(zoom,fit){
    const t=Math.max(0,Math.min(1,(.98-zoom/Math.max(.001,fit))/.25));
    return t*t*(3-2*t);
  }
  function countRadius(count,maxCount){
    const max=Math.max(1,maxCount),value=Math.max(1,Math.min(max,count));
    const oldRadius=n=>5+3.8*String(n).length+20*Math.sqrt(n/max);
    const min=.75*1.5*oldRadius(1),largest=.85*2.4*oldRadius(max);
    if(max===1)return min;
    if(value===max)return largest;
    const t=(Math.sqrt(value)-1)/(Math.sqrt(max)-1);
    return min+(largest-min)*t;
  }
  let constellationSerial=0;
  // Collision penalties are nonnegative. Once a candidate cannot beat the
  // current best, stop scoring it; ties retain the earlier placement.
  function labelCollisionScore(box,boxes,discs,tag,viewport,limit=Infinity){
    let score=box.left<viewport.left||box.right>viewport.right||
      box.top<viewport.top||box.bottom>viewport.bottom?20:0;
    if(score>=limit)return score;
    for(const b of boxes){
      if(b.left<box.right&&box.left<b.right&&b.top<box.bottom&&box.top<b.bottom){
        score+=4;if(score>=limit)return score;
      }
    }
    for(const d of discs){
      if(d.tag!==tag&&d.x+d.r>box.left&&d.x-d.r<box.right&&
        d.y+d.r>box.top&&d.y-d.r<box.bottom){
        score++;if(score>=limit)return score;
      }
    }
    return score;
  }
  function tagbenchConstellation(model,onPick,pickedTag=null,options={}){
    const stage=document.createElement("div");stage.className="studio-tb-constellation";stage.tabIndex=0;
    if(!model.nodes.length&&!options.resume){stage.textContent="No tagged images in this dataset.";return stage;}
    const NS="http://www.w3.org/2000/svg",svg=document.createElementNS(NS,"svg");
    svg.setAttribute("role","group");svg.setAttribute("aria-label","Interactive tag constellation. Drag to pan; Shift-drag to move a tag.");
    const make=(type,attrs={},parent=svg)=>{
      const node=document.createElementNS(NS,type);
      for(const [k,v] of Object.entries(attrs))node.setAttribute(k,String(v));
      parent.append(node);return node;
    };
    const html=(tag,cls,text,parent)=>{
      const node=document.createElement(tag);if(cls)node.className=cls;
      if(text!==undefined)node.textContent=text;if(parent)parent.append(node);return node;
    };
    const button=(parent,label,title,fn)=>{
      const b=html("button","",label,parent);b.type="button";b.title=title;b.setAttribute("aria-label",title);
      b.addEventListener("click",fn);return b;
    };
    const defs=make("defs");
    const gradient=make("linearGradient",{id:"tb-sunlight",x1:"0%",y1:"0%",x2:"100%",y2:"100%"},defs);
    for(const [offset,color] of [["0%","#fffbe5"],["45%","#fff0b3"],["100%","#e4be72"]])
      make("stop",{offset,"stop-color":color},gradient);
    const canvas=html("canvas","studio-tb-strands");
    canvas.setAttribute("aria-hidden","true");
    const ctx=canvas.getContext("2d");
    const packLayer=make("g",{"aria-label":"Dataset community overview"});
    const maskId="tb-edge-clearance-"+(++constellationSerial);
    const edgeMask=make("mask",{id:maskId,maskUnits:"userSpaceOnUse",maskContentUnits:"userSpaceOnUse","mask-type":"luminance"},defs);
    const maskBackground=make("rect",{fill:"white"},edgeMask);
    const maskHoles=make("g",{fill:"black"},edgeMask);
    const edgeLayer=make("g",{mask:"url(#"+maskId+")"}),nodeLayer=make("g"),labelLayer=make("g"),packLabels=make("g");
    const captionOverlay=make("g",{class:"studio-tb-edge-caption","pointer-events":"none","aria-hidden":"true",visibility:"hidden"});
    const captionBacking=make("rect",{fill:"var(--bg-deep)","fill-opacity":.94,stroke:"var(--accent-border)",
      "stroke-width":1,"vector-effect":"non-scaling-stroke"},captionOverlay);
    const captionText=make("text",{fill:"var(--text-primary)","text-anchor":"middle","dominant-baseline":"central",
      "font-family":"system-ui, sans-serif","font-weight":750},captionOverlay);
    const captionCount=make("tspan",{},captionText),captionTag=make("tspan",{},captionText);
    const nodes=model.nodes.map(n=>({...n,ox:0,oy:0,
      color:n.color===tbHue(n.group)?tbHue(n.group,92):n.color}));
    const at=new Map(nodes.map(n=>[n.tag,n])),all=new Map(model.all.map(n=>[n.tag,n]));
    const adjacency=new Map(nodes.map(n=>[n.tag,new Map()]));
    for(const e of model.edges){adjacency.get(e.a)?.set(e.b,e.w);adjacency.get(e.b)?.set(e.a,e.w);}
    const maxCount=nodes[0]?.count||1;
    const visual=new Map();
    let labelOrder=nodes,overviewCamera=null,overviewZoom=1;
    let activePair=null,collection=null,collectionMotion=null;
    let branchTrail=[],globalShared=new Map(),multiSelecting=false,removing=false;
    const selectedTags=()=>multiSelecting?branchTrail:(picked?[picked]:[]);
    const isSelected=tag=>selectedTags().includes(tag);
    const primaryTags=new Set(nodes.map(n=>n.tag));
    const extraPositions=new Map(),maxZoom=8;
    const minZoom=()=>Math.min(.35,overviewZoom*.65);
    const wheelPause=180,wheelExitDistance=40;
    let closingWheel=null;
    const temporaryTags=new Set(),focusEdges=new Map(),edgeHoles=new Map();
    let hoveredPeer=null,focusedPeer=null,linkedHighlight=null,hoverCursor=null;
    const hoverOwners=new WeakMap();
    // A single reusable glow, painted with ordinary SVG strokes instead
    // of a GPU filter inside the full-viewport connection mask.
    const edgeGlow=make("g",{class:"studio-tb-edge-glow","pointer-events":"none","aria-hidden":"true",visibility:"hidden"},edgeLayer);
    const glowPaths=[7,4].map((width,i)=>make("path",{fill:"none","stroke-width":width,
      "stroke-opacity":i===0?.09:.19,"stroke-linecap":"round","vector-effect":"non-scaling-stroke",
      "pointer-events":"none"},edgeGlow));
    const paintAttr=(el,key,value)=>{
      if(!el)return;
      const str=String(value);
      // Cache our paint writes independently of geometry and diagnostics.
      const cache=el._tbPaint||(el._tbPaint=Object.create(null));
      if(cache[key]===str)return;
      cache[key]=str;el.setAttribute(key,str);
    };
    const focusedTags=new Set();
    let typeScale=1,packed=false;
    const activeCovers=new Set();
    let coverScope=[];
    const atlas=model.atlas||constellationAtlas(model.nodes,model.all,model.edges);
    let lossData=null,lossEnabled=false,lossPending=false,qualityEnabled=false;
    const packedLoss=[],packedWarnings=[],alignedGroups=[];
    let atlasOpacity=0;
    const labelSize=n=>(n.tag===picked?22:13+8*Math.sqrt(n.count/maxCount))*typeScale/zoom;

    // Link-free overview. Co-occurrence data remains available for the
    // layout and focused SVG relationships, not per-frame canvas drawing.
    let prefs=constellationPrefs(options.preferences),zoom=1,pan={x:0,y:0},picked=null,drag=null;
    let serial=0,shared=new Map(),frame=null,settling=null,camera=null,pulse=null,disposed=false,dirty=new Set(),lastClick=null;
    let suppressPointerClick=false;
    const media=typeof matchMedia==="function"?matchMedia("(prefers-reduced-motion: reduce)"):null;
    const reduced=()=>!!media?.matches;
    // Reserve room for the full total even when selection shows a shorter shared count.
    // World-space radius: camera zoom magnifies the nodes naturally.
    const radius=n=>countRadius(n.count,maxCount);
    let focusOffsets=new Map(),focusMotion=null,focusTargetCache=null;
    const position=n=>{
      const offset=focusOffsets.get(n.tag);
      return {x:n.x+n.ox+(offset?.x||0),y:n.y+n.oy+(offset?.y||0)};
    };
    function refreshFocusSpread(now=performance.now()){
      let target=new Map();const anchor=at.get(picked);
      if(anchor){
        const spacing=focusSpacingFactor(zoom,overviewZoom);
        const discs=[{tag:picked,x:anchor.x,y:anchor.y,r:radius(anchor)}];
        for(const tag of focusedTags){
          if(tag===picked)continue;
          const n=at.get(tag);if(n)discs.push({tag,x:n.x,y:n.y,r:radius(n)});
        }
        // Camera/viewport changes must never invalidate the collision solution.
        const key=JSON.stringify(discs);
        if(focusTargetCache?.key!==key)
          focusTargetCache={key,offsets:focusLayoutOffsets(discs)};
        target=scaleFocusLayout(discs,focusTargetCache.offsets,spacing);
      }else focusTargetCache=null;
      if(reduced()||!prefs.elasticity)focusMotion=null;
      const next=new Map(target);
      if(focusMotion){
        const t=Math.max(0,Math.min(1,(now-focusMotion.start)/650));
        if(t>=1)focusMotion=null;
        else{
          const k=focusSpreadSpring(t);
          for(const tag of new Set([...focusMotion.from.keys(),...target.keys()])){
            if(!at.has(tag))continue;
            const a=focusMotion.from.get(tag)||{x:0,y:0},b=target.get(tag)||{x:0,y:0};
            const x=a.x+(b.x-a.x)*k,y=a.y+(b.y-a.y)*k;
            if(x||y)next.set(tag,{x,y});else next.delete(tag);
          }
        }
      }
      const changed=new Set();
      for(const tag of new Set([...focusOffsets.keys(),...next.keys()])){
        const a=focusOffsets.get(tag),b=next.get(tag);
        if((a?.x||0)!==(b?.x||0)||(a?.y||0)!==(b?.y||0))changed.add(tag);
      }
      focusOffsets=next;
      return changed;
    }
    function startFocusSpread(){
      focusMotion=!reduced()&&prefs.elasticity>0&&(focusOffsets.size||picked)
        ?{start:performance.now(),from:new Map(focusOffsets)}:null;
      if(focusMotion)wake();
    }
    const view=()=>{
      packed=!picked&&model.all.length>1&&zoom<overviewZoom*.82;
      atlasOpacity=!picked&&model.all.length>1?overviewBlend(zoom,overviewZoom):0;
      // Same camera and same node layer throughout semantic zoom.
      svg.setAttribute("viewBox",[500-500/zoom+pan.x,350-350/zoom+pan.y,1000/zoom,700/zoom].join(" "));
      for(const layer of [packLayer,packLabels]){
        layer.style.display=atlasOpacity>0?"":"none";
        layer.setAttribute("opacity",atlasOpacity);
        layer.style.pointerEvents=packed?"":"none";
      }
      packExtras.hidden=!packed||!packExtras.children.length;
      labelLayer.setAttribute("opacity",1-atlasOpacity);
      canvas.style.opacity=String(1-atlasOpacity);
      edgeLayer.style.display=packed?"none":"";
    };
    const search=html("div","studio-tb-search"),input=html("input","",undefined,search),matches=html("div","studio-tb-suggest",undefined,search);
    input.placeholder="Search Tags";input.setAttribute("aria-label","Search all dataset tags");
    const zoomCtl=html("div","studio-tb-zoom"),spotlight=html("aside","studio-tb-cluster");
    spotlight.hidden=true;
    const menu=html("div","studio-tb-node-menu");menu.hidden=true;menu.setAttribute("role","group");
    const dismissMenu=()=>{menu.hidden=true;menu.replaceChildren();};
    const point=e=>{const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;return p.matrixTransform(svg.getScreenCTM().inverse());};
    const scalePixels=()=>Math.max(.001,Math.abs(svg.getScreenCTM()?.a||1));
    function browsePackedTags(tags){
      input.focus();matches.replaceChildren();
      const selected=new Set(tags);let shown=0;
      for(const n of model.all){
        if(!selected.has(n.tag))continue;
        const b=button(matches,n.tag+" · "+n.count,"Focus "+n.tag,()=>{
          input.value=n.tag;choose(n.tag,false);center(n.tag);matches.replaceChildren();
        });
        b.style.color=model.colors.get(n.tag)||"var(--text-primary)";
        if(++shown>=8)break;
      }
    }
    function enterPacked(c){
      if(c.unmapped){browsePackedTags(c.memberTags);return;}
      const rows=c.tags.map(tag=>at.get(tag)).filter(Boolean);
      if(!rows.length)return;
      const x=rows.reduce((sum,n)=>sum+n.x,0)/rows.length;
      const y=rows.reduce((sum,n)=>sum+n.y,0)/rows.length;
      cameraTo(Math.min(maxZoom,Math.max(overviewZoom*1.18,zoom)),{x:x-500,y:y-350});
    }
    function activatePacked(el,action){
      el.addEventListener("click",e=>{e?.stopPropagation?.();if(!suppressPointerClick||e?.detail===0)action();});
      el.addEventListener("keydown",e=>{
        if(e.key==="Enter"||e.key===" "){e.preventDefault();e.stopPropagation();action();}
      });
    }
    const packExtras=html("div","studio-tb-atlas-extra");
    packExtras.hidden=true;
    Object.assign(packExtras.style,{position:"absolute",right:"12px",bottom:"12px",display:"flex",
      flexDirection:"column",gap:"5px",maxWidth:"180px",zIndex:"2"});
    // Unassigned vocabulary has no graph coordinates. Keep it accessible
    // without inventing another map position or relocating real nodes.
    for(const c of atlas.clusters){
      const desc=c.label+", "+c.memberCount+" tags, "+c.count+" tag occurrences";
      if(c.unmapped){
        const extra=button(packExtras,c.label+" · "+c.memberCount,"Browse "+desc,()=>browsePackedTags(c.memberTags));
        extra.style.color="var(--text-muted)";
        extra.className="studio-tb-pair-action";
        continue;
      }
      const members=c.tags.map(tag=>at.get(tag)).filter(Boolean);
      if(!members.length)continue;
      // Use the exact same display color as the detailed graph. The
      // nodes themselves are never duplicated or recolored.
      const color=members[0].color;
      const g=make("g",{class:"studio-tb-atlas-community","data-community":String(c.id)},packLayer);
      const body=make("path",{fill:color,"fill-opacity":.16,stroke:color,"stroke-opacity":.6,
        "stroke-width":1.5,"stroke-linejoin":"round","vector-effect":"non-scaling-stroke",
        role:"button",tabindex:0,"aria-label":desc,style:"cursor:pointer"},g);
      const title=make("title",{},body);title.textContent=desc;
      activatePacked(body,()=>enterPacked(c));
      const ring=make("path",{fill:"none","stroke-width":3,"stroke-linejoin":"round",
        "vector-effect":"non-scaling-stroke","pointer-events":"none",opacity:0},g);
      packedLoss.push({ring,id:c.id,total:c.imageCount??c.count,community:true,title,base:desc});
      const labels=make("g",{class:"studio-tb-atlas-community","data-community-label":String(c.id),
        role:"button",tabindex:0,"aria-label":"Browse "+desc,style:"cursor:pointer"},packLabels);
      activatePacked(labels,()=>browsePackedTags(c.memberTags));
      const heading=make("text",{"text-anchor":"middle",fill:color,stroke:"var(--bg-deep)",
        "paint-order":"stroke","stroke-linejoin":"round","font-weight":750},labels);
      heading.textContent=c.label;
      const count=make("text",{"text-anchor":"middle",fill:"var(--text-primary)",stroke:"var(--bg-deep)",
        "paint-order":"stroke","stroke-linejoin":"round","font-weight":600},labels);
      count.textContent=c.memberCount+" tags"+(c.memberCount>members.length?" · +"+(c.memberCount-members.length):"");
      alignedGroups.push({members,body,ring,labels,heading,count,key:null});
    }
    function refreshAlignedAtlas(){
      if(!atlasOpacity)return;
      for(const g of alignedGroups){
        const discs=g.members.map(n=>({r:radius(n),...position(n)}));
        const key=discs.map(n=>[n.x,n.y,n.r].join(",")).join(";");
        if(key!==g.key){
          g.key=key;g.envelope=communityEnvelope(discs);
          g.body.setAttribute("d",g.envelope.path);g.ring.setAttribute("d",g.envelope.path);
        }
        const {x,y,width}=g.envelope;
        const font=Math.min(18/Math.max(.001,overviewZoom),Math.max(9/Math.max(.001,overviewZoom),width*.15));
        g.labels.setAttribute("transform","translate("+x+" "+(y-font*.95)+")");
        g.heading.setAttribute("font-size",font);g.heading.setAttribute("stroke-width",font*.19);
        g.count.setAttribute("y",font*.85);g.count.setAttribute("font-size",font*.68);
        g.count.setAttribute("stroke-width",font*.14);
      }
    }
    const auraStates=new Map();
    for(const c of atlas.clusters){
      if(c.unmapped)continue;
      const original=c.tags.map(tag=>at.get(tag)).filter(Boolean);
      const field=original.length===c.tags.length?c:auraDensity(original,maxCount);
      auraStates.set(c.id,{nodes:original,field,update:auraCache(field,original,maxCount)});
    }
    const overviewAuraPaint={},focusAuraPaint={};
    let focusAuraStates=new Map(),focusAuraKey=null,colorProbe=null;
    function focusedAuraGroups(){
      const key=JSON.stringify([picked,[...focusedTags]]);
      if(key===focusAuraKey)return focusAuraStates;
      focusAuraKey=key;focusAuraStates=new Map();
      // A selection uses only the displayed neighbors, never hidden
      // communities. Same-hue peers share a faint background pigment.
      for(const tag of focusedTags){
        const n=at.get(tag);if(!n)continue;
        const hue=tagHueKey(n.color);
        if(!focusAuraStates.has(hue))focusAuraStates.set(hue,{nodes:[]});
        focusAuraStates.get(hue).nodes.push(n);
      }
      focusAuraPaint.inputs=null;focusAuraPaint.paint=null;
      focusAuraPaint.at=-Infinity;
      return focusAuraStates;
    }
    function pigmentRGB(color){
      if(!colorProbe){
        const probe=document.createElement("canvas");probe.width=probe.height=1;
        colorProbe=probe.getContext("2d");
      }
      if(!colorProbe)return [128,128,128];
      colorProbe.clearRect(0,0,1,1);colorProbe.fillStyle=color;
      colorProbe.fillRect(0,0,1,1);
      return Array.from(colorProbe.getImageData(0,0,1,1).data.slice(0,3));
    }
    function mergedAuraPaint(regions,now,moving,cache){
      if(cache.inputs&&regions.length===cache.inputs.length&&regions.every((r,i)=>
        r.field===cache.inputs[i].field&&r.color===cache.inputs[i].color))return cache.paint;
      if(cache.paint&&moving&&now-cache.at<500)return cache.paint;
      cache.at=now;
      cache.inputs=regions.map(({field,color})=>({field,color}));
      cache.paint=mergeAuraFields(regions.map(({state,field,color})=>{
        if(state.rgbColor!==color){state.rgbColor=color;state.rgb=pigmentRGB(color);}
        return {density:field.density,rgb:state.rgb};
      })).map(surface=>{
        const texture=document.createElement("canvas");
        texture.width=surface.nx;texture.height=surface.ny;
        const layer=texture.getContext("2d");
        if(!layer)return null;
        const pixels=layer.createImageData(surface.nx,surface.ny);
        pixels.data.set(surface.rgba);layer.putImageData(pixels,0,0);
        // Shared contours follow the local mixed pigment. Batch quantized
        // colors to avoid a separate stroke for every segment.
        const strokes=surface.contours.map(segments=>{
          const batches=new Map();
          for(const seg of segments){
            const [x1,y1,x2,y2]=seg;
            const x=Math.max(0,Math.min(surface.nx-1,Math.round(((x1+x2)/2-surface.left)/surface.step)));
            const y=Math.max(0,Math.min(surface.ny-1,Math.round(((y1+y2)/2-surface.top)/surface.step)));
            const k=4*(y*surface.nx+x);
            const rgb=[0,1,2].map(c=>Math.min(255,Math.round(surface.rgba[k+c]/32)*32));
            const color="rgb("+rgb.join(",")+")";
            if(!batches.has(color))batches.set(color,{color,segments:[],path:typeof Path2D==="function"?new Path2D():null});
            const batch=batches.get(color);
            if(batch.path){batch.path.moveTo(x1,y1);batch.path.lineTo(x2,y2);}
            else batch.segments.push(seg);
          }
          return [...batches.values()];
        });
        return {surface,texture,strokes};
      }).filter(Boolean);
      return cache.paint;
    }
    function drawStrands(){
      const width=svg.clientWidth,height=svg.clientHeight;
      if(!ctx||!width||!height)return;
      const ratio=Math.min(window.devicePixelRatio||1,2);
      const w=Math.round(width*ratio),h=Math.round(height*ratio);
      if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
      ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,w,h);
      const scale=Math.min(width/1000,height/700)*zoom*ratio;
      ctx.setTransform(scale,0,0,scale,w/2-(500+pan.x)*scale,h/2-(350+pan.y)*scale);
      if(atlasOpacity>=.999)return;
      // Auras join into a single density body, like liquid droplets.
      if(prefs.celestial){
        const style=nebulaStyle(zoom,overviewZoom,!!picked);
        const moving=!!((drag?.kind==="node"&&drag.moved)||settling||focusMotion);
        const now=performance.now(),regions=[];
        const anchor=picked&&at.get(picked)?position(at.get(picked)):null;
        const factor=anchor?focusSpacingFactor(zoom,overviewZoom):1;
        const states=anchor?focusedAuraGroups():auraStates;
        for(const state of states.values()){
          const visualAnchor=visual.get(state.nodes[0]?.tag);
          if(!visualAnchor||!state.nodes.length)continue;
          const rows=state.nodes.map(n=>{
            const p=position(n);
            return {tag:n.tag,count:n.count,...(anchor?nebulaFocusPoint(p,anchor,factor):p)};
          });
          if(!state.update){
            state.field=auraDensity(rows,maxCount);
            state.update=auraCache(state.field,rows,maxCount);
          }else state.field=state.update(rows,now,moving);
          if(!state.color)state.color=getComputedStyle(visualAnchor.halo).fill;
          regions.push({state,field:state.field,color:state.color});
        }
        const surfaces=mergedAuraPaint(regions,now,moving,anchor?focusAuraPaint:overviewAuraPaint);
        ctx.save();
        if(anchor)ctx.setTransform(scale*factor,0,0,scale*factor,
          w/2-(500+pan.x+anchor.x*(factor-1))*scale,
          h/2-(350+pan.y+anchor.y*(factor-1))*scale);
        ctx.globalCompositeOperation="source-over";
        ctx.globalAlpha=.30*style.intensity;ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality="medium";
        for(const {surface:d,texture} of surfaces)
          ctx.drawImage(texture,d.left-d.step/2,d.top-d.step/2,d.nx*d.step,d.ny*d.step);
        ctx.lineWidth=ratio/(scale*factor);
        for(const {strokes} of surfaces)strokes.forEach((batches,i)=>{
          ctx.globalAlpha=(.19+i*.085)*style.intensity*style.contours;
          for(const batch of batches){
            ctx.strokeStyle=batch.color;
            if(batch.path){ctx.stroke(batch.path);continue;}
            ctx.beginPath();
            for(const [x1,y1,x2,y2] of batch.segments){ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);}
            ctx.stroke();
          }
        });
        ctx.restore();
      }
    }
    const edgeViewport=()=>({left:500+pan.x-500/zoom,right:500+pan.x+500/zoom,
      top:350+pan.y-350/zoom,bottom:350+pan.y+350/zoom});
    function syncEdgeMask(discs,routes,scale){
      // The mask lives in world coordinates, like its full-length paths.
      // Never clip it to the camera: some WebViews retain the previous
      // mask surface when only the SVG viewBox changes during a drag.
      let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
      const include=(p,r=0)=>{
        left=Math.min(left,p.x-r);top=Math.min(top,p.y-r);
        right=Math.max(right,p.x+r);bottom=Math.max(bottom,p.y+r);
      };
      for(const d of discs)include(d,d.r);
      // A cubic stays inside its control-point hull. Include that hull
      // plus arrowheads, hit strokes and the lightweight hover glow.
      for(const route of routes)for(const p of [route.start,route.c1,route.c2,route.end])include(p);
      if(!Number.isFinite(left))return;
      const margin=Math.max(24/scale,1);
      const rect={x:left-margin,y:top-margin,width:right-left+2*margin,height:bottom-top+2*margin};
      for(const [k,value] of Object.entries(rect)){paintAttr(maskBackground,k,value);paintAttr(edgeMask,k,value);}
    }
    function paintEdgeCaption(tag){
      const edge=focusEdges.get(tag),n=at.get(tag);
      if(!edge?.route||!n){paintAttr(captionOverlay,"visibility","hidden");return;}
      const bounds=edgeViewport(),p=position(n),font=13*typeScale/zoom,pad=4/zoom;
      const offscreen=orbOutsideFraction(p,radius(n),bounds)>.2;
      const count=String(edge.count??shared.get(tag));
      const maxChars=Math.max(4,Math.floor((bounds.right-bounds.left-4*pad)/(font*.8))-count.length-3);
      const chars=Array.from(tag),name=offscreen?(chars.length>maxChars?chars.slice(0,maxChars-1).join("")+"…":tag):"";
      const suffix=name?" · "+name:"";
      const width=(Array.from(count+suffix).length*.8+1)*font+2*pad,height=font*1.35+2*pad;
      let spot=null;
      if(tag===hoveredPeer&&hoverCursor){
        // Reproject the last client coordinate after camera movement.
        const cursor=point(hoverCursor);
        spot=cursorCaptionPosition(cursor,bounds,width,height,14/scalePixels(),pad);
      }
      if(!spot){
        // Keyboard inspection and pinned relationships retain the
        // existing unobstructed route-relative placement.
        const discs=[...focusedTags].map(tag=>{
          const node=at.get(tag);return {...position(node),r:radius(node)+11/zoom};
        });
        spot=edgeCaptionPosition(edge.route,bounds,discs,width,height,pad);
      }
      if(!spot){paintAttr(captionOverlay,"visibility","hidden");return;}
      if(captionCount.textContent!==count)captionCount.textContent=count;
      if(captionTag.textContent!==suffix)captionTag.textContent=suffix;
      paintAttr(captionTag,"fill",n.color);
      paintAttr(captionText,"font-size",font);
      paintAttr(captionOverlay,"transform","translate("+spot.x+" "+spot.y+")");
      for(const [k,value] of Object.entries({x:-width/2,y:-height/2,width,height,rx:5/zoom}))paintAttr(captionBacking,k,value);
      paintAttr(captionOverlay,"visibility","visible");
    }
    function paintFocusEdges(){
      const isolated=hoveredPeer||focusedPeer;
      const linked=focusEdges.has(isolated)?isolated:null;
      if(linkedHighlight!==linked){
        paintAttr(visual.get(linkedHighlight)?.linkedRing,"opacity",0);
        paintAttr(visual.get(linked)?.linkedRing,"opacity",.85);
        linkedHighlight=linked;
      }
      const glowing=focusEdges.get(linked);
      paintAttr(edgeGlow,"visibility",glowing?.routePath?"visible":"hidden");
      if(glowing?.routePath){
        const width=focusedLineStyle(focusEdges.size,glowing.strength||0,true).width;
        glowPaths.forEach((path,i)=>{
          paintAttr(path,"d",glowing.routePath);
          paintAttr(path,"stroke",at.get(linked).color);
          paintAttr(path,"stroke-width",width+(i===0?5:2.5));
        });
      }
      for(const [tag,edge] of focusEdges){
        const highlighted=isolated===tag||(!isolated&&activePair===tag);
        const style=focusedLineStyle(focusEdges.size,edge.strength||0,highlighted,!!isolated);
        paintAttr(edge.line,"stroke-width",style.width);
        paintAttr(edge.line,"stroke-opacity",style.opacity);
        paintAttr(edge.line,"data-glowing",String(linked===tag));
        paintAttr(edge.arrow,"opacity",style.opacity);
      }
      paintEdgeCaption(isolated||activePair);
    }
    function hoverPeerFor(target){
      for(let el=target;el;el=el.parentNode||el.parent){
        const tag=hoverOwners.get(el);
        if(tag!==undefined)return focusEdges.has(tag)?tag:null;
        if(el===svg)break;
      }
      return null;
    }
    function rememberHoverCursor(e){
      if(!Number.isFinite(e?.clientX)||!Number.isFinite(e?.clientY))return false;
      if(hoverCursor?.clientX===e.clientX&&hoverCursor?.clientY===e.clientY)return false;
      hoverCursor={clientX:e.clientX,clientY:e.clientY};
      return true;
    }
    function setHoverPeer(tag,keyboard=false,event=null){
      const peer=focusEdges.has(tag)?tag:null;
      if(keyboard){if(focusedPeer===peer)return;focusedPeer=peer;}
      else{
        const moved=peer&&rememberHoverCursor(event);
        if(!peer)hoverCursor=null;
        if(hoveredPeer===peer){if(moved)paintEdgeCaption(peer);return;}
        hoveredPeer=peer;
      }
      paintFocusEdges();
    }
    function bindEdgeHover(el,tag){
      hoverOwners.set(el,tag);
      el.addEventListener("pointerenter",e=>setHoverPeer(tag,false,e));
      el.addEventListener("pointerleave",e=>{if(hoveredPeer===tag)setHoverPeer(hoverPeerFor(e?.relatedTarget),false,e);});
      el.addEventListener("pointermove",e=>{
        if(hoveredPeer===tag&&rememberHoverCursor(e)&&!drag)paintEdgeCaption(tag);
      });
      el.addEventListener("focusin",()=>setHoverPeer(tag,true));
      el.addEventListener("focusout",e=>{if(focusedPeer===tag&&!el.contains(e.relatedTarget))setHoverPeer(hoverPeerFor(e.relatedTarget),true);});
    }
    function updateFocusEdges(){
      if(!focusEdges.size)return;
      const from=position(at.get(picked)),scale=Math.max(.001,scalePixels());
      const outer=n=>radius(n)+7/zoom;
      const gap=9/scale;
      const maskDiscs=[],maskRoutes=[];
      // Knock out every visible orb (including unrelated intermediates) and
      // its ring from the connection layer, without rerouting the nodes.
      for(const tag of focusedTags){
        const n=at.get(tag),p=position(n);
        let hole=edgeHoles.get(tag);
        if(!hole){hole=make("circle",{},maskHoles);edgeHoles.set(tag,hole);}
        const r=outer(n)+4/scale;
        maskDiscs.push({...p,r});
        paintAttr(hole,"cx",p.x);paintAttr(hole,"cy",p.y);paintAttr(hole,"r",r);
      }
      // Bundle by hue within angular sectors so distant opposite sides
      // never have to wrap around the selected orb. Sector identity comes
      // from the fixed layout, not the camera.
      const bundles=new Map(),targets=new Map();
      for(const [tag,edge] of focusEdges){
        const n=at.get(tag),to=position(n),dx=to.x-from.x,dy=to.y-from.y,d=Math.hypot(dx,dy)||1;
        const anchor=at.get(picked);
        const sector=Math.round(Math.atan2(n.y-anchor.y,n.x-anchor.x)/(Math.PI/3));
        const key=tagHueKey(n.color)+":"+((sector%6+6)%6);
        let bundle=bundles.get(key);
        if(!bundle){bundle={x:0,y:0};bundles.set(key,bundle);}
        bundle.x+=dx/d;bundle.y+=dy/d;
        targets.set(tag,{n,to,bundle});
      }
      for(const [tag,edge] of focusEdges){
        const {n,to,bundle}=targets.get(tag);
        const route=bundledEdgeRoute(from,to,outer(at.get(picked))+gap,outer(n)+gap,bundle);
        edge.strength=associationStrength(tag,edge.count??shared.get(tag));
        edge.route=route;
        if(route)maskRoutes.push(route);
        edge.routePath=route?.path||"";
        edge.line.setAttribute("d",edge.routePath);edge.hit.setAttribute("d",edge.routePath);
        if(edge.arrow){
          const vertices=route&&routeArrow(route,edge.direction,8/scale,3.5/scale);
          const shape=vertices?"M "+vertices.map(p=>p.x+" "+p.y).join(" L ")+" Z":"";
          edge.arrow.setAttribute("d",shape);edge.arrowHit?.setAttribute("d",shape);
        }
      }
      syncEdgeMask(maskDiscs,maskRoutes,scale);
      paintFocusEdges();
    }
    const nodeGeometry=n=>{
      const v=visual.get(n.tag);if(!v)return;
      const p=position(n),r=radius(n),sz=labelSize(n);
      v.g.setAttribute("transform","translate("+p.x+" "+p.y+")");
      v.hit.setAttribute("r",Math.max(9/zoom,r));v.core.setAttribute("r",r);v.halo.setAttribute("r",r*1.34);
      v.ring.setAttribute("r",r+3/zoom);
      v.lossRing.setAttribute("r",r+7/zoom);
      v.linkedRing.setAttribute("r",r+11/zoom);
      v.warning.setAttribute("x",r*.72);v.warning.setAttribute("y",-r*.68);
      v.warning.setAttribute("font-size",13*typeScale/zoom);
      if(v.cover){
        v.coverClip.setAttribute("r",Math.max(0,r-1.8*typeScale/zoom));
        for(const [key,value] of Object.entries({x:-r,y:-r,width:r*2,height:r*2}))
          v.cover.setAttribute(key,value);
      }
      v.number.setAttribute("font-size",13*typeScale/zoom);
      v.number.setAttribute("stroke-width",1.2/zoom);
      v.hoverTitle.setAttribute("transform","scale("+typeScale/zoom+")");
      v.label.setAttribute("font-size",sz);v.label.setAttribute("stroke-width",Math.max(sz*.28,2/zoom));
      v.ripple.setAttribute("r",r+4/zoom+(pulse?.tag===n.tag?pulse.amount*13/zoom:0));
    };
    const updateGeometry=(changed=null,now=performance.now())=>{
      const spreadChanged=refreshFocusSpread(now);
      if(changed)for(const tag of spreadChanged)changed.add(tag);
      if(!changed){for(const n of at.values())nodeGeometry(n);}
      else for(const tag of changed){const n=at.get(tag);if(n)nodeGeometry(n);}
      refreshAlignedAtlas();
      drawStrands();
      updateFocusEdges();
      placeLabels();
    };
    function createNode(n){
      const id="tb-orb-"+serial++;
      const grad=make("radialGradient",{id,cx:"32%",cy:"25%",r:"85%"},defs);
      for(const [offset,color,opacity] of [["0%","#ffffff",".62"],["35%",n.color,"1"],["100%",n.color,".72"]])
        make("stop",{offset,"stop-color":color,"stop-opacity":opacity},grad);
      const g=make("g",{"data-tag":n.tag,role:"button",tabindex:"0",class:"studio-tb-orb"},nodeLayer);
      const title=make("title",{},g);title.textContent=n.tag+" · "+n.count+" images\nDrag to pan · Shift-drag to move tag";
      const halo=make("circle",{fill:n.color,opacity:0,class:"studio-tb-orb-halo"},g);
      const ripple=make("circle",{fill:"none",stroke:"url(#tb-sunlight)","vector-effect":"non-scaling-stroke","stroke-width":"1.2",opacity:0,"pointer-events":"none"},g);
      const ring=make("circle",{fill:"none",stroke:"#efd16e","vector-effect":"non-scaling-stroke","stroke-width":"1.5",opacity:0,"pointer-events":"none"},g);
      const lossRing=make("circle",{fill:"none","stroke-width":3,"vector-effect":"non-scaling-stroke",
        "pointer-events":"none",opacity:0},g);
      const linkedRing=make("circle",{class:"studio-tb-linked-ring",fill:"none",stroke:n.color,color:n.color,
        "stroke-width":1.8,"vector-effect":"non-scaling-stroke","pointer-events":"none","aria-hidden":"true",opacity:0},g);
      const core=make("circle",{fill:n.color,class:"studio-tb-orb-core"},g);
      const warning=make("text",{fill:"var(--warning)",stroke:"var(--bg-deep)","paint-order":"stroke",
        "stroke-width":1.5,"font-weight":900,"pointer-events":"none",opacity:0},g);
      warning.textContent="!";
      const artwork=make("g",{"pointer-events":"none","aria-hidden":"true",opacity:0},g);
      artwork.style.display="none";
      const number=make("text",{"text-anchor":"middle","dominant-baseline":"central",
        "font-family":"system-ui, sans-serif","font-weight":750,style:"font-variant-numeric:tabular-nums",fill:"#161823",stroke:"#fff",
        "stroke-opacity":.75,"paint-order":"stroke","pointer-events":"none","aria-hidden":"true"},g);
      number.setAttribute("class","studio-tb-orb-count");
      const hit=make("circle",{fill:"transparent"},g);
      // Screen-sized, pointer-transparent title, even when collision
      // avoidance hides the ordinary external label.
      const hoverTitle=make("g",{class:"studio-tb-orb-hover-title","pointer-events":"none","aria-hidden":"true",opacity:0},g);
      const lines=coverLabelLines(n.tag,22,Math.max(1,Array.from(n.tag).length));
      const width=Math.max(24,...lines.map(line=>Array.from(line).length*8.5))+14;
      const height=lines.length*17+10;
      make("rect",{x:-width/2,y:-height/2,width,height,rx:6,fill:"#080911","fill-opacity":.88},hoverTitle);
      const hoverText=make("text",{fill:n.color,"text-anchor":"middle","font-family":"system-ui, sans-serif",
        "font-size":14,"font-weight":750,stroke:"#fff","stroke-width":.65,"stroke-linejoin":"round","paint-order":"stroke"},hoverTitle);
      lines.forEach((line,i)=>{
        const span=make("tspan",{x:0,y:(i-(lines.length-1)/2)*17+5},hoverText);span.textContent=line;
      });
      const label=make("text",{fill:"var(--text-primary)","font-family":"system-ui, sans-serif","font-weight":650,stroke:"var(--bg-deep)","paint-order":"stroke","pointer-events":"none"},labelLayer);
      label.textContent=n.tag;
      visual.set(n.tag,{g,core,halo,ripple,ring,lossRing,linkedRing,warning,hit,artwork,number,label,grad,id,title,hoverTitle});
      bindEdgeHover(g,n.tag);
      g.addEventListener("pointerdown",e=>{
        if(e.button!==0)return;e.stopPropagation();dismissMenu();cancelMotion();
        g.focus?.({preventScroll:true});
        suppressPointerClick=false;
        const p=point(e);
        // Plain drag pans the map; Shift-drag still repositions an individual orb.
        drag={kind:e.shiftKey?"node":"pan",tag:n.tag,dx:p.x-n.x,dy:p.y-n.y,
          x:e.clientX,y:e.clientY,px:pan.x,py:pan.y,moved:false,
          pointerId:e.pointerId,multi:!!(e.ctrlKey||e.metaKey)};
        svg.setPointerCapture(e.pointerId);
      });
      g.addEventListener("keydown",e=>{
        if(e.key==="Enter"||e.key===" "){
          e.preventDefault();e.stopPropagation();
          if(e.ctrlKey||e.metaKey)toggleTag(n.tag);
          else if(n.tag===picked&&options.collectionItems)openCollection(n.tag);
          else choose(n.tag);
        }
        if(e.key==="ContextMenu"||(e.shiftKey&&e.key==="F10")){e.preventDefault();const r=g.getBoundingClientRect();openMenu(n.tag,r.left,r.bottom);}
      });
      g.addEventListener("contextmenu",e=>{e.preventDefault();e.stopPropagation();openMenu(n.tag,e.clientX,e.clientY);});
      nodeGeometry(n);paintTagDiagnostics(n);
    }
    for(const n of nodes)createNode(n);
    function relationMap(tag){return adjacency.get(tag)||new Map();}
    function clearTemporaryTags(keep=new Set()){
      for(const tag of temporaryTags){
        if(keep.has(tag))continue;
        const v=visual.get(tag);
        const n=at.get(tag);if(n)extraPositions.set(tag,{x:n.x,y:n.y});
        v.g.remove();v.label.remove();v.grad.remove();v.clip?.remove();
        visual.delete(tag);at.delete(tag);temporaryTags.delete(tag);
      }
    }
    const atlasGroupByTag=new Map();
    for(const c of atlas.clusters)for(const tag of c.memberTags||[])atlasGroupByTag.set(tag,c);
    // Deterministically find a free location; do not spawn all rare nodes at
    // the world origin or accept an overlapping final candidate.
    // Explicitly opened long-tail tags get a stable map coordinate. Use
    // overview-scale spacing, never the current close-up zoom radius.
    function freeTagPosition(n,anchor,peers){
      const fixedRadius=radius;
      const x=anchor?.x??500,y=anchor?.y??350;
      const spacing=Math.max(16,fixedRadius(n)+16);
      const phase=[...n.tag].reduce((h,c)=>(Math.imul(h,31)+c.codePointAt(0))|0,0);
      const start=(phase>>>0)%360*Math.PI/180;
      for(let i=0;i<1024;i++){
        const d=spacing*(1+Math.sqrt(i)*.85),angle=start+i*2.399963;
        const px=x+Math.cos(angle)*d,py=y+Math.sin(angle)*d;
        if(peers.every(other=>other===n||Math.hypot(other.x-px,other.y-py)>=fixedRadius(n)+fixedRadius(other)+16))
          return {x:px,y:py};
      }
      const right=Math.max(x,...peers.map(other=>other.x+fixedRadius(other)));
      return {x:right+fixedRadius(n)+16,y};
    }
    function ensureTag(tag){
      if(at.has(tag))return at.get(tag);
      const entry=all.get(tag);if(!entry)return null;
      const group=atlasGroupByTag.get(tag);
      const n={...entry,group:group?.id,ox:0,oy:0,color:model.colors.get(tag)||group?.color||"var(--text-muted)"};
      const origin=!group?.unmapped&&Number.isFinite(group?.x)?group:null;
      Object.assign(n,extraPositions.get(tag)||freeTagPosition(n,origin,[...at.values()]));
      at.set(tag,n);temporaryTags.add(tag);createNode(n);
      return n;
    }
    function placeLabels(){
      const previousCovers=new Set(activeCovers);
      activeCovers.clear();
      const finish=()=>{
        for(const tag of previousCovers)if(!activeCovers.has(tag)){
          const v=visual.get(tag);if(!v)continue;
          v.artwork.setAttribute("opacity",0);v.artwork.style.display="none";
          v.number.setAttribute("opacity",1);
          v.label.setAttribute("opacity",1);
          v.coverSize=0;
        }
        syncCoverTimer();
      };
      if(atlasOpacity>=.999){finish();return;}
      const boxes=[];
      const coverOpacity=options.coverForTag?coverZoomOpacity(zoom,overviewZoom,!!picked):0;
      const pixels=coverOpacity>0?scalePixels():0;
      const dpr=window.devicePixelRatio||1;
      // Avoid unnecessary layout reads or thumbnail requests at overview zoom.
      for(const n of at.values()){
        const v=visual.get(n.tag);
        v.number.style.display="";
      }
      const left=500+pan.x-500/zoom,right=500+pan.x+500/zoom;
      const top=350+pan.y-350/zoom,bottom=350+pan.y+350/zoom;
      const discs=labelOrder.map(n=>({...position(n),r:radius(n),tag:n.tag}));
      const viewport={left,right,top,bottom};
      for(let i=0;i<labelOrder.length;i++){
        const n=labelOrder[i],v=visual.get(n.tag),p=discs[i],sz=labelSize(n);
        const gap=p.r+3/zoom;
        if(p.x+gap<left||p.x-gap>right||p.y+gap<top||p.y-gap>bottom){
          v.label.setAttribute("visibility","hidden");continue;
        }
        // Covers are not contingent on winning the label collision test.
        // Every on-screen node with an image gets the same fade amount.
        const requested=coverOpacity>0?coverResolution(2*p.r*pixels,dpr):0;
        // Retain a higher tier until the node leaves view to avoid
        // repeated requests when the user scrolls around a tier boundary.
        const size=Math.max(requested,v.coverSize||0);
        const coverSrc=coverOpacity>0?options.coverForTag?.(n.tag,v.coverFrame||0,size,coverScope):null;
        if(coverSrc){
          v.coverSize=size;
          showCover(n,v,coverSrc,coverOpacity,pixels);
          v.label.setAttribute("opacity",1-coverOpacity);
          // Fully visible photographs carry their own clipped label;
          // don't waste collision-layout work on an invisible external label.
          if(coverOpacity>=.999){v.label.setAttribute("visibility","hidden");continue;}
        }else v.label.setAttribute("opacity",1);
        const label=n.tag;
        const width=(label.length*.60+.5)*sz;
        const candidates=[[p.x+gap,p.y],[p.x-gap-width,p.y],
          [p.x-width/2,p.y-gap-sz*.6],[p.x-width/2,p.y+gap+sz*.6]];
        let best=null,bestScore=Infinity;
        for(const [x,y] of candidates){
          const box={left:x,right:x+width,top:y-sz*.6,bottom:y+sz*.6};
          const score=labelCollisionScore(box,boxes,discs,n.tag,viewport,bestScore);
          if(score<bestScore){best={box,x,y};bestScore=score;}
          if(!score)break;
        }
        const show=bestScore===0||isSelected(n.tag)||(!picked&&n===labelOrder[0]);
        if(show){
          v.label.textContent=label;
          v.label.setAttribute("x",best.x);v.label.setAttribute("y",best.y+sz*.32);
          boxes.push(best.box);
        }
        v.label.setAttribute("visibility",show?"visible":"hidden");
      }
      finish();
    }
    function showCover(n,v,src,opacity,pixels){
      if(!v.cover){
        v.clip=make("clipPath",{id:v.id+"-cover"},defs);
        v.coverClip=make("circle",{},v.clip);
        v.cover=make("image",{href:src,"clip-path":"url(#"+v.id+"-cover)",
          preserveAspectRatio:"xMidYMid slice"},v.artwork);
        v.coverCaption=make("g",{"clip-path":"url(#"+v.id+"-cover)","pointer-events":"none",class:"studio-tb-cover-caption"},v.artwork);
        v.coverBacking=make("rect",{fill:"#080911","fill-opacity":.64},v.coverCaption);
        v.coverText=make("text",{fill:"#fff","text-anchor":"middle","font-family":"system-ui, sans-serif",
          "font-weight":700,stroke:"#080911","stroke-opacity":.7,"paint-order":"stroke"},v.coverCaption);
        v.coverSrc=src;
        nodeGeometry(n);
      }else if(v.coverSrc!==src){
        v.cover.setAttribute("href",src);v.coverSrc=src;
      }
      layoutCoverCaption(n,v,pixels);
      v.artwork.style.display="";
      v.artwork.setAttribute("opacity",opacity);
      v.number.setAttribute("opacity",1-opacity);
      activeCovers.add(n.tag);
    }
    function layoutCoverCaption(n,v,pixels){
      const r=radius(n),scale=Math.max(.001,pixels);
      // Readable screen-space text, bounded by the world-space circle.
      const font=Math.min(r*.25,Math.max(10,Math.min(18,r*scale*.19))/scale);
      const width=r*1.52,limit=Math.max(2,Math.floor(width/(font*.72)));
      const lines=coverLabelLines(n.tag,limit,2);
      const count=String(shared.get(n.tag)??n.count)+" images";
      const key=[font,limit,count,lines.join("\n")].join("|");
      if(v.coverCaptionKey===key)return;
      v.coverCaptionKey=key;
      const lineHeight=font*1.16,height=(lines.length+.9)*lineHeight+font*.6;
      const y=Math.min(r*.37,r*.69-height/2);
      const top=y-height/2;
      for(const [k,val] of Object.entries({x:-width/2-font*.19,y:top,width:width+font*.38,
        height,rx:font*.40}))v.coverBacking.setAttribute(k,val);
      v.coverText.setAttribute("font-size",font);
      v.coverText.setAttribute("stroke-width",font*.10);
      v.coverText.replaceChildren();
      lines.forEach((line,i)=>{
        const span=make("tspan",{x:0,y:top+font*(1.05+i*1.16),
          fill:n.color,stroke:"#fff","stroke-opacity":1,"stroke-width":font*.055,
          "stroke-linejoin":"round"},v.coverText);
        span.textContent=line;
      });
      const sub=make("tspan",{x:0,y:top+font*(1.05+lines.length*1.16),
        "font-size":font*.74,"font-weight":550},v.coverText);
      sub.textContent=count;
    }
    function coversVisible(){
      return !disposed&&!packed&&!collection&&stage.isConnected&&!document.hidden&&
        (typeof stage.getClientRects!=="function"||stage.getClientRects().length>0)&&!reduced();
    }
    const coverClock=coverSlideClock(tag=>{
      if(!coversVisible()){stopCoverTimer();return;}
      const v=visual.get(tag),count=options.coverCountForTag?.(tag,coverScope);
      if(!activeCovers.has(tag)||!v?.cover||!(count>1)){syncCoverTimer();return;}
      v.coverFrame=((v.coverFrame||0)+1)%count;
      const src=options.coverForTag(tag,v.coverFrame,v.coverSize||128,coverScope);
      if(src&&src!==v.coverSrc){v.cover.setAttribute("href",src);v.coverSrc=src;}
    });
    function stopCoverTimer(){coverClock.stop();}
    function syncCoverTimer(){
      if(!coversVisible()||!options.coverCountForTag){stopCoverTimer();return;}
      coverClock.sync([...activeCovers].filter(tag=>visual.get(tag)?.cover&&options.coverCountForTag(tag,coverScope)>1));
    }
    const visibilityChanged=()=>syncCoverTimer();
    document.addEventListener?.("visibilitychange",visibilityChanged);
    media?.addEventListener?.("change",visibilityChanged);
    function addLossRingKey(parent){
      const key=html("div","studio-tb-inline-legend",undefined,parent);
      key.setAttribute("aria-label","Outer rings: higher or lower average training loss than the dataset; gray for similar loss or limited measurements");
      for(const [color,label] of LOSS_RING_KEY){
        const entry=html("span","",undefined,key),ring=html("i","",undefined,entry);
        ring.style.borderColor=color;ring.setAttribute("aria-hidden","true");
        html("span","",label,entry);
      }
      return key;
    }
    function paintLoss(ring,row,total){
      ring.setAttribute("opacity",lossEnabled&&row?.measured?String(.40+.60*Math.min(1,row.measured/Math.max(1,total))):"0");
      ring.setAttribute("stroke",lossTone(row,lossData?.baseline));
      ring.setAttribute("stroke-dasharray",row?.measured<3?"3 3":"none");
    }
    function lossDescription(row,total){
      if(!lossEnabled)return "";
      return row?.measured?" · mean relative loss "+row.mean.toFixed(3)+" · "+row.measured+"/"+total+" measured":
        " · no measured loss";
    }
    function paintTagDiagnostics(n){
      const v=visual.get(n.tag);if(!v)return;
      const row=lossData?.tags.get(n.tag);
      paintLoss(v.lossRing,row,n.count);
      v.title.textContent=n.tag+" · "+n.count+" images"+lossDescription(row,n.count);
      v.warning.setAttribute("opacity",qualityEnabled&&model.warnings?.has(n.tag)?1:0);
    }
    function paintDiagnostics(){
      for(const n of at.values())paintTagDiagnostics(n);
      for(const {ring,id,total,community,title,base} of packedLoss){
        const row=(community?lossData?.communities:lossData?.tags)?.get(id);
        paintLoss(ring,row,total);title.textContent=base+lossDescription(row,total);
      }
      for(const flag of packedWarnings)flag.setAttribute("opacity",qualityEnabled?1:0);
      lossLegend.hidden=!lossEnabled||!!picked;
      const baseline=lossData?.baseline;
      const status=lossPending?"Updating…":baseline?.measured?
        baseline.measured+" measured tagged images":"No measured tagged images for this run";
      if(lossLegendStatus.textContent!==status)lossLegendStatus.textContent=status;
      qualityButton.setAttribute("aria-pressed",String(qualityEnabled));
    }
    function updateAppearance(){
      const focus=picked,neighbors=shared;
      labelOrder=picked?[...focusedTags].map(tag=>at.get(tag)):nodes;
      for(const n of at.values()){
        const v=visual.get(n.tag),selected=isSelected(n.tag),related=!focus||focusedTags.has(n.tag);
        v.g.style.display=related?"":"none";
        v.g.setAttribute("opacity",1);
        v.label.style.display=related?"":"none";
        v.g.setAttribute("aria-pressed",String(selected));
        const sharedCount=neighbors.get(n.tag);
        v.number.textContent=String(sharedCount??n.count);
        v.g.setAttribute("aria-label",n.tag+", "+n.count+" images"+
          (selected?", selected":sharedCount!==undefined?", "+sharedCount+" shared with "+(multiSelecting?branchTrail.join(" and "):picked):""));
        v.core.setAttribute("fill",selected?"#efd16e":prefs.glassNodes?"url(#"+v.id+")":n.color);
        v.ring.setAttribute("opacity",selected?"1":"0");
        v.halo.setAttribute("opacity",selected?".24":"0");
        v.label.setAttribute("fill",selected?"#efd16e":"color-mix(in srgb, "+n.color+" 82%, var(--text-primary))");
        v.label.setAttribute("font-weight",selected?750:650);
        v.label.setAttribute("opacity",related?"1":".38");
      }
      updateGeometry();
    }
    function renderPanel(){
      spotlight.replaceChildren();spotlight.hidden=!picked||!at.has(picked);
      lossLegend.hidden=!lossEnabled||!spotlight.hidden;
      if(spotlight.hidden)return;
      const n=at.get(picked),head=html("p","",undefined,spotlight);
      head.style.color=n.color;
      html("strong","",multiSelecting?branchTrail.join(" + "):n.tag,head);
      html("span","",String(multiSelecting?(options.collectionItems?.(picked,null,branchTrail)?.length??0):n.count),head);
      if(!multiSelecting)html("div","studio-tb-pair-count",((100*n.count/Math.max(1,model.imageCount||n.count)).toFixed(1))+"% of tagged items",spotlight);
      if(lossEnabled){
        const row=lossData?.tags.get(n.tag);
        const detail=html("div","studio-tb-pair-count",row?.measured?
          "Mean relative loss "+row.mean.toFixed(3)+" · "+row.measured+"/"+n.count+" measured":
          lossPending?"Training loss updating…":"No measured loss for this tag",spotlight);
        if(row?.measured){
          detail.style.color=lossTone(row,lossData?.baseline);
          if(row.measured<3)html("div","studio-tb-pair-count","Limited sample; interpret cautiously",spotlight);
        }
        if(row?.stuck||row?.suspect)html("div","studio-tb-pair-count",
          row.stuck+" stuck · "+row.suspect+" suspect (Loss Watch)",spotlight);
        const caveat=html("div","studio-tb-pair-count studio-tb-loss-note","Association only; not a tag-level training verdict.",spotlight);
        caveat.title="Tag rings compare mean loss with the dataset average; they are not per-image learning verdicts.";
        html("div","studio-tb-loss-key-title","Training loss rings",spotlight);
        addLossRingKey(spotlight);
      }
      if(qualityEnabled){
        const warning=model.warnings?.get(n.tag);
        if(warning?.duplicates)html("div","studio-tb-pair-count",
          "Repeated tag in "+warning.duplicates+" captions",spotlight);
        if(warning?.variantCount)html("div","studio-tb-pair-count",
          "Possible formatting variants: "+warning.variants.join(", ")+(warning.variantCount>warning.variants.length?" …":""),spotlight);
        if(!warning)html("div","studio-tb-pair-count","No repeated-tag or formatting-variant warnings",spotlight);
      }
      const scoped=branchTrail.length>1?options.collectionItems?.(picked,null,branchTrail)?.length??n.count:n.count;
      if(multiSelecting){
        html("div","studio-tb-pair-count",scoped+" images containing every selected tag",spotlight);
        html("div","studio-tb-pair-count","Ctrl-click a selected tag to deselect it.",spotlight);
      }else if(branchTrail.length>1){
        html("div","studio-tb-pair-count",branchTrail.join(" → "),spotlight);
        html("div","studio-tb-pair-count",scoped+" images matching the entire branch",spotlight);
        button(spotlight,"← Back one tag","Back one branch level",backBranch).className="studio-tb-pair-action";
      }
      if(options.collectionItems)button(spotlight,"View "+scoped+" "+(scoped===1?"image":"images"),
        "View images tagged "+picked,()=>openCollection(picked)).className="studio-tb-pair-action";
      if(options.openWaterfall&&!(options.directWaterfall&&options.collectionItems))button(spotlight,"Open in Waterfall","Open "+picked+" in Waterfall",
        ()=>options.openWaterfall(picked,null,collectionState(picked,null))).className="studio-tb-pair-action";
      if(!shared.size)html("div","studio-tb-pair-empty",multiSelecting?"No additional shared tags":"No co-occurring tags",spotlight);
      if(activePair)renderPairPreview();
      if(!shared.size)return;
      const heading=html("div","studio-tb-related-heading",undefined,spotlight);
      html("strong","","Related tags",heading);
      html("span","",String(shared.size),heading);
      const list=html("ul","studio-tb-related-list",undefined,spotlight);
      for(const [tag,w] of shared){
        const item=html("li","studio-tb-related-item",undefined,list);
        const direction=multiSelecting?0:tagDirection(globalShared.get(tag)||0,n.count,all.get(tag).count);
        const b=button(item,tag,"Focus "+tag,event=>{if(event?.ctrlKey||event?.metaKey)toggleTag(tag);else choose(tag);if(!primaryTags.has(tag))center(tag);});
        b.className="studio-tb-related-name";b.style.color=model.colors.get(tag)||"";
        const relationship=html("span","studio-tb-related-direction",undefined,item);
        if(options.branching&&direction===1)
          button(relationship,"→","Follow branch to "+tag,()=>followBranch(tag)).className="studio-tb-pair-count-button";
        else if(direction===-1){
          const indicator=html("span","","←",relationship);indicator.title="Incoming relationship";
        }else if(direction===1){
          const indicator=html("span","","→",relationship);indicator.title="Outgoing relationship";
        }
        const pair=button(item,String(w),"Preview "+w+" shared images with "+tag,()=>inspectPair(tag));
        pair.className="studio-tb-pair-count-button";
      }
    }
    function renderPairPreview(){
      const matches=(options.branching?options.previewPair?.(picked,activePair,branchTrail):options.previewPair?.(picked,activePair))||[];
      const preview=html("section","studio-tb-pair-preview",undefined,spotlight);
      html("strong","",picked+" + "+activePair,preview);
      const count=shared.get(activePair);
      html("div","studio-tb-pair-count",count+(count===1?" shared image":" shared images"),preview);
      const total=globalShared.get(activePair)||0,a=at.get(picked).count,b=all.get(activePair).count;
      html("div","studio-tb-pair-count",Math.round(100*total/a)+"% of "+picked+" images also "+activePair+
        " · "+Math.round(100*total/b)+"% in reverse",preview);
      if(options.branching&&!multiSelecting&&!branchTrail.includes(activePair))
        button(preview,"Follow branch →","Follow branch to "+activePair,()=>followBranch(activePair)).className="studio-tb-pair-action";
      const tiles=html("div","studio-tb-pair-thumbs",undefined,preview);
      for(const {src,name} of matches){
        const img=html("img","",undefined,tiles);
        img.src=src;img.alt=name;img.title=name;img.decoding="async";
      }
      if(options.collectionItems)button(preview,"View shared images","View shared images in Constellation",
        ()=>openCollection(picked,activePair)).className="studio-tb-pair-action";
      if((options.openWaterfall||options.openPair)&&!(options.directWaterfall&&options.openWaterfall&&options.collectionItems))button(preview,"Open in Waterfall","Open shared images in Waterfall",
        ()=>options.openWaterfall?options.openWaterfall(picked,activePair,collectionState(picked,activePair)):
          options.openPair(picked,activePair)).className="studio-tb-pair-action";
    }
    function inspectPair(tag){
      const fromPanel=spotlight.contains(document.activeElement);
      activePair=tag;
      renderPanel();spotlight.scrollTop=0;updateFocusEdges();
      if(fromPanel)spotlight.querySelector(".studio-tb-pair-preview button")?.focus({preventScroll:true});
    }
    function collectionKeyframes(tag,opening){
      const stageRect=stage.getBoundingClientRect();
      const node=visual.get(tag)?.core.getBoundingClientRect();
      const x=node?Math.max(0,Math.min(stageRect.width,node.left+node.width/2-stageRect.left)):stageRect.width/2;
      const y=node?Math.max(0,Math.min(stageRect.height,node.top+node.height/2-stageRect.top)):stageRect.height/2;
      const small="circle("+(node?.width/2||14)+"px at "+x+"px "+y+"px)";
      const large="circle("+Math.hypot(stageRect.width,stageRect.height)+"px at "+x+"px "+y+"px)";
      const frames=[{clipPath:small},{clipPath:large}];
      return opening?frames:frames.reverse();
    }
    function collectionState(tag,peer,image=null,imageIndex=0,offset=0){
      return {tag,peer,path:image?.path,imageIndex,offset,zoom,pan:{...pan},overviewCamera,
        query:input.value,picked,branchTrail:[...branchTrail],multiSelecting,related:tag===picked?[...shared.keys()].slice(0,8):[],
        positions:nodes.map(n=>[n.tag,n.x,n.y]),qualityEnabled};
    }
    function openCollection(tag,peer=null,resume=null,animate=true){
      if(!options.collectionItems||!tag||collection)return;
      if(options.directWaterfall&&options.openWaterfall){
        options.openWaterfall(tag,peer,{...collectionState(tag,peer),transition:collectionKeyframes(tag,true)});return;
      }
      cancelMotion();stopCoverTimer();
      const pictures=options.collectionItems(tag,peer,branchTrail);
      const previousFocus=document.activeElement;
      const panel=html("section","studio-tb-collection");
      const header=html("header","studio-tb-collection-header",undefined,panel);
      const back=button(header,"← Back to map","Back to Constellation map",closeCollection);
      back.className="studio-tb-pair-action";
      back.title="Back to map · Scroll down over this header or scroll up at the top of the images";
      const heading=html("h3","",branchTrail.length>1?[...new Set([...branchTrail,tag,...(peer?[peer]:[])])].join(" + "):tag+(peer?" + "+peer:""),header);
      heading.style.color=at.get(tag)?.color||"";
      panel.setAttribute("aria-label",heading.textContent+" image collection");
      html("span","",pictures.length+" "+(pictures.length===1?"image":"images"),header);
      if(options.openWaterfall)button(header,"Open in Waterfall","Open this collection in Waterfall",()=>{
        const state=collectionState(tag,peer);
        options.openWaterfall(tag,peer,state);
      }).className="studio-tb-pair-action";
      const related=tag===picked?[...shared.keys()].slice(0,8):[];
      if(peer&&!related.includes(peer))related.push(peer);
      if(related.length){
        const filter=html("select","studio-tb-collection-filter",undefined,header);
        filter.setAttribute("aria-label","Filter by related tag");
        html("option","",""+(branchTrail.length>1?"All branch images":"All "+tag+" images"),filter).value="";
        for(const other of related)html("option","",other,filter).value=other;
        filter.value=peer||"";
        filter.addEventListener("change",()=>{
          const next=filter.value||null;
          removeCollection(false);openCollection(tag,next,null,false);
          collection.panel.querySelector(".studio-tb-collection-filter")?.focus({preventScroll:true});
        });
      }
      const flow=tagbenchWaterfall(pictures,(image,event)=>{
        const tile=event.currentTarget;
        const offset=tile.getBoundingClientRect().top-flow.getBoundingClientRect().top;
        options.editCollectionImage?.(image,collectionState(tag,peer,image,pictures.indexOf(image),offset));
      },event=>event.preventDefault(),resume?.path,null,options.thumbToken,null,null,options.waterfallScale?.()??100);
      if(pictures.length===1)flow.classList.add("is-single");
      panel.append(flow);
      collection={panel,header,flow,tag,previousFocus,wheel:null};
      for(const part of [svg,search,zoomCtl,spotlight,menu])part.inert=true;
      lossLegend.style.display="none";
      stage.append(panel);
      options.onCollectionChange?.(true);
      if(animate&&!reduced()&&panel.animate&&!resume)
        collectionMotion=panel.animate(collectionKeyframes(tag,true),{duration:240,easing:"cubic-bezier(.2,.75,.25,1)"});
      back.focus({preventScroll:true});
      if(resume)flow.restoreImage(resume);
    }
    function removeCollection(restoreFocus){
      if(!collection)return;
      collectionMotion?.cancel();
      collectionMotion=null;
      const {panel,flow,tag,previousFocus}=collection;
      flow.dispose();panel.remove();collection=null;
      options.onCollectionChange?.(false);
      syncCoverTimer();
      for(const part of [svg,search,zoomCtl,spotlight,menu])part.inert=false;
      lossLegend.style.display="";
      if(restoreFocus){
        const focusTarget=previousFocus?.isConnected&&stage.contains(previousFocus)?
          previousFocus:visual.get(tag)?.g||input;
        focusTarget.focus({preventScroll:true});
      }
    }
    function closeCollection(){
      if(!collection||collection.closing)return;
      collection.panel.inert=true;
      if(reduced()||!collection.panel.animate){removeCollection(true);return;}
      collection.closing=true;
      collectionMotion?.cancel();
      collectionMotion=collection.panel.animate(collectionKeyframes(collection.tag,false),
        {duration:190,easing:"ease-in",fill:"forwards"});
      collectionMotion.finished.then(()=>removeCollection(true),()=>{});
    }
    function associationStrength(tag,count){
      const baseline=all.get(tag).count/Math.max(1,model.imageCount||maxCount);
      const lift=count/(at.get(picked).count*baseline);
      // Shrink isolated coincidences before ranking or sizing a line.
      const logLift=Math.log1p(lift);
      return count/(count+2)*logLift/(1+logLift);
    }
    function layoutNeighborhood(){
      focusedTags.clear();focusEdges.clear();edgeLayer.replaceChildren();
      edgeHoles.clear();maskHoles.replaceChildren();hoveredPeer=null;focusedPeer=null;hoverCursor=null;
      paintAttr(visual.get(linkedHighlight)?.linkedRing,"opacity",0);linkedHighlight=null;
      paintAttr(edgeGlow,"visibility","hidden");
      paintAttr(captionOverlay,"visibility","hidden");
      if(!picked){clearTemporaryTags();return;}
      // Focus is a filter over the existing map, not a new layout.
      // Long-tail relationships stay in the panel until explicitly opened.
      const anchors=multiSelecting?branchTrail.filter(tag=>tag!==picked):[];
      const anchorCount=anchors.length?(options.collectionItems?.(picked,null,branchTrail)?.length??0):0;
      const peers=[...anchors,...[...shared.keys()].filter(tag=>primaryTags.has(tag))];
      clearTemporaryTags(new Set([picked,...anchors]));
      for(const tag of anchors)ensureTag(tag);
      focusedTags.add(picked);
      const anchor=at.get(picked);
      peers.forEach(tag=>{
        const n=at.get(tag);
        focusedTags.add(tag);
        const selectedPeer=anchors.includes(tag);
        const count=selectedPeer?anchorCount:shared.get(tag);
        const control=make("g",{role:"button",tabindex:0,class:"studio-tb-pair-edge",
          "aria-label":(multiSelecting?branchTrail.join(" + ")+(selectedPeer?"":" + "+tag):picked+" and "+tag)+", "+count+(count===1?" shared image":" shared images")},edgeLayer);
        const line=make("path",{fill:"none",stroke:n.color,color:n.color,"vector-effect":"non-scaling-stroke","pointer-events":"none","data-glowing":"false"},control);
        const hit=make("path",{fill:"none",stroke:"transparent","stroke-width":16,
          "vector-effect":"non-scaling-stroke","pointer-events":"stroke"},control);
        const direction=multiSelecting?0:tagDirection(globalShared.get(tag)||0,anchor.count,n.count);
        let arrow=null,arrowHit=null;
        if(direction){
          arrow=make("path",{fill:n.color,stroke:n.color,"stroke-width":.6,"pointer-events":"none",
            "data-direction":direction===1?"outgoing":"incoming"},control);
          if(direction===1&&options.branching){
            arrowHit=make("path",{fill:"transparent",stroke:"transparent","stroke-width":12,
              "vector-effect":"non-scaling-stroke",role:"button",tabindex:0,
              "aria-label":"Follow branch to "+tag,style:"cursor:pointer"},control);
            const follow=e=>{e?.stopPropagation?.();if(!suppressPointerClick||e?.detail===0||e?.type==="keydown")followBranch(tag);};
            arrowHit.addEventListener("click",follow);
            arrowHit.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();follow(e);}});
          }
        }
        const openRelationship=()=>options.collectionItems?openCollection(picked,selectedPeer?null:tag):!selectedPeer&&inspectPair(tag);
        control.addEventListener("click",e=>{if(!suppressPointerClick||e?.detail===0)openRelationship();});
        control.addEventListener("keydown",event=>{
          if(event.key!=="Enter"&&event.key!==" ")return;
          event.preventDefault();openRelationship();
        });
        focusEdges.set(tag,{line,hit,arrow,arrowHit,direction,count});
        bindEdgeHover(control,tag);
      });
      edgeLayer.append(edgeGlow);
    }
    function selectNeighborhood(tag){
      if(!picked&&tag)overviewCamera={zoom,pan:{...pan}};
      camera=null;picked=tag;activePair=null;
      const nextScope=tag?[...new Set([...branchTrail,tag])]:[];
      if(JSON.stringify(nextScope)!==JSON.stringify(coverScope)){
        stopCoverTimer();coverScope=nextScope;
        for(const v of visual.values())v.coverFrame=0;
      }
      if(tag){
        globalShared=options.relationsForTag?.(tag)||relationMap(tag);
        const related=branchTrail.length>1?(options.relationsForTag?.(tag,branchTrail)||globalShared):globalShared;
        const ancestors=new Set(branchTrail.slice(0,-1));
        shared=new Map([...related].filter(([peer])=>peer!==tag&&all.has(peer)&&!ancestors.has(peer))
          .sort((a,b)=>associationStrength(b[0],b[1])-associationStrength(a[0],a[1])
            ||b[1]-a[1]||a[0].localeCompare(b[0])));
      }else{
        shared=new Map();globalShared=new Map();
        if(overviewCamera){zoom=overviewCamera.zoom;pan=overviewCamera.pan;overviewCamera=null;}
      }
      layoutNeighborhood();startFocusSpread();view();renderPanel();updateAppearance();
    }
    function choose(tag,toggle=true,keepBranch=false){
      if(tag&&toggle&&tag===picked&&!multiSelecting)tag=null;
      if(tag&&!ensureTag(tag))return;
      if(!keepBranch){branchTrail=tag?[tag]:[];multiSelecting=false;}
      if(pulse){visual.get(pulse.tag)?.ripple.setAttribute("opacity","0");pulse=null;}
      selectNeighborhood(tag);
      onPick?.(picked,multiSelecting?[...branchTrail]:[]);
      if(picked&&!reduced()&&prefs.elasticity>0){pulse={tag:picked,start:performance.now(),amount:0};wake();}
    }
    function toggleTag(tag){
      if(!options.relationsForTag||!ensureTag(tag))return;
      const prior=selectedTags();
      const next=prior.includes(tag)?prior.filter(value=>value!==tag):[...prior,tag];
      if(next.length<2){choose(next[0]||null,false);return;}
      branchTrail=next;multiSelecting=true;
      choose(next[next.length-1],false,true);
    }
    async function removeSelection(tag=null){
      if(!options.removeTags||removing)return;
      const tags=tag&&!isSelected(tag)?[tag]:[...selectedTags()];
      if(!tags.length)return;
      dismissMenu();removing=true;
      try{await options.removeTags(tags);}finally{removing=false;}
    }
    function followBranch(tag){
      if(multiSelecting||!options.branching||!picked||!shared.has(tag)||branchTrail.includes(tag))return;
      branchTrail=[...(branchTrail.length?branchTrail:[picked]),tag];
      choose(tag,false,true);center(tag);
    }
    function backBranch(){
      if(multiSelecting||branchTrail.length<2)return false;
      branchTrail.pop();const tag=branchTrail[branchTrail.length-1];
      choose(tag,false,true);center(tag);return true;
    }
    function openMenu(tag,x,y){
      dismissMenu();const rect=stage.getBoundingClientRect();
      menu.hidden=false;menu.style.left=Math.max(4,Math.min(x-rect.left,rect.width-185))+"px";
      menu.style.top=Math.max(4,Math.min(y-rect.top,rect.height-(options.removeTags?185:150)))+"px";
      button(menu,"Focus tag","Focus "+tag,()=>{choose(tag,false);dismissMenu();});
      button(menu,"Center tag","Center "+tag,()=>{choose(tag,false);center(tag);dismissMenu();});
      if(options.collectionItems)button(menu,"View images","View images tagged "+tag,()=>{
        choose(tag,false);dismissMenu();openCollection(tag);
      });
      if(options.onNavigate)for(const [label,mode] of [["View in Tags","list"],["View in Waterfall","waterfall"]])
        button(menu,label,label,()=>{choose(tag,false);dismissMenu();options.onNavigate(mode,tag);});
      if(options.removeTags){
        const many=isSelected(tag)&&selectedTags().length>1;
        button(menu,many?"Remove Selected Tags":"Remove Tag",many?"Remove selected tags from dataset":"Remove "+tag+" from dataset",()=>void removeSelection(tag));
      }
      menu.querySelector("button")?.focus({preventScroll:true});
    }
    function cameraTo(nextZoom,nextPan,animate=true){
      nextZoom=Math.max(minZoom(),Math.min(maxZoom,nextZoom));
      if(reduced()||!animate){camera=null;zoom=nextZoom;pan=nextPan;view();updateAppearance();return;}
      camera={start:performance.now(),fromZoom:zoom,fromPan:{...pan},toZoom:nextZoom,toPan:nextPan};wake();
    }
    function center(tag){const n=at.get(tag);if(n)cameraTo(Math.max(zoom,1.45),{x:n.x-500,y:n.y-350});}
    function fit(animate=true){
      const values=picked?[...focusedTags].map(tag=>at.get(tag)):[...at.values()];
      if(!values.length)return;
      const minX=Math.min(...values.map(n=>n.x-radius(n)))-45,maxX=Math.max(...values.map(n=>n.x+radius(n)))+85;
      const minY=Math.min(...values.map(n=>n.y-radius(n)))-45,maxY=Math.max(...values.map(n=>n.y+radius(n)))+45;
      overviewZoom=Math.min(1.6,1000/(maxX-minX),700/(maxY-minY));
      cameraTo(overviewZoom,{x:(minX+maxX)/2-500,y:(minY+maxY)/2-350},animate);
    }
    function zoomBy(factor,e=null){
      const next=Math.min(maxZoom,Math.max(minZoom(),zoom*factor));
      if(factor<1&&!multiSelecting&&branchTrail.length>1&&next<=overviewZoom*.95){backBranch();return;}
      if(next===zoom)return;
      let target={...pan};
      if(e){const p=point(e),ratio=zoom/next;
        target={x:p.x-(p.x-500-pan.x)*ratio-500,y:p.y-(p.y-350-pan.y)*ratio-350};}
      // No camera reset or recenter at the overview threshold. The
      // pointer's world coordinate is preserved in both directions.
      cameraTo(next,target,!e);
    }
    button(zoomCtl,"+","Zoom in",()=>zoomBy(1.2));button(zoomCtl,"−","Zoom out",()=>zoomBy(1/1.2));
    button(zoomCtl,"⛶","Fit full graph",()=>{if(picked)choose(null);fit();});
    const qualityButton=button(zoomCtl,"!","Toggle caption quality warnings",()=>{
      qualityEnabled=!qualityEnabled;paintDiagnostics();renderPanel();
    });
    qualityButton.setAttribute("aria-pressed","false");
    const lossLegend=html("div","studio-tb-loss-legend");
    lossLegend.hidden=true;
    Object.assign(lossLegend.style,{position:"absolute",left:"12px",bottom:"12px",maxWidth:"min(340px,65%)",
      background:"var(--bg-surface)",color:"var(--text-primary)",border:"1px solid var(--accent-border)",zIndex:"2",
      padding:"8px 10px",borderRadius:"6px",fontSize:"11px",pointerEvents:"none"});
    html("div","studio-tb-loss-key-title","Training loss rings",lossLegend);
    const lossLegendKey=addLossRingKey(lossLegend);
    lossLegendKey.className+=" studio-tb-overview-ring-key";
    const lossLegendStatus=html("div","studio-tb-loss-key-status","",lossLegend);
    html("div","studio-tb-loss-key-status","Relative to dataset average · no ring = no measurement",lossLegend);
    const searchMatches=()=>{
      matches.replaceChildren();const q=input.value.toLowerCase().trim();if(!q)return;
      const found=model.all.filter(n=>n.tag.includes(q)).sort((a,b)=>(b.tag===q)-(a.tag===q)||b.count-a.count).slice(0,8);
      for(const n of found){const b=button(matches,n.tag+" · "+n.count,"Focus "+n.tag,event=>{
        input.value=n.tag;if(event?.ctrlKey||event?.metaKey)toggleTag(n.tag);else choose(n.tag,false);center(n.tag);matches.replaceChildren();stage.focus?.({preventScroll:true});
      });b.style.color=model.colors.get(n.tag)||"var(--text-primary)";}
      if(!found.length)html("span","studio-tb-panel-caption","No matching tags",matches);
    };
    input.addEventListener("input",searchMatches);
    input.addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();e.stopPropagation();matches.querySelector("button")?.click();}if(e.key==="Escape"){e.stopPropagation();matches.replaceChildren();input.value="";}});
    function clearOffsets(){
      const changed=new Set();
      for(const n of at.values())if(n.ox||n.oy){n.ox=0;n.oy=0;changed.add(n.tag);}
      settling=null;if(changed.size)updateGeometry(changed);
    }
    function cancelMotion(){camera=null;clearOffsets();}
    function wake(){if(frame===null&&!disposed)frame=requestAnimationFrame(tick);}
    function tick(now){
      frame=null;if(disposed)return;
      if(camera){
        const c=camera,t=Math.min(1,(now-c.start)/180),k=1-Math.pow(1-t,3);
        zoom=c.fromZoom+(c.toZoom-c.fromZoom)*k;pan={x:c.fromPan.x+(c.toPan.x-c.fromPan.x)*k,y:c.fromPan.y+(c.toPan.y-c.fromPan.y)*k};
        view();updateGeometry();if(t>=1)camera=null;
      }
      if(settling){
        const t=Math.min(1,(now-settling.start)/320),k=Math.pow(1-t,3)*Math.cos(t*Math.PI*1.1);
        for(const [tag,p] of settling.offsets){const n=at.get(tag);if(n){n.ox=p.x*k;n.oy=p.y*k;dirty.add(tag);}}
        if(t>=1){settling=null;clearOffsets();}
      }
      if(pulse){
        const t=Math.min(1,(now-pulse.start)/260),v=visual.get(pulse.tag);
        pulse.amount=t;dirty.add(pulse.tag);v?.ripple.setAttribute("opacity",String((1-t)*.65));
        if(t>=1)pulse=null;
      }
      if(dirty.size||focusMotion){updateGeometry(dirty,now);dirty.clear();}
      if(camera||settling||pulse||focusMotion)wake();
    }
    svg.addEventListener("pointerdown",e=>{
      if(e.button!==0||e.target.closest(".studio-tb-orb"))return;
      dismissMenu();cancelMotion();suppressPointerClick=false;
      const interactive=!!e.target.closest(".studio-tb-pair-edge,.studio-tb-atlas-community");
      drag={kind:"pan",x:e.clientX,y:e.clientY,px:pan.x,py:pan.y,moved:false,
        pointerId:e.pointerId,interactive};
      // Preserve native clicks on relationships and atlas controls until a drag starts.
      if(!interactive)svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove",e=>{
      if(!drag||drag.pointerId!==e.pointerId)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(!drag.moved){
        if(Math.hypot(dx,dy)<4)return;
        drag.moved=true;suppressPointerClick=true;lastClick=null;
        if(drag.interactive)svg.setPointerCapture(e.pointerId);
      }
      if(drag.kind==="node"){
        const n=at.get(drag.tag),p=point(e);if(!n)return;
        n.x=p.x-drag.dx;n.y=p.y-drag.dy;dirty.add(n.tag);
        const scale=scalePixels();
        if(!reduced()&&prefs.elasticity>0)for(const [tag,w] of relationMap(n.tag)){
          const peer=at.get(tag);if(!peer)continue;
          const offset=elasticOffset(dx,dy,w/Math.max(1,n.count),prefs.elasticity);
          peer.ox=offset.x/scale;peer.oy=offset.y/scale;dirty.add(tag);
        }
        wake();
      }else{
        const scale=scalePixels();pan={x:drag.px-dx/scale,y:drag.py-dy/scale};view();drawStrands();placeLabels();
        if(focusEdges.size){
          if(hoveredPeer)rememberHoverCursor(e);
          paintEdgeCaption(hoveredPeer||focusedPeer||activePair);
        }
      }
    });
    function release(e,cancel=false){
      if(!drag||drag.pointerId!==e.pointerId)return;
      const prev=drag;drag=null;
      if(prev.tag&&!prev.moved&&!cancel){
        const now=performance.now();
        if(prev.multi||e.ctrlKey||e.metaKey){toggleTag(prev.tag);lastClick=null;stage.focus?.({preventScroll:true});}
        else if(lastClick?.tag===prev.tag&&now-lastClick.time<330){choose(prev.tag,false);center(prev.tag);lastClick=null;}
        else{choose(prev.tag);lastClick={tag:prev.tag,time:now};}
      }else if(prev.kind==="pan"&&!prev.interactive&&!prev.moved&&!cancel){choose(null);lastClick=null;stage.focus?.({preventScroll:true});}
      const offsets=new Map([...at.values()].filter(n=>n.ox||n.oy).map(n=>[n.tag,{x:n.ox,y:n.oy}]));
      if(offsets.size&&!reduced()&&prefs.elasticity>0){settling={start:performance.now(),offsets};wake();}
      else{
        clearOffsets();
        // Force the final contour geometry even if there was no elastic motion.
        if(prev.kind==="node"&&prev.moved)drawStrands();
      }
    }
    svg.addEventListener("pointerup",e=>release(e));svg.addEventListener("pointercancel",e=>release(e,true));
    svg.addEventListener("lostpointercapture",e=>release(e,true));
    svg.addEventListener("wheel",e=>{
      e.preventDefault();
      if(!e.deltaY)return;
      const overPicked=picked&&e.target.closest(".studio-tb-orb")===visual.get(picked)?.g;
      if(overPicked&&e.deltaY<0&&zoom>=maxZoom-.001&&options.collectionItems){
        if(options.directWaterfall&&options.openWaterfall){
          options.openWaterfall(picked,null,{...collectionState(picked,null),wheelAt:e.timeStamp,
            transition:collectionKeyframes(picked,true)});
        }else{
          openCollection(picked);
          // Ignore the rest of the wheel gesture that zoomed into the circle.
          if(collection)collection.wheel={direction:-1,canExit:false,distance:0,at:e.timeStamp};
        }
        return;
      }
      cancelMotion();zoomBy(e.deltaY<0?1.12:1/1.12,e);
    },{passive:false});
    stage.addEventListener("wheel",event=>{
      const {deltaX,deltaY,deltaMode,timeStamp,target}=event;
      if(event.ctrlKey||event.shiftKey||!deltaY||Math.abs(deltaX)>Math.abs(deltaY))return;
      const direction=Math.sign(deltaY);
      if(closingWheel){
        if(direction===closingWheel.direction&&timeStamp-closingWheel.at<wheelPause){
          closingWheel.at=timeStamp;
          event.preventDefault();event.stopPropagation();
          return;
        }
        closingWheel=null;
      }
      if(!collection||collection.closing||target.closest?.("select"))return;

      const {header,flow}=collection;
      const canExit=direction<0?flow.scrollTop<=0:header.contains(target);
      const previous=collection.wheel;
      if(!previous||direction!==previous.direction||timeStamp-previous.at>=wheelPause){
        // Only a gesture that starts at the boundary can leave the collection.
        collection.wheel={direction,canExit,distance:0,at:timeStamp};
      }
      const gesture=collection.wheel;
      gesture.at=timeStamp;
      if(!canExit){
        gesture.canExit=false;
        return;
      }
      event.preventDefault();
      if(!gesture.canExit)return;
      const unit=deltaMode===1?16:deltaMode===2?Math.max(wheelExitDistance,flow.clientHeight):1;
      gesture.distance+=Math.abs(deltaY)*unit;
      if(gesture.distance>=wheelExitDistance){
        closingWheel={direction,at:timeStamp};
        closeCollection();
      }
    },{capture:true,passive:false});
    stage.addEventListener("keydown",e=>{
      if(e.key==="Escape"){e.preventDefault();e.stopPropagation();if(collection)closeCollection();else if(!menu.hidden)dismissMenu();else choose(null);return;}
      if(e.key==="Delete"&&!e.repeat&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!e.shiftKey&&!collection&&
         !e.target?.closest?.("input,textarea,select,[contenteditable]")){
        e.preventDefault();e.stopPropagation();if(options.removeTags&&selectedTags().length)void removeSelection();
      }
    });
    stage.addEventListener("pointerdown",e=>{if(!menu.contains(e.target))dismissMenu();if(!search.contains(e.target))matches.replaceChildren();});
    stage.setPreferences=value=>{
      prefs=constellationPrefs(value);stage.classList.toggle("no-celestial",!prefs.celestial);
      if(!prefs.elasticity||reduced()){
        clearOffsets();if(pulse){visual.get(pulse.tag)?.ripple.setAttribute("opacity","0");pulse=null;}
      }
      updateAppearance();
    };
    const resize=new ResizeObserver(()=>{
      const scale=Math.min(svg.clientWidth/1000,svg.clientHeight/700);
      if(scale>0){typeScale=Math.max(.8,Math.min(1.7,1/scale));updateGeometry();}
    });
    resize.observe(stage);
    const theme=new MutationObserver(()=>{
      for(const state of [...auraStates.values(),...focusAuraStates.values()])state.color=null;
      drawStrands();
    });
    theme.observe(document.documentElement,{attributes:true,attributeFilter:["class","data-theme","style"]});
    stage.dispose=()=>{disposed=true;stopCoverTimer();document.removeEventListener?.("visibilitychange",visibilityChanged);
      media?.removeEventListener?.("change",visibilityChanged);removeCollection(false);resize.disconnect();theme.disconnect();
      if(frame!==null)cancelAnimationFrame(frame);frame=null;camera=null;settling=null;pulse=null;focusMotion=null;focusOffsets.clear();};
    stage.append(canvas,svg,search,zoomCtl,spotlight,menu,lossLegend,packExtras);
    stage.setLearning=(data,enabled,pending=false)=>{
      if(disposed)return;
      if(lossData===data&&lossEnabled===!!enabled&&lossPending===!!pending)return;
      const scroll=spotlight.scrollTop;
      lossData=data;lossEnabled=!!enabled;lossPending=!!pending;paintDiagnostics();renderPanel();
      spotlight.scrollTop=scroll;
    };
    stage.setPreferences(prefs);view();
    if(nodes.length)fit(false);
    else html("p","studio-tb-empty-graph","No tagged images in this dataset.",stage);
    if(pickedTag&&ensureTag(pickedTag)){
      branchTrail=options.resume?.branchTrail?.filter(tag=>all.has(tag))||[pickedTag];
      if(branchTrail[branchTrail.length-1]!==pickedTag)branchTrail=[pickedTag];
      multiSelecting=!!options.resume?.multiSelecting&&branchTrail.length>1;
      selectNeighborhood(pickedTag);
    }
    stage.snapshotMap=()=>({
      ...collectionState(picked,null),overviewZoom,activePair,
      panelScroll:spotlight.scrollTop,
      coverFrames:[...visual].filter(([,v])=>v.coverFrame).map(([tag,v])=>[tag,v.coverFrame]),
      positions:[...at.values()].map(n=>[n.tag,n.x,n.y])
    });
    stage.resumeMap=state=>{
      if(state.branchTrail?.length&&picked){
        branchTrail=state.branchTrail.filter(tag=>all.has(tag));
        if(branchTrail[branchTrail.length-1]!==picked)branchTrail=[picked];
        multiSelecting=!!state.multiSelecting&&branchTrail.length>1;
        selectNeighborhood(picked);
      }else if(picked)layoutNeighborhood();
      // Restore coordinates after the focused neighborhood creates temporary orbs.
      for(const [tag,x,y] of state.positions||[]){
        const node=at.get(tag);
        if(node&&Number.isFinite(x)&&Number.isFinite(y)){node.x=x;node.y=y;}
      }
      for(const [tag,frame] of state.coverFrames||[]){
        const v=visual.get(tag);if(v&&Number.isInteger(frame)&&frame>=0)v.coverFrame=frame;
      }
      if(state.overviewCamera)overviewCamera={zoom:state.overviewCamera.zoom,pan:{...state.overviewCamera.pan}};
      if(Number.isFinite(state.overviewZoom)&&state.overviewZoom>0)overviewZoom=state.overviewZoom;
      if(state.activePair&&shared.has(state.activePair))activePair=state.activePair;
      input.value=state.query||"";
      if(state.qualityEnabled!==undefined)qualityEnabled=!!state.qualityEnabled;
      closingWheel=state.closingWheel||null;
      focusMotion=null; // restoring a view is not a new selection animation
      if(state.focusOnOpen){
        const node=at.get(picked);
        if(node)cameraTo(Math.min(2.2,overviewZoom*1.4),{x:node.x-500,y:node.y-350},false);
        else fit(false);
      }else if(Number.isFinite(state.zoom)&&state.zoom>0&&
        Number.isFinite(state.pan?.x)&&Number.isFinite(state.pan?.y))cameraTo(state.zoom,{...state.pan},false);
      paintDiagnostics();renderPanel();
      if(Number.isFinite(state.panelScroll))spotlight.scrollTop=state.panelScroll;
    };
    stage.resumeCollection=state=>{
      stage.resumeMap(state);
      openCollection(state.tag,state.peer,state);
    };
    return stage;
  }

  return Object.freeze({buildGraph,waterfall,constellation,colorForTag,setTagbenchPalette,tagbenchModel,tagbenchWaterfall,tagbenchConstellation,labelCollisionScore,waterfallScale,waterfallColumns,constellationPrefs,elasticOffset,constellationAtlas,summarizeAtlasLoss,lossTone,captionWarnings,tagDirection,tagArrow,tagHueKey,bundledEdgeRoute,orbOutsideFraction,cursorCaptionPosition,edgeCaptionPosition,routeArrow,focusedLineStyle,auraDensity,auraCache,auraPaintAlpha,mergeAuraFields,coverZoomLevels,coverZoomOpacity,nebulaStyle,nebulaFocusPoint,countRadius,communityEnvelope,overviewBlend,coverResolution,coverLabelLines,coverSlideClock,scopedCoverSamples,focusSpacingFactor,focusSpreadOffset,separateFocusPeers,focusLayoutOffsets,scaleFocusLayout,focusSpreadSpring});
})();
// A classic WebWorker can import this existing pure graph implementation
// without maintaining a second constellation algorithm.
if(typeof self!=="undefined"&&typeof document==="undefined")
  self.CaptionStudioViz=CaptionStudioViz;
if (typeof module !== "undefined" && module.exports) module.exports = CaptionStudioViz;
