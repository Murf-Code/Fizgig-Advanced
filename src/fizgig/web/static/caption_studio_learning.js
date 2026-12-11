/* Small, dependency-free shared learning ring + loss sorting helpers.
 * No ring without a loss-watch verdict. Never infer "easy" from a low raw loss.
 */
const CaptionStudioLearning = (() => {
  const tones = Object.freeze({
    stuck: "Stuck", suspect: "Suspect", watch: "Watching",
    learning: "Learning", easy: "Easy", exhausted: "Fully mined",
    warmup: "Warming up", excluded: "Excluded"
  });
  const statusOptions=Object.freeze([
    ["all","All statuses"],["problems","Worth a look"],["stuck","Stuck"],["suspect","Suspect"],
    ["watch","Watching"],["learning","Learning"],["easy","Easy"],
    ["exhausted","Fully mined"],["warmup","Warming up"],
    ["excluded","Excluded"],["none","No verdict"]
  ]);
  const verdictOrder=Object.freeze(["excluded","stuck","suspect","watch","warmup","exhausted","learning","mid","easy"]);
  const problemVerdicts=new Set(verdictOrder.slice(0,4));
  const pathKey = path => String(path || "").replace(/\\/g, "/").replace(/\/+/g, "/").toLowerCase();
  const index = images => new Map((images || []).filter(im=>im&&im.path)
    .map(im=>[pathKey(im.path), im]));
  const forPath = (map, path) => map?.get(pathKey(path)) || null;
  // Never infer a training verdict from raw loss: the loss watcher is authoritative.
  function filterByVerdict(items,map,status="all") {
    if(!status||status==="all")return items;
    return items.filter(it=>{
      const verdict=String(forPath(map,it.path)?.verdict||"");
      return status==="problems"?problemVerdicts.has(verdict):status==="none"?!Object.prototype.hasOwnProperty.call(tones,verdict):
        verdict===status;
    });
  }
  function decorate(node, im, enabled) {
    if (!node.dataset.learningBaseTitle) node.dataset.learningBaseTitle=node.title || node.getAttribute("aria-label") || "";
    if (!node.dataset.learningBaseLabel) node.dataset.learningBaseLabel=node.getAttribute("aria-label") || "";
    node.removeAttribute("data-learning-status");
    node.title=node.dataset.learningBaseTitle;
    node.setAttribute("aria-label",node.dataset.learningBaseLabel);
    const verdict = enabled ? String(im?.verdict || "") : "";
    if (!(verdict in tones)) return;
    node.dataset.learningStatus=verdict;
    const val=Number(im?.recent),value=im?.recent!=null&&Number.isFinite(val)?" · relative loss "+val.toFixed(3):"";
    node.title=node.dataset.learningBaseTitle+" · "+tones[verdict]+value;
    node.setAttribute("aria-label",node.dataset.learningBaseLabel+", "+tones[verdict]);
  }
  function visibility(Observer){
    const tracked=new Set();
    const observer=Observer?new Observer(entries=>{
      for(const entry of entries){
        const tile=entry.target;
        if(tracked.has(tile)&&entry.isIntersecting&&tile.dataset.learningStatus==="stuck")
          tile.dataset.learningVisible="true";
        else delete tile.dataset.learningVisible;
      }
    }):null;
    const forget=tile=>{
      if(!tile)return;
      if(tracked.delete(tile))observer?.unobserve(tile);
      delete tile.dataset.learningVisible;
    };
    return {
      update(tile){
        if(!observer||tile.dataset.learningStatus!=="stuck"){forget(tile);return;}
        if(!tracked.has(tile)){tracked.add(tile);observer.observe(tile);}
      },
      forget,
      dispose(){observer?.disconnect();for(const tile of tracked)delete tile.dataset.learningVisible;tracked.clear();}
    };
  }
  function sort(items, map, mode) {
    const descending=mode==="loss-high";
    return [...items].sort((a,b)=>{
      const av=Number(forPath(map,a.path)?.recent),bv=Number(forPath(map,b.path)?.recent);
      const ah=forPath(map,a.path)?.recent!=null&&Number.isFinite(av);
      const bh=forPath(map,b.path)?.recent!=null&&Number.isFinite(bv);
      if (ah!==bh) return ah?-1:1;
      if (ah&&av!==bv) return descending?bv-av:av-bv;
      return a.name.localeCompare(b.name);
    });
  }
  // Same verdict ordering as per-image loss charts; preserve the current
  // order on ties and place images with no usable verdict at the end.
  const severity = im => {
    const rank=verdictOrder.indexOf(im?.verdict);
    return rank<0?verdictOrder.length:rank;
  };
  const compareVerdicts=(a,b)=>severity(a)-severity(b)||
    (severity(a)<verdictOrder.length ? (Number.isFinite(b?.recent)?b.recent:-Infinity)-
      (Number.isFinite(a?.recent)?a.recent:-Infinity) : 0)||0;
  const worstFirst=(items,map)=>[...items].sort((a,b)=>compareVerdicts(forPath(map,a.path),forPath(map,b.path)));
  // Explicit opt-out of the current run wins; a different tracked run may
  // auto-enable colors again. A completed run is never an auto trigger.
  const shouldAutoEnable = (data, optedOutRun) =>
    !!(data?.auto_enable && data.run?.id && data.run.id!==optedOutRun);
  return Object.freeze({pathKey,index,forPath,decorate,visibility,sort,tones,shouldAutoEnable,
    statusOptions,filterByVerdict,worstFirst,compareVerdicts,verdictOrder,problemVerdicts});
})();
if(typeof module!=="undefined"&&module.exports)module.exports=CaptionStudioLearning;
