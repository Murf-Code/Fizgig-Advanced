// Bounded exhaustive research oracle, not production optimization.
export function exactSmall(model,greedy=[]){
  // Exhaustively enumerate integer candidate multiplicities. Exact only over the
  // supplied bounded candidate universe, and only when enumeration completes.
  const {baseline:n,budget,perSource,relativeGuard,candidates}=model;
  if(candidates.length>30||budget>6)throw Error("Exact audit is for <=30 candidates and <=6 additions");
  const tags=new Map(model.tagCaps.map(t=>[t.tag,t])),pairs=new Map(model.conjunctions.map(t=>[t.key,t])),targets=new Set(model.targets);
  const E=new Map(),V=new Map(),P=new Map(),Q=new Map(),G=new Map(),chosen=[];
  const at=(m,k)=>m.get(k)??0,add=(m,k,d)=>m.set(k,at(m,k)+d);
  const account=(c,d)=>{for(const t of c.tags)add(E,t,d);for(const t of c.visualProxyTags)add(V,t,d);for(const t of c.explicitPairs)add(P,t,d);for(const t of c.visualPairs)add(Q,t,d);add(G,c.group,d)};
  const admissible=(c)=>at(G,c.group)<perSource&&c.tags.every(t=>at(E,t)<tags.get(t).cap)&&c.visualProxyTags.every(t=>at(V,t)<tags.get(t).cap)&&c.explicitPairs.every(k=>at(P,k)<pairs.get(k).cap)&&c.visualPairs.every(k=>at(Q,k)<pairs.get(k).cap);
  const safe=k=>!relativeGuard||[...tags.values()].every(t=>t.baseline*2<n||(at(E,t.tag)*n<=t.baseline*k&&at(V,t.tag)*n<=t.baseline*k))&&[...pairs.values()].every(t=>t.baseline*2<n||(at(P,t.key)*n<=t.baseline*k&&at(Q,t.key)*n<=t.baseline*k));
  // Transparent lexicographic objective shared by reference and greedy.
  const objective=()=>[...targets].reduce((a,t)=>[a[0]+Number(at(E,t)>0),a[1]+at(E,t),a[2],a[3]],[0,0,[...G.values()].filter(x=>x>0).length,chosen.length]);
  const better=(a,b)=>{for(let i=0;i<a.length;i++)if(a[i]!==b[i])return a[i]>b[i];return false};
  let visited=0,best=[0,0,0,0],bestIds=[];
  function dfs(start){
    if(++visited>2000000)throw Error("Exact audit exceeded enumeration budget; no optimum certified");
    if(safe(chosen.length)){const o=objective();if(better(o,best)){best=o;bestIds=[...chosen]}}
    if(chosen.length===budget)return;
    for(let i=start;i<candidates.length;i++){
      const c=candidates[i];if(!admissible(c))continue;
      account(c,1);chosen.push(i);dfs(i);chosen.pop();account(c,-1);
    }
  }
  dfs(0);
  // Recompute greedy objective under exactly the same model.
  for(const a of greedy){
    const i=candidates.findIndex(c=>c.source===a.source&&c.target===a.target&&JSON.stringify(c.tags)===JSON.stringify(a.tags));
    if(i<0||!admissible(candidates[i]))throw Error("Greedy not feasible in audit universe");
    account(candidates[i],1);chosen.push(i);
  }
  if(!safe(chosen.length)||chosen.length>budget)throw Error("Greedy violates final constraints");
  const greedyObjective=objective();
  if(better(greedyObjective,best))throw Error("Exact enumeration contradiction");
  return {exact:true,visited,objectiveNames:["covered targets","target occurrences","distinct groups","additions"],greedy:greedyObjective,optimum:best,optimalCandidates:bestIds,regret:best.map((x,i)=>x-greedyObjective[i])};
}
