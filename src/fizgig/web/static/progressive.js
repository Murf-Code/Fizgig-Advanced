// Krea 2 research queue. Preserve the main training form while editing a separate schedule.
(() => {
  const el = id => document.getElementById(id);
  const dialog = el("progressiveDialog"), list = el("prStages");
  const key = "fizgig.progressive.v1";
  const defaults = {
    stages:[{mp:1,epochs:10,rate:0},{mp:.25,epochs:6,rate:0}],
    crops:50, adaptive:true
  };
  let generation = 0, timer, pending = false;
  const rows = () => Array.from(list.children);
  const number = (field, fallback) => {
    if (field.validity.badInput || field.value !== "" && !field.validity.valid)
      throw Error("Use 0.10–4 MP, positive whole epochs and percentages from 0 to 100.");
    if (field.value === "" && fallback === undefined) throw Error("Fill in the MP and epochs for each stage.");
    return field.value === "" ? fallback : field.valueAsNumber;
  };
  function add(stage) {
    const row = document.createElement("div");
    row.className = "pr-grid";
    row.innerHTML = '<span></span><input type="number" min="0.1" max="4" step="0.01"><input type="number" min="1" max="10000" step="1"><input type="number" min="0" max="100" step="0.01" placeholder="Auto"><button class="btn btn-sm" type="button">×</button>';
    ["mp","epochs","rate"].forEach((k,i) => row.children[i+1].value = stage[k] ?? "");
    row.lastChild.onclick = () => { row.remove(); refresh(); };
    list.append(row);
  }
  function load(data) {
    el("prFirst").checked = false;
    el("prPolaris").checked = data.polaris_first === true;
    updateStart();
    list.replaceChildren();
    data.stages.forEach(add);
    el("prMP").value = data.reinforce ?? "";
    el("prCrop").value = data.crops ?? "";
    el("prSwap").value = data.adaptive ? "auto" : "fixed";
    refresh();
  }
  function read() {
    const stages = rows().map(row => ({
      mp:number(row.children[1]), epochs:number(row.children[2]), rate:number(row.children[3],null)
    }));
    const draft = {stages, polaris_first:el("prPolaris").checked, reinforce:number(el("prMP"),null), crops:number(el("prCrop"),null), adaptive:el("prSwap").value==="auto"};
    const reinforce = draft.reinforce ?? Math.max(...stages.map(s=>s.mp));
    const resolved = stages.map(s=>({...s,rate:s.rate ?? 0}));
    if (resolved.some(s=>s.rate && s.mp >= reinforce))
      throw Error("Set reinforcement to 0% for stages at or above the reinforcement MP.");
    if (stages.reduce((n,s)=>n+s.epochs,0)>10000) throw Error("Choose at most 10000 total epochs.");
    return {draft, plan:{...draft, stages:resolved, reinforce, crops:draft.crops ?? 50}};
  }
  async function estimate(grids, id, polarisMP) {
    const notes = [], peak = Math.max(...grids);
    for (const mp of grids) {
      if (generation !== id || !dialog.open) return;
      try {
        // The trainer uses 1024² as its reference MP. The form planner takes decimal MP.
        const side = Math.ceil(Math.round(32*Math.sqrt(peak))*32*Math.sqrt(mp/peak)/16)*16;
        const values = {DATASET_MEGAPIXELS:String(side*side/1e6), BLOCKS_SWAP:26, FAMILY_PRECISION:"INT8 (8-bit, fastest)",
          KREA2_TRAINING_METHOD:"Global replay", NETWORK_DIM:32, NETWORK_ALPHA:32, BATCH_SIZE:1,
          OPTIMIZER_TYPE:mp===polarisMP ? "polaris_me" : "muon_me", FAMILY_EMA:"Off", MASKED_TRAINING:S.values.MASKED_TRAINING};
        const state = await api("/api/form/state",{family:"krea2",values,image_folder:S.imageFolder});
        let plan = state.vram_plan;
        const token = plan?.preview_token;
        while (token && plan?.pending && generation===id) {
          plan = await api("/api/form/vram",{token});
          if (plan?.pending) await new Promise(resolve=>setTimeout(resolve,300));
        }
        if (!Number.isFinite(plan?.total_gb)) throw Error();
        notes.push(mp+" MP ≈ "+plan.total_gb.toFixed(1)+" GB"+(plan.fits===false?" (over budget)":""));
      } catch { notes.push(mp+" MP unavailable"); }
      if (generation===id) el("prVram").textContent = "VRAM · "+notes.join("  /  ");
    }
  }
  function refresh() {
    clearTimeout(timer);
    const id = ++generation;
    el("prOptimizer").textContent = el("prPolaris").checked ? "Polaris-ME → Muon-ME" : "Muon-ME · LR 0.00045";
    el("prError").textContent = "";
    el("prTimeline").replaceChildren();
    rows().forEach((row,i)=>{
      row.firstChild.textContent = "—";
      ["MP","epochs","reinforcement percent","remove"].forEach((label,k)=>
        row.children[k+1].setAttribute("aria-label","Stage "+(i+1)+" "+label));
      row.lastChild.disabled = list.childElementCount<=2;
    });
    try {
      const {plan} = read();
      const grids = new Set(plan.stages.filter(s=>s.rate<100).map(s=>s.mp));
      if (plan.stages.some(s=>s.rate)) grids.add(plan.reinforce);
      const peak = Math.max(...grids);
      const seconds = mp => mp<=.5 ? 1.5+5.5*mp : .7+7.1*mp;
      let total = 0, cost = 0;
      const elements = rows();
      for (const [i,s] of plan.stages.entries()) {
        const start = total+1;
        total += s.epochs;
        elements[i].firstChild.textContent = start===total ? start : start+"–"+total;
        elements[i].children[3].placeholder = "Auto · "+s.rate;
        const bar = document.createElement("span");
        bar.style.flex = String(s.epochs);
        bar.style.setProperty("--level",Math.round(15+35*s.mp/peak)+"%");
        bar.title = "Epochs "+start+"–"+total+" · "+s.mp+" MP · "+s.rate+"% at "+plan.reinforce+" MP";
        const label = document.createElement("b");
        label.textContent = s.mp+" MP";
        if (s.rate) {
          const ticks = document.createElement("i");
          ticks.style.setProperty("--period", 200/s.epochs+"%");
          if (s.epochs%2) {
            const last = document.createElement("i");
            last.style.setProperty("--period", 100/s.epochs+"%");
            last.style.setProperty("--share", s.rate+"%");
            last.style.backgroundRepeat = "no-repeat";
            last.style.backgroundPosition = "right bottom";
            bar.append(last);
          }
          ticks.style.setProperty("--share", s.rate+"%");
          bar.append(ticks);
        }
        bar.append(label);
        el("prTimeline").append(bar);
        cost += s.epochs*(seconds(s.mp)*(1-s.rate/100)+seconds(plan.reinforce)*s.rate/100);
      }
      const saved = Math.round(100*(1-cost/(total*seconds(peak))));
      for (const label of el("prTimeline").querySelectorAll("b")) {
        if (label.scrollWidth > label.clientWidth) label.hidden = true;
      }
      el("prTotal").textContent = total+" epochs · "+plan.stages.length+" stages";
      el("prSavings").textContent = plan.polaris_first
        ? "Polaris-ME timing unmeasured"
        : "≈ "+saved+"% less time vs "+peak+" MP";
      el("prCache").textContent = "Cache targets · "+Array.from(grids).join(" / ")+" MP · "+plan.crops+"% crops below "+peak+" MP";
      el("prVram").textContent = "Estimating VRAM…";
      timer = setTimeout(()=>estimate(grids,id,plan.polaris_first ? plan.stages[0].mp : null),450);
    } catch (e) {
      for (const name of ["prTotal","prSavings","prVram","prCache"]) el(name).textContent = "";
      el("prError").textContent = e.message;
    }
  }
  el("btnProgressive").onclick = () => {
    if (S.starting || dialog.open) return;
    el("prExperiments").open = false;
    dialog.showModal();
    dialog.querySelector(".modal-body").scrollTop=0;
    try {
      const saved = JSON.parse(localStorage.getItem(key));
      load(saved?.stages?.length>=2 ? saved : defaults);
    } catch { load(defaults); }
    list.firstChild.children[1].focus();
  };
  el("prExperiments").addEventListener("click", event => {
    if (event.target.closest("button") && !pending) dialog.close();
  });
  el("prAdd").onclick = () => { add({mp:.25,epochs:1}); refresh(); list.lastChild.children[1].focus(); };
  el("prReset").onclick = () => load(defaults);
  el("prSwitch").onclick = () => load({
    ...defaults, polaris_first:true,
    stages:[defaults.stages[0], {mp:.5,epochs:3,rate:0}, {mp:.25,epochs:3,rate:0}]
  });
  el("prClose").onclick = () => dialog.close();
  dialog.oncancel = e => { if (pending) e.preventDefault(); };
  dialog.onclose = () => { ++generation; clearTimeout(timer); };
  function updateStart() {
    el("prStart").textContent = el("prFirst").checked ? "Start all 6 runs" : "Start progressive run";
  }
  dialog.oninput = e => e.target === el("prFirst") ? updateStart() : refresh();
  dialog.querySelector("form").onsubmit = async e => {
    e.preventDefault();
    if (S.starting || pending) return;
    let data;
    try { data = read(); } catch (err) { el("prError").textContent = err.message; return; }
    pending = S.starting = true;
    ++generation;
    const active = Array.from(dialog.querySelectorAll("button:enabled,input:enabled,select:enabled"));
    active.forEach(node=>node.disabled=true);
    try {
      const r = await api("/api/queue/faps",{...runBody(), reinforcement:el("prFirst").checked, progressive:data.plan});
      if (!r.ok) throw Error(r.problems?.join(" ") || r.error || "Could not start progressive training.");
      try { localStorage.setItem(key,JSON.stringify(data.draft)); } catch {}
      dialog.close();
      if (S.viewJob) viewJob(null);
      trainingLeaf("training",{restore:false});
      S.logFollowing=true;
      trainingOpenLog(true);
    } catch (err) { refresh(); el("prError").textContent = err.message; }
    finally {
      pending = S.starting = false;
      active.forEach(node=>node.disabled=false);
      await pollRun();
    }
  };
})();
