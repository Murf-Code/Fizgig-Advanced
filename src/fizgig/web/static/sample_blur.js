/* Generated samples only: explicit callers in app.js; no dataset DOM scans. */
const SampleBlur = (() => {
  let enabled = false, wired = false, save = null, serial = Promise.resolve();
  const idleText = "Local image detection · click a blurred sample to reveal it.";
  let lastError = "";
  function statusText(text) {
    const node = document.getElementById("blurNsfwStatus");
    if (node) node.textContent = text;
  }
  const revisions = new WeakMap(), bound = new WeakSet(), results = new Map(), revealed = new Set();
  const token = () => document.querySelector('meta[name="fizgig-token"]').content;
  const key = img => JSON.stringify([img.dataset.sampleBlurPath, img.dataset.sampleBlurTime]);
  const live = (img, rev) => enabled && revisions.get(img) === rev && !!img.dataset.sampleBlurPath;
  function label(img, text) {
    let node = img._sampleBlurLabel;
    if (!text) { if (node) node.hidden = true; return; }
    if (!node) {
      node = document.createElement("span");
      node.className = "sample-blur-label";
      node.setAttribute("role", "status");
      img._sampleBlurLabel = node;
    }
    if (img.parentNode && node.parentNode !== img.parentNode) img.after(node);
    node.textContent = text; node.hidden = false;
  }
  function display(img, state, reason) {
    img.classList.toggle("sample-blur-pending", state === "pending");
    img.classList.toggle("sample-blur-obscured", state === "flagged" || state === "unknown");
    const blocked = ["pending","flagged","unknown"].includes(state);
    img.dataset.sampleBlurState = state;
    if (blocked) {
      if (!img.hasAttribute("data-sample-blur-tab")) {
        img.dataset.sampleBlurTab = img.getAttribute("tabindex") ?? "";
        img.dataset.sampleBlurTitle = img.getAttribute("title") ?? "";
        img.dataset.sampleBlurRole = img.getAttribute("role") ?? "";
      }
      img.tabIndex = 0; img.setAttribute("role","button");
      img.title = (reason || "Checking sample…") + " Click to reveal.";
    } else if (img.hasAttribute("data-sample-blur-tab")) {
      for (const [attr, prop] of [["tabindex","sampleBlurTab"],["title","sampleBlurTitle"],["role","sampleBlurRole"]]) {
        if (img.dataset[prop]) img.setAttribute(attr,img.dataset[prop]); else img.removeAttribute(attr);
        delete img.dataset[prop];
      }
    }
    label(img, state === "pending" ? "Checking sample…" : state === "flagged" ? "NSFW · click to reveal" :
      state === "unknown" ? "Not scanned · click to reveal" : "");
  }
  function reveal(img, event) {
    if (!["pending","flagged","unknown"].includes(img.dataset.sampleBlurState)) return;
    event.preventDefault(); event.stopImmediatePropagation();
    revealed.add(key(img));
    for (const other of document.querySelectorAll("img[data-sample-blur-path]")) {
      if (key(other) === key(img)) { revisions.set(other, (revisions.get(other)||0)+1); display(other,"clear"); }
    }
    display(img,"clear");
  }
  async function scan(img, rev) {
    if (!live(img,rev) || !img.isConnected || revealed.has(key(img))) return;
    const k = key(img);
    let result = results.get(k);
    if (!result) {
      try {
        statusText("Classifying samples locally · first use may download a 17 MB model…");
        const q = new URLSearchParams({path:img.dataset.sampleBlurPath,t:token()});
        const r = await fetch("/api/sample_safety?" + q, {cache:"no-store"});
        if (!r.ok) throw Error("Scan unavailable");
        result = await r.json();
        if (["clear","flagged"].includes(result.state)) {
          results.set(k,result);
          if (results.size > 2048) results.delete(results.keys().next().value);
        }
      } catch (_) { result = {state:"unknown",reason:"Sample scan unavailable"}; }
    }
    if (live(img,rev) && !revealed.has(k)) {
      const classified = ["clear","flagged"].includes(result.state);
      if (!classified) lastError = result.reason || "Sample scan unavailable";
      display(img, classified ? result.state : "unknown",result.reason);
      statusText(lastError || idleText);
    }
  }
  const queue = img => {
    const rev = revisions.get(img);
    serial = serial.then(() => scan(img,rev)).catch(() => {});
  };
  function refresh(img) {
    revisions.set(img,(revisions.get(img)||0)+1);
    if (!enabled || !img.dataset.sampleBlurPath || revealed.has(key(img))) { display(img,"clear"); return; }
    const cached = results.get(key(img));
    if (cached) { display(img,cached.state,cached.reason); return; }
    display(img,"pending");
    // Wait for newly rendered tiles to be attached, then scan all mounted samples.
    queueMicrotask(() => queue(img));
  }
  function mark(img,path,time) {
    if (!img) return;
    if (!bound.has(img)) {
      bound.add(img);
      img.addEventListener("click", e => reveal(img,e),true);
      img.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") reveal(img,e); },true);
    }
    if (path) { img.dataset.sampleBlurPath = path; img.dataset.sampleBlurTime = String(time ?? ""); }
    else { delete img.dataset.sampleBlurPath; delete img.dataset.sampleBlurTime; }
    refresh(img);
  }
  function setEnabled(value) {
    const changed = enabled !== Boolean(value); enabled = Boolean(value);
    const box = document.getElementById("blurNsfwSamples");
    if (box) box.checked = enabled;
    if (!changed) return;
    revealed.clear(); results.clear(); lastError = "";
    statusText(idleText);
    for (const img of document.querySelectorAll("img[data-sample-blur-path]")) refresh(img);
  }
  function wire(onSave) {
    if (wired) return;
    wired = true; save = onSave;
    const box = document.getElementById("blurNsfwSamples"), status = document.getElementById("blurNsfwStatus");
    box.disabled = false; box.checked = enabled;
    box.addEventListener("change", async () => {
      const value = box.checked, previous = enabled;
      box.disabled = true;
      // Persist the opt-in before launching requests; the server refuses scans while off.
      try { await save(value); setEnabled(value); }
      catch(e) { setEnabled(previous); status.textContent = e.message || "Could not save preference."; }
      finally { box.disabled = false; }
    });
  }
  return {mark,setEnabled,wire};
})();
