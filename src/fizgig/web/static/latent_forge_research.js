/* Local report viewer only. No GPU launch, trainer settings or server mutation. */
(function () {
  "use strict";
  function describe(report) {
    if (!report || report.version !== 1 ||
        report.scope !== "full-size synthetic execution only" ||
        report.status !== "completed" || !Array.isArray(report.cycles) ||
        !report.cycles.length || report.cycles.length > 8) {
      throw new Error("Not a completed Latent Forge full-size qualification report.");
    }
    const number = (v) => {
      if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new Error("Invalid numeric evidence");
      return v;
    };
    const gib = (v) => (number(v) / 1073741824).toFixed(2) + " GiB";
    const lines = [
      "GPU: " + String(report.device),
      "Precision: " + String(report.precision),
      "Resolution: " + number(report.pixels) + " × " + number(report.pixels),
      "Rank: " + number(report.rank),
      "Edited block: " + number(report.block),
      "Streamed blocks / ring slots: " + number(report.streamed_blocks) + " / " + number(report.ring_slots),
      "Load peak allocated / reserved: " + gib(report.load_peak_allocated) + " / " + gib(report.load_peak_reserved),
      ""
    ];
    for (const c of report.cycles) {
      if (!c || typeof c.accepted !== "boolean" || !c.transfers) throw new Error("Invalid cycle evidence");
      lines.push("Cycle " + number(c.cycle) + " — " + (c.accepted ? "correction accepted" : "correction rejected"),
        "Time: " + number(c.seconds).toFixed(2) + " s",
        "Peak allocated / reserved: " + gib(c.peak_allocated) + " / " + gib(c.peak_reserved),
        "Base weight H2D / D2H: " + gib(c.transfers.h2d_bytes) + " / " + gib(c.transfers.d2h_bytes), "");
    }
    return lines.join("\n");
  }
  if (typeof module !== "undefined" && module.exports) module.exports = {describe};
  if (typeof document === "undefined") return;
  let generation=0;
  document.addEventListener("change", async (event) => {
    const input=event.target;
    if (!input || input.id!=="latentForgeReport") return;
    const status=document.getElementById("latentForgeReportStatus");
    const body=document.getElementById("latentForgeReportBody");
    if (!status || !body) return;
    const current=++generation;
    body.hidden=true;
    body.textContent="";
    status.textContent="No hardware report imported.";
    const file=input.files && input.files[0];
    if (!file) return;
    try {
      if (file.size > 1048576) throw new Error("Report exceeds 1 MiB.");
      const report=JSON.parse(await file.text());
      if (current!==generation || !body.isConnected) return;
      body.textContent=describe(report);
      body.hidden=false;
      status.textContent="Imported hardware evidence (synthetic execution only; not independently verified).";
    } catch (e) {
      if (current===generation && status.isConnected) status.textContent=String(e.message || e);
    }
  });
})();
