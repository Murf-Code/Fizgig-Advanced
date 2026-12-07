// Exercise a real Start page with idle work held until the user chooses a view.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
(async () => {
  const browser = await chromium.launch();
  try {
    for (const first of ["samples", "prefs", "training", "idle", "hidden", "rapid", "active"]) {
      const page = await browser.newPage();
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      await page.addInitScript(() => {
        window.idleTasks = [];
        window.requestIdleCallback = fn => window.idleTasks.push(fn);
      });
      // The active case simulates reconnecting to an existing run without
      // starting a trainer or altering the real server's training state.
      if (first === "active") {
        await page.route("**/api/run", async route => {
          const response = await route.fetch();
          const run = await response.json();
          await route.fulfill({response, json: {...run, state:"running", running:true,
            lora:"startup-active-fixture", family:"klein", values:{}, history_id:null}});
        });
      }
      await page.goto("http://127.0.0.1:18947/");
      await page.waitForSelector("#bootCover.done", {state:"attached",timeout:15000});
      await page.waitForFunction(() => window.idleTasks.length > 0);
      await page.evaluate(first => {
        if (samplesForm.childElementCount || trainingForm.childElementCount) throw Error("eager form");
        if (["samples","prefs","training"].includes(first)) showTab(first);
        if (first === "hidden") {
          // Emulate native minimization while an already queued callback runs.
          // Real window minimization remains a native/manual test.
          Object.defineProperty(document,"hidden",{configurable:true,get:()=>window.startupHidden});
          window.startupHidden = true;
          window.idleTasks.shift()();
          if (samplesForm.childElementCount || trainingForm.childElementCount) throw Error("hidden eager form");
          window.startupHidden = false;
          document.dispatchEvent(new Event("visibilitychange"));
          delete document.hidden;
          if (!window.idleTasks.length) throw Error("lost deferred work on visibility restore");
        }
        if (first === "rapid") {
          for (const tab of ["prefs","samples","prep","studio","training","start","training","samples"])
            showTab(tab);
          if (!S.prepWired || !S.studioWired) throw Error("missing first-use wiring");
        }
        if (first === "prefs" && !document.getElementById("prefsModelOutput")) throw Error("output missing");
        if (first === "samples" && !samplesForm.childElementCount) throw Error("samples missing");
        if (first === "training" && !trainingForm.childElementCount) throw Error("training missing");
        for (let n=0; n<20 && window.idleTasks.length; n++) window.idleTasks.shift()();
      }, first);
      await page.waitForFunction(() => samplesForm.childElementCount && trainingForm.childElementCount && !S.state.preview_deferred);
      if (first === "active") {
        await page.waitForFunction(() => S.run?.lora === "startup-active-fixture" && S.run.running);
        await page.evaluate(() => showTab("training"));
        await page.waitForFunction(() => document.getElementById("btnStart").disabled);
      }
      await page.evaluate(() => {
        const sample = samplesForm.firstElementChild, training = trainingForm.firstElementChild;
        for (const tab of ["samples","training","prefs","start"]) showTab(tab);
        if (sample !== samplesForm.firstElementChild || training !== trainingForm.firstElementChild)
          throw Error("duplicate form construction");
      });
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally { await browser.close(); }
})().catch(e => {console.error(e); process.exitCode=1;});
