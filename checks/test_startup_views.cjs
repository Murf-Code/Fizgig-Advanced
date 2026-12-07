// Exercise a real Start page with idle work held until the user chooses a view.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
(async () => {
  const browser = await chromium.launch();
  try {
    for (const first of ["samples", "prefs", "training", "idle"]) {
      const page = await browser.newPage();
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      await page.addInitScript(() => {
        window.idleTasks = [];
        window.requestIdleCallback = fn => window.idleTasks.push(fn);
      });
      await page.goto("http://127.0.0.1:18947/");
      await page.waitForSelector("#bootCover.done", {state:"attached",timeout:15000});
      await page.waitForFunction(() => window.idleTasks.length > 0);
      await page.evaluate(first => {
        if (samplesForm.childElementCount || trainingForm.childElementCount) throw Error("eager form");
        if (first !== "idle") showTab(first);
        if (first === "prefs" && !document.getElementById("prefsModelOutput")) throw Error("output missing");
        if (first === "samples" && !samplesForm.childElementCount) throw Error("samples missing");
        if (first === "training" && !trainingForm.childElementCount) throw Error("training missing");
        for (let n=0; n<20 && window.idleTasks.length; n++) window.idleTasks.shift()();
      }, first);
      await page.waitForFunction(() => samplesForm.childElementCount && trainingForm.childElementCount && !S.state.preview_deferred);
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
