"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");

// Playwright's own inspected target keeps response bodies in the renderer,
// independently of any extra CDP session opened by the profiler. Cap the
// command on the session that actually issues it. Scope this private API
// hook to standalone profiling processes; no on-disk dependency changes.
function boundPlaywrightCapture() {
  const pkg = require.resolve("playwright-core/package.json");
  const version = require(pkg).version;
  assert.equal(version, "1.51.1", "Reverify the profiler's CDP hook before changing Playwright versions");
  const {CRSession} = require(path.join(path.dirname(pkg), "lib/server/chromium/crConnection.js"));
  const originalSend = CRSession.prototype.send;
  assert.equal(typeof originalSend, "function", "Playwright CDP send hook is unavailable");

  const limits = Object.freeze({maxTotalBufferSize: 64 * 1024, maxResourceBufferSize: 4 * 1024});
  const evidence = {playwright: version, limits, commands: 0, acknowledged: 0};
  CRSession.prototype.send = async function (method, params) {
    if (method !== "Network.enable") return originalSend.call(this, method, params);
    evidence.commands++;
    const response = await originalSend.call(this, method, {...params, ...limits});
    evidence.acknowledged++;
    return response;
  };
  return {
    evidence,
    verify() {
      assert.ok(evidence.commands > 0, "Playwright did not issue Network.enable through the cap hook");
      assert.equal(evidence.acknowledged, evidence.commands, "Chromium did not acknowledge all capped Network.enable commands");
    },
  };
}

module.exports = {boundPlaywrightCapture};
