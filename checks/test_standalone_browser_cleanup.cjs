"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {once}=require("node:events");
const {setTimeout:delay}=require("node:timers/promises");
const {launchBrowserGroup,removeBrowserProfile}=require("./standalone_browser_cleanup.cjs");

test("profile cleanup waits for a writer after the browser group leader exits", {timeout:7000}, async()=>{
  const scratch=fs.mkdtempSync(path.join(os.tmpdir(),"fizgig-profile-cleanup-test-"));
  const profile=path.join(scratch,"profile");
  fs.mkdirSync(profile);
  const ready=path.join(scratch,"ready"),flushed=path.join(scratch,"flushed");
  const writer=`
    const fs=require("node:fs");
    const [profile,ready,flushed]=process.argv.slice(1);
    process.on("SIGTERM",()=>setTimeout(()=>{
      fs.writeFileSync(profile+"/late-chromium-write","done");
      fs.writeFileSync(flushed,"done");
      process.exit(0);
    },120));
    fs.writeFileSync(ready,"ready");
    setInterval(()=>{},1000);
  `;
  const launcher=`
    const {spawn}=require("node:child_process");
    spawn(process.execPath,["-e",process.argv[1],...process.argv.slice(2)],{stdio:"ignore"}).unref();
  `;
  const browser=launchBrowserGroup(process.execPath,["-e",launcher,writer,profile,ready,flushed]);
  try {
    const [exitCode]=await once(browser.child,"exit");
    assert.equal(exitCode,0);
    for(let i=0;i<50&&!fs.existsSync(ready);i++)await delay(20);
    assert.ok(fs.existsSync(ready),"owned profile writer started");
    await removeBrowserProfile(browser,profile);
    assert.equal(fs.readFileSync(flushed,"utf8"),"done","writer flushed before profile removal");
    assert.equal(fs.existsSync(profile),false);
    await browser.close(); // idempotent, even when the leader has already exited
  } finally {
    await browser.close();
    fs.rmSync(scratch,{recursive:true,force:true});
  }
});
