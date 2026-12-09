"use strict";
const {spawn,execFileSync}=require("node:child_process");
const {rm}=require("node:fs/promises");
const {setTimeout:delay}=require("node:timers/promises");
const {performance}=require("node:perf_hooks");

// On Linux a detached child is its own process group leader. Chromium can
// exit before its renderer or utility processes stop writing the profile.
function launchBrowserGroup(executable,args) {
  const child=spawn(executable,args,{stdio:"ignore",detached:true});
  const group=child.pid;
  let closing;
  const alive=()=>execFileSync("ps",["-eo","pgid=,stat="],{encoding:"utf8",timeout:1500})
    .split("\n").some(line=>{
      const [pgid,stat]=line.trim().split(/\s+/);
      return Number(pgid)===group && stat && !/^[ZX]/.test(stat);
    });
  const signal=name=>{
    try {process.kill(-group,name);} catch(e) {if(e.code!=="ESRCH")throw e;}
  };
  async function waitForExit(ms) {
    const deadline=performance.now()+ms;
    while(alive()){
      if(performance.now()>=deadline)return false;
      await delay(50);
    }
    return true;
  }
  return {child,close(){
    return closing ??= (async()=>{
      if(!Number.isSafeInteger(group)||group<=1||!alive())return;
      signal("SIGTERM");
      if(await waitForExit(2000))return;
      signal("SIGKILL");
      if(!(await waitForExit(2000)))throw Error("standalone browser process group did not exit");
    })();
  }};
}
async function removeBrowserProfile(browser,dir) {
  await browser?.close();
  // Also tolerate brief filesystem contention from subprocess teardown.
  await rm(dir,{recursive:true,force:true,maxRetries:8,retryDelay:100});
}
module.exports={launchBrowserGroup,removeBrowserProfile};
