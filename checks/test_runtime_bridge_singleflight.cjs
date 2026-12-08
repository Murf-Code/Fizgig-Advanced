const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const src = fs.readFileSync(path.join(__dirname, '../src/fizgig/web/static/app.js'), 'utf8');
const start = src.indexOf('function startRuntimeWatch() {');
const end = src.indexOf('\nfunction notifyStartupVisible()', start);
assert.ok(start >= 0 && end > start, 'runtime watch source exists');
const watch = src.slice(start, end);
const flush = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  const events = {}, ticks = [], calls = [], errors = [];
  let ready = 0, now = 0, failure = false, tab = 'training';
  const api = {
    runtime_ready: () => { ready++; },
    runtime_heartbeat: (...args) => {
      if (failure) throw new Error('synchronous bridge failure');
      return new Promise((resolve, reject) => calls.push({args, resolve, reject}));
    },
    runtime_error: (...args) => new Promise((resolve, reject) => errors.push({args, resolve, reject}))
  };
  const document = {hidden: false, addEventListener: (name, fn) => { events[name] = fn; }};
  const context = vm.createContext({window:{pywebview:{api},addEventListener:(name, fn)=>{events[name]=fn;}},
    document, S:{runtimeGraphPerf:{count:2,total:8,max:5},stats:{vram:[2**20,2**21]},run:{stage:'Training'}},
    runtimeWatchStarted:false, activeTab:()=>tab, setInterval:(fn, ms)=>{assert.equal(ms,15000);ticks.push(fn);},
    Date:{now:()=>now}});
  vm.runInContext(watch+'\nstartRuntimeWatch(); startRuntimeWatch();', context);
  assert.equal(ready, 1);
  assert.equal(ticks.length, 1);
  assert.equal(calls.length, 1);
  for(let i=0;i<480;i++){now+=15000;ticks[0]();events.visibilitychange();}
  assert.equal(calls.length, 1, 'no outstanding bridge calls accumulate');
  calls[0].resolve();await flush();
  document.hidden=true;tab='samples';events.visibilitychange();
  assert.equal(calls.length,2);assert.equal(calls[1].args[0],false);assert.equal(calls[1].args[1],'samples');
  assert.equal(calls[1].args[2].graph_mean_ms,4);
  calls[1].reject(new Error('bridge rejection'));await flush();
  failure=true;ticks[0]();failure=false;ticks[0]();assert.equal(calls.length,3);
  events.error({lineno:42});for(let i=0;i<480;i++){now+=15000;events.unhandledrejection();}
  assert.equal(errors.length,1);errors[0].resolve();await flush();
  events.error({lineno:43});assert.equal(errors.length,2);errors[1].reject(new Error('failure'));await flush();
  events.error({lineno:44});assert.equal(errors.length,2);now+=5000;events.error({lineno:45});assert.equal(errors.length,3);
  console.log('PASS: healthy/resumed heartbeat, stalled heartbeat, rejection, synchronous error, one watch, bounded error reporting');
})().catch(e=>{console.error(e);process.exitCode=1});
