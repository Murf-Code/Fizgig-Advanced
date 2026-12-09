import {planTCR} from "/tcr-planner.js";
import {unifiedSchedule} from "/tcr-unified.js";
import {captionSchedule} from "/tcr-schedule.js";
self.onmessage=({data})=>{
  try{
    const plan=planTCR(data.input,data.options.plan);
    const schedule=unifiedSchedule(data.input,plan,data.options.suppression);
    const legacy=captionSchedule(data.input,plan,{epochs:schedule.epochs,seed:schedule.seed});
    self.postMessage({plan,schedule,legacy});
  }catch(e){self.postMessage({error:e.message})}
};
