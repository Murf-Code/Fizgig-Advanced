import {planTCR} from "/tcr-planner.js";
import {unifiedSchedule} from "/tcr-unified.js";
self.onmessage=({data})=>{try{const plan=planTCR(data.input,data.options.plan),schedule=unifiedSchedule(data.input,plan,data.options.suppression);self.postMessage({plan,schedule})}catch(e){self.postMessage({error:e.message})}};
