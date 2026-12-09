import { readFile, writeFile } from "node:fs/promises";
import { planTCR } from "./planner.mjs";
const [source,output,strength="30"] = process.argv.slice(2);
if (!source || !output) { console.error("Usage: node cli.mjs reviewed-input.json new-plan.json [strength 0-100]"); process.exit(2); }
const input = JSON.parse(await readFile(source,"utf8"));
const plan = planTCR(input,{strength:Number(strength)});
await writeFile(output,JSON.stringify(plan,null,2)+"\n",{flag:"wx"});
console.log("Planned "+plan.allocated+" / "+plan.requested+" extra entries; no images or captions changed.");
