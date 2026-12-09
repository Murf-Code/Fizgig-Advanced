import { readFile,writeFile } from "node:fs/promises";
import { planTCR } from "./planner.mjs";
import { suppressionSchedule } from "./suppression.mjs";
const [inputFile,optionsFile,output]=process.argv.slice(2);
if(!inputFile||!optionsFile||!output)throw Error("Usage: node suppression_cli.mjs reviewed-input.json options.json new-preview.json");
const input=JSON.parse(await readFile(inputFile,"utf8")),options=JSON.parse(await readFile(optionsFile,"utf8"));
const plan=planTCR(input,options.plan??{}),suppression=suppressionSchedule(input,plan,options.suppression??{});
await writeFile(output,JSON.stringify({plan,suppression},null,2)+"\n",{flag:"wx"});
