import { readFile } from "node:fs/promises";
import { prepareDataset, previewRefresh } from "./prepare.mjs";
const [command,...args]=process.argv.slice(2);
if(command==="prepare"){
  const [source,manifest,output,strength="30",epochs="8",mode="photometric",suppressionFile]=args;
  if(!source||!manifest||!output)throw Error("prepare SOURCE REVIEWED_JSON NEW_OUTPUT [strength] [epochs] [photometric|geometric|flip|control] [suppression-options.json]");
  const m=await prepareDataset(source,JSON.parse(await readFile(manifest,"utf8")) ,output,{plan:{strength:Number(strength)},epochs:Number(epochs),mode,textModel:process.env.TCR_TEXT_MODEL,autoProtect:process.env.TCR_AUTO_PROTECT==="1",samModel:process.env.TCR_SAM_MODEL,...(suppressionFile?{suppression:JSON.parse(await readFile(suppressionFile,"utf8"))}:{}),python:process.env.TCR_PYTHON||"python"});
  console.log("Prepared "+m.baseline+" originals + "+m.added+" derivatives; training folder: "+output+"/train");
}else if(command==="prepare-recipe"){
  const [recipeFile,output]=args;
  if(!recipeFile||!output)throw Error("prepare-recipe RECIPE_JSON NEW_OUTPUT");
  const recipe=JSON.parse(await readFile(recipeFile,"utf8"));
  if(recipe.schema!=="tcr-workbench-recipe-v1"||typeof recipe.sourceFolder!=="string"||!recipe.input||!recipe.options||!["photometric","control"].includes(recipe.options.mode))throw Error("Invalid Workbench recipe");
  const options=recipe.options;
  const m=await prepareDataset(recipe.sourceFolder,recipe.input,output,{
    plan:options.plan,epochs:options.epochs,mode:options.mode,suppression:options.suppression,photometric:options.photometric,
    python:process.env.TCR_PYTHON||"python"});
  console.log("Prepared "+m.baseline+" originals + "+m.added+" derivatives; training folder: "+output+"/train");
}else if(command==="preview-refresh"){
  const [prepared,epoch,output]=args;
  if(!prepared||!epoch||!output)throw Error("preview-refresh PREPARED FROM_EPOCH NEW_PATCH_JSON");
  const p=await previewRefresh(prepared,Number(epoch),output);
  console.log("Review-only patch: "+p.changes.length+" captions; no dataset files changed.");
}else throw Error("Use prepare, prepare-recipe or preview-refresh");
