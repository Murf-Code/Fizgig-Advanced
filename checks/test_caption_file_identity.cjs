"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const start=app.indexOf("const capItemName ="),end=app.indexOf("function capSettings()",start);
assert(start>=0&&end>start);
const {capItemName,capItemFolder}=new Function(app.slice(start,end)+"\nreturn {capItemName,capItemFolder};")();
for(const [it,folder,name] of [
  [{path:"/data/img.png",name:"img.png"},"/data","img.png"],
  [{path:"/data/resized/img.png",name:"resized/img.png",sub:"resized"},"/data/resized","img.png"],
  [{path:"C:\\data\\resized\\img.png",name:"resized/img.png",sub:"resized"},"C:\\data\\resized","img.png"],
  [{path:"C:\\img.png",name:"img.png"},"C:\\","img.png"],
  [{path:"/img.png",name:"img.png"},"/","img.png"],
]){
  assert.equal(capItemFolder(it),folder);
  assert.equal(capItemName(it),name);
}
assert.match(app,/reviewLookup\.get\(capItemFolder\(it\)\)\?\.has\(capItemName\(it\)\)/);
assert.match(app,/folder:capItemFolder\(current\),name:capItemName\(current\)/);
assert.doesNotMatch(app,/folder:\s*capItemFolder\(it\),\s*name:\s*it\.name/);
console.log("Caption filesystem identities retain nested paths and root directories");
