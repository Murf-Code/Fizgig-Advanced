"use strict";
const assert=require("node:assert/strict");
const {chromium}=require("playwright");

(async()=>{
  const browser=await chromium.launch();
  try{
    const page=await browser.newPage();
    const errors=[], scans=[];
    page.on("pageerror",e=>errors.push(e.message));
    const start="/fixture/start", old="/fixture/older", live="/fixture/live";
    const names=["a.jpg","b.jpg","c.jpg","d.jpg"];
    const statuses=[
      {verdict:"easy",recent:-.3},{verdict:"stuck",recent:.2},
      {verdict:"suspect",recent:1},{verdict:"stuck",recent:.7}
    ];
    await page.route("**/api/captions/learning_status?*",r=>{
      const id=new URL(r.request().url()).searchParams.get("run");
      if(!id)return r.fulfill({json:{images:[],auto_enable:false}});
      const folder=id==="run-live"?live:old;
      return r.fulfill({json:{review:{id,folder,family:"anima",ext:".cap",name:"Fixture "+id},
        run:{id},auto_enable:false,images:names.map((name,i)=>({path:folder+"/"+name,...statuses[i]}))}});
    });
    await page.route("**/api/captions/scan?*",r=>{
      const q=new URL(r.request().url()).searchParams,folder=q.get("folder");
      scans.push({folder,ext:q.get("ext"),family:q.get("family")});
      const items=names.map(name=>({name,path:folder+"/"+name,caption:"fixture, tags",size:[128,128]}));
      return r.fulfill({contentType:"application/x-ndjson",body:[
        {type:"manifest",total:items.length},
        {type:"batch",items,scanned:items.length,total:items.length},
        {type:"done",total:items.length}
      ].map(x=>JSON.stringify(x)).join("\n")+"\n"});
    });
    await page.route("**/api/captions/reviews?*",r=>r.fulfill({json:{reviewed:[]}}));
    await page.goto("http://127.0.0.1:18947/");
    await page.waitForSelector("#bootCover.done",{state:"attached",timeout:20000});
    // Exercise the actual Training button with a tracked fixture run, no GPU.
    await page.evaluate(start=>{
      S.imageFolder=start;
      S.values.DATASET_CAPTION_EXT=".txt";
      S.run={...S.run,history_id:"run-live"};
      const button=document.getElementById("btnImageLoss");
      button.classList.remove("is-off");
      button.click();
    },start);
    const editor=page.locator("#tab-captions.active[data-caption-load=ready] .studio-editor");
    const loss=page.getByRole("checkbox",{name:"Loss Status"});
    const filter=page.getByRole("combobox",{name:"Filter images by loss status"});
    const order=page.getByRole("button",{name:"Worst first",exact:true});
    const thumbs=page.locator(".studio-thumb-rail [data-path]");
    const paths=()=>thumbs.evaluateAll(rows=>rows.map(r=>r.dataset.path.split("/").at(-1)));
    const expectOrder=async expected=>{
      // The virtual rail mounts on animation frames after sort or refilter.
      await page.waitForFunction(expected=>{
        const rows=[...document.querySelectorAll(".studio-thumb-rail [data-path]")];
        return JSON.stringify(rows.map(r=>r.dataset.path.split("/").at(-1)))===JSON.stringify(expected);
      },expected);
      assert.deepEqual(await paths(),expected);
    };
    await editor.waitFor();
    assert.equal(await loss.isChecked(),true);
    assert.equal(await filter.inputValue(),"all");
    await expectOrder(names);
    assert.equal(scans.at(-1).folder,live);

    // A chart tile uses the same navigation helper with its status and path.
    await page.evaluate(old=>openCaptionLossReview("run-old","stuck",old+"/b.jpg"),old);
    await editor.waitFor();
    assert.deepEqual(scans.at(-1),{folder:old,ext:".cap",family:"anima"});
    assert.equal(await filter.inputValue(),"stuck");
    await expectOrder(["b.jpg","d.jpg"]);
    assert.equal(await page.evaluate(()=>S.cap.studioPath),old+"/b.jpg");
    await order.click();
    assert.equal(await order.getAttribute("aria-pressed"),"true");
    await expectOrder(["d.jpg","b.jpg"]);
    assert.equal(await page.evaluate(()=>S.cap.studioPath),old+"/b.jpg","sorting retains the selected image");
    await filter.selectOption("all");
    await expectOrder(["d.jpg","b.jpg","c.jpg","a.jpg"]);
    await order.click();
    await expectOrder(names);
    assert.deepEqual(await page.evaluate(()=>[S.imageFolder,S.values.DATASET_CAPTION_EXT]),[start,".txt"]);
    await page.getByRole("button",{name:"Back to Start dataset"}).click();
    await editor.waitFor();
    assert.equal(scans.at(-1).folder,start);
    assert.equal(await page.locator("#captionLossReviewContext").isHidden(),true);
    assert.deepEqual(errors,[]);
    console.log("Caption loss route, scoped dataset, focus, filtering and reversible worst-first sort passed");
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
