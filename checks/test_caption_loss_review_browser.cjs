"use strict";
const assert=require("node:assert/strict");
const {chromium}=require("playwright");

(async()=>{
  const browser=await chromium.launch();
  try{
    const page=await browser.newPage();
    const errors=[], scans=[], saves=[];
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
      const items=names.map(name=>({name,path:folder+"/"+name,
        caption:"fixture, tags"+({"a.jpg":", easy-only","c.jpg":", suspect-only","d.jpg":", stuck-only"}[name]||""),
        size:[128,128]}));
      return r.fulfill({contentType:"application/x-ndjson",body:[
        {type:"manifest",total:items.length},
        {type:"batch",items,scanned:items.length,total:items.length},
        {type:"done",total:items.length}
      ].map(x=>JSON.stringify(x)).join("\n")+"\n"});
    });
    await page.route("**/api/captions/reviews?*",r=>r.fulfill({json:{reviewed:[]}}));
    await page.route("**/api/captions/save",r=>{
      saves.push(r.request().postDataJSON());
      if(saves.length===1)return r.fulfill({status:500,json:{error:"fixture save failure"}});
      return r.fulfill({json:{queued:false}});
    });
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
    const allTags=page.getByRole("list",{name:"All Tags",exact:true});
    const expectTags=async expected=>{
      assert.deepEqual(await allTags.locator(".studio-index-tag").allTextContents(),expected);
    };
    await expectTags(["fixture (2)","tags (2)","stuck-only (1)"]);
    await filter.selectOption("problems");
    await expectOrder(["b.jpg","c.jpg","d.jpg"]);
    await expectTags(["fixture (3)","tags (3)","stuck-only (1)","suspect-only (1)"]);
    const imageFilter=page.getByRole("textbox",{name:"Filter images by tags"});
    await imageFilter.fill('"suspect-only"');
    await expectOrder(["c.jpg"]);
    await expectTags(["fixture (1)","suspect-only (1)","tags (1)"]);
    await imageFilter.fill("");
    await expectOrder(["b.jpg","c.jpg","d.jpg"]);
    await loss.uncheck();
    await expectOrder(names);
    await expectTags(["fixture (4)","tags (4)","easy-only (1)","stuck-only (1)","suspect-only (1)"]);
    await loss.check();
    await filter.selectOption("stuck");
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
    const activeImage=await page.evaluate(()=>S.cap.studioPath);
    const tag=page.getByPlaceholder("Add Tag",{exact:true});
    await tag.fill("audit tag");
    await tag.press("ArrowLeft");
    assert.equal(await tag.evaluate(el=>el.selectionStart),"audit tag".length-1);
    assert.equal(await page.evaluate(()=>S.cap.studioPath),activeImage,"typing arrows must not change photos");
    await tag.press("Enter");
    await page.waitForFunction(()=>document.getElementById("captionStatusStar")?.dataset.state==="attention");
    assert.deepEqual(saves[0],{folder:old,name:"b.jpg",text:"fixture, tags, audit tag",ext:".cap"});
    await page.waitForFunction(()=>document.getElementById("captionStatusStar")?.dataset.state==="saved");
    assert.equal(saves.length,2,"the failed immediate save retries once");
    assert.deepEqual(saves[1],saves[0],"retry must keep the original draft and workspace identity");
    await page.locator('#captionsGrid [data-view="constellation"]').click();
    await page.waitForFunction(()=>document.querySelector(".studio-tb-constellation")?.dataset.mapKey);
    assert.equal(await page.locator(".studio-tb-constellation").getAttribute("data-map-key"),old+"|.cap|run:run-old");
    await page.evaluate(()=>{
      const map=document.querySelector(".studio-tb-constellation");
      map.resumeMap({...map.snapshotMap(),zoom:1.7,pan:{x:83,y:-42},focusOnOpen:false});
    });
    const scale=page.getByRole("slider",{name:"Waterfall image scale"});
    assert.equal(await scale.isHidden(),true);
    await page.locator('#captionsGrid [data-view="waterfall"]').click();
    await page.locator('#captionsGrid .studio-tb-waterfall').waitFor();
    assert.equal(await scale.isVisible(),true);
    await page.locator('#captionsGrid [data-view="constellation"]').click();
    await page.waitForFunction(()=>{
      const map=document.querySelector(".studio-tb-constellation");
      const snapshot=map?.snapshotMap?.();
      return snapshot?.zoom===1.7&&snapshot.pan?.x===83&&snapshot.pan?.y===-42;
    });
    await page.locator('#captionsGrid [data-view="list"]').click();
    await editor.waitFor();
    await expectOrder(names);
    assert.equal(await page.evaluate(()=>capFolder()),old);
    assert.deepEqual(await page.evaluate(()=>[S.imageFolder,S.values.DATASET_CAPTION_EXT]),[start,".txt"]);
    await page.getByRole("button",{name:"Back to Start dataset"}).click();
    await editor.waitFor();
    assert.equal(scans.at(-1).folder,start);
    assert.equal(await page.locator("#captionLossReviewContext").isHidden(),true);
    assert.deepEqual(errors,[]);
    console.log("Caption loss route, scoped dataset, focus, filtering and reversible worst-first sort passed");
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
