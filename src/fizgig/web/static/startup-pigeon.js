/* Shared optional startup mascot: actual colored ASCII, no raster asset. */
(() => {
  const host=document.getElementById("startupPigeon");
  if (!host) return;
  const mount=data=>{
    const {cols,rows,palette,frames,duration_ms}=data;
    if(cols!==51||rows!==39||duration_ms!==250||!Array.isArray(frames)||frames.length!==8||!Array.isArray(palette))
      throw Error("Invalid ASCII frames");
    const canvases=new Array(frames.length);
    const renderFrame=i=>{
      if(canvases[i])return canvases[i];
      const frame=frames[i];
      if(!Array.isArray(frame.text)||frame.text.length!==rows||!Array.isArray(frame.colors)||frame.colors.length!==rows)
        throw Error("Invalid ASCII rows");
      const canvas=document.createElement("canvas");
      canvas.width=cols*12; canvas.height=rows*18;
      const ctx=canvas.getContext("2d");
      if(!ctx)throw Error("Canvas unavailable");
      ctx.font="18px monospace"; ctx.textBaseline="middle"; ctx.textAlign="center";
      for(let y=0;y<rows;y++){
        if(typeof frame.text[y]!=="string"||frame.text[y].length!==cols||
           !Array.isArray(frame.colors[y])||frame.colors[y].length!==cols)throw Error("Invalid ASCII columns");
        for(let x=0;x<cols;x++){
          const ch=frame.text[y][x];
          if(ch===" ")continue;
          const color=palette[frame.colors[y][x]];
          if(!/^[\x20-\x7e]$/.test(ch)||typeof color!=="string"||!/^#[0-9a-f]{6}$/i.test(color))
            throw Error("Invalid ASCII glyph");
          ctx.fillStyle=color; ctx.fillText(ch,x*12+6,y*18+9);
        }
      }
      return canvases[i]=canvas;
    };
    // Only one visible canvas: no opacity-layer swaps or intermediate fallback paint.
    const visible=()=>host.isConnected&&!host.hidden&&!host.closest(".done");
    if(!visible())return;
    const canvas=document.createElement("canvas");
    canvas.className="boot-pigeon-frame";
    canvas.width=cols*12; canvas.height=rows*18;
    canvas.style.opacity="1"; canvas.style.animation="none";
    const ctx=canvas.getContext("2d",{alpha:false});
    if(!ctx)throw Error("Canvas unavailable");
    const paint=i=>{
      const frame=renderFrame(i); // finish the next frame before touching the visible surface
      ctx.fillStyle="#0d0c10";
      ctx.fillRect(0,0,canvas.width,canvas.height);
      ctx.drawImage(frame,0,0);
    };
    // Paint the full-size first frame immediately; later frames are cached on demand.
    paint(0);
    host.replaceChildren(canvas);
    const reduced=matchMedia("(prefers-reduced-motion: reduce)");
    const start=performance.now();
    let previous=0;
    const tick=()=>{
      if(!visible())return;
      const i=reduced.matches?0:Math.floor((performance.now()-start)/duration_ms)%frames.length;
      if(i!==previous){paint(i);previous=i;}
      setTimeout(tick,duration_ms);
    };
    setTimeout(tick,duration_ms);
  };
  const embedded=document.getElementById("startupPigeonData");
  Promise.resolve().then(()=>embedded?JSON.parse(embedded.textContent):
    fetch("/pigeon-frames.json").then(r=>{
      if(!r.ok)throw Error("ASCII frames unavailable");
      return r.json();
    })).then(mount).catch(()=>{}); // keep the startup status visible on failure
})();
