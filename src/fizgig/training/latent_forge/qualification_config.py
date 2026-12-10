"""Shared lightweight validation for the Setup tab and full GPU launcher."""
from pathlib import Path
import math

def validate_config(c):
    if not isinstance(c,dict):
        raise ValueError("expected configuration object")
    allowed={"raw","archive","precision","swap","pixels","rank","block","cycles","seed","output","resume","vram_gib","directions","reuse"}
    if set(c)-allowed:
        raise ValueError("unknown full-model qualification setting")
    for key in ("raw","output"):
        if not isinstance(c.get(key),str) or not c[key].strip():
            raise ValueError(f"{key} path required")
    p=c.get("precision","int8")
    if p not in ("int8","refined_int4"):
        raise ValueError("select INT8 or Refined INT4")
    if p=="refined_int4" and not c.get("archive"):
        raise ValueError("Refined INT4 archive required")
    for key,default,lo,hi in (("swap",26,1,26),("rank",4,2,32),("block",24,0,27),
                              ("cycles",1,1,8),("seed",42,0,2**31-1000)):
        v=c.get(key,default)
        if type(v)!=int or not lo<=v<=hi:
            raise ValueError(f"invalid {key}")
    directions,reuse=c.get("directions",4),c.get("reuse",1)
    if type(directions)!=int or directions not in (2,4,8) or type(reuse)!=int or not 0<=reuse<directions:
        raise ValueError("adaptive directions must be below response direction count")
    if c.get("pixels",512) not in (512,768,1024):
        raise ValueError("select 512, 768 or 1024 square pixels")
    limit=c.get("vram_gib",10.0)
    if type(limit) not in (float,int) or not 1<=limit<=128:
        raise ValueError("invalid allocator limit")
    if not all(isinstance(c.get(k,""),str) for k in ("archive","resume")):
        raise ValueError("invalid optional path")
    return dict(raw=c["raw"],archive=c.get("archive",""),precision=p,swap=c.get("swap",26),
          pixels=c.get("pixels",512),rank=c.get("rank",4),block=c.get("block",24),
          cycles=c.get("cycles",1),seed=c.get("seed",42),output=c["output"],
          resume=c.get("resume",""),vram_gib=float(limit),directions=directions,reuse=reuse)



def from_form(values, files, default_output):
    """Translate only visible research controls; no conventional optimizer settings."""
    name=str(values.get("LORA_NAME") or "latent_forge").strip()
    if not name or name in (".","..") or any(ch in name for ch in '/\\:*?"<>|') or name.endswith((".", " ")):
        raise ValueError("Choose a valid qualification run name.")
    output=Path(str(values.get("LORA_OUTPUT_DIR") or default_output))/name
    precision={"Native INT8":"int8","Refined INT4":"refined_int4"}.get(values.get("LF_PRECISION","Native INT8"))
    if precision is None:
        raise ValueError("Select a qualification precision.")
    c={"raw":str(files.get("dit") or ""), "archive":str(files.get("refined_int4_archive") or ""),
       "precision":precision,"output":str(output),"resume":str(values.get("LF_RESUME") or "")}
    for field,key,default in (("swap","LF_SWAP",26),("pixels","LF_PIXELS",512),("rank","LF_RANK",4),
                              ("block","LF_BLOCK",24),("cycles","LF_CYCLES",1),("seed","LF_SEED",42),("directions","LF_DIRECTIONS",4),("reuse","LF_REUSE",1)):
        c[field]=int(str(values.get(key,default)).strip())
    c["vram_gib"]=float(str(values.get("LF_VRAM",10)).strip())
    c=validate_config(c)
    for field in ("raw", "archive" if precision=="refined_int4" else "raw"):
        if not Path(c[field]).is_file():
            raise ValueError("Set the required Krea 2 model files in Preferences first.")
    if c["resume"] and not Path(c["resume"]).is_file():
        raise ValueError("Resume checkpoint does not exist.")
    return c
