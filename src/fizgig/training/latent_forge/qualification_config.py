"""Shared lightweight validation for the Setup tab and full GPU launcher."""
from pathlib import Path
import math

def validate_config(c):
    if not isinstance(c,dict):
        raise ValueError("expected configuration object")
    allowed={"raw","archive","precision","swap","pixels","rank","block","cycles","seed","output","resume","vram_gib","directions","reuse","alpha"}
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
    pixels=c.get("pixels",512)
    if type(pixels) is not int or not 496<=pixels<=1216 or pixels%16:
        raise ValueError("qualification resolution must be aligned to 16 pixels within 0.25–1.5 MP")
    alpha=c.get("alpha",c.get("rank",4))
    if type(alpha) not in (float,int) or not math.isfinite(alpha) or alpha<=0:
        raise ValueError("LoRA alpha must be positive and finite")
    limit=c.get("vram_gib",10.0)
    if limit is not None and (type(limit) not in (float,int) or not 1<=limit<=128):
        raise ValueError("invalid allocator limit")
    if not all(isinstance(c.get(k,""),str) for k in ("archive","resume")):
        raise ValueError("invalid optional path")
    return dict(raw=c["raw"],archive=c.get("archive",""),precision=p,swap=c.get("swap",26),
          pixels=c.get("pixels",512),rank=c.get("rank",4),block=c.get("block",24),
          cycles=c.get("cycles",1),seed=c.get("seed",42),output=c["output"],
          resume=c.get("resume",""),vram_gib=None if limit is None else float(limit),
          directions=directions,reuse=reuse,alpha=float(alpha))



def from_form(values, files, default_output):
    """Translate only visible research controls; no conventional optimizer settings."""
    name=str(values.get("LORA_NAME") or "latent_forge").strip()
    if not name or name in (".","..") or any(ch in name for ch in '/\\:*?"<>|') or name.endswith((".", " ")):
        raise ValueError("Choose a valid qualification run name.")
    output=Path(str(values.get("LORA_OUTPUT_DIR") or default_output))/name
    from fizgig.families import launch
    from fizgig.families.krea2 import KREA2
    precision=launch.precision_key(KREA2,values.get("FAMILY_PRECISION"))
    if precision not in ("int8","refined_int4"):
        raise ValueError("Select explicit INT8 or Refined INT4 for GPU qualification; Auto is not qualified.")
    mp=float(values.get("DATASET_MEGAPIXELS",0.25))
    if not math.isfinite(mp) or not 0.25<=mp<=1.5:
        raise ValueError("Target Megapixels must be within 0.25–1.5 MP.")
    swap_text=values.get("BLOCKS_SWAP","Auto (detect from GPU)")
    if launch.krea2_swap_problem(swap_text) or not 1<=launch.swap_blocks(swap_text)<=26:
        raise ValueError("Select explicit H2D Blocks Swap 1–26 for GPU qualification.")
    c={"raw":str(files.get("dit") or ""), "archive":str(files.get("refined_int4_archive") or ""),
       "precision":precision,"output":str(output),"resume":str(values.get("LF_RESUME") or ""),
       "pixels":launch.train_side(mp),"swap":launch.swap_blocks(swap_text),
       "rank":int(str(values.get("NETWORK_DIM",4)).strip()),
       "alpha":float(values.get("NETWORK_ALPHA",values.get("NETWORK_DIM",4))),
       "seed":int(str(values.get("SEED",42)).strip()),"vram_gib":None}
    for field,key,default in (("block","LF_BLOCK",24),("cycles","LF_CYCLES",1),
                              ("directions","LF_DIRECTIONS",4),("reuse","LF_REUSE",1)):
        c[field]=int(str(values.get(key,default)).strip())
    c=validate_config(c)
    for field in ("raw", "archive" if precision=="refined_int4" else "raw"):
        if not Path(c[field]).is_file():
            raise ValueError("Set the required Krea 2 model files in Preferences first.")
    if c["resume"] and not Path(c["resume"]).is_file():
        raise ValueError("Resume checkpoint does not exist.")
    return c
