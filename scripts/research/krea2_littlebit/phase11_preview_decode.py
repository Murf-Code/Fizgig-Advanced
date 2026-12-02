"""Decode Phase 11 preview latents in a fresh process, without the DiT."""
import argparse
from pathlib import Path
import sys
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vae",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"src"))
    from fizgig.families.registry import get
    data=torch.load(a.input,map_location="cpu",weights_only=True)
    expected={"no_adapter","native-int8","original-int4","refined-int4"}
    if set(data)!=expected or any(not torch.is_tensor(v) or v.shape!=(1,16,1,96,96) or not torch.isfinite(v).all() for v in data.values()):
        raise ValueError("invalid common-base preview latents")
    a.out.mkdir(parents=True,exist_ok=False)
    driver=get("krea2").load_driver(); driver.set_options({})
    vae=driver.load_vae(str(a.vae),torch.device("cuda"))
    for name,v in data.items():
        driver.decode(vae,v,768,768).save(a.out/(name+".png"))
        print("[Phase 11 preview]",name,flush=True)

if __name__=="__main__":
    main()
