from PIL import Image
import numpy as np,json,collections
from pathlib import Path
STATIC=Path(__file__).resolve().parents[1]/"src/fizgig/web/static"
# Offline historical conversion; runtime ships ASCII only.
import argparse
parser=argparse.ArgumentParser(description="Reconstruct ASCII from an explicit historical source GIF")
parser.add_argument("source", type=Path)
parser.add_argument("--output", type=Path, default=STATIC/"pigeon-frames.json")
args=parser.parse_args()
im=Image.open(args.source)
frames=[]; counts=collections.Counter()
# Original glyphs were rasterized onto 51 columns / 39 rows. Sample each cell individually.
for f in range(im.n_frames):
 im.seek(f); a=np.array(im.convert('RGB'),dtype=int); rows=[]; colors=[]
 for j in range(39):
  line=''; rgb=[]
  for i in range(51):
   x=round(i*6.05); y=round(122.1+j*9.3); p=a[y:y+9,x:x+6]; v=np.max(p,axis=2); peak=v.max()
   if peak<45: ch=' '; col='#0d0c10'
   else:
    # The bright part of this exact cell is the foreground color; retain it per character.
    foreground=p[v>=max(45,peak*.85)]; col='#%02x%02x%02x'%tuple(np.round(foreground.mean(axis=0)).astype(int))
    mask=v>=max(32,peak*.46); rr,cc=np.where(mask); width=cc.max()-cc.min()+1;height=rr.max()-rr.min()+1; density=mask.sum(); rowcnt=mask.sum(axis=1)
    if height>=4 and width>=4 and density>=15: ch='@' if density>=16 else '0'
    elif height>=5 and width<=2: ch='1'
    elif height>=4 and max(rowcnt)>=3 and sum(rowcnt>0)>=4: ch='+' if density<=15 else '0'
    elif height>=3 and width>=3: ch='=' if min(rowcnt[rr.min():rr.max()+1])<=1 or density>=8 else '-'
    elif height>=3: ch=':'
    elif width>=3: ch='-'
    else: ch='.'
   line+=ch; rgb.append(col);counts[ch]+=1
  rows.append(line);colors.append(rgb)
 frames.append({'text':rows,'colors':colors})
print(counts);print('\n'.join(frames[0]['text']));
# Compact palette: colors are sampled, never assigned by glyph. Retain sampled values, index into global palette.
palette=sorted(set(c for f in frames for row in f['colors'] for c in row)); print('palette',len(palette))
# Reduce tiny anti-alias fluctuations by quantizing to 5-bit channels, keep per cell hue.
quant=lambda s:'#'+''.join(f'{min(255,round(int(s[k:k+2],16)/8)*8):02x}' for k in (1,3,5))
for f in frames:
 f['colors']=[[c for c in row] for row in f['colors']]
palette=sorted(set(c for f in frames for row in f['colors'] for c in row));print('quant',len(palette)); idx={c:i for i,c in enumerate(palette)}
for f in frames: f['colors']=[[idx[c] for c in row] for row in f['colors']]
with open(args.output,'w',encoding='utf-8') as out:json.dump({'duration_ms':250,'cols':51,'rows':39,'palette':palette,'frames':frames},out,separators=(',',':'))
