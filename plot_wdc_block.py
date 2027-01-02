"""Render aggregate retrieval results (Pillow optional)."""
import json,pathlib,sys,math
from PIL import Image,ImageDraw,ImageFont
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "wdc_block_results.json")
out=pathlib.Path(sys.argv[2] if len(sys.argv)>2 else "wdc_block_summary.png")
r=json.loads(p.read_text())["results"]
W,H=1080,1220
im=Image.new("RGB",(W,H),"#F6F7F3");d=ImageDraw.Draw(im)
font="/usr/share/fonts/truetype/dejavu/DejaVuSans"
def f(s,b=False):
    try:return ImageFont.truetype(font+("-Bold" if b else "")+".ttf",s)
    except OSError:return ImageFont.load_default(size=s)
def t(x,y,txt,s=28,c="#202820",b=False):d.text((x,y),txt,font=f(s,b),fill=c)
def card(x,y,x2,y2,fill="#FFFFFF"):d.rounded_rectangle((x,y,x2,y2),radius=24,fill=fill)
t(48,36,"COMMERCE INTELLIGENCE LAB / 2027.01.02",22,"#536A5D",True)
t(48,86,"When extra retrieval loses",45,b=True)
t(48,145,"WDC Block small • 5,000 × 5,000 product offers",25,"#536A5D")
card(48,210,1032,695)
t(75,231,"Candidate recall",33,b=True)
t(75,277,"500 labeled positive pairs; same candidate count (log scale)",23,"#65736A")
xs=[220+int(645*math.log(v/25000)/math.log(10)) for v in (25000,70000,250000)]
ytop,ybot=375,610
for v in [40,50,60,70,80,90,100]:
 y=ybot-(v-40)/60*(ybot-ytop)
 d.line((150,y,960,y),fill="#E2E5E1",width=2);t(85,y-13,str(v)+"%",21,"#65736A")
names=[("word","Word BM25","#1C674C"),("manager_calls","Manager (25% extra)","#EC8B34"),("fused","Full fusion","#9DAAA3")]
for i,(key,name,c) in enumerate(names):
 t(75+i*320,321,name,20,c,True)
 pts=[]
 for j,k in enumerate(["5","14","50"]):
  v=r[key]["metrics"][k]["recall"]*100
  y=ybot-(v-40)/60*(ybot-ytop);pts.append((xs[j],y))
 d.line(pts,fill=c,width=5)
 for x,y in pts:d.ellipse((x-6,y-6,x+6,y+6),fill=c)
for x,k in zip(xs,["25k","70k","250k"]):t(x-30,636,k,24,"#536A5D")
card(48,715,1032,1074)
t(75,737,"At 70,000 candidates",33,b=True)
t(75,790,"Recovered",23,"#65736A");t(416,790,"Postings visited",23,"#65736A")
for i,(key,name,c) in enumerate(names):
 y=835+i*72
 m=r[key]["metrics"]["14"];w=r[key]["work"]["postings"]
 t(75,y,f'{m["positive_hits"]}/500',30,c,True);t(235,y+7,("Word" if key=="word" else "Manager" if key=="manager_calls" else "Fusion"),21,c,True)
 d.rounded_rectangle((416,y+5,416+int(w/700e6*390),y+32),radius=7,fill=c)
 t(825,y+2,f"{w/1e6:.0f}M",26,c,True)
t(75,1030,"The simpler blocker retrieves more with much less work.",23,"#174D39",True)
t(48,1100,"Source: independently run WDC Block experiment; aggregate JSON.",21,"#536A5D")
t(48,1135,"No neural or paid API calls. Candidate recall is not matching F1.",21,"#536A5D")
t(48,1170,"Postings count ≠ hardware throughput; no production claim.",21,"#536A5D")
im.save(out)
