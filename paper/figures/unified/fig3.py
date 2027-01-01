from pathlib import Path
from aclfig_style import C, F as FS, S as SS, W as FULL_W, STYLE_MANIFEST
from xml.sax.saxutils import escape
D=Path(__file__).parent
W,H=2020,750
U=W/FULL_W
STYLE={'panel_title':FS['panel']*U,'legend':FS['label']*U,'label':FS['label']*U,'tick':FS['tick']*U,'value':FS['tick']*U,'bar':27,'grid':SS['grid']*U,'axis':SS['axis']*U,'data_stroke':SS['mark']*U,'physical_width_pt':FULL_W}
T,P,A,O,I,G,WHITE=(C[k] for k in ('teal','pale_teal','amber','pale_amber','ink','grid','white')); L=G
Adata=[('WoC',125,58,15,52),('DP',183,163,8,12),('Full',140,132,3,5)]
Bdata=[('scope',51,2),('added',22,1),('hedge',22,3),('cause',16,1),('bind',13,1),('omit',10,0),('num',3,0)]
labels={
'EN':dict(a='(a) Identical number sequences',b='(b) Error types',n='Ordered matches',agree='Both approve',split='Split vote',reject='Both reject',prop='Share of ordered matches',count='Drafts flagged by both judges',scope='Scope (E5)',added='Addition (E8)',hedge='Hedge (E10)',cause='Cause (E6)',bind='Binding (E3)',omit='Omission (E9)',num='Number (E1)',unit='Counts by judgment'),
'CN':dict(a='(a) 相同数值序列',b='(b) 错误类型',n='顺序一致',agree='两位认可',split='意见不一致',reject='两位拒绝',prop='在数值序列一致样本中的占比',count='两位评判器均标记的草稿数',scope='范围 (E5)',added='新增 (E8)',hedge='措辞强度 (E10)',cause='因果 (E6)',bind='绑定 (E3)',omit='遗漏 (E9)',num='数值 (E1)',unit='各类判断数量')}
for lang,l in labels.items():
 f=STYLE_MANIFEST['fonts_en' if lang=='EN' else 'fonts_cn']
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>{escape(l["a"])} / {escape(l["b"])}</title>']
 def txt(x,y,v,sz=STYLE['label'],w=400,fill=I,anchor='start'):
  s.append(f'<text x="{x}" y="{y}" font-family="{f}" font-size="{sz}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}">{escape(str(v))}</text>')
 def line(x1,y1,x2,y2,c=G,sw=STYLE['grid']):
  s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{sw}"/>')
 def rect(x,y,w,h,c,stroke='none',sw=1):
  s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" stroke="{stroke}" stroke-width="{sw}"/>')
 rect(0,0,W,H,WHITE)
 line(1001,20,1001,H-25,G,STYLE['grid'])
 txt(37,56,l['a'],STYLE['panel_title'],700)
 txt(1040,56,l['b'],STYLE['panel_title'],700)
 # left legend
 for x,k,c in [(45,'agree',T),(350,'split',O),(625,'reject',A)]:
  rect(x,93,32,STYLE['bar'],c,T if k=='agree' else A,STYLE['axis'])
  txt(x+45,117,l[k],STYLE['legend'],400)
 # ordered match percentages, numeric counts for all judgment groups
 x0=245; width=650
 for tick in range(0,101,25):
  x=x0+width*tick/100
  line(x,155,x,619,L if tick not in (0,100) else G,STYLE['grid'] if tick not in (0,100) else STYLE['axis'])
  txt(x,651,str(tick)+'%',STYLE['tick'],400,I,'middle')
 for i,(policy,n,agree,split,reject) in enumerate(Adata):
  y=204+i*143
  txt(44,y+24,policy,STYLE['label'],700)
  txt(44,y+65,f'n={n}',STYLE['tick'],400,T)
  left=x0
  for val,col in [(agree,T),(split,O),(reject,A)]:
   w=width*val/n
   rect(left,y,w,STYLE['bar'],col,WHITE,SS['grid']*U)
   left+=w
  # count line, no ambiguity or unreadably small internal bar numbers
  cs=[(agree,T),(split,A),(reject,A)]
  mid=[x0+108,x0+325,x0+542]
  for j,((val,col),x) in enumerate(zip(cs,mid)):
   # split styled using dark tone with lighter swatch above; exact counts
   txt(x,y+72,str(val),STYLE['value'],700,col if j!=1 else '#775A42','middle')
   if j<2: txt(x+108,y+72,'/',STYLE['tick'],400,G,'middle')
 txt(x0+width/2,706,l['prop'],STYLE['label'],400,I,'middle')
 # right legend
 for x,k,c in [(1043,'WoC',A),(1318,'Full',T)]:
  rect(x,93,32,STYLE['bar'],c,c,STYLE['axis'])
  txt(x+45,117,k,STYLE['legend'],400)
 bx=1323; maxv=55; bw=650; sc=bw/maxv
 for tick in [0,10,20,30,40,50]:
  x=bx+tick*sc
  line(x,155,x,619,L if tick else G,STYLE['grid'] if tick else STYLE['axis'])
  txt(x,651,tick,STYLE['tick'],400,I,'middle')
 for i,(key,woc,full) in enumerate(Bdata):
  y=171+i*64
  txt(1042,y+36,l[key],STYLE['label'],400)
  for j,(v,c) in enumerate([(woc,A),(full,T)]):
   yy=y+j*31
   if v: rect(bx,yy,v*sc,STYLE['bar'],c)
   else: line(bx,yy,bx,yy+STYLE['bar'],c,STYLE['data_stroke'])
   txt(bx+v*sc+10,yy+26,v,STYLE['value'],700,c)
 txt(bx+bw/2,706,l['count'],STYLE['label'],400,I,'middle')
 s.append('</svg>')
 stem='Fig3_Claims_v3_'+lang
 svg='\n'.join(s)
 (D/(stem+'.svg')).write_text(svg)
 html=f'<!doctype html><html><meta charset="utf-8"><style>@page{{size:{FULL_W:.6f}pt {FULL_W*H/W:.6f}pt;margin:0}}html,body{{margin:0;padding:0;overflow:hidden;background:white}}svg{{display:block;width:{FULL_W:.6f}pt;height:{FULL_W*H/W:.6f}pt}}</style><body>{svg}</body></html>'
 (D/(stem+'.html')).write_text(html)
