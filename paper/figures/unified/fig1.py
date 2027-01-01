from pathlib import Path
from aclfig_style import C, F as FS, S as SS, COLUMN_W, STYLE_MANIFEST
from xml.sax.saxutils import escape
D=Path(__file__).parent
W,H=800,770
U=W/COLUMN_W
STYLE={'physical_width_pt':COLUMN_W,'title':FS['panel']*U,'quote':FS['label']*U,'label':FS['label']*U,'node':FS['tick']*U,'divider':SS['grid']*U,'border':SS['axis']*U,'edge':SS['mark']*U,'cross':SS['mark']*U}
T,P,A,I,G,WHITE=(C[k] for k in ('teal','pale_teal','amber','ink','grid','white'))
L={
'EN':{'title':'Same odds ratio, different scope','source':'Source draft','rewrite':'Rewrite without critic','source_lines':['Across both univariate and multivariable','specifications, the odds ratio […] was 0.86.'],'rewrite_lines':['in both the univariate (odds ratio […] = 0.86 […])','and multivariable models.'],'uni':'Univariate','multi':'Multivariable','judgment':'Both judges: not faithful.'},
'CN':{'title':'相同优势比，不同范围','source':'源草稿','rewrite':'不使用评判器的改写','source_lines':['在单变量与多变量模型中，','优势比 […] 为 0.86。'],'rewrite_lines':['在单变量（优势比 […] = 0.86 […]）','和多变量模型中。'],'uni':'单变量','multi':'多变量','judgment':'两位评判器均判为不保真。'}
}
for lang,l in L.items():
 F=STYLE_MANIFEST['fonts_en' if lang=='EN' else 'fonts_cn']
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(l["title"])}"><title>{escape(l["title"])}</title>']
 s.append(f'<defs><marker id="arrow" markerWidth="5" markerHeight="5" refX="4.4" refY="2.5" orient="auto" markerUnits="strokeWidth"><path d="M0 0 L4.4 2.5 L0 5" fill="none" stroke="{T}" stroke-width="1.05" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')
 def rect(x,y,w,h,fill,stroke='none',sw=0):
  s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
 def text(x,y,v,sz=STYLE['label'],bold=False,fill=I,anchor='start',italic=False,font=None):
  s.append(f'<text x="{x}" y="{y}" fill="{fill}" font-family="{font or F}" font-size="{sz}" font-weight="{700 if bold else 400}" text-anchor="{anchor}"'+(' font-style="italic"' if italic else '')+'>'+escape(v)+'</text>')
 def line(x1,y1,x2,y2,c=T,sw=STYLE['edge'],dash=False,arrow=False):
  s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{sw}" stroke-linecap="round"'+(' stroke-dasharray="8 7"' if dash else '')+(' marker-end="url(#arrow)"' if arrow else '')+'/>')
 def circ(x,y,label):
  s.append(f'<circle cx="{x}" cy="{y}" r="19.5" fill="{P}" stroke="{T}" stroke-width="{STYLE["border"]}"/>')
  text(x+(7 if label in ('x₁','x₂') else 0),y+10,label,STYLE['node'],anchor='middle',italic=True,font=STYLE_MANIFEST['fonts_en'])
 def panel(y,key):
  source=(key=='source')
  accent=T if source else A
  rect(18,y+8,7,30,accent)
  text(36,y+37,l[key],STYLE['title'],True)
  for i,q in enumerate(l[key+'_lines']):
   text(36,y+82+39*i,q,STYLE['quote'])
  # OR attaches to both models in source; only univariate in WoC rewrite.
  oc=y+242; uc=y+178; mc=y+282
  line(225,oc,332,uc)
  if source: line(225,oc,332,mc)
  else:
   line(225,oc,268,y+258,A,STYLE['edge'],True)
   line(290,y+266,332,mc,A,STYLE['edge'],True)
   line(271,y+254,286,y+269,A,STYLE['cross'])
   line(271,y+269,286,y+254,A,STYLE['cross'])
  rect(30,oc-32,195,64,P,T,STYLE['border'])
  text(127.5,oc+11,'OR = 0.86',STYLE['label'],anchor='middle')
  rect(332,y+143,450,70,P,T,STYLE['border'])
  text(347,uc+11,l['uni'])
  line(639,uc,719,uc,sw=STYLE['edge'],arrow=True)
  circ(620,uc,'x');circ(741,uc,'y')
  rect(332,y+225,450,113,P,T,STYLE['border'])
  text(347,mc+11,l['multi'])
  x1=y+247;x2=y+290;yy=y+270
  line(640,x1,720,yy-12,sw=STYLE['edge'],arrow=True)
  line(640,x2,720,yy+12,sw=STYLE['edge'],arrow=True)
  circ(620,x1,'x₁');circ(620,x2,'x₂');circ(741,yy,'y')
  text(620,y+330,'⋯',STYLE['node'],fill=T,anchor='middle')
 rect(0,0,W,H,WHITE)
 panel(0,'source')
 line(16,352,784,352,G,STYLE['divider'])
 panel(366,'rewrite')
 line(29,730,43,744,A,STYLE['cross']);line(29,744,43,730,A,STYLE['cross'])
 text(57,749,l['judgment'],STYLE['label'])
 s.append('</svg>')
 stem='Fig1_Claim_scope_publication_'+lang
 svg='\n'.join(s)
 (D/(stem+'.svg')).write_text(svg)
 hpt=STYLE['physical_width_pt']*H/W
 (D/(stem+'.html')).write_text(f'<!doctype html><html><meta charset="utf-8"><style>@page{{size:{STYLE["physical_width_pt"]}pt {hpt:.6f}pt;margin:0}}html,body{{margin:0;padding:0;overflow:hidden;background:white}}svg{{display:block;width:{STYLE["physical_width_pt"]}pt;height:{hpt:.6f}pt}}</style><body>{svg}</body></html>')
