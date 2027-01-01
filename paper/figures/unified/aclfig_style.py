"""ACL publication figure primitives. All coordinates, font sizes and strokes are physical points.

The SVG width is 16cm (full ACL A4 text block); 1 viewBox unit = 1 physical pt.
EN/CN layouts share coordinates. CSS classes map meaning to line, type, and color.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import json, math
W = 16*72/2.54
COLUMN_W = 7.7*72/2.54
C = dict(ink='#243237', teal='#336C75', pale_teal='#E6F0EF',
         amber='#B97642', pale_amber='#FCF5ED', muted='#647474',
         grid='#CBD3D2', white='#FFFFFF')
F = dict(panel=10.0, label=9.3, small=9.0, tick=8.5)
S = dict(grid=.40, axis=.55, mark=.90, point=.55)
STYLE_MANIFEST = {
 'full_width_cm':16,'full_width_pt':W,'column_width_cm':7.7,'column_width_pt':COLUMN_W,'column_gap_cm':.6,
 'caption_pt':10,'fonts':F,'stroke_weights_pt':S,'colors':C,
 'fonts_en':'Times New Roman, Liberation Serif, Times, serif',
 'fonts_cn':'Songti SC, Noto Serif CJK SC, PingFang SC, serif',
 'design':'White background, thin neutral dividers and grid, readable labels, exact quantitative geometry, panel titles and legends near top, caption carries explanations, no embedded raster, same EN/CN geometry. 1 viewBox coordinate = 1 pt.'
}
def num(v): return f'{v:.3f}'.rstrip('0').rstrip('.') or '0'
class Fig:
 def __init__(self, H, title, lang='EN', width=W):
  self.W,self.H,self.lang=width,H,lang
  self.title=title
  font=STYLE_MANIFEST['fonts_en' if lang=='EN' else 'fonts_cn']
  self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width*2.54/72:.6f}cm" height="{H*2.54/72:.6f}cm" viewBox="0 0 {num(width)} {num(H)}" role="img" aria-label="{escape(title)}">',f'<title>{escape(title)}</title>',
  f'''<style>
  text {{font-family:{font};fill:{C["ink"]}}}
  .panel{{font-size:{F["panel"]}px;font-weight:700}}
  .label{{font-size:{F["label"]}px}}
  .small{{font-size:{F["small"]}px}}
  .tick{{font-size:{F["tick"]}px;fill:{C["muted"]}}}
  .bold{{font-weight:700}}
  .muted{{fill:{C["muted"]}}}
  .teal{{fill:{C["teal"]}}}
  .amber{{fill:{C["amber"]}}}
  .grid{{stroke:{C["grid"]};stroke-width:{S["grid"]};stroke-linecap:round}}
  .axis{{stroke:{C["ink"]};stroke-width:{S["axis"]};stroke-linecap:round}}
  .mark{{stroke-width:{S["mark"]};stroke-linecap:round;stroke-linejoin:round}}
  .outline{{stroke-width:{S["axis"]}}}
  .point{{stroke:{C["white"]};stroke-width:{S["point"]}}}
  </style>''']
  self.rect(0,0,width,H,fill='white')
 def text(self,x,y,t,kind='label',anchor='start',bold=False,color=None):
  cls=kind+(' bold' if bold else '')+(' '+color if color in ('muted','teal','amber') else '')
  self.s.append(f'<text x="{num(x)}" y="{num(y)}" class="{cls}" text-anchor="{anchor}">{escape(str(t))}</text>')
 def line(self,x1,y1,x2,y2,kind='axis',color=None,dashed=False):
  col=f' stroke="{C.get(color,color)}"' if color else ''
  self.s.append(f'<line x1="{num(x1)}" y1="{num(y1)}" x2="{num(x2)}" y2="{num(y2)}" class="{kind}"{col}'+(' stroke-dasharray="3 2"' if dashed else '')+'/>')
 def rect(self,x,y,w,h,fill='white',stroke=None,kind='outline'):
  col='' if stroke is None else f' stroke="{C.get(stroke,stroke)}" class="{kind}"'
  self.s.append(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" fill="{C.get(fill,fill)}"{col}/>')
 def poly(self,points,color,dashed=False):
  p=' '.join(f'{num(x)},{num(y)}' for x,y in points)
  self.s.append(f'<polyline points="{p}" fill="none" stroke="{C[color]}" class="mark"'+(' stroke-dasharray="3 2"' if dashed else '')+'/>')
 def dot(self,x,y,r,color,shape='circle'):
  if shape=='square': self.s.append(f'<rect x="{num(x-r)}" y="{num(y-r)}" width="{num(2*r)}" height="{num(2*r)}" fill="{C[color]}" class="point"/>')
  else: self.s.append(f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}" fill="{C[color]}" class="point"/>')
 def group(self,**data):
  self.s.append('<g '+' '.join(f'data-{k}="{escape(str(v))}"' for k,v in data.items())+'>')
 def end(self): self.s.append('</g>')
 def export(self,stem):
  stem=Path(stem); svg='\n'.join(self.s+['</svg>'])
  stem.with_suffix('.svg').write_text(svg)
  wc=self.W*2.54/72;hc=self.H*2.54/72
  html=f'<!doctype html><html lang="{self.lang.lower()}"><head><meta charset="utf-8"><style>@page{{size:{wc:.7f}cm {hc:.7f}cm;margin:0}}html,body{{margin:0;padding:0;width:{wc:.7f}cm;height:{hc:.7f}cm;overflow:hidden}}svg{{display:block;width:100%;height:100%}}*{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}</style></head><body>{svg}</body></html>'
  stem.with_suffix('.html').write_text(html)
def manifest(path):
 Path(path).write_text(json.dumps(STYLE_MANIFEST,indent=2,ensure_ascii=False)+'\n')

