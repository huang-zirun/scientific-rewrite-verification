from pathlib import Path
from aclfig_style import Fig, C, F, S, W
D=Path(__file__).parent
H=170
L={
'EN': dict(wave='Wave 1',a='(a) Initially ready (n = 52)',b='(b) Initially not ready (n = 188)',c='(c) Jointly faithful pairs (n = 201)',joint='Faithful + ready',faithnot='Faithful, not ready',notfaith='Not jointly faithful',dp='Direct polishing',woc='Without critic',full='Full verification',dpready='DP ready',dpnot='DP not ready',fullready='Full ready',fullnot='Full not ready',comparison='DP-only ready (n = 34): masked edit rate',lower='DP smaller R',larger='DP larger R'),
'CN': dict(wave='第一轮',a='(a) 原稿可直接用（52 篇）',b='(b) 原稿不可直接用（188 篇）',c='(c) 两种改写均保真（201 对）',joint='保真且可直接用',faithnot='保真但不可直接用',notfaith='未获共同保真认可',dp='直接润色',woc='无评审',full='完整验证',dpready='直接润色可用',dpnot='直接润色不可用',fullready='完整验证可用',fullnot='完整验证不可用',comparison='仅直接润色可用（34 对）：掩码编辑率',lower='润色 R 更小',larger='润色 R 更大')
}
rows=[('dp',(39,8,5),(30,137,21)),('woc',(4,17,31),(2,83,103)),('full',(27,21,4),(9,167,12))]
assert sum([29,34,5,133])==201 and 22+12==34
X1,X2,PW=74.,264.,168.
for lang,l in L.items():
 f=Fig(H,l['a']+' / '+l['b']+' / '+l['c'],lang)
 def t(x,y,key,kind='label',anchor='start',bold=False,color=None):
  f.text(x,y,l[key],kind,anchor,bold,color)
 t(5,11,'wave','panel',bold=True)
 t(X1,11,'a','panel',bold=True); t(X2,11,'b','panel',bold=True)
 f.line(5,14.5,W-5,14.5,'grid')
 for x,key,col in [(88,'joint','teal'),(206,'faithnot','pale_teal'),(333,'notfaith','amber')]:
  f.rect(x,19,8.2,6.5,col,'teal' if col=='pale_teal' else None)
  t(x+11,25,key)
 f.line(252,29,252,103,'grid')
 # A/B use the same physical-width bars and thickness; fractions are exact, counts below in legend order.
 for i,(key,ra,rb) in enumerate(rows):
  y=31+i*23
  t(5,y+7.4,key,bold=True)
  for ox,vals,n in [(X1,ra,52),(X2,rb,188)]:
   assert sum(vals)==n
   x=ox
   for v,col in zip(vals,('teal','pale_teal','amber')):
    width=PW*v/n; f.rect(x,y,width,8.5,col); x+=width
   assert abs(x-ox-PW)<1e-7
   f.rect(ox,y,PW,8.5,'none','teal')
   for j,(v,col) in enumerate(zip(vals,('teal',None,'amber'))):
    f.text(ox+PW*(j+.5)/3,y+18.5,v,'label','middle',True,col)
   for j in (1,2):
    f.text(ox+PW*j/3,y+18.5,'/','small','middle',False,'muted')
 for ox in (X1,X2):
  f.line(ox,101,ox+PW,101,'axis','muted')
  for v in (0,25,50,75,100):
   xp=ox+PW*v/100
   f.line(xp,101,xp,103.5,'axis','muted')
   f.text(xp,111,f'{v}%','tick','middle')
 f.line(5,114.5,W-5,114.5,'grid')
 # C: 2x2 readiness matrix for pairs where both policies are faithful.
 t(5,125,'c','panel',bold=True)
 # Matrix labels; the two off-diagonal cells share identical visual emphasis.
 x0=75; cellw=70; gap=2; y0=138.5; cellh=13.2
 t(x0+cellw/2,135.5,'fullready','small','middle')
 t(x0+cellw+gap+cellw/2,135.5,'fullnot','small','middle')
 for j,k in enumerate(('dpready','dpnot')):
  y=y0+j*(cellh+2)
  t(5,y+9.2,k,'small')
  for i,v in enumerate(((29,34),(5,133))[j]):
   x=x0+i*(cellw+gap)
   dis=(i!=j)
   f.rect(x,y,cellw,cellh,'pale_teal' if dis else 'white','teal' if dis else 'grid')
   f.text(x+cellw/2,y+9.5,v,'label','middle',dis,'teal' if dis else None)
 f.line(226,129,226,167,'grid')
 # Edit-rate ordering is descriptive, not a causal or semantic-quality encoding.
 t(239,136,'comparison','label',bold=True)
 bx,bw,by=239,196,143
 v1=bw*22/34
 f.rect(bx,by,v1,8.5,'muted')
 f.rect(bx+v1,by,bw-v1,8.5,'#E8ECEC')
 f.rect(bx,by,bw,8.5,'none','muted')
 f.text(bx+v1/2,163.5,'22: '+l['lower'],'small','middle',True)
 f.text(bx+v1+(bw-v1)/2,163.5,'12: '+l['larger'],'small','middle',True)
 f.export(D/f'Fig5_Editorial_{lang}')
