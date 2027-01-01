from pathlib import Path
from aclfig_style import Fig
D=Path(__file__).parent
H=163
data=[
 ('polished',8.3,.8,15.8,3.3,-3.3,10.0),
 ('outline',24.2,14.2,34.2,5.0,-2.5,12.5),
 ('econ',23.3,8.3,38.3,6.7,-5.0,18.3),
 ('cs',18.3,6.7,30.0,8.3,-3.3,20.0),
 ('bio',11.7,0.0,23.3,-1.7,-6.7,3.3),
 ('stat',11.7,0.0,23.3,3.3,-5.0,13.3)]
L={
'EN':dict(title='Faithfulness differences by subgroup',a='(a) Full vs. Entailment-first (MaxH)',b='(b) Full vs. Direct polishing (DP)',ac='Cross-wave, exploratory',bc='Same wave, exploratory',reg='Draft type (n=120 each)',dis='Discipline (n=60 each)',polished='Polished drafts',outline='Outline drafts',econ='Economics and finance',cs='Computer science',bio='Clinical biomedicine',stat='Statistics and engineering',axis='Faithfulness difference (percentage points)'),
'CN':dict(title='不同子组的保真性差异',a='(a) Full 与蕴含优先（MaxH）',b='(b) Full 与直接润色（DP）',ac='跨轮次探索性比较',bc='同轮次探索性比较',reg='草稿类型（各 n=120）',dis='学科（各 n=60）',polished='润色草稿',outline='提纲草稿',econ='经济与金融',cs='计算机科学',bio='临床生物医学',stat='统计与工程',axis='保真率差异（百分点）')}
for lang,l in L.items():
 f=Fig(H,l['title'],lang)
 bb=[(115,264),(290,439)]
 for i,k,sub in [(0,'a','ac'),(1,'b','bc')]:
  f.text(bb[i][0],13,l[k],'panel')
  f.text(bb[i][0],27,l[sub],'small',color='muted')
 f.line(277,5,277,147,'grid')
 f.text(5,38,l['reg'],'small',bold=True,color='muted')
 f.text(5,78,l['dis'],'small',bold=True,color='muted')
 f.line(5,69,446,69,'grid')
 def xp(v,b):return b[0]+(v+10)/50*(b[1]-b[0])
 for b in bb:
  for t in [-10,0,10,20,30,40]:
   x=xp(t,b);f.line(x,35,x,139,'axis' if t==0 else 'grid')
   f.text(x,151,f'+{t}' if t>0 else (f'−{abs(t)}' if t<0 else '0'),'tick',anchor='middle')
  f.line(b[0],139,b[1],139,'axis')
 for y,(k,m,a,z,m2,a2,z2) in zip([49,62,88,101,114,127],data):
  f.text(5,y+3,l[k],bold=k in ('polished','outline'))
  for j,(m,a,z) in enumerate([(m,a,z),(m2,a2,z2)]):
   b=bb[j]; c='teal' if j==0 else 'amber'
   f.group(stratum=k,comparator='MaxH' if j==0 else 'DP',estimate=m,low=a,high=z)
   f.line(xp(a,b),y,xp(z,b),y,'mark',c)
   for t in [a,z]: f.line(xp(t,b),y-2.5,xp(t,b),y+2.5,'mark',c)
   f.dot(xp(m,b),y,2.4,c,'circle' if j==0 else 'square')
   f.end()
 f.text((bb[0][0]+bb[1][1])/2,160,l['axis'],'small',anchor='middle')
 f.export(D/f'Fig6_Subgroups_{lang}')

