"""Appendix A1 alternative: diagnostic-only design.

Panel a: exact currently reported Stage-2 dev checkpoint measurements from
tab:verifier_conv (unidirectional, 749 valid / 750 corrupt pairs).
Panel b: exact full 4,962-score cache-audited natural sweep + dev point. This does not establish cross-protocol
comparability. No manuscript modification.
"""
from pathlib import Path
from aclfig_style import Fig
D=Path(__file__).parent
H=169
steps=[0,100,200,400,600,788]
valid=[80.4,97.1,98.9,99.3,98.7,98.8]
reject=[87.6,90.4,93.5,96.1,98.5,98.7]
auroc=[.913,.982,.993,.998,.998,.998]
th=[.50,.80,.90,.95,.98,.985,.99]
rc=[71,88,108,128,187,238,714]
fc=[33,42,49,53,98,130,811]
rec=[100*k/1642 for k in rc]
fr=[100*k/3320 for k in fc]
for lang in ['EN','CN']:
 l=(
 {'title':'Development validation and candidate diagnostics','a':'(a) Development validation','b':'(b) Entailment diagnostics','valid':'Valid revision accepted','reject':'Corrupted revision rejected','rate':'Rate (%)','step':'Training step','dev':'Development pairs (AUROC 0.998)','nat':'Generated sweep (AUROC 0.637)','y':'Unfaithful recall (%)','x':'Faithful false rejection (%)'}
 if lang=='EN' else
 {'title':'开发集验证与候选诊断','a':'(a) 开发集验证','b':'(b) 蕴含诊断','valid':'有效改写接受率','reject':'错误改写拒绝率','rate':'比例 (%)','step':'训练步数','dev':'开发集文本对 (AUROC 0.998)','nat':'生成候选扫描 (AUROC 0.637)','y':'不保真召回率 (%)','x':'保真误拒率 (%)'})
 f=Fig(H,l['title'],lang)
 f.line(229,4,229,163,'grid')
 f.text(5,13,l['a'],'panel');f.text(235,13,l['b'],'panel')
 f.line(5,24,14,24,'mark','teal');f.dot(9.5,24,2,'teal')
 f.text(18,27,l['valid'],'small',color='teal')
 f.line(5,37,14,37,'mark','amber',True);f.dot(9.5,37,2,'amber','square')
 f.text(18,40,l['reject'],'small',color='amber')
 # A line chart with explicitly labelled 75–100% range (not a truncated bar chart).
 x0,x1,yt,yb=29,217,56,139
 def xp(v):return x0+(x1-x0)*v/788
 def yp(v):return yb-(yb-yt)*(v-75)/25
 f.text(x0,50,l['rate'],'small')
 for t in [75,80,85,90,95,100]:
  y=yp(t);f.line(x0,y,x1,y,'grid' if t!=75 else 'axis');f.text(x0-4,y+2.8,t,'tick',anchor='end')
 f.line(x0,yt,x0,yb,'axis')
 for t in steps:
  x=xp(t);f.line(x,yb,x,yb+2,'axis');f.text(x,yb+11,t,'tick',anchor='middle')
 f.poly([(xp(s),yp(v)) for s,v in zip(steps,valid)],'teal')
 f.poly([(xp(s),yp(v)) for s,v in zip(steps,reject)],'amber',True)
 for s,v,r,a in zip(steps,valid,reject,auroc):
  f.group(step=s,valid_accept=v,error_reject=r,auroc=a)
  f.dot(xp(s),yp(v),2.2,'teal')
  f.dot(xp(s),yp(r),2.0,'amber','square')
  f.end()
 f.text(x1-3,yp(98.8)+13,'98.8 / 98.7%','small',bold=True,anchor='end')
 f.text((x0+x1)/2,166,l['step'],'small',anchor='middle')
 # B keeps different protocols visually separate; raw natural precision pending.
 f.dot(239,24,2.3,'teal','square');f.text(245,27,l['dev'],'small',color='teal')
 f.line(235,37,244,37,'mark','amber');f.dot(239.5,37,1.8,'amber');f.text(248,40,l['nat'],'small',color='amber')
 x0,x1,yt,yb=259,444,56,139
 def xx(v):return x0+(x1-x0)*v/30
 def yy(v):return yb-(yb-yt)*v/100
 for t in [0,25,50,75,100]:
  y=yy(t);f.line(x0,y,x1,y,'grid' if t else 'axis');f.text(x0-3,y+2.8,t,'tick',anchor='end')
 for t in [0,5,10,15,20,25,30]:
  x=xx(t);f.line(x,yb,x,yb+2,'axis');f.text(x,yb+10,t,'tick',anchor='middle')
 f.line(x0,yt,x0,yb,'axis')
 f.line(xx(0),yy(0),xx(30),yy(30),'grid',dashed=True)
 f.text(x0,50,l['y'],'small')
 f.poly([(xx(a),yy(b)) for a,b in zip(fr,rec)],'amber')
 for t,r,v,nr,nf in zip(th,rec,fr,rc,fc):
  f.group(threshold=t,recall=r,false_rejection=v,recall_count=nr,false_rejection_count=nf,unfaithful_denominator=1642,faithful_denominator=3320)
  f.dot(xx(v),yy(r),1.85,'amber');f.end()
 f.group(protocol='development',false_rejection=1.2,recall=98.7)
 f.dot(xx(1.2),yy(98.7),2.6,'teal','square');f.end()
 f.text(xx(1.2)+6,yy(98.7)+10,'98.7% / 1.2%','small',bold=True,color='teal')
 f.text(xx(fr[-1])-4,yy(rec[-1])-6,'43.5% / 24.4%','small',anchor='end',bold=True,color='amber')
 f.text((x0+x1)/2,166,l['x'],'small',anchor='middle')
 f.export(D/f'FigA1_Diagnostics_{lang}')

