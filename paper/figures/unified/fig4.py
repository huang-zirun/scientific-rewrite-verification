from pathlib import Path
from aclfig_style import Fig, manifest
D=Path(__file__).parent
# Exact threshold counts from full 4,962-score local cache audit, denominator 1,642 critic-unfaithful / 3,320 critic-faithful; main action counts from tab:actions.
H=167
L={
'EN':dict(title='Verification analysis',a='(a) Candidate filtering',b='(b) Threshold sweep',c='(c) Net gains by action',cutoff='Threshold = 0.50',base='Stage 1 survivors',passed='Passed',rejected='Rejected',verdict='Critic verdicts (n=104)',unfaith='Unfaithful',faith='Faithful',recall='Unfaithful recall',fpr='Faithful false rejection',rate='Rate (%)',sel='Selection only',retry='Retry or swap',fall='Any fallback',obs='Full − MaxH (cross-wave)',total='Total: +39'),
'CN':dict(title='验证过程分析',a='(a) 候选筛选',b='(b) 阈值权衡',c='(c) 按操作分析净增益',cutoff='阈值 = 0.50',base='第一阶段通过',passed='通过',rejected='拒绝',verdict='评判器判定（n=104）',unfaith='不保真',faith='保真',recall='不保真召回率',fpr='保真误拒率',rate='比例（%）',sel='仅选择',retry='重试或替换',fall='任何原文回退',obs='Full − MaxH（跨轮次）',total='总净增益：+39')}
for lang,l in L.items():
 f=Fig(H,l['title'],lang)
 for x in [136.5,306.5]: f.line(x,5,x,160,'grid')
 f.text(5,13,l['a'],'panel')
 f.text(142,13,l['b'],'panel')
 f.text(312,13,l['c'],'panel')
 # (a) Proportionate survivor bar; normalized rejected stratum below.
 x=5;w=125
 f.text(x,29,l['cutoff'],'small',color='muted')
 f.text(x,46,l['base'])
 f.text(x+w,46,'4,962',bold=True,anchor='end')
 p=w*4858/4962
 f.rect(x,51,p,18,'pale_teal','teal')
 f.rect(x+p,51,w-p,18,'amber','amber')
 f.text(x+4,63,l['passed']+' 4,858',bold=True,color='teal')
 f.line(x+p+(w-p)/2,69,x+p+(w-p)/2,75,'outline','amber')
 f.text(x+w-2,84,l['rejected']+' 104 (2.1%)','small',anchor='end',color='amber',bold=True)
 f.line(x,92,x+w,92,'grid')
 f.text(x,104,l['verdict'],'label',bold=True)
 p=w*71/104
 f.rect(x,109,p,24,'pale_amber','amber')
 f.rect(x+p,109,w-p,24,'pale_teal','teal')
 for xx,n,pc,col in [(x+p/2,71,'68.3%','amber'),(x+p+(w-p)/2,33,'31.7%','teal')]:
  f.text(xx,119,n,anchor='middle',bold=True,color=col)
  f.text(xx,129,pc,'tick',anchor='middle',color=col)
 f.text(x+p/2,146,l['unfaith'],'small',anchor='middle',color='amber')
 f.text(x+p+(w-p)/2,146,l['faith'],'small',anchor='middle',color='teal')
 # (b) Discrete ordered thresholds (NOT a continuous equally spaced threshold axis).
 # legend deliberately top-aligned directly under heading
 f.line(143,27,154,27,'mark','amber');f.dot(148.5,27,1.85,'amber')
 f.text(158,30,l['recall']+' (%)','small',color='amber')
 f.line(143,40,154,40,'mark','teal',True);f.dot(148.5,40,1.85,'teal','square')
 f.text(158,43,l['fpr']+' (%)','small',color='teal')
 # at 9-pt body and 8.5-pt ticks use actual shared numeric rate scale 0–50.
 x0,x1,yt,yb=159,294,52,137
 def yy(v):return yb-(yb-yt)*v/50
 for t in range(0,51,10):
  y=yy(t);f.line(x0,y,x1,y,'grid' if t else 'axis')
  f.text(x0-3,y+2.8,t,'tick',anchor='end')
 f.line(x0,yt,x0,yb,'axis')
 th=['0.50','0.80','0.90','0.95','0.98','0.985','0.99']
 rc=[71,88,108,128,187,238,714]
 fc=[33,42,49,53,98,130,811]
 rec=[100*k/1642 for k in rc]
 false=[100*k/3320 for k in fc]
 xx=[x0+1+(x1-x0-2)*i/6 for i in range(7)]
 for x,t in zip(xx,th):
  f.line(x,yb,x,yb+2,'axis')
  # Complete threshold series, shown as ordered discrete settings.
  f.text(x,yb+12,t,'tick',anchor='middle')
 f.poly(list(zip(xx,map(yy,rec))),'amber')
 f.poly(list(zip(xx,map(yy,false))),'teal',True)
 for x,t,r,v,nr,nf in zip(xx,th,rec,false,rc,fc):
  f.group(threshold=t,recall=r,false_rejection=v,recall_count=nr,false_rejection_count=nf,unfaithful_denominator=1642,faithful_denominator=3320)
  f.dot(x,yy(r),1.9,'amber')
  f.dot(x,yy(v),1.9,'teal','square')
  f.end()
 f.text((x0+x1)/2,162,'Threshold' if lang=='EN' else '阈值','small',anchor='middle')
 # unit as direct label, avoids separate legend
 # Rate unit appears in direct legend labels.
 # (c) Net faithful draft counts, true shared axis 0–30.
 f.text(312,29,l['obs'],'small',color='muted')
 bx,br=313,435
 def xp(v):return bx+(br-bx)*v/30
 for t in [0,10,20,30]:
  x=xp(t);f.line(x,43,x,139,'grid' if t else 'axis')
  f.text(x,151,t,'tick',anchor='middle')
 for y,val,n,k in [(49,5,118,'sel'),(81,6,32,'retry'),(113,28,90,'fall')]:
  # labels backed by white, bars geometry does not change
  f.rect(bx+0.4,y-7,br-bx-0.8,9,'white')
  f.text(bx+1,y,l[k],bold=True)
  f.text(br,y,f'n={n}','small',anchor='end',color='muted')
  f.group(action=k,n=n,net_gain=val)
  f.rect(bx,y+4,xp(val)-bx,13,'teal' if k=='fall' else 'pale_teal','teal')
  f.text(xp(val)+3,y+14,f'+{val}',bold=True,color='teal')
  f.end()
 f.line(bx,139,br,139,'axis')
 f.text(bx,162,l['total'],bold=True,color='teal')
 f.export(D/f'Fig4_Verification_{lang}')
manifest(D/'style_manifest.json')

