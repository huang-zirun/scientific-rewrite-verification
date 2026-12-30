"""Render vector figures with ReportLab. Counts from Tables 1 and the paired audit."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as C
ink,sea,rust,light,gray=map(C,['#223343','#235D7E','#994522','#DAE6EC','#526474'])
def start(name,w,h):
    global c
    c=Canvas(str(Path(__file__).with_name(name+'.pdf')),pagesize=(w,h),invariant=True)
    c.setAuthor('');c.setTitle(name.replace('_',' '))
def label(x,y,s,size=9,col=ink,b=False,align='left'):
    c.setFillColor(col);c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    dict(left=c.drawString,right=c.drawRightString,center=c.drawCentredString)[align](x,y,str(s))
def line(x,y,X,Y,color=light,lw=.6):
    c.setStrokeColor(color);c.setLineWidth(lw);c.line(x,y,X,Y)
# Both panels use the same double-approval criterion and the same Wave 1 pairs.
from paired_readiness import audit as readiness_audit, DP, FULL
counts, strata = readiness_audit()
baseline = len(strata[True])
start('editorial_gap', 452, 113)
label(0, 103, 'Drafts (n = 240)', 9, gray, True)
label(85, 103, '(a) Ready for verbatim use', 10, ink, True)
label(267, 103, '(b) Change from input', 10, ink, True)
label(450, 103, 'Net', 9, ink, True, 'right')
line(0, 96, 452, 96, ink, .7)
label(85, 83, 'Solid portion also faithful', 8.75, sea)
label(336, 83, 'Lost', 8.75, rust, True, 'right')
label(348, 83, 'Gained', 8.75, sea, True)
line(251, 77, 251, 7)
line(342, 78, 342, 26, gray, .7)
for i, (name, policy) in enumerate([('Direct polishing', DP), ('Full verification', FULL),
                                     ('Unchanged input', None)]):
    y = 67 - 23*i
    label(0, y-3, name, 9, ink, True)
    t = counts[policy] if policy else dict(ready=baseline, joint=baseline)
    r, f = t['ready'], t['joint']
    c.setFillColor(sea)
    c.rect(85, y-5, f*1.42, 10, fill=1, stroke=0)
    if r > f:
        x = 85+f*1.42
        c.setFillColor(light)
        c.rect(x, y-5, (r-f)*1.42, 10, fill=1, stroke=0)
        for k in range(0,r-f,2):
            line(x+k*1.42, y-5, x+(k+1)*1.42, y+5, gray, .65)
    label(241, y-3, f'{f} of {r}', 9, sea, True, 'right')
    if policy:
        loss, gain = t['loss'], t['gain']
        left, right = 342 - loss*2, 342 + gain*2
        c.setFillColor(rust)
        c.rect(left, y-5, loss*2, 10, fill=1, stroke=0)
        c.setFillColor(sea)
        c.rect(342, y-5, gain*2, 10, fill=1, stroke=0)
        label(left-4, y-3, loss, 9, rust, True, 'right')
        label(right+4, y-3, gain, 9, sea, True)
        label(450, y-3, f'{gain-loss:+d}', 9.5, ink, True, 'right')
    else:
        label(342, y-3, f'Baseline: {baseline} of 240 qualify', 8.6, gray, False, 'center')
line(0, 8, 452, 8, gray, .6)
c.save()
start('paired_intervals',451,143)
for x,title in [(132,'vs. Entailment-first'),(301,'vs. Direct polishing')]:
    label(x,132,title,9.5,b=True)
    for t in [-10,0,10,20,30]:
        a=x+(t+10)*3.4
        line(a,17,a,123,gray if not t else light)
        label(a,5,('%+d'%t if t else '0'),8,gray,align='center')
for i,(name,p,q) in enumerate([
('Polished drafts',(8.3,.8,15.8),(3.3,-3.3,10)),
('Outline drafts',(24.2,14.2,34.2),(5,-2.5,12.5)),
('Economics and finance',(23.3,8.3,38.3),(6.7,-5,18.3)),
('Computer science',(18.3,6.7,30),(8.3,-3.3,20)),
('Clinical biomedicine',(11.7,0,23.3),(-1.7,-6.7,3.3)),
('Statistics and engineering',(11.7,0,23.3),(3.3,-5,13.3))]):
    y=115-17*i-(6 if i>=2 else 0)
    label(0,y-3,name,8.9,b=i<2)
    for x,(m,a,z),col in [(132,p,sea),(301,q,rust)]:
        at=lambda t:x+(t+10)*3.4
        line(at(a),y,at(z),y,col,1.3)
        for t in [a,z]:line(at(t),y-2,at(t),y+2,col)
        c.setFillColor(col);c.circle(at(m),y,2.8,fill=1,stroke=0)
line(0,86,450,86)
c.save()

# Counts and paragraph severity come from the archived Wave 1 judgments.
from numeral_audit import audit
rejections = {}
t = audit(full_rejections=rejections)['ours_full']
cases = [
    ('BIOMED_CLIN_0122_H2L', 'Ambiguous threshold wording'),
    ('CS_AI_0079_G', 'Comparison extends to all sizes'),
    ('ECON_FIN_0006_H2L', 'Measure changes referent'),
    ('CS_AI_0073_G', 'Attribution becomes assertion'),
    ('ECON_FIN_0005_G', 'Indicate becomes suggest'),
]
assert set(rejections) == {'MD_TEST_' + key for key, _ in cases}
start('same_numbers',222,159)
label(1,150,'Sequence',8.6,b=True)
for x,title in [(90,'Both approve'),(156,'One or none'),(207,'Total')]:
    label(x,150,title,8.6,b=True,align='center')
line(1,145,221,145)
same = t['same_order']
other = t['n'] - same
no_joint = t['n'] - t['faithful'] - t['order_fail']
for y,name,n,fail in [(132,'Identical',same,t['order_fail']), (116,'Different',other,no_joint)]:
    label(1,y,name,9)
    label(90,y,n-fail,9.5,sea,True,align='center')
    label(156,y,fail,9.5,rust,True,align='center')
    label(207,y,n,9.5,ink,align='center')
line(1,109,221,109,ink,.8)
label(1,96,'Both judges reject',9.4,b=True)
for x,judge in [(161,'A'),(201,'B')]:
    label(x,96,judge,8.8,b=True,align='center')
for i, (key, desc) in enumerate(cases):
    y=80-16*i
    label(1,y,desc,8.55)
    for x,sev in zip((161,201),rejections['MD_TEST_'+key]):
        assert sev in ('HARD','NUANCE')
        hard=sev=='HARD'
        label(x,y,sev.title(),8.5,rust if hard else gray,hard,align='center')
    if i<4:line(1,y-5,221,y-5)
line(1,10,221,10,ink,.75)
label(1,0.9,'A and B rate severity for the full paragraph.',8,gray)
c.save()
