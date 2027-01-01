from pathlib import Path
from aclfig_style import Fig, C, F, S, W, num
D=Path(__file__).parent
H=170
labels={
'EN':dict(a='(a) Sentence rewriting',b='(b) Paragraph rewriting',ro='Read-only verification',gen='Generator',rule='Rule check',ent='Bidirectional NLI',rev='Sentence review',sel='Selected unit',retry='Resample',retain='Retain source (retry fails)',asm='Assemble',para='Paragraph review',final='Final rule check',out='Revised paragraph',alt='Approved alternative / source',restore='Restore source units'),
'CN':dict(a='(a) 句子改写',b='(b) 段落改写',ro='只读验证',gen='生成器',rule='规则检查',ent='双向蕴含',rev='句子评审',sel='选定句子',retry='重新采样',retain='保留原句（重试失败）',asm='组装段落',para='段落评审',final='最终规则检查',out='改写段落',alt='已通过评审的候选或原句',restore='逐步恢复原句')
}
for lang,L in labels.items():
    f=Fig(H,L['a']+' / '+L['b'],lang)
    f.s.append(f'<defs><marker id="arrow" markerUnits="userSpaceOnUse" markerWidth="3.9" markerHeight="3.6" viewBox="0 0 4 4" refX="3.6" refY="2" orient="auto"><path d="M0 0 L4 2 L0 4 Z" fill="{C["ink"]}"/></marker><marker id="retry" markerUnits="userSpaceOnUse" markerWidth="3.9" markerHeight="3.6" viewBox="0 0 4 4" refX="3.6" refY="2" orient="auto"><path d="M0 0 L4 2 L0 4 Z" fill="{C["amber"]}"/></marker></defs>')
    def txt(x,y,k,kind='label',bold=True,color=None,anchor='middle'):
        f.text(x,y,L[k],kind,anchor,bold,color)
    def box(x,y,w,h,fill='pale_teal',stroke='teal',radius=1.8,dashed=False):
        f.s.append(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{num(radius)}" fill="{C.get(fill,fill)}" stroke="{C.get(stroke,stroke)}" stroke-width="{S["axis"]}"'+(' stroke-dasharray="3 2"' if dashed else '')+'/>')
    def path(d,color='ink',width=None,arrow=False,dash=False):
        f.s.append(f'<path d="{d}" fill="none" stroke="{C.get(color,color)}" stroke-width="{width if width is not None else S["axis"]}" stroke-linecap="round" stroke-linejoin="round"'+(' stroke-dasharray="3 2"' if dash else '')+(f' marker-end="url(#{("retry" if color=="amber" else "arrow")})"' if arrow else '')+'/>')
    def tile(x,y,w=14,h=11,kind='normal'):
        fill,stroke=('teal','teal') if kind=='selected' else ('pale_amber','amber') if kind=='reject' else ('pale_teal','teal')
        box(x,y,w,h,fill,stroke,1.2)
        col='white' if kind=='selected' else '#CBB49F' if kind=='reject' else 'teal'
        path(f'M{num(x+2.6)} {num(y+3.7)} H{num(x+w-2.6)}',col,S['mark'])
        path(f'M{num(x+2.6)} {num(y+7.6)} H{num(x+w-3.9)}',col,S['mark'])
        if kind=='reject':
            path(f'M{num(x+1.6)} {num(y+1.6)} L{num(x+w-1.6)} {num(y+h-1.6)}','amber',S['mark'])
            path(f'M{num(x+1.6)} {num(y+h-1.6)} L{num(x+w-1.6)} {num(y+1.6)}','amber',S['mark'])
    def tiles(cx,y,states,w=14,g=2.4,h=11):
        x=cx-(len(states)*w+(len(states)-1)*g)/2
        for i,k in enumerate(states): tile(x+i*(w+g),y,w,h,k)
    def mod(x,y,w,h,key,states=None,tw=14):
        box(x,y,w,h)
        if states:
            txt(x+w/2,y+12,key)
            tiles(x+w/2,y+h-15,states,tw,2.4,11)
        else:
            txt(x+w/2,y+h/2+3,key)
    # (a) approved sentence architecture, with explicit fallback decision.
    txt(8,13,'a','panel',anchor='start')
    txt(250,19,'ro','panel')
    path('M127 28 V24 H372 V28','teal',S['axis'])
    for x1,x2 in [(33,43),(117,127),(199,209),(285,295),(372,382)]:
        path(f'M{x1} 48 H{x2-1}',arrow=True)
    path('M333.5 65 V77 H80 V66','amber',S['axis'],True,True)
    path('M20.5 57 V91 H297','ink',S['axis'],True)
    path('M357 65 V83','amber',S['axis'],True,True)
    path('M406 91 H414 V66','ink',S['axis'],True)
    box(8,39,25,18,'white')
    f.s.append('<text x="17.3" y="49.8" text-anchor="middle" font-size="10px" font-style="italic">s</text><text x="22.5" y="53.1" text-anchor="middle" font-size="8.5px" font-style="italic">m</text>')
    mod(43,30,74,35,'gen',['normal']*4,14)
    mod(127,30,72,35,'rule',['reject','normal','normal','normal'],13.6)
    mod(209,30,76,35,'ent',['reject','normal','normal'],16)
    mod(295,30,77,35,'rev',['reject','selected'],21)
    mod(382,30,64,35,'sel',['selected'],23)
    box(179,70,55,14,'pale_amber','amber')
    txt(206.5,80,'retry','small',True,'amber')
    box(298,84,108,14)
    txt(352,94.3,'retain','small')
    f.line(7,103,446,103,'grid')
    # (b) same approved paragraph assembly and review.
    txt(8,114,'b','panel',anchor='start')
    for x1,x2 in [(117,131),(221,235),(326,342)]:
        path(f'M{x1} 135 H{x2-1}',arrow=True)
    mod(35,119,82,32,'asm',['normal']*3,18)
    mod(131,123,90,24,'para')
    mod(235,123,91,24,'final')
    box(342,119,104,32)
    txt(394,131,'out')
    box(386,134,19,12,'white','teal',1.3)
    box(382,137,21,12,'white','teal',1.3)
    for yy in (140,143,146):path(f'M385 {yy} H399','teal',S['mark'])
    path('M176 156 V148','amber',S['axis'],True,True)
    path('M290.5 156 V148','amber',S['axis'],True,True)
    box(110,156,132,12,'pale_amber','amber',1.6,True)
    txt(176,165.3,'alt','small',True,'amber')
    box(245,156,91,12,'pale_amber','amber',1.6,True)
    txt(290.5,165.3,'restore','small',True,'amber')
    f.export(D/f'Fig2_Publication_{lang}')
