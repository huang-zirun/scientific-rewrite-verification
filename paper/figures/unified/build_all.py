from pathlib import Path
from shutil import copy2
import subprocess, sys
from aclfig_style import manifest
D=Path(__file__).resolve().parent
manifest(D/'style_manifest.json')
for n in range(1,7):
 subprocess.run([sys.executable,'-B',str(D/f'fig{n}.py')],check=True)
subprocess.run([sys.executable,'-B',str(D/'figA1.py')],check=True)
subprocess.run([sys.executable,'-B',str(D/'render_figures.py')],check=True)
if '--install' in sys.argv:
 files=[('Fig1_Claim_scope_publication','fig1_claim_scope'),('Fig2_Publication','fig2_three_tier_pipeline'),('Fig3_Claims_v3','same_numbers'),('Fig4_Verification','fig4_verification_analysis'),('Fig5_Editorial','editorial_gap'),('Fig6_Subgroups','paired_intervals'),('FigA1_Diagnostics','fig_tradeoff_diagnostics')]
 for src,dst in files:
  for lang in ('EN','CN'):
   for ext in ('svg','pdf'):
    copy2(D/f'{src}_{lang}.{ext}',D.parent/(dst+('_CN' if lang=='CN' else '')+'.'+ext))
