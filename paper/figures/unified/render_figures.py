#!/usr/bin/env python3
"""Render a set of HTML wrappers from aclfig_style.Fig into vector PDFs.

Usage: python3 -B render_figures.py [file.html ...]
Default is all Fig*.html in this directory. No network is needed.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess, sys, re, xml.etree.ElementTree as ET
CHROME='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
D=Path(__file__).resolve().parent
paths=[Path(p).resolve() for p in sys.argv[1:]] or sorted(D.glob('Fig*.html'))
with TemporaryDirectory(prefix='aclfig-chrome-') as profile:
 for p in paths:
  dst=p.with_suffix('.pdf')
  subprocess.run([CHROME,'--headless','--disable-gpu','--no-first-run','--no-default-browser-check',
   '--no-pdf-header-footer',f'--user-data-dir={profile}',f'--print-to-pdf={dst}',p.as_uri()],
   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  pdf=dst.read_bytes()
  assert not re.search(rb'/Subtype\s*/Image\b',pdf), f'Raster object in {dst}'
  svg=p.with_suffix('.svg')
  root=ET.parse(svg).getroot()
  ns='{http://www.w3.org/2000/svg}'
  assert not root.findall('.//'+ns+'image'),f'Embedded image in {svg}'
  print(svg.name,root.get('width'),root.get('height'),'->',dst.name,'vector only')

