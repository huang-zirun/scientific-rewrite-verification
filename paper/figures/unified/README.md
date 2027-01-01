# ACL figure design system

All six bilingual figures use the same physical-size and visual standards defined in aclfig_style.py and style_manifest.json, adapted from the ACLPUB formatting guide (https://acl-org.github.io/ACLPUB/formatting.html). Fig. 1 is 7.7 cm wide; Figs. 2--6 are 16 cm wide. Main labels, panel titles, line weights, muted semantic colors, legends and PDF rendering are coordinated by the common style module. Each figure retains data and geometry across languages. Labels are intended to be read at actual A4 print size; do not scale the figures to tiny text to fit the page limit.

Run python3 -B build_all.py to generate editable SVGs and vector PDFs in this directory. The renderer uses the installed Google Chrome executable on macOS. Pass --install only when you have reviewed the rendered outputs and intend to replace the figures in the manuscript. SVG text, shapes and paths remain editable; no diagrams embed a raster image.

Figures 4 and 5 follow the revised scientific narrative (verification and edit extent, then faithfulness and editorial gains). All aggregate values are the recorded data or descriptive paired analyses reported in the manuscript.
