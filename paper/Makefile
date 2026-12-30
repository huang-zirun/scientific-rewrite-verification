.PHONY: build check check-fast all

CHECKER := preflight/check_submission.py
LEAK_KW ?=

build:
	@rm -f main.aux main.bbl main.blg main.out main.toc main.lof main.lot
	@pdflatex -interaction=nonstopmode main.tex > /tmp/acl2027_build.log 2>&1 \
	  && bibtex main >> /tmp/acl2027_build.log 2>&1 \
	  && pdflatex -interaction=nonstopmode main.tex >> /tmp/acl2027_build.log 2>&1 \
	  && prev_hash=$$(shasum main.aux | awk '{print $$1}'); \
	  for pass in 1 2 3 4; do \
	    pdflatex -interaction=nonstopmode main.tex >> /tmp/acl2027_build.log 2>&1 || exit 1; \
	    cur_hash=$$(shasum main.aux | awk '{print $$1}'); \
	    if [ "$$cur_hash" = "$$prev_hash" ]; then \
	      echo "Build converged after extra pass $$pass -> main.pdf"; \
	      break; \
	    fi; \
	    prev_hash="$$cur_hash"; \
	  done \
	  || (tail -n 40 /tmp/acl2027_build.log; exit 1)

check:
	@python3 $(CHECKER) --paper-dir . --paper-type long --allow-title-colon --full $(if $(LEAK_KW),--leak-keywords $(LEAK_KW),)

check-fast:
	@python3 $(CHECKER) --paper-dir . --paper-type long --allow-title-colon --fast $(if $(LEAK_KW),--leak-keywords $(LEAK_KW),)

all: build check

.PHONY: supplement
supplement: judge_prompts.txt
	@python3 -m zipfile -c anonymous-supplement.zip judge_prompts.txt
