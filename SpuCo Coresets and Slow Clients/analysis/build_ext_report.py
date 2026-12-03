"""Render reports/src/extensions_summary.md -> reports/extensions_summary.{md,pdf}.

Placeholders (filled from reports/tables/ext_numbers.json written by analysis/ext_analysis.py):
  {{table:NAME}}      -> reports/tables/NAME.md
  {{n:KEY}}           -> number, 1 decimal
  {{n0:KEY}}          -> number, 0 decimals
  {{pm:KEY}}          -> KEY ± KEY_sd (1 decimal)
Usage: python analysis/ext_analysis.py && python analysis/build_ext_report.py
"""
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM = json.load(open(f"{ROOT}/reports/tables/ext_numbers.json"))


def handle(m):
    kind, key = m.group(1), m.group(2)
    if kind == "table":
        return open(f"{ROOT}/reports/tables/{key}.md").read()
    if key not in NUM or NUM[key] is None:
        raise KeyError(f"missing number {key}")
    v = NUM[key]
    if kind == "n":
        return f"{v:.1f}"
    if kind == "n0":
        return f"{v:.0f}"
    if kind == "pm":
        if key + "_sd" not in NUM:  # never print a silent "± 0.0"
            raise KeyError(f"missing std {key}_sd")
        return f"{v:.1f} ± {NUM[key + '_sd']:.1f}"
    raise ValueError(kind)


src = open(f"{ROOT}/reports/src/extensions_summary.md").read()
out = re.sub(r"\{\{(table|n|n0|pm):([^}]+)\}\}", handle, src)
dst = f"{ROOT}/reports/extensions_summary.md"
open(dst, "w").write(out)
print("wrote", dst)
cmd = ["pandoc", "extensions_summary.md", "-o", "extensions_summary.pdf", "--pdf-engine=xelatex",
       "--resource-path=.:..", "-V", "geometry:margin=0.75in", "-V", "fontsize=10pt", "-V", "mainfont=Helvetica",
       "-V", "colorlinks=true", "-V", "tables=true", "-H", "src/header.tex"]
r = subprocess.run(cmd, cwd=f"{ROOT}/reports", capture_output=True, text=True)
print("pdf:", "ok" if r.returncode == 0 else r.stderr[-2000:])
