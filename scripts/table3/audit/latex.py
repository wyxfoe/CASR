"""Single-column Table 3. Only the booktabs package is required."""
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import METRICS, require


def render(table):
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablations on Cap Retrieval.}",
        r"\label{tab:cap-retrieval-ablations}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcc@{}}",
        r"\toprule",
        r"Variant & \parbox{5.5em}{\centering Correct Lift (\%)} & \parbox{6.1em}{\centering Task Success (\%)} \\",
        r"\midrule",
    ]
    gaps = False
    for item in table:
        cells = [item[k + "_pct"] or "---" for k in METRICS]
        gaps |= "---" in cells
        rows.append(" & ".join([item["variant"], *cells]) + r" \\")
    rows.extend([r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
                 r"\parbox{\columnwidth}{\raggedright",
                 "The design pairs 3 training seeds across 20 development scenes (60 trials per variant)."])
    if gaps:
        rows.append("A dash indicates incomplete trial or scoring coverage.")
    rows.extend(["}", r"\end{table}"])
    return "\n".join(rows) + "\n"


def check_width(tex, width=240, *, keep=None):
    """Compile generated markup inside a two-column document. Retain proof privately if requested."""
    template = r"""\documentclass[10pt,twocolumn]{article}
\usepackage{booktabs}
\setlength{\columnsep}{18pt}
\setlength{\textwidth}{WIDTHpt}
\hfuzz=0pt
\vfuzz=0pt
\begin{document}
\typeout{AUDITWIDTH=\the\columnwidth}
\input{table3.tex}
\end{document}
"""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) if keep is None else Path(keep)
        if keep is not None:
            folder.mkdir(parents=True, exist_ok=False)
        (folder / "table3.tex").write_text(tex, encoding="utf-8")
        (folder / "check.tex").write_text(template.replace("WIDTHpt", f"{2*width+18}pt"), encoding="utf-8")
        result = subprocess.run(["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                                 "check.tex"], cwd=folder, capture_output=True, text=True, timeout=60)
        require(result.returncode == 0, "pdflatex failed: " + result.stdout[-600:])
        log = (folder / "check.log").read_text(encoding="utf-8", errors="replace")
        require(f"AUDITWIDTH={width}.0pt" in log and (folder / "check.pdf").is_file(),
                "unverified LaTeX column width")
        bad = re.findall(r"Overfull \\[hv]box[^\n]*|Missing character[^\n]*", log)
        require(not bad, f"LaTeX overflow or missing character at {width} pt: {bad}")
        return width
