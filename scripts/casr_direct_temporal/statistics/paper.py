"""Generate booktabs and Markdown tables directly from the native trial counts."""
from __future__ import annotations

from .records import POLICY, SEEDS, require


LABELS = {"Long": "Long (1.55 s)", "Spatial Average": "Spatial Average",
          "Short": "Short History (0.80 s)", "Current": "Current Only"}
VARIANTS = ("_SPAVG", "_SHORT", "_CUR")
NAMES = {"_SPAVG": LABELS["Spatial Average"], "_SHORT": LABELS["Short"], "_CUR": LABELS["Current"]}


def one(value, signed=False):
    if value is None:
        return "N/A"
    if abs(value) < .05:
        return "0.0"
    return format(value, "+.1f" if signed else ".1f")


def count(row, metric):
    return f"{row[metric+'_num']}/{row[metric+'_den']}" if row[metric+"_den"] else "N/A"


def interval(row, metric):
    lo, hi = row[metric+"_ci95_low"], row[metric+"_ci95_high"]
    if lo is None or hi is None:
        return "N/A"
    return f"[{one(lo)}, {one(hi)}]"


def delta_rows(absolute, pairs):
    """The cell sign is Variant minus Long. Round only once, after subtraction."""
    lookup = {row["mode"]: row for row in absolute}
    matched = {(r["arms"], r["metric"]): r for r in pairs if r["subset"] == "all" and r["seed"] == "all"}
    for suffix in VARIANTS:
        cells = dict(context=NAMES[suffix])
        for p, policy in POLICY.items():
            m = p + suffix
            for metric, label in (("correct_lift", "lift"), ("success", "sr")):
                field = policy.lower()+"_delta_"+label+"_pp"
                if m not in lookup:
                    cells[field] = None
                    continue
                a, b = lookup[m], lookup[p]
                require(a["n"] == b["n"] == 60, "Incomplete denominator")
                delta = a[label+"_num"] - b[label+"_num"]
                pair = matched[(m+"|"+p, metric)]
                require(pair["difference_n"] == delta and pair["pairs"] == a["n"]
                        and abs(pair["delta_pp"] - 100*delta/a["n"]) < 1e-9, "Table sign disagreement")
                cells[field] = one(100*delta/a["n"], signed=True)
        yield cells


def appendix_rows(absolute, splits):
    per_seed = {(r["mode"], r["seed"]): r for r in splits}
    for row in absolute:
        result = dict(mode=row["mode"], policy=row["policy"], context=row["context"])
        for field in ("lift", "sr", "placement"):
            result[field+"_count"] = count(row, field)
            result[field+"_pct"] = one(row[field+"_pct"])
            result[field+"_ci95_pct"] = interval(row, field)
        for seed in SEEDS:
            r = per_seed[row["mode"], seed]
            for field in ("lift", "sr", "placement"):
                result[f"seed{seed}_{field}"] = count(r, field)
        yield result


def markdown(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |\n"
    return line(headers) + line(["---"]*len(headers)) + "".join(line(row) for row in rows)


def absolute_rows(absolute):
    for r in absolute:
        cells = [r["policy"], LABELS[r["context"]]]
        for metric in ("lift", "sr", "placement"):
            cells.extend([count(r, metric), one(r[metric+"_pct"])])
        yield cells


def table3(delta, historical):
    titles = ["Visual Context"] + [f"{p} Δ{m}" for p in POLICY.values() for m in ("Lift", "SR")]
    lines = [[v if v is not None else "N/A" for v in row.values()] for row in delta]
    note = (" Changes in percentage points relative to each policy with intact spatial features "
            "and 1.55 s of visual history. Each available configuration uses 60 trials, "
            "three training seeds and 20 scenes.")
    extra = " Historical audit only. N/A marks missing conditions." if historical else ""
    md = markdown(titles, lines) + "\nΔ = variant − Long." + note + extra + "\n"
    head = r"""\begin{table*}[t]
    \centering
    \caption{Effect of spatial structure and temporal sampling of visual history on manipulation performance.}
    \label{tab:spatiotemporal_ablation}
    \renewcommand{\arraystretch}{1.18}
    \setlength{\tabcolsep}{3pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
        \toprule
        & \multicolumn{2}{c}{Vision}
        & \multicolumn{2}{c}{Direct}
        & \multicolumn{2}{c}{CASR} \\
        \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
        Visual Context
        & $\Delta$Lift & $\Delta$SR
        & $\Delta$Lift & $\Delta$SR
        & $\Delta$Lift & $\Delta$SR \\
        \midrule
"""
    body = []
    for name, *values in lines:
        tex = name.replace(" s)", r"\,s)")
        cells = ["$"+v+"$" if v != "N/A" else v for v in values]
        body.append("        " + " & ".join([tex] + cells) + r" \\")
    tail = r"""
        \bottomrule
    \end{tabular*}
    \par\smallskip
    \begin{minipage}{\textwidth}
        \footnotesize
        $\Delta$Lift and $\Delta$SR denote changes in correct lift rate and task success rate,
        respectively, measured in percentage points relative to each policy with intact spatial
        features and 1.55\,s of visual history.
        Each configuration is evaluated over 60 trials across three training seeds and 20 scenes."""
    return md, head + "\n".join(body) + tail + extra + "\n" + r"""    \end{minipage}
\end{table*}
"""


def secondary_tex(absolute, appendix):
    spec = "llcccccc" if not appendix else "llccccc"
    caption = ("Absolute correct lift, task success and conditional placement on Ribbed Cap Sorting."
               if not appendix else "Scene-cluster intervals and training-seed outcomes on Ribbed Cap Sorting.")
    label = "tab:spatiotemporal_absolute" if not appendix else "tab:spatiotemporal_seeds"
    head = [r"\begin{table*}[t]", r"    \centering", r"    \footnotesize",
            r"    \caption{" + caption + "}", r"    \label{" + label + "}",
            r"    \setlength{\tabcolsep}{2pt}", r"    \renewcommand{\arraystretch}{1.12}",
            r"    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + spec + "@{}}", r"        \toprule"]
    if appendix:
        title = (r"Policy & Context & Lift [95\% CI] & SR [95\% CI] & Seed 0 & Seed 1 & Seed 2 \\")
        rows = []
        for r in appendix:
            row = [r["policy"], LABELS[r["context"]]]
            for field in ("lift", "sr"):
                row.append(r[field+"_pct"] + " " + r[field+"_ci95_pct"])
            for seed in SEEDS:
                a, b = [r[f"seed{seed}_{f}"].split("/")[0] for f in ("lift", "sr")]
                row.append(a + ", " + b)
            rows.append(row)
        note = (r"Lift and SR are percentages. Each seed cell gives correct lifts and official successes, "
                r"in that order, out of 20 scenes. Pointwise 95\% percentile intervals use 10,000 "
                "resamples of whole scenes, keeping all three training seeds together.")
    else:
        title = (r"Policy & Context & Lift $n/N$ & Lift (\%) & SR $n/N$ & SR (\%) & Place $n/L$ & Place (\%) \\")
        rows = list(absolute_rows(absolute))
        note = (r"Lift and official task success (SR) use all 60 trials per configuration. "
                r"Conditional placement (Place) uses only the $L$ trials with a correct lift. "
                r"Spatial Average retains the 1.55\,s sampling window.")
    head.extend(["        " + title, r"        \midrule"])
    previous = ""
    for row in rows:
        if previous and row[0] != previous:
            head.append(r"        \addlinespace[2pt]")
        previous = row[0]
        row[1] = row[1].replace(" s)", r"\,s)")
        head.append("        " + " & ".join(row) + r" \\")
    return "\n".join(head + [r"        \bottomrule", r"    \end{tabular*}", r"    \par\smallskip",
                             r"    \begin{minipage}{\textwidth}", "        "+note,
                             r"    \end{minipage}", r"\end{table*}", ""])


def render(output, tables, historical):
    absolute = tables["absolute_results"]
    delta = list(delta_rows(absolute, tables["paired_effects"]))
    appendix = list(appendix_rows(absolute, tables["per_seed"]))
    tables.update(table3=delta, table3_appendix=appendix)
    md, tex = table3(delta, historical)
    files = {"table3.md": md, "table3.tex": tex,
             "table3_absolute.tex": secondary_tex(absolute, None),
             "table3_appendix.tex": secondary_tex(absolute, appendix),
             "absolute_results.md": markdown(
                 ["Policy", "Context", "Lift n/N", "Lift %", "SR n/N", "SR %", "Place n/L", "Place %"],
                 absolute_rows(absolute)) + "\nConditional placement uses only correct lifts as its denominator.\n",
             "table3_appendix.md": markdown(list(appendix[0]), [row.values() for row in appendix]) +
             "\nIntervals are scene-cluster 95% percentiles. Seed counts retain their own denominators.\n"}
    for name, text in files.items():
        with (output / name).open("x", encoding="utf-8") as f:
            f.write(text)
