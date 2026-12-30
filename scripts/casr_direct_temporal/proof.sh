#!/usr/bin/env bash
# Optional typesetting check using the reader's existing TeX installation.
# No shell escapes. Never overwrites any article or publication files.
set -euo pipefail
if [[ $# != 2 ]]; then echo "usage: bash proof.sh TABLES FRESH_DIR" >&2; exit 2; fi
src=$(realpath "$1")
mkdir "$2"
cd "$2"
for stem in table3 table3_absolute table3_appendix; do
    cp "$src/$stem.tex" .
    case "$stem" in
        table3) height=71; num=2 ;;
        table3_absolute) height=94; num=3 ;;
        table3_appendix) height=94; num=4 ;;
    esac
    cat > "$stem-proof.tex" <<'TEX'
\documentclass[10pt,twocolumn]{article}
\usepackage{booktabs}
\usepackage[paperwidth=190mm,paperheight=HEIGHTmm,margin=6mm]{geometry}
\pagestyle{empty}
\begin{document}
\setcounter{table}{NUM}
\input{STEM}
\clearpage
\end{document}
TEX
    sed -i "s/HEIGHT/$height/g; s/NUM/$num/g; s/STEM/$stem/g" "$stem-proof.tex"
    pdflatex -halt-on-error -no-shell-escape -interaction=nonstopmode "$stem-proof.tex" > "$stem-proof.stdout"
    if grep -Ei 'overfull|missing character|undefined control|^!' "$stem-proof.log"; then exit 2; fi
    test "$(pdfinfo "$stem-proof.pdf" | awk '/^Pages:/{print $2}')" = 1
    pdftoppm -png -r 160 -singlefile "$stem-proof.pdf" "$stem-proof"
done
