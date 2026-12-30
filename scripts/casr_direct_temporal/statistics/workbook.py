"""Write a deterministic, filterable Excel workbook with the standard library."""
from __future__ import annotations

from math import isfinite
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


NS = "http://schemas.openxmlformats.org/"
MAIN = NS + "spreadsheetml/2006/main"
REL = NS + "officeDocument/2006/relationships"
PKG = NS + "package/2006/relationships"
MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml."
HEADER = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
ORDER = (
    "table3", "absolute_results", "table3_appendix", "per_seed", "stage_metrics",
    "paired_effects", "interaction_effects", "seed_directions", "paired_lifts",
    "paired_outcomes", "per_scene", "bootstrap_summary", "hardware_summary",
    "reset_comparison", "reset_pairs", "failure_stages",
)


def column(i):
    text = ""
    while i:
        i, remainder = divmod(i - 1, 26)
        text = chr(65 + remainder) + text
    return text


def style():
    return f'''<styleSheet xmlns="{MAIN}">
<numFmts count="3">
<numFmt numFmtId="164" formatCode="0.0"/>
<numFmt numFmtId="165" formatCode="+0.0;-0.0;0.0"/>
<numFmt numFmtId="166" formatCode="0.000000"/>
</numFmts>
<fonts count="2">
<font><sz val="10"/><color rgb="FF192F43"/><name val="Calibri"/></font>
<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
</fonts>
<fills count="4">
<fill><patternFill patternType="none"/></fill>
<fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF1F435D"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFEAF3FA"/><bgColor indexed="64"/></patternFill></fill>
</fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="9">''' + "".join(
        f'<xf numFmtId="{fmt}" fontId="{font}" fillId="{fill}" borderId="0" xfId="0" '
        'applyFont="1" applyFill="1" applyNumberFormat="1" applyAlignment="1">'
        f'<alignment vertical="center" wrapText="{wrap}"/></xf>'
        for font, fill, fmt, wrap in ([(0, 0, 0, 0), (1, 2, 0, 1), (0, 3, 0, 0)]
                                     + [(0, f, n, 0) for n in (164, 165, 166) for f in (0, 3)])
    ) + ('</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/>'
         '</cellStyles></styleSheet>')


def sheet(name, rows):
    fields = list(rows[0])
    span = "A1:" + column(len(fields)) + str(len(rows)+1)
    parts = [f'<worksheet xmlns="{MAIN}"><dimension ref="{span}"/>',
             '<sheetViews><sheetView showGridLines="0" workbookViewId="0">'
             '<pane xSplit="1" ySplit="1" topLeftCell="B2" activePane="bottomRight" state="frozen"/>'
             '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="16"/><cols>']
    for i, field in enumerate(fields, 1):
        width = max(13, min(52, max(len(field), max(len(str(r[field])) for r in rows)) + 5))
        parts.append(f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>')
    parts.append("</cols><sheetData>")
    for j, row in enumerate([dict(zip(fields, fields)), *rows], 1):
        parts.append(f'<row r="{j}" ht="{30 if j == 1 else 16}" customHeight="1">')
        for i, field in enumerate(fields, 1):
            v = row[field]
            ref = column(i) + str(j)
            stripe = j % 2
            cell_style = 1 if j == 1 else 2*stripe
            if v is None:
                v = "N/A"
            if j > 1 and name == "table3" and field.endswith("_pp") and v != "N/A":
                v = float(v)
                cell_style = 5 + stripe
            elif j > 1 and name == "table3_appendix" and field.endswith("_pct") and "_ci95_" not in field and v != "N/A":
                v = float(v)
                cell_style = 3 + stripe
            elif isinstance(v, float):
                cell_style = (3 if name == "absolute_results" else 7) + stripe
            if isinstance(v, (int, float)) and isfinite(v):
                parts.append(f'<c r="{ref}" t="n" s="{cell_style}"><v>{v}</v></c>')
            else:
                parts.append(f'<c r="{ref}" t="inlineStr" s="{cell_style}"><is><t>{escape(str(v))}</t></is></c>')
        parts.append("</row>")
    parts.append(f'</sheetData><autoFilter ref="{span}"/></worksheet>')
    return "".join(parts)


def workbook(path, tables):
    names = [k for k in ORDER if k in tables]
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        def add(file, body):
            info = ZipInfo(file, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, (HEADER + body).encode())

        add("_rels/.rels", f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" '
            f'Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        content = [f'<Types xmlns="{NS}package/2006/content-types">',
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
                   '<Default Extension="xml" ContentType="application/xml"/>',
                   f'<Override PartName="/xl/workbook.xml" ContentType="{MIME}sheet.main+xml"/>',
                   f'<Override PartName="/xl/styles.xml" ContentType="{MIME}styles+xml"/>']
        links, items = [f'<Relationships xmlns="{PKG}">'], []
        for i, name in enumerate(names, 1):
            part = f"worksheets/sheet{i}.xml"
            content.append(f'<Override PartName="/xl/{part}" ContentType="{MIME}worksheet+xml"/>')
            links.append(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="{part}"/>')
            items.append(f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>')
            add("xl/"+part, sheet(name, tables[name]))
        links.append(f'<Relationship Id="rId{len(names)+1}" Type="{REL}/styles" Target="styles.xml"/>')
        add("xl/styles.xml", style())
        add("[Content_Types].xml", "".join(content) + "</Types>")
        add("xl/_rels/workbook.xml.rels", "".join(links) + "</Relationships>")
        add("xl/workbook.xml", f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><bookViews><workbookView/>'
            '</bookViews><sheets>'+"".join(items)+"</sheets></workbook>")
