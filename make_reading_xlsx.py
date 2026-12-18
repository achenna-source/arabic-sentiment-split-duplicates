# -*- coding: utf-8 -*-
"""Turn the blind reading sheets of kernel A (sheet_L5u.tsv, sheet_A4u.tsv) into one Excel workbook for the author.

The key (sheet_key.json) is NOT copied into the workbook: the reading stays blind.
Usage: python make_reading_xlsx.py results/ka lecture/feuille_lecture.xlsx
"""
import csv
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

INSTRUCTIONS = [
    "Lecture en aveugle des paires de textes (protocole principal, section 10).",
    "",
    "Pour chaque ligne, une seule question : les deux textes sont-ils le même texte, à des retouches près ?",
    "Répondre dans la colonne « réponse » par : oui, non ou douteux.",
    "",
    "« À des retouches près » : mêmes phrases, avec au plus des ajouts, suppressions ou changements mineurs",
    "(ponctuation, émojis, un mot ajouté ou retiré, une faute corrigée, un hashtag ou une mention en plus).",
    "Deux textes différents qui disent la même chose avec d'autres mots : non.",
    "En cas d'hésitation réelle : douteux (compté comme « non » dans l'analyse).",
    "",
    "Ne pas chercher à deviner l'étiquette ni la source : elles sont masquées exprès.",
    "Les lignes sont mélangées. Merci de ne rien modifier d'autre que la colonne « réponse ».",
]


def main(src, dst):
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Consignes"
    for r, line in enumerate(INSTRUCTIONS, 1):
        ws0.cell(row=r, column=1, value=line)
    ws0.column_dimensions["A"].width = 110
    ws0["A1"].font = Font(bold=True, size=13)
    head_fill = PatternFill("solid", fgColor="2F4F4F")
    for code in ("L5u", "A4u"):
        path = os.path.join(src, "sheet_%s.tsv" % code)
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh, delimiter="\t"))
        ws = wb.create_sheet("Banc %s" % ("LABR" if code == "L5u" else "ASTD"))
        ws.sheet_view.rightToLeft = True
        header = ["id", "texte 1", "texte 2", "réponse"]
        ws.append(header)
        for c in range(1, 5):
            cell = ws.cell(row=1, column=c)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = head_fill
            cell.alignment = Alignment(horizontal="center")
        for r in rows[1:]:
            ws.append([r[0], r[1], r[2], ""])
        n = len(rows) - 1
        for row in ws.iter_rows(min_row=2, max_row=n + 1):
            for cell in row[1:3]:
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="right", readingOrder=2)
            row[0].alignment = Alignment(vertical="top")
            row[3].alignment = Alignment(vertical="top", horizontal="center")
        ws.column_dimensions["A"].width = 11
        ws.column_dimensions["B"].width = 70
        ws.column_dimensions["C"].width = 70
        ws.column_dimensions["D"].width = 12
        dv = DataValidation(type="list", formula1='"oui,non,douteux"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add("D2:D%d" % (n + 1))
        ws.freeze_panes = "A2"
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    wb.properties.creator = "Abdelbassette Chenna"
    wb.save(dst)
    print("written", dst)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "ka"),
         sys.argv[2] if len(sys.argv) > 2 else os.path.join("lecture", "feuille_lecture.xlsx"))
