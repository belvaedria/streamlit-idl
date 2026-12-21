"""Ekspor Excel untuk tombol unduh di halaman Ringkasan."""
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from segmentation import NAMES

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
NAVY = "19345C"
BLUE = "305AEA"


def _header(sheet, row, titles, widths):
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.row_dimensions[row].height = 36
    for col, (title, width) in enumerate(zip(titles, widths), 1):
        cell = sheet.cell(row, col, title)
        sheet.column_dimensions[cell.column_letter].width = width
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _customers(sheet, raw, models, segments, info):
    sheet.title = "Pelanggan"
    sheet.sheet_properties.tabColor = BLUE
    sheet.sheet_view.zoomScale = 85
    sheet.freeze_panes = "B2"
    sheet.print_title_rows = "1:1"
    titles = ["ID Pelanggan", "Hari sejak belanja terakhir", "Jumlah transaksi", "Total belanja (£)"]
    widths = [18, 20, 17, 21]
    for key in models:
        titles.extend([f"Cluster {NAMES[key]}", f"Segmen {NAMES[key]}", f"Status {NAMES[key]}"])
        widths.extend([22, 32, 22])
    _header(sheet, 1, titles, widths)

    noise_column = titles.index("Cluster DBSCAN") + 1 if "dbscan" in models else None
    for i, (customer_id, days, orders, amount) in enumerate(raw.itertuples(name=None)):
        values = [customer_id, days, orders, round(amount, 2)]
        for key, model in models.items():
            label = int(model.labels_[i])
            values.extend([label, segments[key][label]["name"], info[key]["status"]])
        sheet.append(values)
        sheet.cell(i + 2, 4).number_format = '"£"#,##0.00'
        if noise_column:
            sheet.cell(i + 2, noise_column).number_format = '0;[Red]"-1 (noise)";0'

    table = Table(displayName="SegmenPelanggan", ref=f"A1:{get_column_letter(len(titles))}{len(raw)+1}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)


def _comparison(sheet, models, info, scores, same_sample):
    sheet.sheet_properties.tabColor = "0BAA97"

    def banner(row, text, background, foreground, size=11):
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        cell = sheet.cell(row, 1, text)
        cell.fill = PatternFill("solid", fgColor=background)
        cell.font = Font(name="Calibri", size=size, bold=size > 11, color=foreground)
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        sheet.row_dimensions[row].height = 34

    banner(1, "Perbandingan algoritma", NAVY, "FFFFFF", 16)
    note = ("Sampel sama aktif. Semua skor dihitung tanpa pelanggan yang ditandai sebagai noise oleh DBSCAN."
            if same_sample else "Sampel sama nonaktif. Hanya skor DBSCAN yang mengecualikan noise.")
    banner(2, note, "EDF2FF", NAVY)
    _header(sheet, 4, ["Algoritma", "Status", "Jumlah cluster", "Noise", "Pelanggan dinilai",
                       "Silhouette ↑", "Davies-Bouldin ↓"], [22, 14, 14, 14, 17, 16, 19])
    for row, key in enumerate(models, 5):
        score = scores[key]
        total = info[key]["scores"]
        sheet.append([NAMES[key], info[key]["status"], total["k"], total["noise"] if key == "dbscan" else "—",
                      score["n"], score["silhouette"], score["dbi"]])
        sheet.row_dimensions[row].height = 26
        for cell in sheet[row]:
            cell.fill = PatternFill("solid", fgColor="F1F5FC" if row % 2 else "FFFFFF")
            cell.alignment = Alignment(horizontal="left" if cell.column == 1 else "center", vertical="center")
            if cell.column >= 6:
                cell.number_format = "0.0000"
            elif cell.column in (3, 4, 5):
                cell.number_format = "#,##0"
    banner(6 + len(models), "Silhouette lebih tinggi dan Davies-Bouldin lebih rendah menunjukkan pemisahan cluster yang lebih baik.", "E5F7F2", NAVY)
    banner(7 + len(models), "Label −1 berarti noise. Nomor cluster hanya berlaku untuk algoritma masing-masing.", "F1F5FC", NAVY)


def build_excel(raw, models, segments, info, scores, same_sample):
    workbook = Workbook()
    _customers(workbook.active, raw, models, segments, info)
    _comparison(workbook.create_sheet("Perbandingan"), models, info, scores, same_sample)
    stream = BytesIO()
    workbook.save(stream)
    return stream.getvalue()
