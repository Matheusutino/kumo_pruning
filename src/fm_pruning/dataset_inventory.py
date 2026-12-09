"""Export the fixed TabArena calibration and evaluation partition to Excel."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo
from pyarrow import types
import pyarrow.compute as pc
from pyarrow.parquet import ParquetFile

from .pilot import RESULTS, read_json
from .tabarena_cv import INPUTS, csv_catalog, dataset_path, global_partition


def inventory(partition):
    records = []
    for item in partition.itertuples(index=False):
        dataset_id = item.dataset_id
        path = dataset_path(dataset_id)
        artifact = ParquetFile(path)
        metadata = read_json(INPUTS / f"{dataset_id}.json")
        target = item.target_feature
        features = set(artifact.schema_arrow.names) - {target, *metadata["ignored_columns"]}
        labels = artifact.read(columns=[target])[target]
        if types.is_dictionary(labels.type):
            labels = labels.cast(labels.type.value_type)
        rows, classes = artifact.metadata.num_rows, pc.count_distinct(labels).as_py()
        if (rows, len(features), classes) != (metadata["rows"], metadata["input_features"], metadata["classes"]):
            raise ValueError(f"Parquet metadata differs from the benchmark inventory for {dataset_id}.")
        records.append({
            "name": item.dataset_name, "id": dataset_id, "rows": rows, "features": len(features),
            "classes": classes, "type": "Binária" if classes == 2 else "Multiclasse",
            "target": target, "mib": path.stat().st_size / 1024**2,
        })
    return sorted(records, key=lambda row: (-row["rows"], row["id"]))


def header(sheet, text, columns):
    sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=columns)
    cell = sheet.cell(1, 1, text)
    cell.font = Font(name="Calibri", size=16, bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="173B4A")
    cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[1].height = 30
    sheet.sheet_view.showGridLines = False


def detail_sheet(workbook, title, table_name, records):
    sheet = workbook.create_sheet(title)
    header(sheet, title, 8)
    sheet.append(["Dataset", "OpenML ID", "Tipo", "Linhas", "Variáveis", "Classes", "Alvo", "Parquet (MiB)"])
    for record in records:
        sheet.append([record[key] for key in ("name", "id", "type", "rows", "features", "classes", "target", "mib")])
        row = sheet.max_row
        sheet.cell(row, 2).hyperlink = f"https://www.openml.org/d/{record['id']}"
        sheet.cell(row, 2).style = "Hyperlink"
        sheet.cell(row, 4).number_format = "#,##0"
        sheet.cell(row, 8).number_format = "0.00"
    table = Table(displayName=table_name, ref=f"A2:H{sheet.max_row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    sheet.freeze_panes = "C3"
    for column, width in zip("ABCDEFGH", (49, 14, 18, 13, 13, 12, 41, 18), strict=True):
        sheet.column_dimensions[column].width = width


def summary_sheet(sheet, evaluation, calibration, excluded):
    header(sheet, "Inventário TabArena v0.1", 4)
    sheet.append(["Medida", "Avaliação", "Calibração", "Excluídos"])
    for cell in sheet[2]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="27777C")
    for label, fn in (
        ("Datasets", len),
        ("Datasets binários", lambda records: sum(r["classes"] == 2 for r in records)),
        ("Datasets multiclasse", lambda records: sum(r["classes"] > 2 for r in records)),
        ("Linhas no total", lambda records: sum(r["rows"] for r in records)),
        ("Menor número de linhas", lambda records: min(r["rows"] for r in records)),
        ("Mediana de linhas", lambda records: median(r["rows"] for r in records)),
        ("Maior número de linhas", lambda records: max(r["rows"] for r in records)),
        ("Menor número de variáveis", lambda records: min(r["features"] for r in records)),
        ("Maior número de variáveis", lambda records: max(r["features"] for r in records)),
        ("Tamanho total em disco (MiB)", lambda records: sum(r["mib"] for r in records)),
    ):
        sheet.append([label, fn(evaluation), fn(calibration), fn(excluded)])
        for cell in sheet[sheet.max_row][1:]:
            cell.number_format = "0.00" if label.endswith("(MiB)") else "#,##0"
    for note in (
        "Variáveis de entrada excluem o alvo e as colunas ignoradas pelo benchmark.",
        "Linhas, colunas e classes foram conferidas nos arquivos Parquet locais.",
        "Excluídos são os cinco maiores por número de linhas após separar a calibração.",
    ):
        sheet.append([note])
        sheet.merge_cells(start_row=sheet.max_row, start_column=1, end_row=sheet.max_row, end_column=4)
    for column, width in zip("ABCD", (38, 20, 20, 20), strict=True):
        sheet.column_dimensions[column].width = width


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "inventario_tabarena.xlsx")
    args = parser.parse_args()
    catalog = csv_catalog()
    calibration, evaluation, excluded = map(inventory, global_partition(catalog[catalog.is_classification]))
    workbook = Workbook()
    workbook.active.title = "Resumo"
    summary_sheet(workbook.active, evaluation, calibration, excluded)
    detail_sheet(workbook, "Avaliação", "DadosAvaliacao", evaluation)
    detail_sheet(workbook, "Calibração", "DadosCalibracao", calibration)
    detail_sheet(workbook, "Excluídos", "DadosExcluidos", excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(args.output)
    print(f"{len(evaluation)} evaluation, {len(calibration)} calibration and {len(excluded)} excluded datasets. "
          f"Saved {args.output}")


if __name__ == "__main__":
    main()
