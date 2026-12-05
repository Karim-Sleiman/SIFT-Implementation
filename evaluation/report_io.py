'''
Shared output helpers for the report: figures as PNG (200 dpi) and PDF, tables as CSV and Markdown; nothing is ever overwritten.
'''
import csv
import os

import numpy as np

DPI = 200
METHOD_COLOURS = {"ours": "#1f77b4", "skimage_0.03": "#ff7f0e", "skimage_default": "#8c564b", "opencv_0.09": "#2ca02c",
                  "opencv_0.04": "#9467bd"}  # same as results/figures/comparison/


def refuse_existing(paths: list):
    '''Raises if any of the paths already exists.'''
    clashes = [p for p in paths if os.path.exists(p)]
    if clashes:
        raise SystemExit("Refusing to overwrite existing outputs:\n  " + "\n  ".join(clashes))


def save_figure(fig, path: str, pdf: bool = True):
    '''Saves <path> (a .png) and, for charts, the same name as .pdf.'''
    import matplotlib.pyplot as plt
    paths = [path] + ([os.path.splitext(path)[0] + ".pdf"] if pdf else [])
    refuse_existing(paths)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for p in paths:
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _cell(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.2f}"
    return str(v)


def markdown_table(rows: list, columns: list = None) -> str:
    '''Rows (dicts) as a Markdown table.'''
    columns = columns or list(rows[0].keys())
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_cell(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_table(rows: list, csv_path: str, md_path: str = None, title: str = None, note: str = None):
    '''Writes rows as CSV and as Markdown (same name, .md, unless md_path is given).'''
    md_path = md_path or os.path.splitext(csv_path)[0] + ".md"
    refuse_existing([csv_path, md_path])
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(md_path, (f"# {title}\n\n" if title else "") + (f"{note}\n\n" if note else "") + markdown_table(rows))


def write_markdown(path: str, text: str):
    '''Writes a Markdown file; refuses to overwrite.'''
    refuse_existing([path])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
