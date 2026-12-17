"""Small markdown table writer (no tabulate dependency)."""

from __future__ import annotations

import pandas as pd


def _cell(v) -> str:
    if isinstance(v, float):
        if pd.isna(v):
            return ""
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    if isinstance(v, pd.Timestamp):
        return str(v.date())
    return str(v)


def md_table(df: pd.DataFrame, columns: list[str] | None = None, index: bool = False) -> str:
    if index:
        df = df.reset_index()
    cols = list(columns or df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in df[cols].itertuples(
        index=False)]
    return "\n".join(lines) + "\n"
