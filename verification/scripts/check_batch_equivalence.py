#!/usr/bin/env python3
"""Compare the batched and single-trial verification runner outputs.

Used only on dev seeds (<10000) with a zero or pilot checkpoint to validate that
stacking identical-grid trials does not change the per-trial results.  Reads
`<dir>/{mode}_trials.csv` and `<dir>/figdata/<mode>/trial*.npz` from two runs
(same pairs, different batch size) and reports the maximum absolute differences.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
from typing import Any, Dict, List

import numpy as np

MODES = ("fully_aided", "outage")


def read_rows(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def numeric_compare(a: Any, b: Any) -> Dict[str, Any]:
    try:
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return {"kind": "nan_equal", "ok": True, "max_abs_diff": 0.0}
        diff = abs(fa - fb)
        return {"kind": "numeric", "ok": np.isclose(fa, fb, rtol=1e-9, atol=1e-10), "max_abs_diff": diff,
                "a": fa, "b": fb}
    except (TypeError, ValueError):
        return {"kind": "string", "ok": str(a) == str(b), "max_abs_diff": 0.0, "a": a, "b": b}


def compare_dirs(dir_a: pathlib.Path, dir_b: pathlib.Path, out: pathlib.Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"dir_a": str(dir_a), "dir_b": str(dir_b), "modes": {}, "pass": True}
    for mode in MODES:
        csv_a = dir_a / f"{mode}_trials.csv"
        csv_b = dir_b / f"{mode}_trials.csv"
        if not csv_a.exists() or not csv_b.exists():
            continue
        rows_a = read_rows(csv_a)
        rows_b = read_rows(csv_b)
        key = lambda r: (r.get("trial_index"), r.get("filter"))
        map_a = {key(r): r for r in rows_a}
        map_b = {key(r): r for r in rows_b}
        if set(map_a) != set(map_b):
            summary["modes"][mode] = {"ok": False, "error": "trial/filter key mismatch"}
            summary["pass"] = False
            continue
        col_results = {}
        max_diff = 0.0
        all_ok = True
        columns = [c for c in rows_a[0].keys() if c in rows_b[0]]
        for c in columns:
            ok = True
            md = 0.0
            for k in map_a:
                res = numeric_compare(map_a[k].get(c), map_b[k].get(c))
                ok &= res["ok"]
                md = max(md, res.get("max_abs_diff", 0.0))
            col_results[c] = {"ok": bool(ok), "max_abs_diff": float(md)}
            max_diff = max(max_diff, md)
            all_ok &= bool(ok)
        # figdata arrays
        fig_a = dir_a / "figdata" / mode
        fig_b = dir_b / "figdata" / mode
        fig_results = {}
        files_a = sorted(fig_a.glob("trial*.npz")) if fig_a.exists() else []
        files_b = sorted(fig_b.glob("trial*.npz")) if fig_b.exists() else []
        names_a = {p.name for p in files_a}
        names_b = {p.name for p in files_b}
        fig_ok = names_a == names_b
        fig_max = 0.0
        if fig_ok:
            for name in sorted(names_a):
                with np.load(fig_a / name, allow_pickle=False) as za, np.load(fig_b / name, allow_pickle=False) as zb:
                    keys = set(za.files) & set(zb.files)
                    if za.files != zb.files:
                        fig_ok = False
                        fig_results[name] = {"ok": False, "error": "array key mismatch"}
                        continue
                    for k in keys:
                        a, b = za[k], zb[k]
                        if a.shape != b.shape:
                            fig_ok = False
                            fig_results[name] = {"ok": False, "error": f"shape mismatch {k}"}
                            break
                        if np.issubdtype(a.dtype, np.number):
                            eq = np.allclose(a, b, rtol=1e-9, atol=1e-10, equal_nan=True)
                            md = float(np.nanmax(np.abs(a.astype(float) - b.astype(float)))) if a.size else 0.0
                        else:
                            eq = np.array_equal(a, b)
                            md = 0.0
                        fig_max = max(fig_max, md)
                        if not eq:
                            fig_ok = False
                            fig_results.setdefault(name, {"ok": False, "arrays": []})
                            fig_results[name].setdefault("arrays", []).append({"key": k, "max_abs_diff": md})
        summary["modes"][mode] = {
            "ok": bool(all_ok and fig_ok),
            "max_numeric_abs_diff": float(max_diff),
            "max_figdata_abs_diff": float(fig_max),
            "columns": col_results,
            "figdata_ok": bool(fig_ok),
            "figdata_issues": fig_results,
            "n_trials_a": len(rows_a),
            "n_trials_b": len(rows_b),
        }
        summary["pass"] = summary["pass"] and bool(all_ok and fig_ok)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-a", required=True)
    ap.add_argument("--dir-b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    s = compare_dirs(pathlib.Path(args.dir_a), pathlib.Path(args.dir_b), pathlib.Path(args.out))
    print(json.dumps({"pass": s["pass"], "modes": {k: {"ok": v.get("ok"),
                                                        "max_numeric_abs_diff": v.get("max_numeric_abs_diff"),
                                                        "max_figdata_abs_diff": v.get("max_figdata_abs_diff")}
                                                   for k, v in s["modes"].items()}}, indent=2))
