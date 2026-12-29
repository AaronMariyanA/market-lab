"""Saved tables (price bars, trade lists) on disk: plain numbers and text in a .npz file.

A file here can only ever hold data. The earlier .pkl files could also hold instructions that Python carried out
while opening them, so a planted file could run anything; nothing in this app opens those any more
(python -m lab.convert reads old ones once, with only the table building blocks allowed)."""
import json
import os
import tempfile
from datetime import date

import numpy as np
import pandas as pd

EXT = ".npz"
_NUMBERS = "fiub"


class Damaged(ValueError):
    """The file is not one of ours, or it was cut short."""


def _pack_values(s, add, what):
    """One column or index as plain arrays plus a small description."""
    t = s.dtype
    if isinstance(t, np.dtype) and t.kind in _NUMBERS:
        return {"k": "num", "a": add(np.asarray(s))}
    if isinstance(t, pd.DatetimeTZDtype) or (isinstance(t, np.dtype) and t.kind == "M"):
        idx = pd.DatetimeIndex(s)
        tz = str(idx.tz) if idx.tz is not None else None
        return {"k": "time", "a": add(idx.asi8), "unit": idx.unit, "tz": tz}
    vals = list(s)
    names, codes = {}, np.empty(len(vals), "int32")
    kind = None
    for i, v in enumerate(vals):
        if v is None or (isinstance(v, float) and v != v) or v is pd.NA:
            codes[i] = -1
            continue
        k = "text" if type(v) is str else "day" if type(v) is date else None
        if k is None or kind not in (None, k):
            raise TypeError(f"{what}: only numbers, times, dates or text can be saved")
        kind = k
        codes[i] = names.setdefault(v, len(names))
    return {"k": kind or "text", "a": add(codes), "names": [str(n) if kind != "day" else n.isoformat() for n in names]}


def _unpack_values(d, arrays, name=None):
    a = arrays[d["a"]]
    if d["k"] == "num":
        return a
    if d["k"] == "time":
        x = pd.DatetimeIndex(a.view(f"M8[{d['unit']}]"))
        return x if d["tz"] is None else x.tz_localize("UTC").tz_convert(_zone(d["tz"]))
    names = [date.fromisoformat(n) for n in d["names"]] if d["k"] == "day" else list(d["names"])
    vals = [names[c] if c >= 0 else (None if d["k"] == "day" else np.nan) for c in a.tolist()]
    return pd.Series(vals, dtype=object) if d["k"] == "day" else pd.Series(vals, dtype="str" if vals else object)


def _zone(name):
    from zoneinfo import ZoneInfo
    return name if name == "UTC" else ZoneInfo(name)


def save(x, path):
    """Write one table, or a {name: table} dictionary. The old file stays until the new one is complete."""
    arrays = {}

    def add(a):
        k = f"a{len(arrays)}"
        arrays[k] = np.ascontiguousarray(a)
        return k
    many = isinstance(x, dict)
    tables = []
    for name, df in (x.items() if many else [("", x)]):
        if not all(isinstance(c, str) for c in df.columns) or not df.columns.is_unique:
            raise TypeError("column names must be different pieces of text")
        ix = df.index
        head = {"k": "range", "n": len(ix)} if isinstance(ix, pd.RangeIndex) and ix.start == 0 and ix.step == 1 else _pack_values(ix, add, "index")
        tables.append({"name": str(name), "index": head, "cols": [[c, _pack_values(df[c], add, c)] for c in df.columns]})
    head = json.dumps({"v": 1, "many": many, "tables": tables})
    arrays["head"] = np.frombuffer(head.encode(), "uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".saving-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load(path):
    try:
        with open(path, "rb") as f, np.load(f, allow_pickle=False) as z:     # allow_pickle=False: data only, never code
            arrays = {k: z[k] for k in z.files}
        head = json.loads(arrays["head"].tobytes())
        out = {}
        for t in head["tables"]:
            cols = {c: _unpack_values(d, arrays) for c, d in t["cols"]}
            ix = pd.RangeIndex(t["index"]["n"]) if t["index"]["k"] == "range" else pd.Index(_unpack_values(t["index"], arrays))
            if any(len(v) != len(ix) for v in cols.values()):
                raise Damaged("columns of different lengths")
            out[t["name"]] = pd.DataFrame({c: np.asarray(v) if isinstance(v, np.ndarray) else v.values if isinstance(v, pd.Series) else pd.Series(v).values if v.tz is None else pd.Series(v).array
                                           for c, v in cols.items()}, index=ix, columns=[c for c, _ in t["cols"]])
        return out if head["many"] else out[""]
    except FileNotFoundError:
        raise
    except Exception as e:
        raise Damaged(f"{os.path.basename(path)} cannot be read ({type(e).__name__})") from None


def load_or_none(path):
    """The table, or None when there is no readable file. A damaged file is set aside, so a fresh one can be made."""
    try:
        return load(path)
    except FileNotFoundError:
        return None
    except Damaged:
        try:
            os.replace(path, f"{path}.damaged")
        except OSError:
            pass
        return None
