"""One time, after updating from an older version: add the price history in the old .pkl files to the new files.
    python -m lab.convert

A .pkl file can hold instructions as well as data. Python's own reader would carry them out. The reader below knows
only the few building blocks of a price table and stops at anything else, before it is run. The old files are left
where they are; delete them when you are happy with the result."""
import io
import pickle
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import bars as B

# exactly what a table of numbers with a time index is made of, in pandas 2 and 3
ALLOWED = {
    ("pandas", "DataFrame"), ("pandas.core.frame", "DataFrame"), ("pandas", "Index"), ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.base", "_new_Index"),
    ("pandas", "DatetimeIndex"), ("pandas.core.indexes.datetimes", "DatetimeIndex"), ("pandas.core.indexes.datetimes", "_new_DatetimeIndex"),
    ("pandas.core.internals.managers", "BlockManager"), ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.arrays.datetimes", "DatetimeArray"), ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
    ("pandas.core.dtypes.dtypes", "DatetimeTZDtype"), ("pandas", "DatetimeTZDtype"), ("pandas", "StringDtype"), ("pandas.core.arrays.string_", "StringDtype"),
    ("pandas.arrays", "DatetimeArray"), ("pandas.arrays", "StringArray"), ("pandas.core.arrays.string_", "StringArray"), ("pandas.core.arrays.string_", "StringArrayNumpySemantics"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
    ("builtins", "slice"), ("datetime", "timedelta"), ("zoneinfo", "ZoneInfo"),
}


def _zone_only(obj, name):
    """Time zones are stored as "look up _unpickle on ZoneInfo". Python's general look-up (getattr) could reach
    anything, so this stands in for it and answers that one question only."""
    if obj is ZoneInfo and name == "_unpickle":
        return ZoneInfo._unpickle
    raise Refused("it looks up something that is not part of a price table")


class Refused(Exception):
    pass


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("builtins", "getattr"):
            return _zone_only
        if (module, name) not in ALLOWED:
            raise Refused(f"it holds {module}.{name}, which is not part of a price table")
        return super().find_class(module, name)

    def persistent_load(self, pid):
        raise Refused("it points to something outside the file")


def read(path):
    d = _Reader(io.BytesIO(path.read_bytes())).load()
    cols = ["open", "high", "low", "close", "volume"]
    if type(d) is not pd.DataFrame or list(d.columns) != cols or not isinstance(d.index, pd.DatetimeIndex) or d.index.tz is None:
        raise Refused("it is not a price table")
    return pd.DataFrame({c: np.asarray(d[c], float) for c in cols}, index=d.index.tz_convert(B.M.IST))


def main():
    done, bad = 0, 0
    for tf in B.RANGE:
        for p in sorted((B.ROOT / tf).glob("*.pkl")):
            try:
                old, new = B.clean(read(p), tf), B.load(p.stem, tf)
                if new is not None and len(new):         # what was downloaded since wins, day by day
                    days = set(new.index.date)
                    old = old[np.asarray([d not in days for d in old.index.date], bool)]
                    old = pd.concat([old, new])
                B.store.save(B.clean(old, tf), B.path(p.stem, tf))
                done += 1
            except Exception as e:
                bad += 1
                print(f"left out {tf}/{p.name}: {str(e)[:160]}", flush=True)
    print(f"{done} files converted, {bad} left out. The old .pkl files are no longer used and can be deleted.")


if __name__ == "__main__":
    main()
