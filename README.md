# Integer spatial coverage index

`Coverage.set` transactionally associates a named closed rectangle with a SQLite `rtree_i32` entry. `match(x, y)` returns all matching names in order. Signed 32-bit integer coordinates avoid floating-point rounding at edges. Overlap is permitted, and boundary coordinates count as inside. `remove` deletes the named entry and index row in one transaction. Each query observes current state in one snapshot. The caller chooses a shared coordinate system and assigns downstream handling.

## Run locally

Python 3.9+ with the standard library. Requires the SQLite RTree module. The demo uses synthetic coverage areas in a temporary database.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

Expected demonstration output

```text
boundary=north,west invalid_box=rejected reopened_missing=none moved_inside=north
```
