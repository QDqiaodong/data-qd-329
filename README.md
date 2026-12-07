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

## Gap scanning and probe planning

`scan_gaps(bounds, minimum, emit)` scans the closed integer `Rectangle`
`bounds` and treats every integer point whose current coverage count is less
than `minimum` as a gap point. Gap points are connected only by shared
up/down/left/right edges. Each maximal component is emitted once as
`emit((anchor_x, anchor_y), size)`, where `anchor` is the lexicographically
smallest `(x, y)` point and `size` is the exact number of integer points.
Components are delivered in anchor order; the method returns `None`.

`plan_probes(bounds, minimum, probes, budget, emit)` plans probes over the
same components. `probes` maps 1–32-byte printable ASCII probe names to
`(sampling_rectangle, startup_cost, channel_name)`; there are at most 16
probes, costs are 1–32, channel names use the same ASCII rule, and
`budget` is 0–512. A probe is eligible for a component only when its closed
rectangle contains at least one actual point of that component. A selected
probe may cover several components and is paid once; selected probes must
fit the budget and use distinct channels. The optimum first maximizes the
summed exact sizes of sampled components (each component counted once),
then minimizes total cost, then chooses the lexicographically smallest
sorted selected-name tuple.

For every sampled component, the smallest-named eligible selected probe is
used, and the emitted point is the lexicographically smallest component
point inside that probe rectangle. Output is
`emit((anchor_x, anchor_y), probe_name, (x, y))` in anchor order; components
without a selected eligible probe produce no callback. The return value is
`(selected_name_tuple, sampled_component_point_total, total_cost)`.

Both methods load one consistent map snapshot before the first callback;
commits made while callbacks run affect only later calls. Callback
exceptions propagate unchanged and stop further delivery. The implementation
uses coordinate-boundary compression, weighted horizontal runs, compact
union-find labels, and fixed-width arrays so full int32 ranges and more than
200,000 components remain practical in a 64 MiB address space.

## Staged maintenance releases

`plan_release(changes, guards, width)` plans a sequence of waves that moves the
stored map toward a target while every guarded rectangle keeps its replica count
inside the configured inclusive bounds after each wave.

- `changes` maps at most 12 region names to `(old, target)` rectangles; `None`
  means the region does not exist. A stored region equal to its target is done,
  one equal to its old rectangle is pending, and anything else raises
  `ReleaseConflict`.
- `guards` is a list of at most 32 `(rectangle, minimum, maximum)` triples whose
  bounds are integers from 0 to 1024. Every integer point inside a guard is
  checked, including its boundary; overlapping guards all apply at once.
- `width` (1-3) limits how many pending regions each wave may publish atomically.

The result is a tuple of waves, each wave a tuple of names sorted ascending. The
fewest-wave schedule wins, with the lexicographically smallest wave sequence
breaking ties. An already-complete safe map returns `()`; if no schedule exists
the result is `None`.

`apply_wave(changes, guards, width, wave, approve)` runs one operator-supplied
wave. It returns `stale` when a named region is already at its target, `unsafe`
when the current or next state violates a guard, `stranded` when both states are
safe but no schedule can finish afterwards, `declined` when the approval callback
returns `False`, and `applied` after a successful atomic commit. The callback is
invoked once with the sorted wave and must return a real `bool`; an exception
propagates unchanged. After approval the same wave is re-judged against the map as
it exists at commit time, so changes made by another process while approval was
paused are always observed, and a failed commit writes nothing.

Safety is evaluated on an integer boundary grid per guard rectangle. Grid cells
with identical baseline counts and change-coverage signatures share one compact
record, which keeps a full 12-change, 32-guard, 1024-region map within a 64 MiB
address space even when a guard spans the whole int32 coordinate range.

