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

## Coverage ranks and order-preserving shard rebalancing

The coverage address set is the set of distinct integer `(x, y)` points inside
a closed `Rectangle` `bounds` covered by at least one current region; overlaps
count once and points are sorted lexicographically by `(x, y)` with ranks
starting at 0. Both entries load exactly one current map section (the audit
authority when index audit is enabled, otherwise the rtree index rows), read
only, accept at most 1024 regions, and raise `ValueError` for invalid
arguments or an oversized base map. Coordinate arguments must be non-boolean
signed int32 pairs inside `bounds`; capacity bounds are non-boolean integers in
`[0, 2**64]` with `minimum <= maximum`.

`coverage_rank(bounds, points)` returns `(total, results)` where `total` is the
number of distinct covered addresses and `results` is a tuple aligned with the
at most 64 `points` (empty allowed, duplicates allowed). Each result is
`(rank_before, covered)`: the number of address-set points strictly
lexicographically before the queried point and whether the point itself is
covered. An uncovered point receives its insertion rank.

`plan_shards(bounds, fences, limits, pins)` rebalances 2–6 workers. `limits`
is the per-worker inclusive `(minimum, maximum)` address-count band in worker
order. `fences` has exactly `workers - 1` strictly ascending `(x, y)`
coordinates defining the old contiguous shards; a point equal to a fence
belongs to the right worker. `pins` is at most 64 distinct covered in-flight
addresses, each of which must remain in its old worker; a pin that lost
coverage (or any capacity/pin contradiction) makes the call return `None`.

New shards are non-decreasing boundary ranks `r_i` with shard `i` holding
ranks `[r_i, r_{i+1})` (endpoints `0` and `total`), so empty shards are
allowed and every shard must satisfy its capacity band and pin constraints.
The plan first minimizes the number of addresses whose worker changes (an
address crossing several old fences is counted once) and then chooses the
lexicographically smallest rank tuple. On success it returns
`(fence_items, counts, migrations)`: `fence_items` is a tuple of
`(r, coordinate_at_rank_r)` pairs with `coordinate` an `(x, y)` tuple and
`None` for a boundary at rank `total` (after the last address); `counts` is the
exact per-shard address count and `migrations` the exact moved-address count.

The ordered set is compressed into O(regions) x-slabs with merged covered
y-runs, so a full int32 plane (`2**64` addresses) is handled with exact Python
integers and O(R) working memory; the optimizer is a small chain dynamic
program over the finite vertex-closure candidates of the difference-constraint
capacity system, with exact overlap scoring and lexicographic reconstruction.

## Route contact periods and continuous relay planning

`route_contacts(vertices, names, emit)` walks one polyline of 2–32 integer
`(x, y)` vertices joined by nonzero horizontal or vertical segments (turns
and revisits allowed; coordinates stay signed int32). Step offsets are unit
steps from the start, beginning at 0 and growing through revisits. It loads
one authoritative map section (the audit authority when index audit is
enabled, otherwise the index rows) and, for each of the at most 8 distinct
1–64-byte printable-ASCII names (unknown names have no coverage), emits every
maximal closed integer-offset contact period as
`emit(start, end, name)` in `(start, end, name)` sorted order. Endpoints may
be equal; adjacent integer steps inside one region merge into one period.
The method returns `None`. The snapshot is fully materialized before the
first callback, so map updates committed from a callback do not change the
running output; a callback exception propagates unchanged and stops delivery.

`plan_handoffs(vertices, names, gates, min_run, max_run, max_switches)`
returns the lexicographically smallest `(name, end_offset)` tuple sequence
of the plan with the fewest switches (at most `max_switches`, 0–6) from one
current authoritative map section, or `None` when no complete relay exists.
Every segment is continuously covered by one named region; its length
`end_offset - start_offset`, including the first and last segment, must lie
in `[min_run, max_run]` where `1 <= min_run <= max_run <= 31*(2**32-1)` and
booleans are rejected as integers. `gates` maps at most 16
`(from_name, to_name)` keys of two distinct candidate names to closed
`Rectangle` windows; an unconfigured direction is forbidden. Adjacent
segments must use different names (a name may be reused after leaving), and
they hand off at one shared integer offset whose coordinate lies in both
regions' contact and in the directed gate rectangle; the handoff may lie
inside a contact period rather than at an endpoint. The final offset equals
the total route length.

Contact and gate facts are reduced to inclusive offset intervals per vertex
segment and solved with layered forward reachability plus backward interval
projection and lexicographic reconstruction, so a segment spanning the full
int32 axis (over four billion steps) is handled in O(segments × names ×
interval counts) time and compact memory without enumerating steps. Invalid
vertices, names, gates, or run/switch parameters raise `ValueError`.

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

## Online index audit and batched repair

`enable_index_audit()` adopts the geometry currently stored in the index as an
independent authoritative copy (`audit_regions`) and returns `None`. The adoption
takes effect atomically and the fact that the audit is enabled is persisted, so
calling it again or reopening the database never overwrites the authority with a
later (possibly broken) index. Once enabled, `set`, `remove`, and a successful
`apply_wave` update the authority and the index together, and drop any known fault
for the names they write. Rejected waves have no side effects. Gap scanning,
probe planning, release planning, wave judgement, and `export_window` all read the
authority geometry. On a database that is not enabled every original entry point
keeps its old behaviour; the new entry points raise `RuntimeError`.

`audit_index()` compares the authority with the index at one snapshot, installs
the findings and the derived query restrictions together, and returns
`(name, actual, indexed)` tuples in name order. `actual` is a `Rectangle`; `indexed`
is `None` for a missing index row. Only two fault shapes are in scope: an authority
region whose index rectangle is gone, or whose index rectangle is a different
legal rectangle. Audit records, for each unresolved fault, the integer points where
the old index and the authority rectangle cover exactly one of them. Their union
is persisted and is the affected-point set.

`match_indexed(x, y)` raises `IndexUnavailable` at affected points and otherwise
returns the same tuple as `match`. It reads the index, names, and audit state only;
it never reads the authority rectangles. Ordinary `match` still returns the
authority result at affected points. Points covered by both the old and the new
rectangle remain index-eligible, and a missing and a surplus region at the same
point are not allowed to cancel each other.

`repair_index(batch, checkpoint)` fixes identified faults. Each transaction takes
at most `batch` still-unresolved names in name order and rewrites their index rows
from the authority geometry in force at that moment, making the repaired results
and read eligibility take effect together. After every non-empty committed batch it
calls `checkpoint(names)` with the batch's name tuple; the callback may pause, and
another process can still query and edit the map through the old entry points
meanwhile. Callback exceptions propagate unchanged, and a crash or reopen resumes
the remaining names without reverting committed batches or restoring coordinates
that a normal write has since replaced. With nothing to repair it calls no
checkpoint and returns the total number of names committed, across this call.
`batch` is a non-boolean integer in 1..128 and the callback must be callable;
invalid arguments raise `ValueError`. Enabled databases accept up to 65536 regions
and raise `ValueError` without partial writes beyond that.


