"""Resolve maintenance coverage from transactional integer rectangle indexing."""
import array
import itertools
import sqlite3
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass


class ReleaseConflict(Exception):
    """A stored region is neither its old nor its target rectangle."""


def _coordinates(values):
    if any(type(value) is not int or not -(2**31) <= value < 2**31 for value in values):
        raise ValueError('coordinates must be signed int32')


def _is_int(value):
    return type(value) is int


@dataclass(frozen=True)
class Rectangle:
    left: int
    right: int
    bottom: int
    top: int

    def __post_init__(self):
        _coordinates((self.left, self.right, self.bottom, self.top))
        if self.left > self.right or self.bottom > self.top:
            raise ValueError('inverted rectangle')


def _clip(rect, guard):
    """Return half-open clipped spans (x0, x1, y0, y1) or None when disjoint."""
    left = max(rect.left, guard.left)
    right = min(rect.right, guard.right)
    bottom = max(rect.bottom, guard.bottom)
    top = min(rect.top, guard.top)
    if left > right or bottom > top:
        return None
    return left, right + 1, bottom, top + 1


def _add_rectangle(matrix, width, i0, i1, j0, j1, delta):
    """Rectangle add on a flat (nx+1)*(ny+1) difference matrix."""
    matrix[i0 * width + j0] += delta
    matrix[i1 * width + j0] -= delta
    matrix[i0 * width + j1] -= delta
    matrix[i1 * width + j1] += delta


def _prefix_flat(matrix, nx, ny):
    """In-place 2D prefix sum over the first nx*ny cells of a flat matrix."""
    width = ny + 1
    for i in range(nx):
        base = i * width
        above = base - width
        for j in range(ny):
            value = matrix[base + j]
            if i:
                value += matrix[above + j]
            if j:
                value += matrix[base + j - 1]
            if i and j:
                value -= matrix[above + j - 1]
            matrix[base + j] = value


class _GuardGrid:
    """Coverage structure for one guard rectangle.

    The guard area is split into cells by every relevant rectangle boundary.
    Each cell is described by (baseline count, bit-set of changes whose old
    rectangle covers it, bit-set of changes whose target rectangle covers it).
    Cells with the same signature are equivalent for every possible wave, so
    safety checks only touch one compact entry per distinct signature.
    """

    def __init__(self, rect, base, changes, change_order):
        self.guard = rect
        guard_xs = [rect.left, rect.right + 1]
        guard_ys = [rect.bottom, rect.top + 1]
        coarse_xs = set(guard_xs)
        coarse_ys = set(guard_ys)
        clipped = []
        for name in change_order:
            old, new = changes[name]
            old_span = None if old is None else _clip(old, rect)
            new_span = None if new is None else _clip(new, rect)
            for span in (old_span, new_span):
                if span is not None:
                    coarse_xs.add(span[0])
                    coarse_xs.add(span[1])
                    coarse_ys.add(span[2])
                    coarse_ys.add(span[3])
            clipped.append((old_span, new_span))
        # Immutable regions in the baseline can also start or end inside the
        # guard, so their boundaries become grid lines as well; otherwise two
        # cells with different baseline counts could share a signature.
        baseline_spans = []
        fine_xs = set(coarse_xs)
        fine_ys = set(coarse_ys)
        for part in base.values():
            span = _clip(part, rect)
            if span is None:
                continue
            baseline_spans.append(span)
            fine_xs.add(span[0])
            fine_xs.add(span[1])
            fine_ys.add(span[2])
            fine_ys.add(span[3])
        coarse_xs = sorted(coarse_xs)
        coarse_ys = sorted(coarse_ys)
        self.xs = sorted(fine_xs)
        self.ys = sorted(fine_ys)
        nx = self.nx = len(self.xs) - 1
        ny = self.ny = len(self.ys) - 1
        cn_x, cn_y = len(coarse_xs) - 1, len(coarse_ys) - 1
        index_spans = []
        relevant = 0
        for bit, (old_span, new_span) in enumerate(clipped):
            pair = []
            if old_span is not None or new_span is not None:
                relevant |= 1 << bit
            for span in (old_span, new_span):
                if span is None:
                    pair.append(None)
                else:
                    x0, x1, y0, y1 = span
                    pair.append((bisect_left(coarse_xs, x0), bisect_left(coarse_xs, x1),
                                 bisect_left(coarse_ys, y0), bisect_left(coarse_ys, y1)))
            index_spans.append(tuple(pair))
        self.relevant = relevant
        # Coverage bit-sets only change at change boundaries, so they are
        # evaluated once on the small coarse grid and then looked up per cell.
        bit_typecode = 'I' if len(change_order) <= 32 else 'Q'
        coarse_old = array.array(bit_typecode, [0]) * (cn_x * cn_y)
        coarse_new = array.array(bit_typecode, [0]) * (cn_x * cn_y)
        for ci in range(cn_x):
            for cj in range(cn_y):
                old_mask = new_mask = 0
                for bit, (old_span, new_span) in enumerate(index_spans):
                    flag = 1 << bit
                    if old_span is not None and self._covers(old_span, ci, cj):
                        old_mask |= flag
                    if new_span is not None and self._covers(new_span, ci, cj):
                        new_mask |= flag
                coarse_old[ci * cn_y + cj] = old_mask
                coarse_new[ci * cn_y + cj] = new_mask
        # Fine cells refine coarse cells; map each fine line to its coarse cell.
        fine_cx = array.array('i', (bisect_right(coarse_xs, value) - 1
                                    for value in self.xs[:-1]))
        fine_cy = array.array('i', (bisect_right(coarse_ys, value) - 1
                                    for value in self.ys[:-1]))
        # The difference matrix only ever holds partial sums of the region
        # count (at most 1024), so a signed 16-bit array is safe and compact.
        baseline = array.array('h', [0]) * ((nx + 1) * (ny + 1))
        width = ny + 1
        for x0, x1, y0, y1 in baseline_spans:
            i0 = bisect_right(self.xs, x0) - 1
            i1 = bisect_left(self.xs, x1)
            j0 = bisect_right(self.ys, y0) - 1
            j1 = bisect_left(self.ys, y1)
            _add_rectangle(baseline, width, i0, i1, j0, j1, 1)
        _prefix_flat(baseline, nx, ny)
        base_levels = array.array('i')
        old_covers = array.array(bit_typecode)
        new_covers = array.array(bit_typecode)
        signature_index = {}
        for i in range(nx):
            base_index = i * width
            ci = fine_cx[i] * cn_y
            row_cy = fine_cy
            for j in range(ny):
                cj = row_cy[j]
                key = (baseline[base_index + j],
                       coarse_old[ci + cj], coarse_new[ci + cj])
                position = signature_index.get(key)
                if position is None:
                    position = len(base_levels)
                    signature_index[key] = position
                    base_levels.append(key[0])
                    old_covers.append(key[1])
                    new_covers.append(key[2])
        self.base_levels = base_levels
        self.old_covers = old_covers
        self.new_covers = new_covers

    @staticmethod
    def _covers(span, i, j):
        i0, i1, j0, j1 = span
        return i0 <= i < i1 and j0 <= j < j1

    def evaluate(self, mask, lo, hi):
        mask &= self.relevant
        base_levels = self.base_levels
        old_covers = self.old_covers
        new_covers = self.new_covers
        for position in range(len(base_levels)):
            total = (base_levels[position]
                     - (old_covers[position] & mask).bit_count()
                     + (new_covers[position] & mask).bit_count())
            if total < lo or total > hi:
                return False
        return True


class _GuardModel:
    def __init__(self, guards, base, changes, change_order):
        self.index = {name: i for i, name in enumerate(change_order)}
        # Grids only depend on the guard rectangle, not on its replica bounds;
        # guards sharing geometry reuse one grid.
        shared = {}
        self.entries = []
        for rect, lo, hi in guards:
            grid = shared.get(rect)
            if grid is None:
                grid = _GuardGrid(rect, base, changes, change_order)
                shared[rect] = grid
            self.entries.append((grid, lo, hi))
        self._memo = {}

    def safe(self, global_mask):
        cached = self._memo.get(global_mask)
        if cached is not None:
            return cached
        result = all(grid.evaluate(global_mask, lo, hi)
                     for grid, lo, hi in self.entries)
        self._memo[global_mask] = result
        return result


def _schedule(model, pending, width, start_mask=0):
    """Layer-wise BFS: fewest waves first, lexicographically smallest sequence on ties.

    Each reached subset keeps the lexicographically smallest path of its depth;
    layers expand in path order so the first route to the full set is optimal.
    """
    if not model.safe(start_mask):
        return None
    n = len(pending)
    if n == 0:
        return ()
    local_to_global = [0] * (1 << n)
    for local_mask in range(1, 1 << n):
        low = local_mask & -local_mask
        bit = low.bit_length() - 1
        local_to_global[local_mask] = (local_to_global[local_mask ^ low]
                                       | (1 << model.index[pending[bit]]))
    candidates = []
    for size in range(1, width + 1):
        for combo in itertools.combinations(range(n), size):
            local_mask = 0
            for bit in combo:
                local_mask |= 1 << bit
            names = tuple(pending[bit] for bit in combo)
            candidates.append((names, local_mask,
                               local_to_global[local_mask]))
    candidates.sort(key=lambda item: item[0])
    full = (1 << n) - 1
    best_path = {0: ()}
    frontier = [0]
    while frontier:
        ordered = sorted(frontier, key=lambda state: best_path[state])
        discovered = {}
        for state in ordered:
            path = best_path[state]
            for names, local_mask, global_part in candidates:
                if state & local_mask:
                    continue
                nxt = state | local_mask
                if nxt in best_path:
                    continue
                if not model.safe(start_mask | local_to_global[state] | global_part):
                    continue
                candidate_path = path + (names,)
                previous = discovered.get(nxt)
                if previous is None or candidate_path < previous:
                    discovered[nxt] = candidate_path
        if not discovered:
            return None
        if full in discovered:
            return discovered[full]
        best_path.update(discovered)
        frontier = list(discovered)
    return None


_COORD_BIAS = 1 << 31
_UINT32_MASK = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


def _pack_xy(x, y):
    """Pack two signed int32 coordinates into an order-preserving Q value."""
    return ((x + _COORD_BIAS) << 32) | (y + _COORD_BIAS)


def _unpack_xy(packed):
    return ((packed >> 32) - _COORD_BIAS,
            (packed & _UINT32_MASK) - _COORD_BIAS)


def _validate_small_int(value, low, high, description):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{description} must be an integer in [{low}, {high}]')
    return value


def _validate_ascii_name(name):
    if not isinstance(name, str):
        raise ValueError('names must be strings')
    try:
        raw = name.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError('names must be printable ASCII') from exc
    if not 1 <= len(raw) <= 32 or any(not 32 <= byte <= 126 for byte in raw):
        raise ValueError('names must be 1-32 bytes of printable ASCII')
    return name


def _validate_bounds(bounds):
    if not isinstance(bounds, Rectangle):
        raise ValueError('bounds must be a Rectangle')
    return bounds


def _normalize_probes(probes):
    if not isinstance(probes, Mapping):
        raise ValueError('probes must be a mapping')
    items = list(probes.items())
    if len(items) > 16:
        raise ValueError('at most 16 probes are supported')
    normalized = []
    for name, specification in items:
        _validate_ascii_name(name)
        if not isinstance(specification, (list, tuple)) or len(specification) != 3:
            raise ValueError('each probe must be (sampling rectangle, cost, channel)')
        rectangle, cost, channel = specification
        if not isinstance(rectangle, Rectangle):
            raise ValueError('probe sampling rectangle must be a Rectangle')
        _validate_small_int(cost, 1, 32, 'probe startup cost')
        _validate_ascii_name(channel)
        normalized.append((name, rectangle, cost, channel))
    normalized.sort(key=lambda item: item[0])
    return tuple(normalized)


def _clip_closed_rectangle(rectangle, guard):
    left = max(rectangle.left, guard.left)
    right = min(rectangle.right, guard.right)
    bottom = max(rectangle.bottom, guard.bottom)
    top = min(rectangle.top, guard.top)
    if left > right or bottom > top:
        return None
    return left, right, bottom, top


class _RunComponentEngine:
    """Sweep weighted gap runs and maintain 4-connected components.

    Rectangle boundaries create at most O(R) coordinate lines on each axis.
    For each y-slab the coverage profile along x is a one-dimensional event
    sweep; maximal below-threshold x runs are rectangles.  A run can only
    touch runs in the immediately preceding y-slab, so sorted interval
    overlap plus a compact union-find structure joins late branches correctly.
    The exact area of every compressed run is added without enumerating the
    potentially 2**64 integer points.
    """

    __slots__ = ('bounds', 'minimum', 'probes', 'collect_points', 'xs', 'ys',
                 'nx', 'ny', 'parent', 'component_sizes', 'anchors', 'masks',
                 'run_corners', 'run_widths_x', 'run_widths_y', 'run_roots',
                 'root_order')

    def __init__(self, snapshot, bounds, minimum, probes=(), collect_points=False):
        self.bounds = bounds
        self.minimum = minimum
        self.probes = tuple(probes)
        self.collect_points = bool(collect_points and self.probes)

        x_lines = {bounds.left, bounds.right + 1}
        y_lines = {bounds.bottom, bounds.top + 1}
        spans = []
        for rectangle in snapshot.values():
            clipped = _clip_closed_rectangle(rectangle, bounds)
            if clipped is None:
                continue
            left, right, bottom, top = clipped
            x0, x1 = left, right + 1
            y0, y1 = bottom, top + 1
            spans.append((x0, x1, y0, y1))
            x_lines.add(x0)
            x_lines.add(x1)
            y_lines.add(y0)
            y_lines.add(y1)

        self.xs = sorted(x_lines)
        self.ys = sorted(y_lines)
        self.nx = len(self.xs) - 1
        self.ny = len(self.ys) - 1
        nx, ny = self.nx, self.ny

        indexed_spans = []
        for x0, x1, y0, y1 in spans:
            indexed_spans.append((
                bisect_left(self.xs, x0), bisect_left(self.xs, x1),
                bisect_left(self.ys, y0), bisect_left(self.ys, y1)))

        y_start_events = [[] for _ in range(ny + 1)]
        y_end_events = [[] for _ in range(ny + 1)]
        for xi0, xi1, yj0, yj1 in indexed_spans:
            y_start_events[yj0].append((xi0, xi1))
            y_end_events[yj1].append((xi0, xi1))

        self.parent = array.array('i')
        self.component_sizes = []
        self.anchors = array.array('Q')
        self.masks = array.array('H')
        if self.collect_points:
            self.run_corners = array.array('Q')
            self.run_widths_x = array.array('Q')
            self.run_widths_y = array.array('Q')
            self.run_roots = array.array('i')
        else:
            self.run_corners = None
            self.run_widths_x = None
            self.run_widths_y = None
            self.run_roots = None
        self.root_order = None

        self._sweep(y_start_events, y_end_events)

    def _find(self, component):
        parent = self.parent
        while parent[component] != component:
            parent[component] = parent[parent[component]]
            component = parent[component]
        return component

    def _add_run(self, x0, x1, y0, y1,
                 prev_x0, prev_x1, prev_component,
                 current_x0, current_x1, current_component):
        parent = self.parent
        overlap = bisect_right(prev_x1, x0)
        target = -1

        # Both sides' run intervals are disjoint and sorted.  bisect locates
        # the first previous run whose exclusive end is after this run's start.
        while overlap < len(prev_x1):
            if prev_x0[overlap] >= x1:
                break
            root = self._find(prev_component[overlap])
            if target < 0:
                target = root
            elif root != target:
                parent[root] = target
                self.component_sizes[target] += self.component_sizes[root]
                self.masks[target] |= self.masks[root]
                if self.anchors[root] < self.anchors[target]:
                    self.anchors[target] = self.anchors[root]
            overlap += 1

        area = (x1 - x0) * (y1 - y0)
        anchor_packed = _pack_xy(x0, y0)
        if target < 0:
            target = len(parent)
            parent.append(target)
            self.component_sizes.append(area)
            self.anchors.append(anchor_packed)
            self.masks.append(0)
        else:
            self.component_sizes[target] += area
            if anchor_packed < self.anchors[target]:
                self.anchors[target] = anchor_packed

        run_mask = 0
        for probe_bit, (_, rectangle, _, _) in enumerate(self.probes):
            # Run coordinates are half-open integer spans; probe coordinates
            # are closed, so convert the probe's right/top to exclusive ends.
            if (rectangle.left < x1 and rectangle.right + 1 > x0
                    and rectangle.bottom < y1 and rectangle.top + 1 > y0):
                run_mask |= 1 << probe_bit

        self.masks[target] |= run_mask

        if self.collect_points:
            self.run_corners.append(anchor_packed)
            self.run_widths_x.append(x1 - x0)
            self.run_widths_y.append(y1 - y0)
            self.run_roots.append(target)

        current_x0.append(x0)
        current_x1.append(x1)
        current_component.append(target)
        return target

    def _sweep(self, y_start_events, y_end_events):
        nx = self.nx
        ny = self.ny
        xs = self.xs
        ys = self.ys
        minimum = self.minimum

        # Difference array for the x coverage profile of rectangles active in
        # the current y-slab.  Values are counts/events and stay int16-safe.
        x_difference = array.array('h', [0]) * (nx + 1)
        previous_x0 = []
        previous_x1 = []
        previous_component = []

        for j in range(ny):
            for xi0, xi1 in y_end_events[j]:
                x_difference[xi0] -= 1
                x_difference[xi1] += 1
            for xi0, xi1 in y_start_events[j]:
                x_difference[xi0] += 1
                x_difference[xi1] -= 1

            y0 = ys[j]
            y1 = ys[j + 1]
            current_x0 = []
            current_x1 = []
            current_component = []

            coverage = 0
            run_start = -1
            for i in range(nx):
                coverage += x_difference[i]
                if coverage < minimum:
                    if run_start < 0:
                        run_start = i
                elif run_start >= 0:
                    self._add_run(
                        xs[run_start], xs[i], y0, y1,
                        previous_x0, previous_x1, previous_component,
                        current_x0, current_x1, current_component)
                    run_start = -1

            if run_start >= 0:
                self._add_run(
                    xs[run_start], xs[nx], y0, y1,
                    previous_x0, previous_x1, previous_component,
                    current_x0, current_x1, current_component)

            previous_x0 = current_x0
            previous_x1 = current_x1
            previous_component = current_component

    def sorted_root_order(self):
        if self.root_order is None:
            order = [component for component in range(len(self.parent))
                     if self.parent[component] == component]
            order.sort(key=self.anchors.__getitem__)
            self.root_order = order
        return self.root_order

    def representative_points(self, selected_mask):
        """Compute one lex-min intersection point per final component.

        Probe bit order is the sorted probe-name order.  Intersecting the
        component mask with the selected mask and taking the lowest set bit
        gives the smallest-name applicable selected probe.  Stored runs are
        replayed once after all unions are known.
        """
        component_count = len(self.parent)
        choice = array.array('b', [-1]) * component_count
        for component in range(component_count):
            if self.parent[component] != component:
                continue
            applicable = self.masks[component] & selected_mask
            if applicable:
                choice[component] = (
                    (applicable & -applicable).bit_length() - 1)

        best_packed = array.array('Q', [_UINT64_MAX]) * component_count
        corners = self.run_corners
        widths_x = self.run_widths_x
        widths_y = self.run_widths_y
        run_roots = self.run_roots
        probes = self.probes

        for run_index in range(len(corners)):
            component = self._find(run_roots[run_index])
            probe_bit = choice[component]
            if probe_bit < 0:
                continue
            x0, y0 = _unpack_xy(corners[run_index])
            x1 = x0 + widths_x[run_index]
            y1 = y0 + widths_y[run_index]
            rectangle = probes[probe_bit][1]
            if not (rectangle.left < x1 and rectangle.right + 1 > x0
                    and rectangle.bottom < y1 and rectangle.top + 1 > y0):
                continue

            point_x = x0 if x0 >= rectangle.left else rectangle.left
            point_y = y0 if y0 >= rectangle.bottom else rectangle.bottom
            packed = _pack_xy(point_x, point_y)
            if packed < best_packed[component]:
                best_packed[component] = packed

        # The run geometry is no longer needed; release its compact arrays.
        self.run_corners = None
        self.run_widths_x = None
        self.run_widths_y = None
        self.run_roots = None
        return choice, best_packed


def _select_probes(masks, sizes, probes, budget):
    probe_count = len(probes)
    if probe_count == 0:
        return 0, 0, 0, ()

    subset_count = 1 << probe_count
    exact_mask_weight = [0] * subset_count
    total_points = 0
    for mask, size in zip(masks, sizes):
        exact_mask_weight[mask] += size
        total_points += size

    # zeta[t] = total size of components whose eligibility mask is a subset
    # of t.  For selected set s, components not covered by s have masks
    # disjoint from s, hence masks subset of the complement of s.
    zeta = exact_mask_weight.copy()
    for bit in range(probe_count):
        step = 1 << bit
        block = step << 1
        for base in range(0, subset_count, block):
            for mask in range(base + step, base + block):
                zeta[mask] += zeta[mask - step]

    channel_ids = {}
    channel_of_probe = []
    for _, _, _, channel in probes:
        channel_of_probe.append(channel_ids.setdefault(
            channel, len(channel_ids)))

    full_mask = subset_count - 1
    best_mask = 0
    best_gained = 0
    best_cost = 0
    best_names = ()

    for selected in range(subset_count):
        cost = 0
        channel_bits = 0
        valid = True
        names = []
        for bit in range(probe_count):
            if not (selected & (1 << bit)):
                continue
            name, _, probe_cost, channel = probes[bit]
            cost += probe_cost
            channel_bit = 1 << channel_of_probe[bit]
            if channel_bits & channel_bit:
                valid = False
                break
            channel_bits |= channel_bit
            names.append(name)

        if not valid or cost > budget:
            continue

        uncovered = zeta[full_mask ^ selected]
        gained = total_points - uncovered
        names_tuple = tuple(names)
        if (gained > best_gained
                or (gained == best_gained and cost < best_cost)
                or (gained == best_gained and cost == best_cost
                    and names_tuple < best_names)):
            best_mask = selected
            best_gained = gained
            best_cost = cost
            best_names = names_tuple

    return best_mask, best_gained, best_cost, best_names


class Coverage:
    def __init__(self, path):
        self.path = path
        with self._db(write=True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS areas (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)')
            db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS boxes USING rtree_i32(id,left,right,bottom,top)')

    @contextmanager
    def _db(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    def set(self, name, area):
        if not isinstance(name, str) or not name or not isinstance(area, Rectangle):
            raise ValueError('expected a name and a rectangle')
        with self._db(write=True) as db:
            db.execute('INSERT OR IGNORE INTO areas(name) VALUES (?)', (name,))
            key = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()[0]
            db.execute('INSERT OR REPLACE INTO boxes VALUES (?,?,?,?,?)',
                       (key, area.left, area.right, area.bottom, area.top))

    def remove(self, name):
        with self._db(write=True) as db:
            row = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()
            if row is None:
                return False
            db.execute('DELETE FROM boxes WHERE id=?', row)
            db.execute('DELETE FROM areas WHERE id=?', row)
            return True

    def match(self, x, y):
        _coordinates((x, y))
        with self._db() as db:
            rows = db.execute('SELECT a.name FROM boxes b JOIN areas a ON a.id=b.id '
                              'WHERE b.left<=? AND b.right>=? AND b.bottom<=? AND b.top>=? ORDER BY a.name',
                              (x, x, y, y))
            return tuple(name for name, in rows)

    # ------------------------------------------------------------------
    # Gap scanning and probe planning
    # ------------------------------------------------------------------
    def scan_gaps(self, bounds, minimum, emit):
        _validate_bounds(bounds)
        _validate_small_int(minimum, 1, 1024, 'minimum')
        if not callable(emit):
            raise ValueError('emit must be callable')

        # Load one consistent map section before any component is emitted.
        snapshot = self._load_snapshot()
        engine = _RunComponentEngine(snapshot, bounds, minimum)
        for component_id in engine.sorted_root_order():
            anchor = _unpack_xy(engine.anchors[component_id])
            emit(anchor, engine.component_sizes[component_id])
        return None

    def plan_probes(self, bounds, minimum, probes, budget, emit):
        _validate_bounds(bounds)
        _validate_small_int(minimum, 1, 1024, 'minimum')
        normalized_probes = _normalize_probes(probes)
        _validate_small_int(budget, 0, 512, 'budget')
        if not callable(emit):
            raise ValueError('emit must be callable')

        snapshot = self._load_snapshot()
        # The same sweep builds connectivity, all-probe eligibility masks,
        # and compact run geometry used after the global choice is known.
        engine = _RunComponentEngine(
            snapshot, bounds, minimum, normalized_probes, collect_points=True)
        order = engine.sorted_root_order()
        selected_mask, gained, total_cost, selected_names = _select_probes(
            (engine.masks[component_id] for component_id in order),
            (engine.component_sizes[component_id] for component_id in order),
            normalized_probes, budget)

        if selected_mask == 0:
            return selected_names, gained, total_cost

        choices, representative_points = engine.representative_points(
            selected_mask)
        for component_id in order:
            probe_bit = choices[component_id]
            if probe_bit < 0:
                continue
            anchor = _unpack_xy(engine.anchors[component_id])
            point = _unpack_xy(representative_points[component_id])
            emit(anchor, normalized_probes[probe_bit][0], point)

        return selected_names, gained, total_cost

    # ------------------------------------------------------------------
    # Release planning
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_changes(changes):
        if not isinstance(changes, dict) or len(changes) > 12:
            raise ValueError('changes must be a mapping of at most 12 regions')
        parsed = {}
        for name, pair in changes.items():
            if not isinstance(name, str) or not (1 <= len(name) <= 64):
                raise ValueError('region names must be 1-64 characters')
            try:
                encoded = name.encode('ascii')
            except UnicodeEncodeError:
                raise ValueError('region names must be ASCII')
            if any(not 32 <= byte <= 126 for byte in encoded):
                raise ValueError('region names must be printable ASCII')
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('each change must be an (old, target) pair')
            old, new = pair
            if old is not None and not isinstance(old, Rectangle):
                raise ValueError('old rectangle must be Rectangle or None')
            if new is not None and not isinstance(new, Rectangle):
                raise ValueError('target rectangle must be Rectangle or None')
            if old == new:
                raise ValueError('old and target rectangles must differ')
            parsed[name] = (old, new)
        order = tuple(sorted(parsed))
        return parsed, order

    @staticmethod
    def _validate_guards(guards):
        if not isinstance(guards, (list, tuple)) or len(guards) > 32:
            raise ValueError('guards must be a sequence of at most 32 items')
        normalized = []
        for item in guards:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError('each guard must be (rectangle, minimum, maximum)')
            rect, lo, hi = item
            if not isinstance(rect, Rectangle):
                raise ValueError('guard rectangle must be a Rectangle')
            if not (_is_int(lo) and _is_int(hi)) or not (0 <= lo <= hi <= 1024):
                raise ValueError('replica bounds must be integers within 0..1024 with min <= max')
            normalized.append((rect, lo, hi))
        return tuple(normalized)

    @staticmethod
    def _validate_width(width):
        if not _is_int(width) or not 1 <= width <= 3:
            raise ValueError('width must be an integer from 1 to 3')

    def _load_snapshot(self, db=None):
        if db is None:
            with self._db() as connection:
                return self._load_snapshot(connection)
        rows = db.execute('SELECT a.name, b.left, b.right, b.bottom, b.top '
                          'FROM boxes b JOIN areas a ON a.id=b.id').fetchall()
        return {name: Rectangle(left, right, bottom, top)
                for name, left, right, bottom, top in rows}

    def _classify(self, snapshot, parsed, order):
        pending = []
        for name in order:
            old, new = parsed[name]
            current = snapshot.get(name)
            if current == new:
                continue
            if current == old:
                pending.append(name)
            else:
                raise ReleaseConflict(name)
        return pending

    @staticmethod
    def _check_name_limit(snapshot, parsed):
        if len(set(snapshot) | set(parsed)) > 1024:
            raise ValueError('at most 1024 distinct region names are supported')

    def plan_release(self, changes, guards, width):
        parsed, order = self._validate_changes(changes)
        guards = self._validate_guards(guards)
        self._validate_width(width)
        snapshot = self._load_snapshot()
        self._check_name_limit(snapshot, parsed)
        pending = self._classify(snapshot, parsed, order)
        model = _GuardModel(guards, snapshot, parsed, order)
        if not pending:
            return () if model.safe(0) else None
        return _schedule(model, pending, width)

    def _judge(self, snapshot, parsed, order, wave, guards, width):
        pending = self._classify(snapshot, parsed, order)
        if any(name not in pending for name in wave):
            return 'stale'
        # The model's baseline is the current map; only regions still pending
        # contribute diffs, so regions already switched count via the snapshot.
        pending_order = tuple(name for name in order if name in pending)
        pending_changes = {name: parsed[name] for name in pending_order}
        model = _GuardModel(guards, snapshot, pending_changes, pending_order)
        global_mask = 0
        for name in wave:
            global_mask |= 1 << model.index[name]
        if not model.safe(0) or not model.safe(global_mask):
            return 'unsafe'
        remaining = [name for name in pending if name not in set(wave)]
        if _schedule(model, remaining, width, start_mask=global_mask) is None:
            return 'stranded'
        return 'ok', model

    def apply_wave(self, changes, guards, width, wave, approve):
        parsed, order = self._validate_changes(changes)
        guards = self._validate_guards(guards)
        self._validate_width(width)
        if not isinstance(wave, (list, tuple)) or not wave:
            raise ValueError('wave must be a non-empty sequence of region names')
        if len(set(wave)) != len(wave) or any(name not in parsed for name in wave):
            raise ValueError('wave names must be unique and belong to changes')
        if len(wave) > width:
            raise ValueError('wave exceeds the release width')
        if not callable(approve):
            raise ValueError('approve must be callable')
        ordered = tuple(sorted(wave))
        snapshot = self._load_snapshot()
        self._check_name_limit(snapshot, parsed)
        verdict = self._judge(snapshot, parsed, order, ordered, guards, width)
        if isinstance(verdict, str):
            return verdict
        result = approve(ordered)
        if not isinstance(result, bool):
            raise ValueError('approve must return a bool')
        if not result:
            return 'declined'
        with self._db(write=True) as db:
            current = self._load_snapshot(db)
            self._check_name_limit(current, parsed)
            verdict = self._judge(current, parsed, order, ordered, guards, width)
            if isinstance(verdict, str):
                return verdict
            for name in ordered:
                target = parsed[name][1]
                if target is None:
                    row = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()
                    if row is not None:
                        db.execute('DELETE FROM boxes WHERE id=?', row)
                        db.execute('DELETE FROM areas WHERE id=?', row)
                else:
                    db.execute('INSERT OR IGNORE INTO areas(name) VALUES (?)', (name,))
                    key = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()[0]
                    db.execute('INSERT OR REPLACE INTO boxes VALUES (?,?,?,?,?)',
                               (key, target.left, target.right, target.bottom, target.top))
        return 'applied'
