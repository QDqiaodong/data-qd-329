"""Resolve maintenance coverage from transactional integer rectangle indexing."""
import array
import itertools
import sqlite3
from bisect import bisect_left, bisect_right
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
