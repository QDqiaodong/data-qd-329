"""Resolve maintenance coverage from transactional integer rectangle indexing."""
import array
import hashlib
import hmac
import itertools
import json
import re
import sqlite3
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass


class ReleaseConflict(Exception):
    """A stored region is neither its old nor its target rectangle."""


class IndexUnavailable(Exception):
    """The known-bad index cannot answer for this integer point."""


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


# ---------------------------------------------------------------------------
# Order-preserving coverage ranks and contiguous shard rebalancing
# ---------------------------------------------------------------------------

_SHARD_REGION_MAX = 1024
_SHARD_POINT_MAX = 64
_SHARD_WORKER_MIN = 2
_SHARD_WORKER_MAX = 6
_SHARD_CAPACITY_MAX = 1 << 64


def _validate_shard_pair(value, description):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{description} must be an (x, y) coordinate pair')
    x, y = value
    # _coordinates rejects booleans, non-integers and out-of-int32 values.
    _coordinates((x, y))
    return x, y


def _validate_shard_point(point, bounds, description):
    x, y = _validate_shard_pair(point, description)
    if not (bounds.left <= x <= bounds.right
            and bounds.bottom <= y <= bounds.top):
        raise ValueError(f'{description} must lie inside bounds')
    return x, y


def _validate_shard_points(points, bounds):
    if isinstance(points, str) or not isinstance(points, (list, tuple)):
        raise ValueError('points must be a sequence of (x, y) pairs')
    if len(points) > _SHARD_POINT_MAX:
        raise ValueError(f'at most {_SHARD_POINT_MAX} points are supported')
    return tuple(_validate_shard_point(point, bounds, 'point')
                 for point in points)


def _validate_shard_limits(limits):
    if isinstance(limits, str) or not isinstance(limits, (list, tuple)):
        raise ValueError('limits must be a sequence of capacity pairs')
    if not _SHARD_WORKER_MIN <= len(limits) <= _SHARD_WORKER_MAX:
        raise ValueError('limits must contain 2..6 worker capacity pairs')
    normalized = []
    for item in limits:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('each limit must be a (minimum, maximum) pair')
        low, high = item
        # bool is an int subclass but capacity bounds must be real integers.
        if type(low) is not int or type(high) is not int:
            raise ValueError('capacity bounds must be non-boolean integers')
        if not 0 <= low <= _SHARD_CAPACITY_MAX:
            raise ValueError('capacity lower bound must be in [0, 2**64]')
        if not 0 <= high <= _SHARD_CAPACITY_MAX:
            raise ValueError('capacity upper bound must be in [0, 2**64]')
        if low > high:
            raise ValueError('capacity minimum must not exceed maximum')
        normalized.append((low, high))
    return tuple(normalized)


def _validate_shard_fences(fences, worker_count, bounds):
    if isinstance(fences, str) or not isinstance(fences, (list, tuple)):
        raise ValueError('fences must be a sequence of (x, y) coordinates')
    if len(fences) != worker_count - 1:
        raise ValueError('fences must have exactly worker_count - 1 coordinates')
    normalized = []
    previous = None
    for fence in fences:
        coordinate = _validate_shard_point(fence, bounds, 'fence')
        if previous is not None and coordinate <= previous:
            raise ValueError('fence coordinates must be strictly ascending '
                             'in (x, y) lexicographic order')
        previous = coordinate
        normalized.append(coordinate)
    return tuple(normalized)


def _validate_shard_pins(pins, bounds):
    if isinstance(pins, str) or not isinstance(pins, (list, tuple)):
        raise ValueError('pins must be a sequence of (x, y) coordinates')
    if len(pins) > _SHARD_POINT_MAX:
        raise ValueError(f'at most {_SHARD_POINT_MAX} pins are supported')
    normalized = []
    seen = set()
    for pin in pins:
        coordinate = _validate_shard_point(pin, bounds, 'pin')
        if coordinate in seen:
            raise ValueError('pins must be distinct')
        seen.add(coordinate)
        normalized.append(coordinate)
    return tuple(normalized)


class _OrderedCoverage:
    """Distinct covered integer points of one map section in (x, y) order.

    Every clipped rectangle boundary becomes an x or y grid line, so coverage
    is constant inside each compressed x-slab.  A slab contributes
    ``width * covered_y_length`` addresses, and rank facts plus rank->coordinate
    lookup are answered from the compressed runs without enumerating the
    potentially 2**64 integer points of a full int32 plane.
    """

    __slots__ = ('bounds', 'xs', 'ys', 'nx', 'ny', 'grid_spans',
                 'covered_y', 'prefix', 'total')

    def __init__(self, snapshot, bounds):
        self.bounds = bounds
        bl, br = bounds.left, bounds.right
        bb, bt = bounds.bottom, bounds.top
        x_lines = {bl, br + 1}
        y_lines = {bb, bt + 1}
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
        self.grid_spans = tuple(
            (bisect_left(self.xs, x0), bisect_left(self.xs, x1),
             bisect_left(self.ys, y0), bisect_left(self.ys, y1))
            for x0, x1, y0, y1 in spans)

        # Sweep x-slabs, maintaining the covered-count profile over y cells.
        events = [[] for _ in range(self.nx + 1)]
        for xi0, xi1, yj0, yj1 in self.grid_spans:
            events[xi0].append((yj0, yj1, 1))
            events[xi1].append((yj0, yj1, -1))
        y_count = [0] * self.ny
        covered_y = [0] * self.nx
        for i in range(self.nx):
            for yj0, yj1, delta in events[i]:
                for j in range(yj0, yj1):
                    y_count[j] += delta
            length = 0
            j = 0
            while j < self.ny:
                if y_count[j] <= 0:
                    j += 1
                    continue
                run_end = j
                while run_end < self.ny and y_count[run_end] > 0:
                    run_end += 1
                length += self.ys[run_end] - self.ys[j]
                j = run_end
            covered_y[i] = length
        self.covered_y = tuple(covered_y)

        # prefix[i] = number of addresses in grid slabs strictly before i.
        prefix = [0] * (self.nx + 1)
        for i in range(self.nx):
            prefix[i + 1] = (prefix[i]
                             + (self.xs[i + 1] - self.xs[i]) * covered_y[i])
        self.prefix = tuple(prefix)
        self.total = prefix[self.nx]

    def y_runs(self, slab):
        """Merged covered half-open y intervals of one x-slab."""
        ys = self.ys
        intervals = []
        for xi0, xi1, yj0, yj1 in self.grid_spans:
            if xi0 <= slab < xi1:
                intervals.append((ys[yj0], ys[yj1]))
        intervals.sort()
        runs = []
        for start, end in intervals:
            if runs and start <= runs[-1][1]:
                if end > runs[-1][1]:
                    runs[-1] = (runs[-1][0], end)
            else:
                runs.append((start, end))
        return tuple(runs)

    def rank_and_covered(self, x, y):
        """Return (addresses strictly before (x, y), whether it is covered).

        For an uncovered coordinate the first component is its insertion rank
        in the sorted distinct address set.
        """
        slab = bisect_right(self.xs, x) - 1
        base = (self.prefix[slab]
                + (x - self.xs[slab]) * self.covered_y[slab])
        before = 0
        covered = False
        for start, end in self.y_runs(slab):
            if start <= y < end:
                covered = True
            before += max(0, min(end, y) - start)
        return base + before, covered

    def coordinate_at_rank(self, rank):
        """Coordinate of the address at ``rank``; None for rank == total."""
        if rank == self.total:
            return None
        slab = bisect_right(self.prefix, rank) - 1
        local = rank - self.prefix[slab]
        y_columns = self.covered_y[slab]
        column, within_column = divmod(local, y_columns)
        x = self.xs[slab] + column
        consumed = 0
        for start, end in self.y_runs(slab):
            length = end - start
            if within_column < consumed + length:
                return x, start + (within_column - consumed)
            consumed += length
        raise RuntimeError('compressed rank mapping failed')


def _shard_overlap(left_old, right_old, left_new, right_new):
    """Exact length of the intersection of two half-open rank intervals."""
    low = max(left_old, left_new)
    high = min(right_old, right_new)
    return high - low if high > low else 0


def _solve_shard_boundaries(worker_count, total, old_cuts, limits, pins):
    """Optimal non-decreasing boundary ranks for one re-sharding.

    Variables are R_0=0 <.. non-decreasing ..> R_k=total with k workers;
    shard i has size R_{i+1}-R_i and must lie in limits[i].  Pins are
    (rank, old_worker) and impose R_o <= rank < R_{o+1}.  The objective
    maximizes same-worker address overlap (equivalently minimizes migrations),
    with the lexicographically smallest (R_1, ..., R_{k-1}) winning ties.

    The objective is piecewise linear with breakpoints only at the old cuts
    and pin ranks.  Inside one ordering regime it is linear over a
    difference-constraint polytope whose matrix is totally unimodular, so an
    integer optimum sits at a vertex whose coordinates are event anchors
    propagated along the chain edges through tight capacity bounds
    (L_i or U_i).  The candidate closure below contains every such vertex; the
    final chain DP enforces all constraints and applies the exact objective
    and lexicographic tie-break.
    """
    k = worker_count
    lower = tuple(item[0] for item in limits)
    upper = tuple(item[1] for item in limits)

    pin_low = [0] * (k + 1)
    pin_high = [total] * (k + 1)
    pin_low[0] = pin_high[0] = 0
    pin_low[k] = pin_high[k] = total
    for rank, old_worker in pins:
        # R_o <= rank < R_{o+1}; integer ranks make the right bound rank + 1.
        if rank < pin_high[old_worker]:
            pin_high[old_worker] = rank
        right_lower = rank + 1
        if right_lower > pin_low[old_worker + 1]:
            pin_low[old_worker + 1] = right_lower
    for node in range(k + 1):
        if pin_low[node] > pin_high[node]:
            return None

    anchors = {0, total}
    anchors.update(old_cuts[1:k])
    for rank, _old_worker in pins:
        anchors.add(rank)
        anchors.add(rank + 1)
    anchor_values = set()
    for value in anchors:
        anchor_values.add(value)
        # Integer strict-order regime boundaries sit one unit off a constant.
        anchor_values.add(value - 1)
        anchor_values.add(value + 1)

    candidates = [None] * (k + 1)
    candidates[0] = (0,)
    candidates[k] = (total,)
    for node_index in range(1, k):
        values = set()
        for anchor in anchor_values:
            for anchor_node in range(k + 1):
                if node_index >= anchor_node:
                    edges = range(anchor_node, node_index)
                    for mask in range(1 << len(edges)):
                        value = anchor
                        for offset, edge in enumerate(edges):
                            step = (upper[edge] if (mask >> offset) & 1
                                    else lower[edge])
                            value += step
                        values.add(value)
                else:
                    edges = range(node_index, anchor_node)
                    for mask in range(1 << len(edges)):
                        value = anchor
                        for offset, edge in enumerate(edges):
                            step = (upper[edge] if (mask >> offset) & 1
                                    else lower[edge])
                            value -= step
                        values.add(value)
        candidates[node_index] = tuple(sorted(
            value for value in values
            if 0 <= value <= total
            and pin_low[node_index] <= value <= pin_high[node_index]))
        if not candidates[node_index]:
            return None

    # Layer DP: state R_i = value maps to (best same-worker overlap, path
    # (R_0, ..., R_i)); for a fixed state only the best score and then the
    # lexicographically smallest prefix can matter.
    dp = {0: (0, (0,))}
    for edge in range(k):
        next_values = candidates[edge + 1]
        current_sorted = sorted(dp)
        next_dp = {}
        cap_low, cap_high = lower[edge], upper[edge]
        old_left, old_right = old_cuts[edge], old_cuts[edge + 1]
        for new_right in next_values:
            band_low = new_right - cap_high
            band_high = new_right - cap_low
            first = bisect_left(current_sorted, band_low)
            last = bisect_right(current_sorted, band_high)
            best_score = None
            best_path = None
            for position in range(first, last):
                new_left = current_sorted[position]
                score, path = dp[new_left]
                if cap_low <= new_right - new_left <= cap_high:
                    candidate_score = score + _shard_overlap(
                        old_left, old_right, new_left, new_right)
                    candidate_path = path + (new_right,)
                    if (best_score is None
                            or candidate_score > best_score
                            or (candidate_score == best_score
                                and candidate_path < best_path)):
                        best_score = candidate_score
                        best_path = candidate_path
            if best_score is not None:
                next_dp[new_right] = (best_score, best_path)
        dp = next_dp
        if not dp:
            return None

    final = dp.get(total)
    if final is None:
        return None
    stay_score, full_path = final
    boundary_ranks = full_path[1:-1]
    return boundary_ranks, total - stay_score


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


def _decode_index_rectangle(values):
    """Return the legal int32 index rectangle encoded by a row, else None."""
    if any(value is None for value in values):
        return None
    try:
        rectangle = Rectangle(*values)
    except ValueError:
        return None
    return rectangle


def _difference_minus(outer, inner):
    """Closed integer rectangles covering ``outer`` minus ``inner``."""
    pl, pr, pb, pt = outer
    ql, qr, qb, qt = inner
    pieces = []
    # Above and below the inner band, spanning all of outer's width.
    if pb <= min(pt, qb - 1):
        pieces.append((pl, pr, pb, min(pt, qb - 1)))
    if max(pb, qt + 1) <= pt:
        pieces.append((pl, pr, max(pb, qt + 1), pt))
    # Within the inner band's rows, the outer pieces left and right of it.
    mb, mt = max(pb, qb), min(pt, qt)
    if mb <= mt:
        if pl <= min(pr, ql - 1):
            pieces.append((pl, min(pr, ql - 1), mb, mt))
        if max(pl, qr + 1) <= pr:
            pieces.append((max(pl, qr + 1), pr, mb, mt))
    return pieces


def _audit_windows(actual, indexed):
    """Closed integer rectangles of points whose index result is unreliable.

    A point is affected only when exactly one of the region's old index
    rectangle and its authority rectangle covers it.  A missing index row
    contributes no index coverage, so its affected set is just the authority
    rectangle.  Behaviour is the union across findings; a covered-by-both or
    covered-by-neither point is reliable even if global counts coincide.
    """
    al, ar, ab, at = actual.left, actual.right, actual.bottom, actual.top
    if indexed is None:
        return [(al, ar, ab, at)]
    il, ir, ib, it = indexed.left, indexed.right, indexed.bottom, indexed.top
    pieces = _difference_minus((al, ar, ab, at), (il, ir, ib, it))
    pieces.extend(_difference_minus((il, ir, ib, it), (al, ar, ab, at)))
    return pieces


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


# ---------------------------------------------------------------------------
# Moving-collection route contacts and continuous relay planning
# ---------------------------------------------------------------------------

_ROUTE_NAME_LIMIT = 8
_ROUTE_NAME_BYTES_MAX = 64
_ROUTE_VERTEX_MIN = 2
_ROUTE_VERTEX_MAX = 32
_ROUTE_GATE_LIMIT = 16
_ROUTE_MAX_SWITCHES = 6
# At most 31 nonzero axis-aligned segments, each spanning the full signed
# int32 axis range, so the longest route is exactly 31 * (2**32 - 1) steps.
_ROUTE_MAX_RUN = 31 * (2 ** 32 - 1)


def _validate_route_name(name):
    if not isinstance(name, str):
        raise ValueError('route region names must be strings')
    try:
        raw = name.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError(
            'route region names must be printable ASCII') from exc
    if (not 1 <= len(raw) <= _ROUTE_NAME_BYTES_MAX
            or any(not 32 <= byte <= 126 for byte in raw)):
        raise ValueError(
            'route region names must be 1-64 bytes of printable ASCII')
    return name


def _validate_route_names(names):
    if isinstance(names, str) or not isinstance(names, (list, tuple)):
        raise ValueError('names must be a sequence of at most 8 region names')
    if len(names) > _ROUTE_NAME_LIMIT:
        raise ValueError('at most 8 route region names are supported')
    normalized = []
    seen = set()
    for name in names:
        _validate_route_name(name)
        if name in seen:
            raise ValueError('route region names must be distinct')
        seen.add(name)
        normalized.append(name)
    return tuple(normalized)


def _validate_route_vertices(vertices):
    if (not isinstance(vertices, (list, tuple))
            or not _ROUTE_VERTEX_MIN <= len(vertices) <= _ROUTE_VERTEX_MAX):
        raise ValueError('vertices must be a sequence of 2..32 integer points')
    points = []
    for point in vertices:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError('each vertex must be an (x, y) pair')
        x, y = point
        # _coordinates rejects booleans, non-integers and out-of-int32 values.
        _coordinates((x, y))
        points.append((x, y))
    for index in range(len(points) - 1):
        x0, y0 = points[index]
        x1, y1 = points[index + 1]
        horizontal = y0 == y1 and x0 != x1
        vertical = x0 == x1 and y0 != y1
        if not horizontal and not vertical:
            raise ValueError(
                'every consecutive vertex pair must be a nonzero horizontal '
                'or vertical segment')
    return tuple(points)


def _validate_route_gates(gates):
    if not isinstance(gates, Mapping):
        raise ValueError(
            'gates must be a mapping of (from_name, to_name) to Rectangle')
    if len(gates) > _ROUTE_GATE_LIMIT:
        raise ValueError('at most 16 handoff gates are supported')
    normalized = {}
    for key, rectangle in gates.items():
        if not isinstance(key, (list, tuple)) or len(key) != 2:
            raise ValueError('each gate key must be a (from_name, to_name) pair')
        from_name, to_name = key
        _validate_route_name(from_name)
        _validate_route_name(to_name)
        if from_name == to_name:
            raise ValueError('gate endpoints must be two distinct region names')
        if not isinstance(rectangle, Rectangle):
            raise ValueError('each gate value must be a Rectangle')
        normalized[(from_name, to_name)] = rectangle
    return normalized


def _validate_route_run_limits(min_run, max_run, max_switches):
    if type(min_run) is not int or not 1 <= min_run <= _ROUTE_MAX_RUN:
        raise ValueError(
            f'min_run must be a non-boolean integer in [1, {_ROUTE_MAX_RUN}]')
    if (type(max_run) is not int
            or not min_run <= max_run <= _ROUTE_MAX_RUN):
        raise ValueError(
            'max_run must be a non-boolean integer with '
            f'min_run <= max_run <= {_ROUTE_MAX_RUN}')
    if (type(max_switches) is not int
            or not 0 <= max_switches <= _ROUTE_MAX_SWITCHES):
        raise ValueError(
            'max_switches must be a non-boolean integer in [0, 6]')


def _merge_offset_intervals(intervals):
    """Merge inclusive integer offset intervals; adjacent runs stay one."""
    ordered = sorted((int(lo), int(hi)) for lo, hi in intervals
                     if lo <= hi)
    merged = []
    for lo, hi in ordered:
        if merged and lo <= merged[-1][1] + 1:
            if hi > merged[-1][1]:
                merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _intersect_offset_intervals(left, right):
    """Intersection of two merged inclusive interval sequences."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        lo = max(left[i][0], right[j][0])
        hi = min(left[i][1], right[j][1])
        if lo <= hi:
            result.append((lo, hi))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return tuple(result)


def _offset_interval_contains(intervals, value):
    for lo, hi in intervals:
        if lo <= value <= hi:
            return True
        if lo > value:
            return False
    return False


class _Route:
    """An offset-indexed axis-aligned polyline.

    Every geometric fact is reduced to inclusive integer step-offset
    intervals per vertex segment, so a segment spanning the whole int32 axis
    (over four billion unit steps) costs O(1) memory and time.  Revisits keep
    distinct global offsets because the cumulative ``base`` grows along the
    walk.
    """

    __slots__ = ('points', 'segments', 'length')

    def __init__(self, vertices):
        self.points = _validate_route_vertices(vertices)
        segments = []
        base = 0
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            length = abs(x1 - x0) if y0 == y1 else abs(y1 - y0)
            segments.append((base, length, x0, y0, x1, y1))
            base += length
        self.segments = tuple(segments)
        self.length = base

    def segment_interval(self, segment, rectangle):
        """Global inclusive offsets covered by ``rectangle`` on one segment."""
        base, _length, x0, y0, x1, y1 = segment
        if y0 == y1:  # horizontal segment at fixed y
            if not rectangle.bottom <= y0 <= rectangle.top:
                return None
            low = max(min(x0, x1), rectangle.left)
            high = min(max(x0, x1), rectangle.right)
            if low > high:
                return None
            if x1 > x0:
                step_lo, step_hi = low - x0, high - x0
            else:  # travelling toward smaller x
                step_lo, step_hi = x0 - high, x0 - low
        else:  # vertical segment at fixed x
            if not rectangle.left <= x0 <= rectangle.right:
                return None
            low = max(min(y0, y1), rectangle.bottom)
            high = min(max(y0, y1), rectangle.top)
            if low > high:
                return None
            if y1 > y0:
                step_lo, step_hi = low - y0, high - y0
            else:  # travelling toward smaller y
                step_lo, step_hi = y0 - high, y0 - low
        return base + step_lo, base + step_hi

    def intervals_for(self, rectangle):
        """All maximal merged contact offsets of one rectangle on the route."""
        if rectangle is None:
            return ()
        pieces = []
        for segment in self.segments:
            interval = self.segment_interval(segment, rectangle)
            if interval is not None:
                pieces.append(interval)
        return _merge_offset_intervals(pieces)


def _forward_segment_ends(p_starts, contacts, min_run, max_run):
    """Project possible segment start offsets to its possible end offsets.

    A segment named by one region must stay inside a single maximal contact
    interval ``[cs, ce]`` of that region and have integer length in
    ``[min_run, max_run]``.  Over a contiguous start range the achievable end
    offsets form one contiguous integer interval per contact, so no unit step
    is enumerated.
    """
    produced = []
    m, m_max = min_run, max_run
    for u, v in p_starts:
        for cs, ce in contacts:
            pu = max(u, cs)
            pv = min(v, ce)
            if pu > pv:
                continue
            # A start p can only host a segment of at least m steps inside C
            # when p + m <= ce.
            q = min(pv, ce - m)
            if pu > q:
                continue
            lo = pu + m
            hi = min(q + m_max, ce)
            if lo <= hi:
                produced.append((lo, hi))
    return _merge_offset_intervals(produced)


def _backward_segment_starts(h_ends, contacts, min_run, max_run):
    """Inverse projection: possible segment start offsets for given ends."""
    produced = []
    m, m_max = min_run, max_run
    for hl, hr in h_ends:
        for cs, ce in contacts:
            a = max(hl, cs)
            d = min(hr, ce)
            if a > d:
                continue
            lo = max(a - m_max, cs)
            hi = min(d - m, ce)
            if lo <= hi:
                produced.append((lo, hi))
    return _merge_offset_intervals(produced)


def _route_plan_exists_layers(route, names, contacts, gate_sets,
                              min_run, max_run, max_switches):
    """Layer-wise forward reachability.

    Layer k maps a region name to the union of offsets at which a valid
    k-segment prefix ending with that name can stand.  A boundary p between
    names a and b additionally has to lie in the merged offset set of gate
    ``(a, b)``.  Returns the first feasible segment count k (minimal switches
    + 1) and the list of layers, or ``None`` when nothing reaches the route
    end within the switch budget.
    """
    limit_segments = max_switches + 1
    layers = []
    total = route.length
    for k in range(1, limit_segments + 1):
        current = {name: () for name in names}
        if k == 1:
            for name in names:
                current[name] = _forward_segment_ends(
                    ((0, 0),), contacts[name], min_run, max_run)
        else:
            previous = layers[-1]
            for from_name in names:
                from_set = previous[from_name]
                if not from_set:
                    continue
                for to_name in names:
                    if to_name == from_name:
                        continue
                    gate_set = gate_sets.get((from_name, to_name))
                    if not gate_set:
                        continue
                    boundary = _intersect_offset_intervals(from_set, gate_set)
                    if not boundary:
                        continue
                    ends = _forward_segment_ends(
                        boundary, contacts[to_name], min_run, max_run)
                    if ends:
                        current[to_name] = _merge_offset_intervals(
                            list(current[to_name]) + list(ends))
        layers.append(current)
        if any(_offset_interval_contains(current[name], total)
               for name in names):
            return k, layers
    return None


class Coverage:
    _AUDIT_REGION_MAX = 65536
    _AUDIT_BATCH_MAX = 128
    _AUDIT_META_KEY = 'enabled'

    def __init__(self, path):
        self.path = path
        with self._db(write=True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS areas (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)')
            db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS boxes USING rtree_i32(id,left,right,bottom,top)')
            db.execute('CREATE TABLE IF NOT EXISTS audit_meta '
                       '(key TEXT PRIMARY KEY, value INTEGER NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS audit_regions '
                       '(name TEXT PRIMARY KEY, left INTEGER NOT NULL, '
                       'right INTEGER NOT NULL, bottom INTEGER NOT NULL, '
                       'top INTEGER NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS audit_findings '
                       '(name TEXT PRIMARY KEY, '
                       'actual_left INTEGER NOT NULL, actual_right INTEGER NOT NULL, '
                       'actual_bottom INTEGER NOT NULL, actual_top INTEGER NOT NULL, '
                       'indexed_left INTEGER, indexed_right INTEGER, '
                       'indexed_bottom INTEGER, indexed_top INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS audit_windows '
                       '(name TEXT NOT NULL, '
                       'left INTEGER NOT NULL, '
                       'right INTEGER NOT NULL, bottom INTEGER NOT NULL, '
                       'top INTEGER NOT NULL)')

    @contextmanager
    def _db(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    # ------------------------------------------------------------------
    # Shared row helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _audit_state(db):
        try:
            row = db.execute(
                'SELECT value FROM audit_meta WHERE key=?',
                (Coverage._AUDIT_META_KEY,)).fetchone()
        except sqlite3.OperationalError:
            return False
        return row is not None and row[0] == 1

    @staticmethod
    def _require_enabled(db):
        if not Coverage._audit_state(db):
            raise RuntimeError('index audit is not enabled for this database')

    @staticmethod
    def _write_box(db, name, rectangle):
        db.execute('INSERT OR IGNORE INTO areas(name) VALUES (?)', (name,))
        key = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()[0]
        db.execute('INSERT OR REPLACE INTO boxes VALUES (?,?,?,?,?)',
                   (key, rectangle.left, rectangle.right,
                    rectangle.bottom, rectangle.top))

    @staticmethod
    def _delete_box(db, name):
        row = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()
        if row is None:
            return False
        db.execute('DELETE FROM boxes WHERE id=?', row)
        db.execute('DELETE FROM areas WHERE id=?', row)
        return True

    @staticmethod
    def _load_authority(db):
        rows = db.execute('SELECT name, left, right, bottom, top '
                          'FROM audit_regions').fetchall()
        return {name: Rectangle(left, right, bottom, top)
                for name, left, right, bottom, top in rows}

    @staticmethod
    def _load_index_rows(db):
        rows = db.execute('SELECT a.name, b.left, b.right, b.bottom, b.top '
                          'FROM boxes b JOIN areas a ON a.id=b.id').fetchall()
        return {name: (left, right, bottom, top)
                for name, left, right, bottom, top in rows}

    @staticmethod
    def _insert_windows(db, rows):
        for name, window in rows:
            db.execute('INSERT INTO audit_windows(name, left, right, bottom, top) '
                       'VALUES (?,?,?,?,?)', (name,) + window)

    def _windows_for(self, name, actual, indexed):
        return [(name, window)
                for window in _audit_windows(actual, indexed)]

    def _reconcile(self, db, names):
        """Drop findings a normal write has just rewritten, with their windows."""
        if not db.execute('SELECT 1 FROM audit_findings LIMIT 1').fetchone():
            return
        for name in names:
            db.execute('DELETE FROM audit_windows WHERE name=?', (name,))
            db.execute('DELETE FROM audit_findings WHERE name=?', (name,))

    def _check_authority_capacity(self, db, name):
        if db.execute('SELECT 1 FROM audit_regions WHERE name=?', (name,)).fetchone():
            return
        count = db.execute('SELECT COUNT(*) FROM audit_regions').fetchone()[0]
        if count >= self._AUDIT_REGION_MAX:
            raise ValueError('at most 65536 regions are supported')

    def _current_enabled(self):
        with self._db() as db:
            return self._audit_state(db)

    # ------------------------------------------------------------------
    # Index audit
    # ------------------------------------------------------------------
    def enable_index_audit(self):
        with self._db(write=True) as db:
            if self._audit_state(db):
                return None
            raw = self._load_index_rows(db)
            adopted = {}
            for name, values in raw.items():
                rectangle = _decode_index_rectangle(values)
                if rectangle is not None:
                    adopted[name] = rectangle
            if len(adopted) > self._AUDIT_REGION_MAX:
                raise ValueError('at most 65536 regions are supported')
            for name in sorted(adopted):
                rectangle = adopted[name]
                db.execute('INSERT OR REPLACE INTO audit_regions '
                           '(name, left, right, bottom, top) VALUES (?,?,?,?,?)',
                           (name, rectangle.left, rectangle.right,
                            rectangle.bottom, rectangle.top))
            db.execute('INSERT INTO audit_meta(key, value) VALUES (?, ?)',
                       (self._AUDIT_META_KEY, 1))
        return None

    def audit_index(self):
        with self._db(write=True) as db:
            self._require_enabled(db)
            authority = self._load_authority(db)
            raw = self._load_index_rows(db)
            findings = []
            windows = []
            for name in sorted(authority):
                actual = authority[name]
                values = raw.get(name)
                if values is None:
                    faulty, indexed = True, None
                else:
                    indexed = _decode_index_rectangle(values)
                    if indexed is None:
                        # Outside the stated fault scope (not a legal
                        # replacement rectangle), so it is not audited.
                        continue
                    faulty = indexed != actual
                if not faulty:
                    continue
                findings.append((name, actual, indexed))
                windows.extend(self._windows_for(name, actual, indexed))
            db.execute('DELETE FROM audit_findings')
            db.execute('DELETE FROM audit_windows')
            for name, actual, indexed in findings:
                db.execute(
                    'INSERT INTO audit_findings VALUES (?,?,?,?,?,?,?,?,?)',
                    (name, actual.left, actual.right, actual.bottom, actual.top,
                     None if indexed is None else indexed.left,
                     None if indexed is None else indexed.right,
                     None if indexed is None else indexed.bottom,
                     None if indexed is None else indexed.top))
            self._insert_windows(db, windows)
            return tuple(findings)

    def match_indexed(self, x, y):
        _coordinates((x, y))
        with self._db() as db:
            if not self._audit_state(db):
                raise RuntimeError('index audit is not enabled for this database')
            blocked = db.execute(
                'SELECT 1 FROM audit_windows WHERE left<=? AND right>=? '
                'AND bottom<=? AND top>=? LIMIT 1',
                (x, x, y, y)).fetchone()
            if blocked is not None:
                raise IndexUnavailable()
            rows = db.execute(
                'SELECT a.name FROM boxes b JOIN areas a ON a.id=b.id '
                'WHERE b.left<=? AND b.right>=? AND b.bottom<=? AND b.top>=? '
                'ORDER BY a.name', (x, x, y, y))
            return tuple(name for name, in rows)

    def repair_index(self, batch, checkpoint):
        if not self._current_enabled():
            raise RuntimeError('index audit is not enabled for this database')
        if type(batch) is not int or not 1 <= batch <= self._AUDIT_BATCH_MAX:
            raise ValueError('batch must be an integer in [1, 128]')
        if not callable(checkpoint):
            raise ValueError('checkpoint must be callable')
        total = 0
        while True:
            with self._db(write=True) as db:
                self._require_enabled(db)
                names = tuple(row[0] for row in db.execute(
                    'SELECT name FROM audit_findings ORDER BY name LIMIT ?',
                    (batch,)))
                if not names:
                    break
                for name in names:
                    row = db.execute(
                        'SELECT left, right, bottom, top FROM audit_regions '
                        'WHERE name=?', (name,)).fetchone()
                    if row is None:
                        self._delete_box(db, name)
                    else:
                        self._write_box(db, name, Rectangle(*row))
                    db.execute('DELETE FROM audit_windows WHERE name=?', (name,))
                    db.execute('DELETE FROM audit_findings WHERE name=?',
                               (name,))
            total += len(names)
            checkpoint(names)
        return total

    def set(self, name, area):
        if not isinstance(name, str) or not name or not isinstance(area, Rectangle):
            raise ValueError('expected a name and a rectangle')
        with self._db(write=True) as db:
            enabled = self._audit_state(db)
            if enabled:
                self._check_authority_capacity(db, name)
            self._write_box(db, name, area)
            if enabled:
                db.execute('INSERT OR REPLACE INTO audit_regions '
                           '(name, left, right, bottom, top) VALUES (?,?,?,?,?)',
                           (name, area.left, area.right, area.bottom, area.top))
                self._reconcile(db, (name,))

    def remove(self, name):
        with self._db(write=True) as db:
            enabled = self._audit_state(db)
            row = db.execute('SELECT id FROM areas WHERE name=?', (name,)).fetchone()
            authority = (enabled
                         and db.execute('SELECT 1 FROM audit_regions WHERE name=?',
                                        (name,)).fetchone() is not None)
            if row is None and not authority:
                return False
            if row is not None:
                db.execute('DELETE FROM boxes WHERE id=?', row)
                db.execute('DELETE FROM areas WHERE id=?', row)
            if enabled:
                db.execute('DELETE FROM audit_regions WHERE name=?', (name,))
                self._reconcile(db, (name,))
            return True

    def match(self, x, y):
        _coordinates((x, y))
        with self._db() as db:
            if not self._audit_state(db):
                rows = db.execute('SELECT a.name FROM boxes b JOIN areas a ON a.id=b.id '
                                  'WHERE b.left<=? AND b.right>=? AND b.bottom<=? AND b.top>=? ORDER BY a.name',
                                  (x, x, y, y))
                return tuple(name for name, in rows)
            authority = db.execute(
                'SELECT name FROM audit_regions WHERE left<=? AND right>=? '
                'AND bottom<=? AND top>=? ORDER BY name',
                (x, x, y, y)).fetchall()
            blocked = db.execute(
                'SELECT 1 FROM audit_windows WHERE left<=? AND right>=? '
                'AND bottom<=? AND top>=? LIMIT 1',
                (x, x, y, y)).fetchone()
            if blocked is not None:
                return tuple(name for name, in authority)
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
        snapshot = self._load_snapshot(use_authority=True)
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

        snapshot = self._load_snapshot(use_authority=True)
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
    # Order-preserving coverage ranks and shard rebalancing
    # ------------------------------------------------------------------
    def coverage_rank(self, bounds, points):
        """Inventory ranks for probe points against one current map section.

        Returns ``(total_covered_addresses, ((rank_before, covered), ...))``
        in the caller's point order.  Every call loads exactly one snapshot;
        the audit authority geometry wins when index audit is enabled.  The
        call is read-only.
        """
        _validate_bounds(bounds)
        normalized_points = _validate_shard_points(points, bounds)
        snapshot = self._load_snapshot(use_authority=True)
        if len(snapshot) > _SHARD_REGION_MAX:
            raise ValueError('at most 1024 regions are supported')
        ordered = _OrderedCoverage(snapshot, bounds)
        results = tuple(ordered.rank_and_covered(x, y)
                       for x, y in normalized_points)
        return ordered.total, results

    def plan_shards(self, bounds, fences, limits, pins):
        """Rebalance contiguous worker shards with minimum migration.

        ``fences`` are the old ascending (x, y) cut coordinates (a coordinate
        equal to a cut belongs to the right worker); ``limits`` gives each
        worker's inclusive ``(min, max)`` address count; ``pins`` are distinct
        in-flight covered addresses that must keep their old worker.

        Returns ``(fence_items, counts, migrations)`` where each fence item
        is ``(rank, coordinate_at_rank)`` (coordinate ``None`` at rank total),
        or ``None`` when capacity or pin constraints are unsatisfiable (which
        includes a pinned address that lost coverage).  Read-only and based on
        one current map section.
        """
        _validate_bounds(bounds)
        normalized_limits = _validate_shard_limits(limits)
        worker_count = len(normalized_limits)
        normalized_fences = _validate_shard_fences(
            fences, worker_count, bounds)
        normalized_pins = _validate_shard_pins(pins, bounds)

        snapshot = self._load_snapshot(use_authority=True)
        if len(snapshot) > _SHARD_REGION_MAX:
            raise ValueError('at most 1024 regions are supported')
        ordered = _OrderedCoverage(snapshot, bounds)
        total = ordered.total

        # Old coordinate cuts become insertion ranks: ranks strictly below the
        # fence coordinate stay left; the fence point itself (when covered) and
        # everything at or after it goes to the right worker.
        old_cuts = [0] * (worker_count + 1)
        old_cuts[worker_count] = total
        for index, (fx, fy) in enumerate(normalized_fences, start=1):
            old_cuts[index] = ordered.rank_and_covered(fx, fy)[0]
        old_cuts = tuple(old_cuts)

        pin_facts = []
        for px, py in normalized_pins:
            rank, covered = ordered.rank_and_covered(px, py)
            if not covered:
                return None
            old_worker = bisect_right(old_cuts, rank) - 1
            pin_facts.append((rank, old_worker))

        solved = _solve_shard_boundaries(
            worker_count, total, old_cuts, normalized_limits, tuple(pin_facts))
        if solved is None:
            return None
        boundary_ranks, migration = solved

        fence_items = tuple(
            (rank, ordered.coordinate_at_rank(rank))
            for rank in boundary_ranks)
        extended = (0,) + boundary_ranks + (total,)
        counts = tuple(extended[i + 1] - extended[i]
                       for i in range(worker_count))
        return fence_items, counts, migration

    # ------------------------------------------------------------------
    # Moving-collection route contacts and relay planning
    # ------------------------------------------------------------------
    def _load_named_snapshot(self, names):
        """One consistent read of exactly the requested candidate regions.

        The audit authority wins whenever auditing is enabled; otherwise the
        SQLite rtree-backed index rows are the current map section.
        """
        if not names:
            return {}
        placeholders = ','.join('?' for _ in names)
        with self._db() as db:
            if self._audit_state(db):
                rows = db.execute(
                    f'SELECT name, left, right, bottom, top '
                    f'FROM audit_regions WHERE name IN ({placeholders})',
                    names).fetchall()
            else:
                rows = db.execute(
                    f'SELECT a.name, b.left, b.right, b.bottom, b.top '
                    f'FROM boxes b JOIN areas a ON a.id = b.id '
                    f'WHERE a.name IN ({placeholders})',
                    names).fetchall()
        return {name: Rectangle(left, right, bottom, top)
                for name, left, right, bottom, top in rows}

    def route_contacts(self, vertices, names, emit):
        route = _Route(vertices)
        normalized_names = _validate_route_names(names)
        if not callable(emit):
            raise ValueError('emit must be callable')

        # Load the whole output section once; commits made by emit callbacks
        # affect only later calls.  Geometry comes from the authoritative
        # copy when index audit is enabled.
        snapshot = self._load_named_snapshot(normalized_names)

        records = []
        for name in normalized_names:
            intervals = route.intervals_for(snapshot.get(name))
            for start, end in intervals:
                records.append((start, end, name))
        # Canonical delivery order is the (start, end, name) key itself.
        records.sort()
        for start, end, name in records:
            emit(start, end, name)
        return None

    def plan_handoffs(self, vertices, names, gates, min_run, max_run,
                      max_switches):
        route = _Route(vertices)
        normalized_names = _validate_route_names(names)
        normalized_gates = _validate_route_gates(gates)
        _validate_route_run_limits(min_run, max_run, max_switches)

        snapshot = self._load_named_snapshot(normalized_names)
        contacts = {
            name: route.intervals_for(snapshot.get(name))
            for name in normalized_names}
        gate_sets = {
            key: route.intervals_for(rectangle)
            for key, rectangle in normalized_gates.items()}

        solved = _route_plan_exists_layers(
            route, normalized_names, contacts, gate_sets,
            min_run, max_run, max_switches)
        if solved is None:
            return None
        segment_count, _layers = solved
        total = route.length
        ordered_names = tuple(sorted(normalized_names))

        # Backward reachability B[r][name]: start offsets from which exactly r
        # further segments, whose first segment carries ``name``, can reach
        # the route end.  B[1] is the final segment; deeper layers project a
        # preceding segment through its contact and run-length band.
        backward = {1: {}}
        final_layer = {}
        for name in normalized_names:
            pieces = []
            for cs, ce in contacts[name]:
                if cs <= total <= ce:
                    lo = max(cs, total - max_run)
                    hi = min(ce, total - min_run)
                    if lo <= hi:
                        pieces.append((lo, hi))
            final_layer[name] = _merge_offset_intervals(pieces)
        backward[1] = final_layer
        for remaining in range(2, segment_count):
            layer = {name: () for name in normalized_names}
            previous = backward[remaining - 1]
            for first_name in normalized_names:
                pieces = []
                for next_name in normalized_names:
                    if next_name == first_name:
                        continue
                    gate_set = gate_sets.get((first_name, next_name))
                    if not gate_set:
                        continue
                    end_set = _intersect_offset_intervals(
                        previous[next_name], gate_set)
                    if not end_set:
                        continue
                    pieces.extend(_backward_segment_starts(
                        end_set, contacts[first_name],
                        min_run, max_run))
                layer[first_name] = _merge_offset_intervals(pieces)
            backward[remaining] = layer

        # Greedy lexicographic reconstruction: at every position pick the
        # smallest name that still admits a completion, then the smallest
        # end offset for that name.  The forward layers proved that a plan
        # with the minimal switch count exists, so the oracle never fails.
        plan = []
        start_offset = 0
        previous_name = None
        for position in range(1, segment_count + 1):
            remaining_after = segment_count - position
            chosen = None
            for name in ordered_names:
                if previous_name is not None and name == previous_name:
                    continue
                if previous_name is not None:
                    gate_set = gate_sets.get((previous_name, name))
                    if not gate_set or not _offset_interval_contains(
                            gate_set, start_offset):
                        continue
                end_set = _forward_segment_ends(
                    ((start_offset, start_offset),), contacts[name],
                    min_run, max_run)
                if position == segment_count:
                    if _offset_interval_contains(end_set, total):
                        chosen = (name, total)
                        break
                    continue
                completion = []
                suffix_layer = backward[remaining_after]
                for next_name in ordered_names:
                    if next_name == name:
                        continue
                    gate_set = gate_sets.get((name, next_name))
                    if not gate_set:
                        continue
                    completion.extend(_intersect_offset_intervals(
                        suffix_layer[next_name], gate_set))
                completion = _merge_offset_intervals(completion)
                candidates = _intersect_offset_intervals(end_set, completion)
                if candidates:
                    chosen = (name, candidates[0][0])
                    break
            if chosen is None:
                return None
            name, end_offset = chosen
            plan.append((name, end_offset))
            start_offset = end_offset
            previous_name = name
        return tuple(plan)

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

    def _load_snapshot(self, db=None, use_authority=False):
        if db is None:
            with self._db() as connection:
                return self._load_snapshot(connection, use_authority)
        if use_authority and self._audit_state(db):
            return self._load_authority(db)
        rows = db.execute('SELECT a.name, b.left, b.right, b.bottom, b.top '
                          'FROM boxes b JOIN areas a ON a.id=b.id').fetchall()
        return {name: Rectangle(left, right, bottom, top)
                for name, left, right, bottom, top in rows}

    # ------------------------------------------------------------------
    # Edge window export (JSON Lines transport)
    # ------------------------------------------------------------------
    def export_window(self, id, revision, bounds, sink):
        _validate_window_id(id)
        _validate_revision(revision)
        _validate_bounds(bounds)
        sink_write = getattr(sink, 'write', None)
        if not callable(sink_write):
            # Also tolerate a bare callable sink accepting bytes.
            if callable(sink):
                sink_write = sink
            else:
                raise ValueError(
                    'sink must be a binary write end with write(bytes)')
        bl, br, bb, bt = bounds.left, bounds.right, bounds.bottom, bounds.top

        # Materialize one consistent base-map section into a private temp
        # table before the first byte is written.  The materializing
        # INSERT ... SELECT is a single statement snapshot; after commit the
        # main database lock is released, so a stalled sink never blocks
        # other processes from reading or updating the main map.  The temp
        # table is disk-backed and scanned in name order, keeping a full
        # 65536-region, 1024-byte-name package inside a 64 MiB address space.
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            conn.execute('PRAGMA cache_size=-2048')
            conn.execute('PRAGMA mmap_size=0')
            conn.execute('PRAGMA temp_store=1')
            conn.execute('''CREATE TEMP TABLE _export_window_regions (
                name TEXT PRIMARY KEY,
                left INTEGER NOT NULL, right INTEGER NOT NULL,
                bottom INTEGER NOT NULL, top INTEGER NOT NULL
            ) WITHOUT ROWID''')
            conn.execute('''
                INSERT INTO _export_window_regions(name, left, right, bottom, top)
                SELECT name,
                       MAX(left, ?), MIN(right, ?),
                       MAX(bottom, ?), MIN(top, ?)
                FROM (
                    SELECT a.name AS name, b.left AS left, b.right AS right,
                           b.bottom AS bottom, b.top AS top
                    FROM boxes b JOIN areas a ON a.id = b.id
                    WHERE b.left <= ? AND b.right >= ?
                      AND b.bottom <= ? AND b.top >= ?
                      AND NOT EXISTS (
                          SELECT 1 FROM audit_meta
                          WHERE key = ? AND value = 1)
                    UNION ALL
                    SELECT name, left, right, bottom, top
                    FROM audit_regions
                    WHERE left <= ? AND right >= ?
                      AND bottom <= ? AND top >= ?
                      AND EXISTS (
                          SELECT 1 FROM audit_meta
                          WHERE key = ? AND value = 1)
                ) AS regions
            ''', (bl, br, bb, bt, br, bl, bt, bb,
                  Coverage._AUDIT_META_KEY,
                  br, bl, bt, bb, Coverage._AUDIT_META_KEY))
            conn.commit()

            total = conn.execute(
                'SELECT COUNT(*) FROM _export_window_regions').fetchone()[0]
            if total > _WINDOW_REGION_MAX:
                raise ValueError('window package exceeds 65536 regions')
            for (name,) in conn.execute(
                    'SELECT name FROM _export_window_regions'):
                _validate_window_name(name)

            digest = hashlib.sha256()
            header_bytes = _window_json_line(
                ['window', id, revision, [bl, br, bb, bt]])
            if len(header_bytes) > _WINDOW_LINE_MAX:
                raise ValueError('window header line exceeds 8192 bytes')
            sink_write(header_bytes)
            digest.update(header_bytes)

            count = 0
            cursor = conn.execute('''
                SELECT name, left, right, bottom, top
                FROM _export_window_regions ORDER BY name
            ''')
            for name, left, right, bottom, top in cursor:
                line_bytes = _window_json_line(
                    [name, left, right, bottom, top])
                if len(line_bytes) > _WINDOW_LINE_MAX:
                    raise ValueError('window region line exceeds 8192 bytes')
                # The sink contract is "write(bytes) accepts all or raises";
                # write errors propagate untouched and the receiver drops the
                # incomplete package.
                sink_write(line_bytes)
                digest.update(line_bytes)
                count += 1

            tail_bytes = _window_json_line(
                ['end', count, digest.hexdigest()])
            if len(tail_bytes) > _WINDOW_LINE_MAX:
                raise ValueError('window end line exceeds 8192 bytes')
            sink_write(tail_bytes)
            return None
        finally:
            conn.close()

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
        snapshot = self._load_snapshot(use_authority=True)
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
        snapshot = self._load_snapshot(use_authority=True)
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
            current = self._load_snapshot(db, use_authority=True)
            self._check_name_limit(current, parsed)
            verdict = self._judge(current, parsed, order, ordered, guards, width)
            if isinstance(verdict, str):
                return verdict
            enabled = self._audit_state(db)
            if enabled:
                # COMMIT replicates a wave into the independent authority
                # inside the same transaction, so its index changes and
                # fault-clearing never split across a crash.  Only this wave
                # changes the authority count; reject before writing.
                authority = self._load_authority(db)
                after = (len(set(authority) - set(ordered))
                         + sum(1 for name in ordered
                               if parsed[name][1] is not None))
                if after > self._AUDIT_REGION_MAX:
                    raise ValueError('at most 65536 regions are supported')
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
            if enabled:
                for name in ordered:
                    target = parsed[name][1]
                    if target is None:
                        db.execute('DELETE FROM audit_regions WHERE name=?', (name,))
                    else:
                        db.execute('INSERT OR REPLACE INTO audit_regions '
                                   '(name, left, right, bottom, top) '
                                   'VALUES (?,?,?,?,?)',
                                   (name, target.left, target.right,
                                    target.bottom, target.top))
                self._reconcile(db, ordered)
        return 'applied'


# ---------------------------------------------------------------------------
# Edge window package format and the bounded-slot edge cache
# ---------------------------------------------------------------------------

_WINDOW_ID_MAX = 64
_WINDOW_NAME_MAX = 1024
_WINDOW_REGION_MAX = 65536
_WINDOW_LINE_MAX = 8192
_REVISION_MAX = (1 << 63) - 1
_SHA256_HEX = re.compile(r'[0-9a-f]{64}\Z')


def _validate_window_id(value):
    if not isinstance(value, str):
        raise ValueError('window id must be a string')
    try:
        raw = value.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError('window id must be printable ASCII') from exc
    if (not 1 <= len(raw) <= _WINDOW_ID_MAX
            or any(not 32 <= byte <= 126 for byte in raw)):
        raise ValueError('window id must be 1-64 bytes of printable ASCII')
    return value


def _validate_revision(value):
    # bool is a subclass of int but versions must be real integers.
    if type(value) is not int or not 1 <= value <= _REVISION_MAX:
        raise ValueError('revision must be an integer in [1, 2**63-1]')
    return value


def _validate_window_name(value):
    if not isinstance(value, str):
        raise ValueError('region name must be a string')
    try:
        raw = value.encode('ascii')
    except UnicodeEncodeError as exc:
        raise ValueError('region name must be printable ASCII') from exc
    if (not 1 <= len(raw) <= _WINDOW_NAME_MAX
            or any(not 32 <= byte <= 126 for byte in raw)):
        raise ValueError('region name must be 1-1024 bytes of printable ASCII')
    return value


def _parse_rectangle_array(value, description):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f'{description} must be a four-integer array')
    left, right, bottom, top = value
    # _coordinates rejects bools, non-ints and values outside signed int32.
    _coordinates((left, right, bottom, top))
    if left > right or bottom > top:
        raise ValueError(f'{description} is inverted')
    return left, right, bottom, top


def _window_json_line(value):
    return (json.dumps(value, separators=(',', ':'), ensure_ascii=True)
            + '\n').encode('utf-8')


def _clip_tuple(rect, guard):
    """Clip closed integer rect tuple to closed guard tuple; None if disjoint."""
    left, right, bottom, top = rect
    gl, gr, gb, gt = guard
    clipped_left = max(left, gl)
    clipped_right = min(right, gr)
    clipped_bottom = max(bottom, gb)
    clipped_top = min(top, gt)
    if (clipped_left > clipped_right
            or clipped_bottom > clipped_top):
        return None
    return clipped_left, clipped_right, clipped_bottom, clipped_top


class _WindowLineReader:
    """Reassemble JSON Lines from a source exposing only sequential read(n).

    read(n) is allowed to return short reads.  Only one line plus a small
    read chunk is buffered, so an overlong or hostile stream cannot grow the
    working set beyond the line bound.
    """

    __slots__ = ('source', 'buffer', 'line_limit')

    def __init__(self, source, line_limit=_WINDOW_LINE_MAX):
        if not hasattr(source, 'read'):
            raise ValueError('install source must provide read(n)')
        self.source = source
        self.buffer = b''
        self.line_limit = line_limit

    def read_line(self):
        while True:
            newline = self.buffer.find(b'\n')
            if newline >= 0:
                line = self.buffer[:newline + 1]
                self.buffer = self.buffer[newline + 1:]
                return line
            if len(self.buffer) > self.line_limit:
                raise ValueError('window line exceeds 8192 bytes')
            chunk = self.source.read(65536)
            if chunk is None:
                chunk = b''
            if isinstance(chunk, memoryview):
                chunk = chunk.tobytes()
            elif not isinstance(chunk, (bytes, bytearray)):
                raise ValueError('source.read(n) must return bytes')
            if not chunk:
                if self.buffer:
                    # Clean EOF in the middle of a line: return the residual
                    # so the JSON/format validation reports the truncation.
                    line = self.buffer
                    self.buffer = b''
                    return line
                return b''
            self.buffer += bytes(chunk)


def _select_retention(windows):
    """Minimum-cardinality retention set, lex-smallest sorted id tuple on ties.

    Each window is ``(id, revision, left, right, bottom, top)``.  Build the
    integer boundary grid of every window bound (at most 2*13 lines per axis
    for 12 slots plus the new package).  Window membership and the maximum
    revision are constant inside each compressed cell.  Same-revision
    overlapping windows are conflict-checked before this runs and carry
    identical per-name facts in their overlap, so hitting every cell's set of
    maximum-revision windows preserves both the winning revision and the hit
    name tuple at every integer point of the union.
    """
    m = len(windows)
    xs = sorted({coord for window in windows
                 for coord in (window[2], window[3] + 1)})
    ys = sorted({coord for window in windows
                 for coord in (window[4], window[5] + 1)})

    constraints = []
    for i in range(len(xs) - 1):
        probe_x = xs[i]
        for j in range(len(ys) - 1):
            probe_y = ys[j]
            best_revision = None
            for window in windows:
                _wid, revision, left, right, bottom, top = window
                if (left <= probe_x < right + 1
                        and bottom <= probe_y < top + 1
                        and (best_revision is None
                             or revision > best_revision)):
                    best_revision = revision
            if best_revision is None:
                continue
            best_mask = 0
            for index, window in enumerate(windows):
                _wid, revision, left, right, bottom, top = window
                if (revision == best_revision
                        and left <= probe_x < right + 1
                        and bottom <= probe_y < top + 1):
                    best_mask |= 1 << index
            constraints.append(best_mask)

    best_ids = None
    for size in range(1, m + 1):
        for combo in itertools.combinations(range(m), size):
            subset_mask = 0
            for index in combo:
                subset_mask |= 1 << index
            if all(subset_mask & mask for mask in constraints):
                ids = tuple(sorted(windows[index][0] for index in combo))
                if best_ids is None or ids < best_ids:
                    best_ids = ids
        if best_ids is not None:
            return best_ids
    raise RuntimeError('retention selection found no feasible set')


class EdgeCoverage:
    """Bounded-slot edge cache of versioned coverage windows."""

    SCHEMA = '''
    CREATE TABLE IF NOT EXISTS edge_meta (
        key TEXT PRIMARY KEY,
        value INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS edge_windows (
        id TEXT PRIMARY KEY,
        revision INTEGER NOT NULL,
        left INTEGER NOT NULL,
        right INTEGER NOT NULL,
        bottom INTEGER NOT NULL,
        top INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS edge_regions (
        window_id TEXT NOT NULL,
        name TEXT NOT NULL,
        left INTEGER NOT NULL,
        right INTEGER NOT NULL,
        bottom INTEGER NOT NULL,
        top INTEGER NOT NULL,
        ord INTEGER NOT NULL,
        UNIQUE (window_id, name)
    );
    CREATE INDEX IF NOT EXISTS edge_regions_geo
        ON edge_regions(window_id, left, right, bottom, top);
    '''

    def __init__(self, path, slots):
        # bool is an int subclass but slot counts are real integers.
        if type(slots) is not int or not 1 <= slots <= 12:
            raise ValueError('slots must be an integer in [1, 12]')
        self.path = path
        self.slots = slots
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            conn.execute('PRAGMA cache_size=-2048')
            conn.execute('PRAGMA mmap_size=0')
            conn.executescript(self.SCHEMA)
            row = conn.execute(
                'SELECT value FROM edge_meta WHERE key = ?',
                ('slots',)).fetchone()
            if row is None:
                conn.execute(
                    'INSERT INTO edge_meta(key, value) VALUES (?, ?)',
                    ('slots', slots))
                conn.commit()
            elif row[0] != slots:
                raise ValueError('EdgeCoverage slots are fixed after creation')
        finally:
            conn.close()

    @contextmanager
    def _db(self, *, write=False):
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            conn.execute('PRAGMA cache_size=-2048')
            conn.execute('PRAGMA mmap_size=0')
            conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def retained(self):
        with self._db() as db:
            return tuple(row[0] for row in db.execute(
                'SELECT id FROM edge_windows ORDER BY id'))

    def match(self, x, y):
        with self._db() as db:
            covering = db.execute(
                'SELECT id, revision FROM edge_windows '
                'WHERE left <= ? AND right >= ? '
                'AND bottom <= ? AND top >= ?',
                (x, x, y, y)).fetchall()
            if not covering:
                return None
            revision = max(row[1] for row in covering)
            rows = db.execute('''
                SELECT DISTINCT r.name
                FROM edge_regions r
                JOIN edge_windows w ON w.id = r.window_id
                WHERE w.revision = ?
                  AND w.left <= ? AND w.right >= ?
                  AND w.bottom <= ? AND w.top >= ?
                  AND r.left <= ? AND r.right >= ?
                  AND r.bottom <= ? AND r.top >= ?
                ORDER BY r.name
            ''', (revision, x, x, y, y, x, x, y, y)).fetchall()
            return revision, tuple(name for name, in rows)

    # ------------------------------------------------------------------
    # Package ingestion
    # ------------------------------------------------------------------
    def install(self, source):
        reader = _WindowLineReader(source)
        # Autocommit mode gives explicit control over the staging transaction
        # and the final atomic replacement transaction.  The staging temp
        # table is private to this connection and never locks the edge file
        # while the source stream is stalled.
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            conn.execute('PRAGMA cache_size=-2048')
            conn.execute('PRAGMA mmap_size=0')
            conn.execute('PRAGMA temp_store=1')
            conn.execute('''CREATE TEMP TABLE stage_regions (
                ord INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                left INTEGER NOT NULL, right INTEGER NOT NULL,
                bottom INTEGER NOT NULL, top INTEGER NOT NULL
            )''')

            header_raw = reader.read_line()
            if not header_raw:
                raise ValueError('empty window package')
            window_id, revision, bounds = _parse_window_header(header_raw)
            digest = hashlib.sha256()
            digest.update(header_raw)

            count = 0
            last_name = None
            tail = None
            conn.execute('BEGIN')
            try:
                while True:
                    raw = reader.read_line()
                    if not raw:
                        raise ValueError(
                            'truncated window package: missing end line')
                    try:
                        obj = json.loads(raw)
                    except ValueError as exc:
                        raise ValueError(
                            'invalid JSON line in window package') from exc
                    if (isinstance(obj, list) and len(obj) == 3
                            and obj[0] == 'end'):
                        tail = obj
                        break
                    name, rect = _parse_region_record(obj)
                    if last_name is not None and name <= last_name:
                        raise ValueError(
                            'region names must be unique and ascending')
                    last_name = name
                    if count >= _WINDOW_REGION_MAX:
                        raise ValueError(
                            'window package exceeds 65536 regions')
                    if not (rect[0] >= bounds[0] and rect[1] <= bounds[1]
                            and rect[2] >= bounds[2]
                            and rect[3] <= bounds[3]):
                        raise ValueError(
                            'region rectangle lies outside window bounds')
                    digest.update(raw)
                    conn.execute(
                        'INSERT INTO stage_regions'
                        '(ord, name, left, right, bottom, top) '
                        'VALUES (?, ?, ?, ?, ?, ?)',
                        (count, name, rect[0], rect[1], rect[2], rect[3]))
                    count += 1
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

            _verify_end_tail(tail, count, digest)
            if reader.read_line() != b'':
                raise ValueError('trailing data after window end line')

            return self._decide_and_commit(
                conn, window_id, revision, bounds)
        finally:
            conn.close()

    def _decide_and_commit(self, conn, window_id, revision, bounds):
        conn.execute('BEGIN IMMEDIATE')
        try:
            rows = conn.execute(
                'SELECT id, revision, left, right, bottom, top '
                'FROM edge_windows').fetchall()
            existing_ids = {row[0] for row in rows}

            if window_id in existing_ids:
                same = next(row for row in rows if row[0] == window_id)
                (_sid, stored_revision, stored_left, stored_right,
                 stored_bottom, stored_top) = same
                header_identical = (
                    stored_revision == revision
                    and (stored_left, stored_right,
                         stored_bottom, stored_top) == bounds)
                if not header_identical or not self._stage_equals_stored(
                        conn, window_id):
                    # A retained id only accepts the exact same package.
                    return 'conflict'
                windows = rows
                new_id = None
            else:
                if self._stage_conflicts(conn, revision, bounds, rows):
                    return 'conflict'
                windows = list(rows) + [
                    (window_id, revision, bounds[0], bounds[1],
                     bounds[2], bounds[3])]
                new_id = window_id

            chosen = _select_retention(windows)
            if len(chosen) > self.slots:
                # Nothing is written; the open transaction is rolled back by
                # the connection close in install's finally block.
                return 'capacity'

            keep = tuple(chosen)
            placeholders = ','.join('?' for _ in keep)
            conn.execute(
                f'DELETE FROM edge_regions WHERE window_id NOT IN '
                f'({placeholders})', keep)
            conn.execute(
                f'DELETE FROM edge_windows WHERE id NOT IN '
                f'({placeholders})', keep)
            if new_id is not None and new_id in keep:
                conn.execute(
                    'INSERT INTO edge_windows'
                    '(id, revision, left, right, bottom, top) '
                    'VALUES (?, ?, ?, ?, ?, ?)',
                    (window_id, revision, bounds[0], bounds[1],
                     bounds[2], bounds[3]))
                conn.execute('''
                    INSERT INTO edge_regions
                        (window_id, name, left, right, bottom, top, ord)
                    SELECT ?, name, left, right, bottom, top, ord
                    FROM stage_regions ORDER BY ord
                ''', (window_id,))
            conn.commit()
            return 'accepted'
        except BaseException:
            conn.rollback()
            raise

    @staticmethod
    def _stage_equals_stored(conn, window_id):
        stage_count = conn.execute(
            'SELECT COUNT(*) FROM stage_regions').fetchone()[0]
        stored_count = conn.execute(
            'SELECT COUNT(*) FROM edge_regions WHERE window_id = ?',
            (window_id,)).fetchone()[0]
        if stage_count != stored_count:
            return False
        mismatched = conn.execute('''
            SELECT 1 FROM stage_regions s
            JOIN edge_regions r
              ON r.window_id = ? AND r.name = s.name
            WHERE r.left <> s.left OR r.right <> s.right
               OR r.bottom <> s.bottom OR r.top <> s.top
            LIMIT 1
        ''', (window_id,)).fetchone()
        if mismatched is not None:
            return False
        missing = conn.execute('''
            SELECT 1 FROM stage_regions s
            WHERE NOT EXISTS (
                SELECT 1 FROM edge_regions r
                WHERE r.window_id = ? AND r.name = s.name)
            LIMIT 1
        ''', (window_id,)).fetchone()
        return missing is None

    @staticmethod
    def _stage_conflicts(conn, revision, bounds, retained_rows):
        nl, nr, nb, nt = bounds
        for row in retained_rows:
            wid, stored_revision, left, right, bottom, top = row
            if stored_revision != revision:
                continue
            # Closed-rectangle overlap test.
            if left > nr or right < nl or bottom > nt or top < nb:
                continue
            overlap = (max(left, nl), min(right, nr),
                       max(bottom, nb), min(top, nt))

            current = conn.execute('''
                SELECT s.name, s.left, s.right, s.bottom, s.top,
                       w.left, w.right, w.bottom, w.top
                FROM stage_regions s
                LEFT JOIN edge_regions w
                  ON w.window_id = ? AND w.name = s.name
            ''', (wid,))
            for _name, sl, sr, sb, st, wl, wr, wb, wt in current:
                incoming_fact = _clip_tuple((sl, sr, sb, st), overlap)
                retained_fact = (
                    None if wl is None
                    else _clip_tuple((wl, wr, wb, wt), overlap))
                if incoming_fact != retained_fact:
                    return True

            missing = conn.execute('''
                SELECT w.name, w.left, w.right, w.bottom, w.top
                FROM edge_regions w
                WHERE w.window_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM stage_regions s WHERE s.name = w.name)
            ''', (wid,))
            for _name, wl, wr, wb, wt in missing:
                if _clip_tuple((wl, wr, wb, wt), overlap) is not None:
                    return True
        return False


def _parse_window_header(raw):
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        raise ValueError('invalid window header JSON') from exc
    if not isinstance(obj, list) or len(obj) != 4 or obj[0] != 'window':
        raise ValueError('invalid window header')
    window_id = _validate_window_id(obj[1])
    revision = _validate_revision(obj[2])
    bounds = _parse_rectangle_array(obj[3], 'window bounds')
    return window_id, revision, bounds


def _parse_region_record(obj):
    if not isinstance(obj, list) or len(obj) != 5:
        raise ValueError('region record must be a five-element array')
    name = _validate_window_name(obj[0])
    rect = _parse_rectangle_array(obj[1:], 'region rectangle')
    return name, rect


def _verify_end_tail(tail, count, digest):
    if not isinstance(tail, list) or len(tail) != 3 or tail[0] != 'end':
        raise ValueError('invalid window end line')
    declared_count = tail[1]
    declared_digest = tail[2]
    if (type(declared_count) is not int
            or not 0 <= declared_count <= _WINDOW_REGION_MAX):
        raise ValueError('invalid end count')
    if (not isinstance(declared_digest, str)
            or _SHA256_HEX.fullmatch(declared_digest) is None):
        raise ValueError('invalid end digest')
    if declared_count != count:
        raise ValueError('end count does not match region line count')
    if not hmac.compare_digest(declared_digest, digest.hexdigest()):
        raise ValueError('window package sha256 mismatch')
