"""Tests for order-preserving coverage ranks and shard rebalancing."""
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from geoindex import Coverage, Rectangle

I32_MIN = -(2 ** 31)
I32_MAX = 2 ** 31 - 1
H = 2 ** 63

SMALL_BOUNDS = Rectangle(-3, 11, 0, 0)
SMALL_LIMITS = [(5, 6), (2, 4), (3, 8)]
SMALL_FENCES = [(2, 0), (4, 0)]


class ShardAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.cov = Coverage(str(Path(self.temp.name) / 'shard.db'))
        self.cov.set('A', Rectangle(0, 8, 0, 0))
        self.cov.set('B', Rectangle(3, 11, 0, 0))

    def tearDown(self):
        self.temp.cleanup()

    def test_coverage_rank_acceptance_numbers(self):
        total, results = self.cov.coverage_rank(
            SMALL_BOUNDS, [(-1, 0), (3, 0)])
        self.assertEqual(total, 12)
        self.assertEqual(results, ((0, False), (3, True)))

    def test_coverage_rank_empty_duplicates_and_order(self):
        self.assertEqual(
            self.cov.coverage_rank(SMALL_BOUNDS, []), (12, ()))
        total, results = self.cov.coverage_rank(
            SMALL_BOUNDS, [(3, 0), (3, 0), (-1, 0), (11, 0)])
        self.assertEqual(total, 12)
        self.assertEqual(results, (
            (3, True), (3, True), (0, False), (11, True)))

    def test_plan_without_pins_moves_five(self):
        plan = self.cov.plan_shards(
            SMALL_BOUNDS, SMALL_FENCES, SMALL_LIMITS, [])
        self.assertEqual(
            plan,
            ((((5, (5, 0)), (7, (7, 0))), (5, 2, 5), 5)))

    def test_pin_at_x3_makes_plan_impossible(self):
        self.assertIsNone(self.cov.plan_shards(
            SMALL_BOUNDS, SMALL_FENCES, SMALL_LIMITS, [(3, 0)]))

    def test_wave_then_same_pin_keeps_old_cuts(self):
        verdict = self.cov.apply_wave(
            {'A': (Rectangle(0, 8, 0, 0), Rectangle(-3, 8, 0, 0))},
            [], 3, ['A'], lambda wave: True)
        self.assertEqual(verdict, 'applied')
        self.assertEqual(self.cov.match(-3, 0), ('A',))

        total, results = self.cov.coverage_rank(
            SMALL_BOUNDS, [(2, 0), (4, 0), (3, 0)])
        self.assertEqual((total, results),
                         (15, ((5, True), (7, True), (6, True))))

        plan = self.cov.plan_shards(
            SMALL_BOUNDS, SMALL_FENCES, SMALL_LIMITS, [(3, 0)])
        self.assertEqual(
            plan,
            ((((5, (2, 0)), (7, (4, 0))), (5, 2, 8), 0)))

    def test_audit_authority_geometry_prevails(self):
        # Audit is on before the wave; apply_wave updates the authority copy
        # atomically.  Corrupting only the rtree index must not change the
        # shard plan, which is computed from authoritative geometry.
        self.cov.enable_index_audit()
        verdict = self.cov.apply_wave(
            {'A': (Rectangle(0, 8, 0, 0), Rectangle(-3, 8, 0, 0))},
            [], 3, ['A'], lambda wave: True)
        self.assertEqual(verdict, 'applied')
        with sqlite3.connect(self.cov.path) as db:
            db.execute(
                'UPDATE boxes SET left=9, right=10 WHERE id='
                '(SELECT id FROM areas WHERE name=?)', ('A',))
        plan = self.cov.plan_shards(
            SMALL_BOUNDS, SMALL_FENCES, SMALL_LIMITS, [(3, 0)])
        self.assertEqual(
            plan,
            ((((5, (2, 0)), (7, (4, 0))), (5, 2, 8), 0)))
        self.assertEqual(
            self.cov.coverage_rank(SMALL_BOUNDS, [(3, 0)]),
            (15, ((6, True),)))

    def test_methods_are_read_only(self):
        before = Path(self.cov.path).read_bytes()
        self.cov.coverage_rank(SMALL_BOUNDS, [(0, 0)])
        self.cov.plan_shards(
            SMALL_BOUNDS, SMALL_FENCES, SMALL_LIMITS, [])
        after = Path(self.cov.path).read_bytes()
        self.assertEqual(before, after)


class BigInt32PlaneTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.cov = Coverage(str(Path(self.temp.name) / 'big.db'))
        self.plane = Rectangle(I32_MIN, I32_MAX, I32_MIN, I32_MAX)
        self.cov.set('S', self.plane)
        self.fences = [(0, I32_MIN), (0, I32_MIN + 20)]
        self.limits = [(H + 5, H + 9), (20, 22), (0, H)]
        self.pin = [(0, I32_MIN + 8)]

    def tearDown(self):
        self.temp.cleanup()

    def test_full_plane_ranks(self):
        total, results = self.cov.coverage_rank(
            self.plane, [(0, I32_MIN), (0, I32_MIN + 20),
                         (I32_MAX, I32_MAX), (0, I32_MIN + 8)])
        self.assertEqual(total, 2 ** 64)
        self.assertEqual(results, (
            (H, True), (H + 20, True), (2 ** 64 - 1, True), (H + 8, True)))

    def test_acceptance_plan(self):
        plan = self.cov.plan_shards(
            self.plane, self.fences, self.limits, self.pin)
        self.assertEqual(plan, (
            (((H + 5, (0, I32_MIN + 5)),
              (H + 25, (0, I32_MIN + 25))),
             (H + 5, 20, H - 25), 10)))

    def test_lost_pin_coverage_returns_none(self):
        self.cov.set('S', Rectangle(0, 0, 0, 0))
        self.assertIsNone(self.cov.plan_shards(
            self.plane, self.fences, self.limits, self.pin))
        total, results = self.cov.coverage_rank(
            self.plane, [(0, I32_MIN + 8)])
        self.assertEqual((total, results), (1, ((0, False),)))


class OrderingAndTieTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.cov = Coverage(str(Path(self.temp.name) / 'order.db'))

    def tearDown(self):
        self.temp.cleanup()

    def test_lex_order_is_x_primary(self):
        bounds = Rectangle(0, 2, 0, 2)
        self.cov.set('A', bounds)
        total, results = self.cov.coverage_rank(
            bounds, [(0, 0), (0, 1), (0, 2), (1, 0), (2, 2)])
        self.assertEqual(total, 9)
        self.assertEqual(results, (
            (0, True), (1, True), (2, True), (3, True), (8, True)))
        plan = self.cov.plan_shards(
            bounds, [(0, 1)], [(0, 10), (0, 10)], [])
        self.assertEqual(plan, (((1, (0, 1)),), (1, 8), 0))

    def test_fence_after_last_address_uses_none_coordinate(self):
        bounds = Rectangle(0, 10, 0, 0)
        self.cov.set('A', Rectangle(0, 2, 0, 0))
        plan = self.cov.plan_shards(
            bounds, [(5, 0)], [(0, 10), (0, 10)], [])
        self.assertEqual(plan, (((3, None),), (3, 0), 0))

    def test_fence_before_first_address_uses_first_coordinate(self):
        bounds = Rectangle(0, 10, 0, 0)
        self.cov.set('A', Rectangle(8, 10, 0, 0))
        plan = self.cov.plan_shards(
            bounds, [(2, 0)], [(0, 10), (0, 10)], [])
        self.assertEqual(plan, (((0, (8, 0)),), (0, 3), 0))

    def test_lexicographic_tie_break(self):
        # Two optimal tuples (4, 8) and (5, 9) both migrate one address;
        # the lexicographically smallest rank tuple must win.
        bounds = Rectangle(0, 9, 0, 0)
        self.cov.set('S', bounds)
        plan = self.cov.plan_shards(
            bounds, [(5, 0), (8, 0)],
            [(0, 10), (4, 11), (0, 7)], [])
        self.assertEqual(plan, (((4, (4, 0)), (8, (8, 0))),
                                (4, 4, 2), 1))

    def test_capacity_infeasible_returns_none(self):
        bounds = Rectangle(0, 9, 0, 0)
        self.cov.set('S', bounds)
        # Ten addresses but worker capacities sum to at most 8.
        self.assertIsNone(self.cov.plan_shards(
            bounds, [(5, 0)], [(0, 4), (0, 4)], []))
        # Lower bounds summing past the total are also infeasible.
        self.assertIsNone(self.cov.plan_shards(
            bounds, [(5, 0)], [(6, 10), (6, 10)], []))

    def test_pin_forces_worker_and_empty_shards_allowed(self):
        bounds = Rectangle(0, 9, 0, 0)
        self.cov.set('S', bounds)
        # Old cuts at x=2 and x=7: pin x=5 lives in worker 1.  Capacities
        # force worker 0 to hold 0 and worker 2 to hold 0-ish while the pin
        # stays in the middle; the solver keeps the pin's old worker.
        plan = self.cov.plan_shards(
            bounds, [(2, 0), (7, 0)],
            [(0, 0), (10, 10), (0, 0)], [(5, 0)])
        self.assertEqual(plan[1], (0, 10, 0))
        # All ten addresses end in worker 1; the old workers 0 and 2 are
        # emptied, moving 2 + 3 = 5 addresses (the five old-worker-1 stay).
        self.assertEqual(plan[2], 5)
        ranks = tuple(r for r, _ in plan[0])
        self.assertEqual(ranks, (0, 10))
        self.assertEqual(plan[0], ((0, (0, 0)), (10, None)))


class ShardValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.cov = Coverage(str(Path(self.temp.name) / 'v.db'))
        self.bounds = Rectangle(0, 10, 0, 10)
        self.cov.set('A', Rectangle(0, 5, 0, 5))

    def tearDown(self):
        self.temp.cleanup()

    def assertValueError(self, fn):  # noqa: N802
        with self.assertRaises(ValueError):
            fn()

    def test_rank_arguments(self):
        self.assertValueError(
            lambda: self.cov.coverage_rank((0, 0), [(1, 1)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(0,)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(True, 0)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(1.0, 0)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(-(2 ** 31) - 1, 0)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(11, 0)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(0, 11)]))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, [(0, 0)] * 65))
        self.assertValueError(
            lambda: self.cov.coverage_rank(self.bounds, 'ab'))

    def test_limit_arguments(self):
        def plan(fences, limits, pins=()):
            return self.cov.plan_shards(self.bounds, fences, limits, pins)

        self.assertValueError(lambda: plan([], [(0, 1)]))
        self.assertValueError(lambda: plan([], [(0, 1)] * 7))
        self.assertValueError(lambda: plan([(0, 0)], [(True, 1), (0, 1)]))
        self.assertValueError(lambda: plan([(0, 0)], [(-1, 1), (0, 1)]))
        self.assertValueError(
            lambda: plan([(0, 0)], [(0, 2 ** 64 + 1), (0, 1)]))
        self.assertValueError(lambda: plan([(0, 0)], [(5, 4), (0, 1)]))
        self.assertValueError(lambda: plan([(0, 0)], [(0.0, 1), (0, 1)]))
        self.assertValueError(lambda: plan([(0, 0)], 'nope'))

    def test_fence_arguments(self):
        def plan(fences, limits=((0, 100), (0, 100)), pins=()):
            return self.cov.plan_shards(self.bounds, fences, list(limits), pins)

        self.assertValueError(lambda: plan([]))
        self.assertValueError(lambda: plan([(0, 0), (1, 1)]))
        self.assertValueError(lambda: plan([(5, 0), (3, 0)],
                                           ((0, 100), (0, 100), (0, 100))))
        self.assertValueError(lambda: plan([(5, 0), (5, 0)],
                                           ((0, 100), (0, 100), (0, 100))))
        self.assertValueError(lambda: plan([(11, 0)]))
        self.assertValueError(lambda: plan([(0, True)]))
        self.assertValueError(lambda: plan([2]))
        self.assertValueError(lambda: plan([(2, 0, 1)]))

    def test_pin_arguments(self):
        def plan(pins):
            return self.cov.plan_shards(
                self.bounds, [(0, 0)], [(0, 100), (0, 100)], pins)

        self.assertValueError(lambda: plan([(0, 0), (0, 0)]))
        self.assertValueError(lambda: plan([(11, 0)]))
        self.assertValueError(lambda: plan([(0, 0)] * 65))
        self.assertValueError(lambda: plan('x'))

    def test_region_limit(self):
        temp = TemporaryDirectory()
        path = str(Path(temp.name) / 'bigmap.db')
        with sqlite3.connect(path) as db:
            db.execute(
                'CREATE TABLE areas (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)')
            db.execute(
                'CREATE VIRTUAL TABLE boxes USING rtree_i32'
                '(id,left,right,bottom,top)')
            db.executemany('INSERT INTO areas(id, name) VALUES (?,?)',
                           ((i, f'r{i}') for i in range(1025)))
            db.executemany(
                'INSERT INTO boxes(id,left,right,bottom,top) VALUES (?,?,?,?,?)',
                ((i, 0, 0, 0, 0) for i in range(1025)))
        over = Coverage(path)
        window = Rectangle(-1, 1, -1, 1)
        with self.assertRaises(ValueError):
            over.coverage_rank(window, [(0, 0)])
        with self.assertRaises(ValueError):
            over.plan_shards(window, [(0, 0)], [(0, 10), (0, 10)], [])
        temp.cleanup()


if __name__ == '__main__':
    unittest.main()
