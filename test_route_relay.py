import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from geoindex import Coverage, Rectangle


LINE_0_18 = [(0, 0), (18, 0)]
NAMES = ('A', 'B', 'C')


def acceptance_map(cov):
    cov.set('A', Rectangle(0, 8, 0, 0))
    cov.set('B', Rectangle(3, 14, 0, 0))
    cov.set('C', Rectangle(9, 18, 0, 0))


def acceptance_gates(bc_right=14):
    return {
        ('A', 'B'): Rectangle(3, 8, 0, 0),
        ('B', 'C'): Rectangle(9, bc_right, 0, 0),
    }


class RouteContactsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.cov = Coverage(str(Path(self.temp.name) / 'route.db'))
        acceptance_map(self.cov)

    def tearDown(self):
        self.temp.cleanup()

    def test_acceptance_contact_periods(self):
        calls = []
        result = self.cov.route_contacts(
            LINE_0_18, NAMES,
            lambda start, end, name: calls.append((start, end, name)))
        self.assertIsNone(result)
        self.assertEqual(calls, [
            (0, 8, 'A'),
            (3, 14, 'B'),
            (9, 18, 'C'),
        ])

    def test_equal_endpoints_and_adjacent_merging(self):
        # A single gateway point visited once gives a zero-length period;
        # offsets t and t+1 covered by the same region merge into one.
        self.cov.set('P', Rectangle(5, 5, 0, 0))
        self.cov.set('Q', Rectangle(0, 5, 0, 0))
        calls = []
        self.cov.route_contacts(
            [(0, 0), (10, 0)], ['P', 'Q'],
            lambda s, e, n: calls.append((s, e, n)))
        self.assertEqual(calls, [
            (0, 5, 'Q'),
            (5, 5, 'P'),
        ])

    def test_revisit_keeps_distinct_offset_periods(self):
        # 0 -> 10 -> 0: A=[0,5] is touched on the outbound leg at offsets
        # [0,5] and on the inbound leg at offsets [15,20].
        self.cov.set('A', Rectangle(0, 5, 0, 0))
        calls = []
        self.cov.route_contacts(
            [(0, 0), (10, 0), (0, 0)], ['A'],
            lambda s, e, n: calls.append((s, e, n)))
        self.assertEqual(calls, [(0, 5, 'A'), (15, 20, 'A')])

    def test_missing_name_has_no_contacts(self):
        calls = []
        self.cov.route_contacts(
            LINE_0_18, ['A', 'GHOST'],
            lambda s, e, n: calls.append((s, e, n)))
        self.assertEqual(calls, [(0, 8, 'A')])

    def test_callback_uses_snapshot_and_exception_stops(self):
        seen = []

        def emit(start, end, name):
            seen.append((start, end, name))
            if name == 'A':
                # A map update during delivery must not change this output.
                self.cov.set('A', Rectangle(0, 18, 0, 0))
            if name == 'B':
                raise RuntimeError('stop')

        with self.assertRaisesRegex(RuntimeError, 'stop'):
            self.cov.route_contacts(LINE_0_18, NAMES, emit)
        self.assertEqual(seen, [(0, 8, 'A'), (3, 14, 'B')])
        # The committed update is visible to the next call.
        later = []
        self.cov.route_contacts(
            LINE_0_18, ['A'], lambda s, e, n: later.append((s, e, n)))
        self.assertEqual(later, [(0, 18, 'A')])

    def test_contacts_use_authority_when_audit_enabled(self):
        self.cov.enable_index_audit()
        with sqlite3.connect(self.cov.path) as db:
            db.execute(
                'UPDATE boxes SET left=0, right=999 WHERE id='
                '(SELECT id FROM areas WHERE name=?)', ('A',))
        calls = []
        self.cov.route_contacts(
            LINE_0_18, NAMES,
            lambda s, e, n: calls.append((s, e, n)))
        self.assertEqual(calls, [
            (0, 8, 'A'),
            (3, 14, 'B'),
            (9, 18, 'C'),
        ])


class PlanHandoffsAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.path = str(Path(self.temp.name) / 'route.db')
        self.cov = Coverage(self.path)
        acceptance_map(self.cov)

    def tearDown(self):
        self.temp.cleanup()

    def test_acceptance_relay_sequence(self):
        plan = self.cov.plan_handoffs(
            LINE_0_18, NAMES, acceptance_gates(), 4, 7, 2)
        self.assertEqual(plan, (('A', 4), ('B', 11), ('C', 18)))
        self.assertEqual(plan[-1], ('C', 18))

    def test_shrunk_bc_gate_makes_plan_impossible(self):
        plan = self.cov.plan_handoffs(
            LINE_0_18, NAMES, acceptance_gates(bc_right=10), 4, 7, 2)
        self.assertIsNone(plan)
        # Contact geometry is unchanged by gate configuration.
        contacts = []
        self.cov.route_contacts(
            LINE_0_18, NAMES,
            lambda s, e, n: contacts.append((s, e, n)))
        self.assertEqual(contacts, [
            (0, 8, 'A'), (3, 14, 'B'), (9, 18, 'C')])

    def test_apply_wave_moves_b_left_edge(self):
        self.assertEqual(
            self.cov.apply_wave(
                {'B': (Rectangle(3, 14, 0, 0), Rectangle(6, 14, 0, 0))},
                [], 3, ['B'], lambda wave: True),
            'applied')
        plan = self.cov.plan_handoffs(
            LINE_0_18, NAMES, acceptance_gates(), 4, 7, 2)
        self.assertEqual(plan, (('A', 6), ('B', 11), ('C', 18)))

    def test_apply_wave_under_audit_also_feeds_planner(self):
        self.cov.enable_index_audit()
        self.assertEqual(
            self.cov.apply_wave(
                {'B': (Rectangle(3, 14, 0, 0), Rectangle(6, 14, 0, 0))},
                [], 3, ['B'], lambda wave: True),
            'applied')
        plan = self.cov.plan_handoffs(
            LINE_0_18, NAMES, acceptance_gates(), 4, 7, 2)
        self.assertEqual(plan, (('A', 6), ('B', 11), ('C', 18)))

    def test_minimal_switches_then_lexicographic(self):
        # With max_switches=1 only a two-segment plan is allowed; the
        # acceptance chain needs three segments, so there is no plan.
        self.assertIsNone(self.cov.plan_handoffs(
            LINE_0_18, NAMES, acceptance_gates(), 4, 7, 1))
        # Relaxing the run window lets a two-segment A->C style chain through
        # only where a gate exists; with just A->B and B->C gates the minimal
        # feasible chain stays three segments.
        plan = self.cov.plan_handoffs(
            LINE_0_18, NAMES, acceptance_gates(), 1, 18, 2)
        self.assertEqual(len(plan), 3)
        self.assertEqual(plan[-1][1], 18)

    def test_turnback_revisit_gateway_handoffs_are_offset_exact(self):
        # Route 0 -> 10 -> 0: gateway (5,0) is visited at offsets 5 and 15.
        self.cov.set('A', Rectangle(0, 5, 0, 0))
        self.cov.set('B', Rectangle(5, 10, 0, 0))
        verts = [(0, 0), (10, 0), (0, 0)]
        gates = {
            ('A', 'B'): Rectangle(5, 5, 0, 0),
            ('B', 'A'): Rectangle(5, 5, 0, 0),
        }
        plan = self.cov.plan_handoffs(verts, ['A', 'B'], gates, 1, 20, 2)
        self.assertEqual(plan, (('A', 5), ('B', 15), ('A', 20)))
        # A gate in the reverse direction missing forbids the return relay.
        self.assertIsNone(self.cov.plan_handoffs(
            verts, ['A', 'B'],
            {('A', 'B'): Rectangle(5, 5, 0, 0)}, 1, 20, 2))

    def test_full_int32_axis_picks_interior_handoff(self):
        i0 = -(2 ** 31)
        i1 = 2 ** 31 - 1
        total = 2 ** 32 - 1
        self.cov.set('A', Rectangle(i0, 2 ** 30, 0, 0))
        self.cov.set('B', Rectangle(-(2 ** 30), i1, 0, 0))
        verts = [(i0, 0), (i1, 0)]
        gates = {('A', 'B'): Rectangle(-(2 ** 30), 2 ** 30, 0, 0)}
        plan = self.cov.plan_handoffs(
            verts, ['A', 'B'], gates, 100, total, 1)
        self.assertEqual(plan, (('A', 2 ** 30), ('B', total)))
        contacts = []
        self.cov.route_contacts(
            verts, ['A', 'B'],
            lambda s, e, n: contacts.append((s, e, n)))
        self.assertEqual(contacts, [
            (0, 2 ** 31 + 2 ** 30, 'A'),
            (2 ** 30, total, 'B'),
        ])

    def test_single_segment_when_no_switch_allowed(self):
        self.cov.set('S', Rectangle(0, 18, 0, 0))
        plan = self.cov.plan_handoffs(
            LINE_0_18, ['S'], {}, 4, 18, 0)
        self.assertEqual(plan, (('S', 18),))
        # Run window excluding the full length.
        self.assertIsNone(self.cov.plan_handoffs(
            LINE_0_18, ['S'], {}, 1, 17, 0))


class RouteValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.cov = Coverage(str(Path(self.temp.name) / 'v.db'))

    def tearDown(self):
        self.temp.cleanup()

    def assertValueError(self, fn):  # noqa: N802 - unittest naming
        with self.assertRaises(ValueError):
            fn()

    def test_vertices(self):
        emit = lambda *args: None  # noqa: E731
        self.assertValueError(
            lambda: self.cov.route_contacts([(0, 0)], ['A'], emit))
        self.assertValueError(
            lambda: self.cov.route_contacts(
                [(i, 0) for i in range(33)], ['A'], emit))
        self.assertValueError(
            lambda: self.cov.route_contacts([(0, 0), (1, 1)], ['A'], emit))
        self.assertValueError(
            lambda: self.cov.route_contacts([(0, 0), (0, 0)], ['A'], emit))
        self.assertValueError(
            lambda: self.cov.route_contacts([(0, 0), (2 ** 31, 0)], ['A'], emit))
        self.assertValueError(
            lambda: self.cov.route_contacts([(True, 0), (1, 0)], ['A'], emit))

    def test_names(self):
        emit = lambda *args: None  # noqa: E731
        line = [(0, 0), (1, 0)]
        self.assertValueError(lambda: self.cov.route_contacts(line, 'AB', emit))
        self.assertValueError(lambda: self.cov.route_contacts(
            line, list('ABCDEFGHI'), emit))
        self.assertValueError(lambda: self.cov.route_contacts(
            line, ['A', 'A'], emit))
        self.assertValueError(lambda: self.cov.route_contacts(
            line, ['é'], emit))
        self.assertValueError(lambda: self.cov.route_contacts(
            line, ['x' * 65], emit))
        self.assertValueError(lambda: self.cov.route_contacts(line, [''], emit))
        self.assertValueError(
            lambda: self.cov.route_contacts(line, ['A'], None))

    def test_gates_and_limits(self):
        line = [(0, 0), (1, 0)]
        self.assertValueError(lambda: self.cov.plan_handoffs(
            line, ['A', 'B'], [('A', 'B')], 1, 10, 1))
        self.assertValueError(lambda: self.cov.plan_handoffs(
            line, ['A', 'B'],
            {(f'x{i}', f'y{i}'): Rectangle(0, 0, 0, 0) for i in range(17)},
            1, 10, 1))
        self.assertValueError(lambda: self.cov.plan_handoffs(
            line, ['A'], {('A', 'A'): Rectangle(0, 0, 0, 0)}, 1, 10, 1))
        self.assertValueError(lambda: self.cov.plan_handoffs(
            line, ['A', 'B'], {('A', 'B'): (0, 1, 0, 0)}, 1, 10, 1))
        gates = {('A', 'B'): Rectangle(0, 1, 0, 0)}
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, 0, 10, 1))
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, True, 10, 1))
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, 1, False, 1))
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, 10, 9, 1))
        self.assertValueError(lambda: self.cov.plan_handoffs(
            line, ['A'], gates, 1, 31 * (2 ** 32 - 1) + 1, 1))
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, 1, 10, 7))
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, 1, 10, True))
        self.assertValueError(
            lambda: self.cov.plan_handoffs(line, ['A'], gates, 1.0, 10, 1))


if __name__ == '__main__':
    unittest.main()
