import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from geoindex import Coverage, IndexUnavailable, Rectangle

A = Rectangle(0, 2, 0, 0)
B = Rectangle(4, 4, 0, 0)
C = Rectangle(8, 8, 0, 0)


def raw(path, sql, params=()):
    with sqlite3.connect(path) as conn:
        conn.execute(sql, params)


def indexed_read(coverage, x, y=0):
    try:
        return coverage.match_indexed(x, y)
    except IndexUnavailable:
        return 'UNAVAILABLE'


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.path = str(Path(self.temp.name) / 'coverage.db')
        self.cov = Coverage(self.path)
        for name, rectangle in (('A', A), ('B', B), ('C', C)):
            self.cov.set(name, rectangle)

    def tearDown(self):
        self.temp.cleanup()

    def simulate_faults(self):
        raw(self.path, 'UPDATE boxes SET left=1, right=3 '
                       'WHERE id=(SELECT id FROM areas WHERE name=?)', ('A',))
        raw(self.path, 'DELETE FROM boxes '
                       'WHERE id=(SELECT id FROM areas WHERE name=?)', ('B',))
        raw(self.path, 'UPDATE boxes SET left=9, right=9 '
                       'WHERE id=(SELECT id FROM areas WHERE name=?)', ('C',))

    def test_new_entry_points_require_enable(self):
        for call in (self.cov.audit_index,
                     lambda: self.cov.match_indexed(0, 0),
                     lambda: self.cov.repair_index(1, lambda names: None)):
            with self.assertRaises(RuntimeError):
                call()
        # Pre-existing behaviour is untouched on an unaudited database.
        self.assertEqual(self.cov.match(1, 0), ('A',))

    def test_enable_is_idempotent_and_authority_survives_reopen(self):
        self.assertIsNone(self.cov.enable_index_audit())
        self.assertIsNone(self.cov.enable_index_audit())
        reopened = Coverage(self.path)
        self.assertIsNone(reopened.enable_index_audit())
        # Re-enabling must not re-adopt the index over the authority.
        raw(self.path, 'UPDATE boxes SET left=9, right=9 '
                       'WHERE id=(SELECT id FROM areas WHERE name=?)', ('C',))
        finding = reopened.audit_index()[0]
        self.assertEqual(finding[1], C)
        self.assertEqual(reopened.match(8, 0), ('C',))

    def test_audit_and_index_read_limits(self):
        self.cov.enable_index_audit()
        self.simulate_faults()
        findings = self.cov.audit_index()
        self.assertEqual(findings, (
            ('A', A, Rectangle(1, 3, 0, 0)),
            ('B', B, None),
            ('C', C, Rectangle(9, 9, 0, 0)),
        ))
        self.assertEqual(indexed_read(self.cov, 1), ('A',))
        for x in (0, 3):
            self.assertEqual(indexed_read(self.cov, x), 'UNAVAILABLE')
            self.assertEqual(self.cov.match(x, 0), ('A',) if x == 0 else ())
        self.assertEqual(indexed_read(self.cov, 4), 'UNAVAILABLE')
        self.assertEqual(self.cov.match(4, 0), ('B',))

    def test_repair_checkpoint_hooks_and_resume(self):
        self.cov.enable_index_audit()
        self.simulate_faults()
        self.cov.audit_index()
        external = str(Path(self.temp.name) / 'external.py')
        Path(external).write_text(
            'import sys\n'
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            'from geoindex import Coverage, Rectangle\n'
            'c = Coverage(sys.argv[1])\n'
            "assert c.apply_wave({'B': (Rectangle(4,4,0,0), Rectangle(6,6,0,0))},"
            " [], 3, ['B'], lambda w: True) == 'applied'\n")

        seen = []

        def checkpoint(names):
            seen.append(names)
            if names == ('A',):
                subprocess.run([sys.executable, '-B', external, self.path],
                               check=True)
                self.assertEqual(indexed_read(self.cov, 0), ('A',))
                self.assertEqual(indexed_read(self.cov, 6), ('B',))
                raise StopIteration

        with self.assertRaises(StopIteration):
            self.cov.repair_index(1, checkpoint)
        self.assertEqual(seen, [('A',)])

        resumed = Coverage(self.path)
        self.assertEqual(resumed.audit_index(), (('C', C, Rectangle(9, 9, 0, 0)),))
        self.assertNotIn('B', resumed.match(4, 0))
        later = []
        total = resumed.repair_index(1, later.append)
        self.assertEqual(later, [('C',)])
        self.assertEqual(total, 1)
        self.assertEqual(resumed.match_indexed(8, 0), ('C',))
        self.assertEqual(resumed.audit_index(), ())
        # No pending repairs means no callback.
        self.assertEqual(resumed.repair_index(1, lambda names: self.fail('callback')),
                         0)

    def test_batch_order_and_total(self):
        self.cov.enable_index_audit()
        self.simulate_faults()
        self.cov.audit_index()
        batches = []
        self.assertEqual(self.cov.repair_index(2, batches.append), 3)
        self.assertEqual(batches, [('A', 'B'), ('C',)])

    def test_identical_counts_do_not_cancel(self):
        # One region missing at a point and another with an extra entry there:
        # the counts match, but each point is still unreachable by index.
        self.cov.enable_index_audit()
        raw(self.path, 'DELETE FROM boxes '
                       'WHERE id=(SELECT id FROM areas WHERE name=?)', ('B',))
        raw(self.path, 'UPDATE boxes SET left=3, right=5 '
                       'WHERE id=(SELECT id FROM areas WHERE name=?)', ('A',))
        self.cov.audit_index()
        # x=4: A's index covers it but authority does not; B's authority covers
        # it but its index row is gone.  Total counts agree, yet index is refused.
        self.assertEqual(indexed_read(self.cov, 4), 'UNAVAILABLE')
        self.assertEqual(self.cov.match(4, 0), ('B',))

    def test_enable_ignores_index_above_region_limit(self):
        path = str(Path(self.temp.name) / 'big.db')
        with sqlite3.connect(path) as conn:
            conn.execute('CREATE TABLE areas (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)')
            conn.execute('CREATE VIRTUAL TABLE boxes USING rtree_i32(id,left,right,bottom,top)')
            conn.executemany('INSERT INTO areas(id, name) VALUES (?,?)',
                             ((i, f'r{i}') for i in range(65537)))
            conn.executemany('INSERT INTO boxes(id,left,right,bottom,top) '
                             'VALUES (?,0,0,0,0)',
                             ((i,) for i in range(65537)))
        coverage = Coverage(path)
        with self.assertRaises(ValueError):
            coverage.enable_index_audit()
        # Nothing was adopted or marked enabled.
        with self.assertRaises(RuntimeError):
            coverage.audit_index()

    def test_write_above_region_limit_rejected_atomically(self):
        self.cov.enable_index_audit()
        with sqlite3.connect(self.path) as conn:
            conn.execute('DELETE FROM audit_regions')
            conn.executemany(
                'INSERT OR REPLACE INTO audit_regions '
                '(name, left, right, bottom, top) VALUES (?,?,?,?,?)',
                ((f'r{i}', 100, 100, 0, 0) for i in range(65536)))
        with self.assertRaises(ValueError):
            self.cov.set('new', Rectangle(0, 0, 0, 0))
        # Removing a region frees a slot.
        self.assertTrue(self.cov.remove('r0'))
        self.cov.set('new', Rectangle(0, 0, 0, 0))
        self.assertIn('new', self.cov.match(0, 0))

    def test_repair_does_not_reintroduce_superseded_coordinate(self):
        self.cov.enable_index_audit()
        self.simulate_faults()
        self.cov.audit_index()
        self.cov.remove('B')  # A normal write replaces the coordinate.
        self.assertEqual(self.cov.audit_index(), (
            ('A', A, Rectangle(1, 3, 0, 0)),
            ('C', C, Rectangle(9, 9, 0, 0)),
        ))
        self.cov.repair_index(1, lambda names: None)
        self.assertEqual(self.cov.match(4, 0), ())

    def test_repair_argument_validation(self):
        self.cov.enable_index_audit()
        for batch in (0, 129, True, 1.0, '1'):
            with self.assertRaises(ValueError):
                self.cov.repair_index(batch, lambda names: None)
        with self.assertRaises(ValueError):
            self.cov.repair_index(1, None)


class AuditDemoScenario(unittest.TestCase):
    """Acceptance story from the task, exercised end to end."""

    def test_full_story(self):
        with TemporaryDirectory() as temp:
            path = str(Path(temp) / 'coverage.db')
            cov = Coverage(path)
            for name, rectangle in (('A', A), ('B', B), ('C', C)):
                cov.set(name, rectangle)
            cov.enable_index_audit()
            # Logical faults introduced outside the library's normal writes.
            raw(path, 'UPDATE boxes SET left=1, right=3 '
                      'WHERE id=(SELECT id FROM areas WHERE name=?)', ('A',))
            raw(path, 'DELETE FROM boxes '
                      'WHERE id=(SELECT id FROM areas WHERE name=?)', ('B',))
            raw(path, 'UPDATE boxes SET left=9, right=9 '
                      'WHERE id=(SELECT id FROM areas WHERE name=?)', ('C',))
            cov.audit_index()
            self.assertEqual(indexed_read(cov, 1), ('A',))
            self.assertEqual(indexed_read(cov, 0), 'UNAVAILABLE')
            self.assertEqual(indexed_read(cov, 3), 'UNAVAILABLE')
            self.assertEqual(indexed_read(cov, 4), 'UNAVAILABLE')
            self.assertEqual(cov.match(0, 0), ('A',))
            self.assertEqual(cov.match(3, 0), ())
            self.assertEqual(cov.match(4, 0), ('B',))


if __name__ == '__main__':
    unittest.main()
