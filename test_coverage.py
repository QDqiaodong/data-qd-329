import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from geoindex import Coverage, Rectangle
from demo import exercise


class CoverageTests(unittest.TestCase):
    def test_exact_index_updates_and_reopen(self):
        with TemporaryDirectory() as temp:
            self.assertEqual(exercise(Path(temp) / 'coverage.db'), (('north', 'west'), (), ('north',)))

    def test_index_matches_independent_geometry_at_int32_edges(self):
        with TemporaryDirectory() as temp:
            index = Coverage(Path(temp) / 'coverage.db')
            boxes = {'a': Rectangle(-(2**31), -1, 0, 7), 'b': Rectangle(-3, 2**31 - 1, 3, 3)}
            for name, box in boxes.items():
                index.set(name, box)
            for x, y in ((-(2**31), 0), (-3, 3), (2**31 - 1, 3), (2**31 - 1, 4)):
                expected = tuple(k for k, b in boxes.items() if b.left <= x <= b.right and b.bottom <= y <= b.top)
                self.assertEqual(index.match(x, y), expected)
