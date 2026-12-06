from pathlib import Path
from tempfile import TemporaryDirectory

from geoindex import Coverage, Rectangle


def exercise(path):
    index = Coverage(path)
    index.set('north', Rectangle(0, 4, 1, 9))
    index.set('west', Rectangle(-6, 0, 2, 4))
    original = index.match(0, 3)
    try:
        index.set('north', Rectangle(4, 3, 1, 9))
    except ValueError:
        assert index.match(0, 3) == original
    else:
        raise AssertionError('inverted region was accepted')
    index.set('north', Rectangle(1, 5, 1, 9))
    reopened = Coverage(path)
    assert reopened.remove('west')
    return original, reopened.match(0, 3), reopened.match(1, 3)


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        assert exercise(Path(temp) / 'coverage.db') == (('north', 'west'), (), ('north',))
        print('boundary=north,west invalid_box=rejected reopened_missing=none moved_inside=north')
