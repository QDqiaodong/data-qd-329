"""Resolve maintenance coverage from transactional integer rectangle indexing."""
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass


def _coordinates(values):
    if any(type(value) is not int or not -(2**31) <= value < 2**31 for value in values):
        raise ValueError('coordinates must be signed int32')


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
