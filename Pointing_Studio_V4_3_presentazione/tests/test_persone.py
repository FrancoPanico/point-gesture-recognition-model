"""Test sintetici: python -m unittest test_persone"""
import unittest
from persone import TrackerPersone


def p(x):
    return dict(centro=(x, 100), scala=100, box=(x-20, 50, x+20, 180), pl=[])


class TestTracker(unittest.TestCase):
    def test_ordine_rilevamenti(self):
        t = TrackerPersone()
        self.assertEqual([x['id'] for x in t.aggiorna([p(100),p(300),p(500)])], [1,2,3])
        self.assertEqual([x['id'] for x in t.aggiorna([p(505),p(105),p(305)])], [3,1,2])

    def test_assenza_breve(self):
        t = TrackerPersone()
        t.aggiorna([p(100), p(300)])
        t.aggiorna([p(300)])
        self.assertEqual([x['id'] for x in t.aggiorna([p(105),p(300)])], [1,2])

    def test_assenza_lunga(self):
        t = TrackerPersone(max_assenza=2)
        t.aggiorna([p(100)])
        for _ in range(3): t.aggiorna([])
        self.assertEqual(t.aggiorna([p(100)])[0]['id'], 2)

    def test_ambiguita(self):
        t = TrackerPersone()
        t.aggiorna([p(100),p(160)])
        self.assertIsNone(t.aggiorna([p(130)])[0]['id'])

    def test_reset(self):
        t = TrackerPersone()
        t.aggiorna([p(100),p(300)])
        t.reset()
        self.assertEqual(t.aggiorna([p(300)])[0]['id'], 1)

if __name__ == '__main__': unittest.main()
