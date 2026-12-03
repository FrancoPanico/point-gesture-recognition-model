import unittest
from batch import IdentitaBatch


class TestIdentitaBatch(unittest.TestCase):
    def test_id_stabile_dopo_cambio_e_assenza(self):
        t = IdentitaBatch()
        for pid in (1, 2, 7):
            p, cambio = t.seleziona([{'id': pid}])
            self.assertEqual(p['id'], 1)
            self.assertFalse(cambio)
            self.assertEqual(t.seleziona([]), (None, False))
        self.assertEqual(t.cambi, 0)
        self.assertEqual(t.cambi_tracker, 2)

    def test_una_sola_posa_senza_id(self):
        t = IdentitaBatch()
        p, cambio = t.seleziona([{'id': None, 'pl': [1]}])
        self.assertEqual(p, {'id': 1, 'pl': [1]})
        self.assertFalse(cambio)
        self.assertEqual(t.ambigui_tracker, 1)

    def test_due_pose_non_assegnate(self):
        t = IdentitaBatch()
        t.seleziona([{'id': 7}])
        self.assertEqual(t.seleziona([{'id': 7}, {'id': 8}]), (None, False))
        self.assertEqual(t.ambigui_tracker, 1)
        self.assertEqual(t.precedente, 1)

    def test_legacy(self):
        t = IdentitaBatch('legacy')
        self.assertEqual(t.seleziona([{'id': 2}]), ({'id': 2}, False))
        self.assertEqual(t.seleziona([{'id': None}]), (None, False))
        self.assertEqual(t.seleziona([{'id': 3}]), ({'id': 3}, True))
        self.assertEqual(t.cambi, 1)
        self.assertEqual(t.cambi_tracker, 1)

    def test_non_modifica_pose_originale(self):
        t = IdentitaBatch()
        p = {'id': 42}
        t.seleziona([p])
        self.assertEqual(p['id'], 42)

    def test_reset_tra_video(self):
        t = IdentitaBatch()
        t.seleziona([{'id': 9}])
        nuovo = IdentitaBatch()
        self.assertIsNone(nuovo.precedente)
        self.assertEqual(nuovo.cambi_tracker, 0)


if __name__ == '__main__':
    unittest.main()
