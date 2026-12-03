import csv
import json
from pathlib import Path
import tempfile
import unittest
from sincronizzazione import cerca_tempos, carica_tempos
from eventi import Eventi, fmt_video


class TestSincronizzazione(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.video = self.base / 'video123.45.avi'
        self.tempos = self.base / 'tempos123.45.txt'
        self.tempos.write_text('1793639189.0\n1793639189.09\n1793639189.23\n1793639189.34\n')

    def test_scoperta(self):
        self.assertEqual(cerca_tempos(self.video), self.tempos)
        self.assertIsNone(cerca_tempos(self.base / 'altro.avi'))

    def test_copie(self):
        copia = self.base / 'tempos123.45(1).txt'
        self.tempos.rename(copia)
        self.assertEqual(cerca_tempos(self.video), copia)
        (self.base / 'tempos123.45 (2).txt').write_text('0')
        with self.assertRaises(ValueError):
            cerca_tempos(self.video)

    def test_irregolare(self):
        m = carica_tempos(self.tempos, 4)
        self.assertEqual(m.origine, 1793639189.0)
        self.assertAlmostEqual(m.relativo(2), .23, places=5)
        self.assertEqual(m.metadati()['stato'], 'indici_assunti')

    def test_discrepanza(self):
        with self.assertRaises(ValueError):
            carica_tempos(self.tempos, 2)
        for off in (0,1,2):
            m = carica_tempos(self.tempos, 2, off)
            self.assertEqual(m.origine, m.timestamps[off])
            self.assertEqual(m.metadati()['stato'], 'approssimativo')
            self.assertEqual(m.relativo(0), 0)
        for off in (-1,3):
            with self.assertRaises(ValueError):
                carica_tempos(self.tempos, 2, off)
        with self.assertRaises(IndexError):
            m.relativo(2)
        with self.assertRaises(ValueError):
            carica_tempos(self.tempos, 5, 0)

    def test_invalidi(self):
        for s in ('', '1\n1', '2\n1', 'NaN\n2', '1\nabc'):
            self.tempos.write_text(s)
            with self.assertRaises(ValueError):
                carica_tempos(self.tempos, 2)

    def test_export(self):
        m = carica_tempos(self.tempos, 4)
        path = self.base / 'registro.csv'
        e = Eventi(path, fmt_video, m.origine, m.metadati())
        # Evento sintetico su timestamp della mappa, durata maggiore di 0.3 s.
        stato = {'gesto':None}
        e.cambia('Destra', stato, 'Pointing', m.relativo(0))
        e.cambia('Destra', stato, None, m.relativo(3))
        e.chiudi()
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(float(rows[1]['timestamp_unix']), m.timestamps[3])
        self.assertAlmostEqual(float(rows[1]['tempo_analisi_s']), .34, places=5)
        t = path.with_suffix('.txt').read_text().splitlines()
        self.assertEqual(len(t), 3)
        self.assertEqual(float(t[-1].split()[0]), m.timestamps[3])
        self.assertEqual(json.loads((self.base/'registro_sincronizzazione.json').read_text())['offset_frame'], 0)

if __name__ == '__main__': unittest.main()
