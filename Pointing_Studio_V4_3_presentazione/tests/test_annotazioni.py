import tempfile
import unittest
from pathlib import Path
from annotazioni import Annotazioni, FasiMano
from eventi import Eventi, fmt_video


def esempio(offset=0):
    # riposo, stacco, pointing confermato, ritorno, riposo confermato
    return [(offset+t, (a, False), p) for t, a, p in [
        (0, 10, False), (.15, 10, False), (.3, 30, False),
        (.45, 50, True), (.60, 55, True), (.75, 35, False),
        (.9, 15, False), (1.05, 10, False)]]


def esegui(f, dati):
    return [r for t, o, p in dati if (r := f.aggiorna(t, o, p)) is not None]


class TestAnnotazioni(unittest.TestCase):
    def test_tre_istanti_osservati(self):
        self.assertEqual(esegui(FasiMano(), esempio()), [(.3, .45, .9)])

    def test_braccio_teso_non_basta(self):
        self.assertEqual(esegui(FasiMano(), [(t,o,False) for t,o,p in esempio()]), [])

    def test_pointing_isolato_non_basta(self):
        self.assertEqual(esegui(FasiMano(), [(t,o,p and t == .45) for t,o,p in esempio()]), [])

    def test_occlusione(self):
        dati = esempio(); dati[5] = (.75, None, False)
        self.assertEqual(esegui(FasiMano(), dati), [])

    def test_intervallo_non_osservato(self):
        dati = esempio()[:5] + [(2, (10, False), False), (2.15, (10, False), False)]
        self.assertEqual(esegui(FasiMano(), dati), [])

    def test_inizio_non_visibile(self):
        self.assertEqual(esegui(FasiMano(), esempio()[3:]), [])

    def test_inizio_e_pointing_stesso_frame(self):
        dati = [(t,o,p or t==.3) for t,o,p in esempio()]
        self.assertEqual(esegui(FasiMano(), dati), [])

    def test_fine_non_visibile(self):
        self.assertEqual(esegui(FasiMano(), esempio()[:-2]), [])

    def test_due_gesti(self):
        eventi = esegui(FasiMano(), esempio() + esempio(1.2))
        self.assertEqual(len(eventi), 2)
        self.assertAlmostEqual(eventi[1][0], 1.5)

    def test_verso_camera(self):
        dati = [(t,(10, a>=25),p) for t,(a,_),p in esempio()]
        self.assertEqual(esegui(FasiMano(), dati), [(.3,.45,.9)])

    def test_formato_txt_csv_offset_e_cambio_bersaglio(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'registro.csv'
            e = Eventi(path, fmt_video, 1793642885.0)
            for i,(t,o,p) in enumerate(esempio()):
                record = [{'nome':'Sinistra', 'gesto':'Pointing' if p else 'Altro', 'bersaglio':f'Poster {i}'}]
                e.annotazioni.aggiorna(t, {'Sinistra':o}, record)
            e.chiudi()
            righe = path.with_suffix('.txt').read_text().splitlines()
            self.assertEqual([x.split()[1] for x in righe], ['start','pointing','end'])
            for x,t in zip(righe,(.3,.45,.9)):
                self.assertAlmostEqual(float(x.split()[0]), 1793642885.0+t, places=6)
            self.assertTrue(path.read_text().startswith('tempo,mano,evento'))

    def test_interruzione_e_file_senza_incompleti(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'a.txt'; a = Annotazioni(path)
            for t,o,p in esempio()[:5]:
                a.aggiorna(t, {'Sinistra':o}, [{'nome':'Sinistra','gesto':'Pointing'}] if p else [])
            a.interrompi()
            for t,o,p in esempio()[5:]:
                a.aggiorna(t, {'Sinistra':o}, [])
            self.assertEqual(path.read_text(), '')

    def test_sovrapposizione_mani(self):
        a = Annotazioni(); a.eventi = [(1,2,4),(3,3.5,5),(6,7,8)]
        self.assertEqual(a.segmenti(), [(1,2,5),(6,7,8)])

    def test_disabilitato(self):
        a = Annotazioni()
        for t,o,p in esempio():
            a.aggiorna(t, {'Sinistra':o}, [{'nome':'Sinistra','gesto':'Pointing'}] if p else [])
        self.assertEqual(a.eventi, [])

if __name__ == '__main__': unittest.main()
