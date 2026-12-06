import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from cinematica import stima_cinematica
from geometria import polso_relativo
from annotazioni import Annotazioni


def esempio():
    # quiete, estensione, pointing, ritorno, quiete; tutto in coordinate relative
    dati = []
    for i,x in enumerate([0,0,0,0,.1,.2,.3,.4,.4,.4,.4,.4,.3,.2,.1,0,0,0,0]):
        t = i/10
        dati.append((t,(45,False,(x,0,0)), 7<=i<=11))
    return dati


class TestCinematica(unittest.TestCase):
    def test_tre_fasi(self):
        self.assertEqual(stima_cinematica(esempio(),.8,1.3,-1,3),
                         dict(start=.3,pointing=.7,end=1.5))
    def test_solo_movimento_z(self):
        dati = [(t,(a,v,(0,0,p[0])),pt) for t,(a,v,p),pt in esempio()]
        self.assertEqual(stima_cinematica(dati,.8,1.3,-1,3)['start'],.3)
    def test_nessun_ponte_su_occlusione(self):
        dati = esempio(); dati[5] = (.5,None,False)
        self.assertIsNone(stima_cinematica(dati,.8,1.3,-1,3)['start'])
    def test_salto_isolato_non_basta(self):
        dati = [(i/10,(45,False,(0 if i<4 else .4,0,0)),7<=i<=11) for i in range(19)]
        self.assertIsNone(stima_cinematica(dati,.8,1.3,-1,3)['start'])
    def test_fine_non_visibile(self):
        dati=esempio()[:15]
        self.assertIsNone(stima_cinematica(dati,.8,1.3,-1,3)['end'])
    def test_nessuna_fine_se_ancora_pointing(self):
        dati = [(t,o,p or t>=1.5) for t,o,p in esempio()]
        self.assertIsNone(stima_cinematica(dati,.8,1.3,-1,3)['end'])
    def test_limite_episodio_successivo(self):
        self.assertIsNone(stima_cinematica(esempio(),.8,1.3,-1,1.6)['end'])
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'a.txt'; a=Annotazioni(path)
            for t,o,p in esempio():
                a.aggiorna(t,{'Destra':o},[{'nome':'Destra','gesto':'Pointing'}] if p else [])
            a.registra_segmento('Pointing','Destra',.8,1.3)
            a.salva_finale()
            self.assertEqual(path.read_text().splitlines(),['0.3 start','0.7 pointing','1.5 end'])
            self.assertIn('cinematico,inizio_movimento_polso,pointing_grezzo_confermato_cinematica,arresto_movimento_polso',path.with_name('a_qualita.csv').read_text())
    def test_coordinate_relative(self):
        pl = [SimpleNamespace(x=.2,y=.3,z=0.,visibility=1.) for _ in range(33)]
        pl[12].x=.4; pl[15].x=.3; pl[15].z=-.1
        pos=polso_relativo(pl,1000,500,11,15)
        self.assertAlmostEqual(pos[0],.5); self.assertAlmostEqual(pos[2],-.5)
        for p in pl: p.x+=.1; p.y+=.1; p.z+=.2
        for x,y in zip(pos,polso_relativo(pl,1000,500,11,15)):
            self.assertAlmostEqual(x,y)
        pl[15].visibility=.1
        self.assertIsNone(polso_relativo(pl,1000,500,11,15))

if __name__=='__main__': unittest.main()
