import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from associazione_mani import recupera_mani
from eventi import Eventi, fmt_video


def mano(x,y):
    return [SimpleNamespace(x=x,y=y,z=0)] * 21


class TestRecupero(unittest.TestCase):
    def setUp(self):
        self.polsi = {(0,15):(100,100),(0,16):(200,100),(1,15):(300,100)}

    def test_recupero(self):
        m=mano(104,100)
        self.assertIs(recupera_mani([m],self.polsi,{},100)[(0,15)],m)

    def test_due_mani(self):
        self.assertEqual(set(recupera_mani([mano(104,100),mano(201,100)],self.polsi,{},100)),{(0,15),(0,16)})

    def test_altra_persona(self):
        self.assertEqual(recupera_mani([mano(301,100)],self.polsi,{},100),{})

    def test_distanza(self):
        self.assertEqual(recupera_mani([mano(100,145)],self.polsi,{},100),{})

    def test_ambiguo(self):
        self.assertEqual(recupera_mani([mano(105,100)],{(0,15):(100,100),(1,16):(110,100)}, {},100),{})

    def test_duplicato(self):
        self.assertEqual(recupera_mani([mano(104,100)],self.polsi,{(0,15):(100,100)},100),{})

    def test_due_candidati(self):
        self.assertEqual(recupera_mani([mano(100,101),mano(101,102)],self.polsi,{},100),{})

    def test_visibilita(self):
        self.assertEqual(recupera_mani([mano(100,100)],{(0,15):None}, {},100),{})

    def test_nan(self):
        self.assertEqual(recupera_mani([mano(float('nan'),100)],self.polsi,{},100),{})

    def test_csv(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'registro.csv'
            e=Eventi(str(p),fmt_video,100.)
            e.diagnostica_frame(5,.5,1,{'Destra':{'stato_pose':'braccio_visibile','mano_xyz':[(1,2,3)]}}, {'Destra':'Pointing'}, {'Destra':'Altro'})
            e.diagnostica_frame(6,.6,1,{}, {}, {})
            e.chiudi()
            with p.with_name('registro_diagnostica.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[1]['gesto_dopo_poster'],'Pointing')
            self.assertEqual(rows[1]['gesto_stabile'],'Altro')
            self.assertEqual(json.loads(rows[1]['mano_xyz']),[[1,2,3]])
            self.assertEqual(rows[1]['timestamp_unix'],'100.500000000')
            self.assertEqual(rows[2]['stato_pose'],'soggetto_assente')

    def test_nessun_file(self):
        e=Eventi(None,fmt_video)
        e.diagnostica_frame(1,0.,None,{}, {}, {})
        e.chiudi()
