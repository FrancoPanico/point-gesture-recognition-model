import unittest
import numpy as np
from fasi_v274 import recupera_start, pointing_stabile

class TestFasi(unittest.TestCase):
    def test_start_movimento_sostenuto(self):
        t=np.arange(7)*.1
        v=np.array([.1,.2,1.6,1.8,.4,.3])
        self.assertAlmostEqual(recupera_start(t,v,5,0),.2)
    def test_start_non_attraversa_gap(self):
        t=np.arange(7)*.1
        v=np.array([.1,.2,1.6,1.8,np.nan,.3])
        self.assertAlmostEqual(recupera_start(t,v,5,0),.5)
    def test_start_non_attraversa_precedente(self):
        t=np.arange(7)*.1
        v=np.array([.1,.2,1.6,1.8,.4,.3])
        self.assertAlmostEqual(recupera_start(t,v,5,.3),.5)
    def test_pointing_stabile(self):
        t=np.arange(7)*.1
        v=np.array([1.5,1.2,.3,.2,.1,.1])
        self.assertAlmostEqual(pointing_stabile(t,v,np.ones(7,bool),0,.6),.2)
    def test_pointing_non_visibile(self):
        t=np.arange(7)*.1
        v=np.array([1.5,1.2,.3,.2,.1,.1])
        self.assertEqual(pointing_stabile(t,v,np.zeros(7,bool),0,.6),0)
    def test_pointing_non_oltre_end(self):
        t=np.arange(7)*.1
        v=np.array([1.5,1.2,.3,.2,.1,.1])
        self.assertEqual(pointing_stabile(t,v,np.ones(7,bool),0,.3),0)

if __name__=='__main__': unittest.main()
