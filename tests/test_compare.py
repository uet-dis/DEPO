import unittest
import numpy as np
from depo.compare import route_outputs, route_threshold
from depo.evaluation import EVAL_SPLITS

class RouteTests(unittest.TestCase):
    def test_routes(self):
        s=np.arange(200,dtype=float)
        r=np.arange(200)<100
        cs={n:s for n in EVAL_SPLITS}
        fs={n:s*2 for n in EVAL_SPLITS}
        cp={n:np.zeros(200,dtype=int) for n in EVAL_SPLITS}
        fp={n:np.ones(200,dtype=int) for n in EVAL_SPLITS}
        routes={n:r for n in EVAL_SPLITS}
        scores,pred,info=route_outputs((cs,cp),(fs,fp),routes,.1)
        self.assertAlmostEqual(info["context_tau"],89.1)
        self.assertAlmostEqual(info["flow_tau"],378.2)
        self.assertEqual(np.sum(scores["val_thr"]>0),20)
        np.testing.assert_array_equal(pred["test_known"],(~r).astype(int))
        self.assertTrue(route_threshold(s,s<2,.1)[1])
        # Test-score changes cannot influence calibration.
        cs["test_known"]=s*99
        _,_,other=route_outputs((cs,cp),(fs,fp),routes,.1)
        self.assertEqual(info,other)
