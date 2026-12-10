import unittest
import numpy as np
import pandas as pd

from depo.protocols import grouped_split, temporal_split
from depo.openset_data import build_graphs, fit_scaler
from depo.verify import validate


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        n=200
        self.raw=pd.DataFrame(dict(IPV4_SRC_ADDR=["a"]*n, IPV4_DST_ADDR=["b"]*n,
             Attack=np.repeat(["Benign","A","U"],[90,90,20]), row_id=np.arange(n),
             x=np.arange(n,dtype=float), Timestamp=pd.date_range("2020-01-01",periods=n,freq="min").astype(str)))
        self.cfg=dict(dataset="toy",data=dict(held_out=["U"],timestamp_dayfirst=False),
                      split=dict(train=.8,validation=.1,test=.1,selection_share=.5,seed=42))

    def test_grouped(self):
        # Held-out duplicate must move known counterpart to test as well.
        self.raw.loc[180,"x"]=self.raw.loc[0,"x"]
        self.raw.loc[1,"x"]=self.raw.loc[2,"x"]
        parts=grouped_split(self.raw,self.cfg,["x"])
        self.assertIn(0,parts["test_known"].row_id.values)
        for a in ("train","val_sel","val_thr","test_known"):
            for b in ("train","val_sel","val_thr","test_known","test_unknown"):
                if a!=b and set((a,b))!={"test_known","test_unknown"}:
                    self.assertFalse(set(parts[a].x)&set(parts[b].x))
        graphs,meta=build_graphs(parts,fit_scaler(parts["train"],["x"]),["x"],[-10.,10.])
        self.assertEqual(validate(graphs,meta)["test_unknown"]["n"],20)
        graphs["val_thr"]["row_id"][0]=graphs["train"]["row_id"][0]
        with self.assertRaises(ValueError):
            validate(graphs,meta)

    def test_temporal(self):
        parts=temporal_split(self.raw,self.cfg)
        for c in ("Benign","A"):
            times=[pd.to_datetime(parts[p].loc[parts[p].Attack==c,"Timestamp"]) for p in ("train","val_sel","val_thr","test_known")]
            self.assertTrue(all(a.max()<b.min() for a,b in zip(times,times[1:])))

if __name__=="__main__":
    unittest.main()
