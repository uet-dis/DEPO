"""Small synthetic integration test; not benchmark-dataset evidence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dope.classifier import fit_classifier
from dope.compare import run
from dope.config import load_config
from dope.evaluation import evaluate_seed
from dope.inference import FrozenDEPO
from dope.openset_data import build_graphs, fit_scaler, save_data, data_folder
from dope.training import train_seed
from dope.verify import validate


class PipelineTest(unittest.TestCase):
    def test_end_to_end_and_no_test_files_at_inference(self):
        dataset = "NF-UNSW-NB15-v2"
        rng = np.random.default_rng(42)
        row = 0
        def part(n, unknown=False):
            nonlocal row
            labels = np.full(n, "U") if unknown else np.where(np.arange(n)%2, "A", "Benign")
            x = rng.normal(0,.2,(n,2)) + np.where(labels=="U",3.,np.where(labels=="A",1.,0.))[:,None]
            ids = np.arange(row,row+n)
            row += n
            return pd.DataFrame(dict(IPV4_SRC_ADDR=np.where(ids%5==0,"c","a"),
                IPV4_DST_ADDR=np.where(ids%3==0,"a","b"),Attack=labels,row_id=ids,x=x[:,0],y=x[:,1]))
        parts = dict(train=part(200),val_sel=part(40),val_thr=part(40),test_known=part(40),test_unknown=part(20,True))
        parts["test_unknown"]["IPV4_SRC_ADDR"]="new"
        features=["x","y"]
        scaler=fit_scaler(parts["train"],features)
        graphs,meta=build_graphs(parts,scaler,features,[-10.,10.])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            save_data(dataset,graphs,meta,root)
            validate(graphs,meta)
            torch.manual_seed(42)
            for encoder in ("dope","flow-only"):
                train_seed(dataset,encoder,1,root,epochs=2,patience=1,device="cpu",data=(graphs,meta))
                fit_classifier(dataset,encoder,1,root,"cpu",data=(graphs,meta))
            out=evaluate_seed(dataset,"dope",1,root)
            raw=run(dataset,1,"raw",root,"cpu")
            fallback=run(dataset,1,"fallback",root,"cpu")
            for result in (out,raw,fallback):
                self.assertTrue(0 <= result["kp1_all"] <= 1)
                self.assertTrue(0 <= result["calibration_frr"] <= 1)
            folder=data_folder(dataset,root)
            (folder/"test_known.pt").unlink()
            (folder/"test_unknown.pt").unlink()
            state=FrozenDEPO.from_dataset(dataset,1,root,"cpu","cpu")
            known=parts["test_known"].iloc[0]
            q=[known.x,known.y]
            label,score=state.predict_one(known.IPV4_SRC_ADDR,known.IPV4_DST_ADDR,q)
            labels,scores=state.predict_batch([known.IPV4_SRC_ADDR,"unseen"],[known.IPV4_DST_ADDR,"unseen"],[q,q])
            self.assertEqual(label,labels[0])
            np.testing.assert_allclose(score,scores[0],atol=1e-3)
            print("Synthetic pipeline passed: fit, evaluation, raw baseline, fallback, standalone inference without test files.")
