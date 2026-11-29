"""Public batch planning and metric semantics; no GPU or dataset needed."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from infer import metrics_from_matrix

class PublicContract(unittest.TestCase):
    def plan(self, *args):
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream): train.main([*args, '--dry-run'])
        return json.loads(stream.getvalue())

    def test_accumulation_single_and_eight_gpu(self):
        one=self.plan('--model','agfr_dino','--gpus','1')
        eight=self.plan('--model','agfr_dino','--gpus','8')
        self.assertEqual((one['global_batch'],one['accumulation']),(80,40))
        self.assertEqual((eight['global_batch'],eight['accumulation']),(80,1))
        self.assertEqual(self.plan('--model','segformer')['accumulation'],48)

    def test_native_loss_rejects_accumulation(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.plan('--model','mask2former')
        self.assertEqual(self.plan('--model','mask2former','--global-batch','2')['accumulation'],1)

    def test_merged_road_does_not_penalize_subtype_confusion(self):
        cm=np.eye(10,dtype=np.int64)*10
        cm[3,3]=0;cm[3,4]=10
        scores=metrics_from_matrix(cm)
        self.assertEqual(scores['Road'],100.)
        self.assertLess(scores['mIoU'],100.)
        self.assertEqual(scores['OA'],90.)

    def test_background_confusions_reduce_foreground_metrics(self):
        cm=np.eye(10,dtype=np.int64)*10;cm[0,1]=10
        scores=metrics_from_matrix(cm)
        self.assertAlmostEqual(scores['per_class_IoU'][1],50.)
        self.assertAlmostEqual(scores['mIoU'],(8*100+50)/9)

if __name__=='__main__': unittest.main()
