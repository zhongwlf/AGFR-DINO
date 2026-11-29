"""Public batch planning and metric semantics; no GPU or dataset needed."""
import contextlib
import io
import json
import re
import shlex
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from benchmark import MODELS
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
        self.assertEqual(self.plan('--model','segformer')['accumulation'],40)

    def test_all_models_global_batch_80(self):
        for name in MODELS:
            for world in (1,8):
                plan=self.plan('--model',name,'--gpus',str(world))
                self.assertEqual(plan['global_batch'],80)
                self.assertEqual(plan['micro_batch']*plan['world_size']*plan['accumulation'],80)
            if MODELS[name][1]=='baseline':
                cfg=json.loads((train.ROOT/'configs'/f'{MODELS[name][0]}.json').read_text())
                self.assertEqual(cfg['global_batch_size'],80)
                self.assertEqual(cfg['batch_size_per_device'][MODELS[name][0]],10)

    def test_native_loss_rejects_accumulation(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.plan('--model','mask2former','--micro-batch','2')
        self.assertEqual(self.plan('--model','mask2former')['micro_batch'],80)
        self.assertEqual(self.plan('--model','mask2former','--gpus','8')['accumulation'],1)

    def test_bilingual_readme_commands(self):
        import infer
        import dino_prototype_eval_10class as prototype
        for name in ('README.md','README.zh-CN.md'):
            text=(train.ROOT/name).read_text(encoding='utf-8')
            for block in re.findall(r'```bash\n(.*?)\n```',text,re.S):
                for line in block.splitlines():
                    tokens=shlex.split(line,comments=True)
                    if 'train.py' in tokens:
                        args=tokens[tokens.index('train.py')+1:]
                        if tokens[0]=='torchrun':args+=['--gpus','8']
                        self.assertEqual(self.plan(*args)['global_batch'],80)
                    elif 'infer.py' in tokens:
                        infer.parser().parse_args(tokens[tokens.index('infer.py')+1:])
                    elif 'dino_prototype_eval_10class.py' in tokens:
                        args=prototype.parser().parse_args(tokens[2:])
                        self.assertEqual(args.output.name,'val_seed1024')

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
