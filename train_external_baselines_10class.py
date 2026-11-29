"""LapDINO-L/16 and Mask2Former Swin-B: explicit pixel CE+Dice adaptations."""
import argparse
import os
from pathlib import Path

from terrainseg.dino_d0 import ROOT
from terrainseg.external_baselines_10class import VARIANTS, check_training, train_experiment, validate_output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=VARIANTS, default=list(VARIANTS), help='Each adapter uses all GPUs sequentially')
    p.add_argument('--data-root', type=Path, default=ROOT/'data')
    p.add_argument('--weight-root', type=Path, default=ROOT/'Pweight')
    p.add_argument('--source-root', type=Path, default=ROOT/'upstream_sources')
    p.add_argument('--output-root', type=Path, default=ROOT/'runs_external_baselines_10class')
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--global-batch-size', type=int, default=80)
    p.add_argument('--batch-size-per-device', type=int, default=10)
    p.add_argument('--dino-batch-size', type=int, default=1, help='Reserved compatibility argument; LapDINO adapters require full autograd')
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--warmup-updates', type=int, default=1500)
    p.add_argument('--lr', type=float, default=6e-5)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--patience', type=int, default=0, help='0 disables early stopping, matching Demo2')
    p.add_argument('--min-epochs', type=int, default=40)
    p.add_argument('--min-delta', type=float, default=.001)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--resume', choices=('auto','none'), default='auto')
    p.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--planned-world-size', type=int, default=8)
    p.add_argument('--activation-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv=None):
    p = parser(); args = p.parse_args(argv)
    for key in ('data_root','weight_root','source_root','output_root'):
        setattr(args, key, getattr(args,key).expanduser().resolve())
    try:
        validate_output(args.output_root, [args.data_root,args.weight_root,args.source_root,
            ROOT/'inference_results_external_baselines_10class'])
        world = int(os.environ.get('WORLD_SIZE', args.planned_world_size if args.check_only else 1))
        samples = check_training(args, world)
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        p.error(str(exc))
    if args.check_only:
        print('Check only: no model loading, hashing, training, TEST access or output writes.')
        return
    train_experiment(args, samples)


if __name__ == '__main__':
    main()
