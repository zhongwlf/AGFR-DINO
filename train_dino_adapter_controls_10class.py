"""Python CLI: isolated adapter controls; auto-launch eight DDP workers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from terrainseg.dino_d0 import ROOT
from terrainseg.dino_adapter_controls_10class import VARIANTS,check_training,train_experiment,validate_output

# Complete the two Attention-only groups without changing the training configuration.
# Transfer the updated code to the server via SSH; training is started manually.
def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--weight-root',type=Path,default=ROOT/'Pweight')
    p.add_argument('--source-root',type=Path,default=ROOT/'upstream_sources')
    p.add_argument('--output-root',type=Path,default=ROOT/'runs_dino_adapter_controls_10class')
    p.add_argument('--seed',type=int,default=1024)
    p.add_argument('--global-batch-size',type=int,default=80)
    p.add_argument('--batch-size-per-device',type=int,default=10)
    p.add_argument('--dino-batch-size',type=int,default=1,help='Compatibility only; no splitting of adapter autograd path')
    p.add_argument('--eval-batch-size',type=int,default=1)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--warmup-updates',type=int,default=1500)
    p.add_argument('--lr',type=float,default=6e-5)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--patience',type=int,default=0)
    p.add_argument('--min-epochs',type=int,default=40)
    p.add_argument('--min-delta',type=float,default=.001)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--resume',choices=('auto','none'),default='auto')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--planned-world-size',type=int,default=8,help='GPUs auto-spawned by the Python entry point')
    p.add_argument('--activation-checkpointing',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--distributed-worker',action='store_true',help=argparse.SUPPRESS)
    return p


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv);p=parser();args=p.parse_args(argv)
    for key in ('data_root','weight_root','source_root','output_root'):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    external='WORLD_SIZE' in os.environ
    world=int(os.environ['WORLD_SIZE']) if external else args.planned_world_size if args.device=='cuda' or args.check_only else 1
    try:
        validate_output(args.output_root,[args.data_root,args.weight_root,args.source_root,ROOT/'inference_results_dino_adapter_controls_10class'])
        samples=check_training(args,world)
        if args.check_only:
            print('CONFIG PASS; no GPU allocation, hashing, formal training, TEST access, output writes or auto-spawn.')
            return
        if args.distributed_worker and not external:raise ValueError('Worker requires torchrun environment')
        if not external and args.device=='cuda' and world>1:
            import torch
            if torch.cuda.device_count()<world:raise ValueError(f'Requires {world} GPUs; found {torch.cuda.device_count()}')
            cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',f'--nproc_per_node={world}',
                str(Path(__file__).resolve()),*argv,'--distributed-worker']
            print('Launching same-Python DDP:',cmd,flush=True)
            result=subprocess.run(cmd,cwd=ROOT)
            if result.returncode:raise SystemExit(result.returncode)
            return
        train_experiment(args,samples)
    except (ValueError,FileNotFoundError,RuntimeError) as exc:p.error(str(exc))


if __name__=='__main__':main()
