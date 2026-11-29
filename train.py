"""Train any Table-II model; one GPU or one-node torchrun/DDP."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from benchmark import ROOT,MODELS

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--weight-root',type=Path,default=ROOT/'Pweight')
    p.add_argument('--source-root',type=Path,default=ROOT/'upstream_sources')
    p.add_argument('--output-root',type=Path,default=ROOT/'runs')
    p.add_argument('--gpus',type=int,default=1,help='Auto-launch this many local workers; torchrun WORLD_SIZE takes precedence')
    p.add_argument('--micro-batch',type=int,default=None)
    p.add_argument('--global-batch',type=int,default=None)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seed',type=int,default=1024)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',choices=['auto','none'],default='auto')
    p.add_argument('--check-only',action='store_true',help='Validate local TRAIN/VAL inputs and resource paths without training')
    p.add_argument('--dry-run',action='store_true',help='Print launch plan without importing torch or accessing data')
    return p

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    p=parser();a=p.parse_args(argv)
    internal,family,global_default,micro_default=MODELS[a.model]
    world=int(os.environ.get('WORLD_SIZE',a.gpus))
    glob=a.global_batch if a.global_batch is not None else global_default
    if min(world,glob)<1:
        p.error('GPU count and global batch must be positive.')
    default_micro=glob//world if family=='mask2former_native' else (micro_default if world>1 else 2)
    micro=a.micro_batch if a.micro_batch is not None else default_micro
    if min(world,micro,glob,a.epochs)<1 or glob%(world*micro):
        p.error('Require positive counts and global_batch divisible by world_size * micro_batch.')
    if family=='mask2former_native' and glob!=world*micro:
        p.error('Native Mask2Former requires accumulation=1: use 8 GPUs x micro-batch 10 for global batch 80, or one GPU x micro-batch 80 only if memory permits. Micro-batch accumulation is not implemented for the native set-loss normalization.')
    plan=dict(model=a.model,internal_id=internal,world_size=world,micro_batch=micro,
              accumulation=glob//(world*micro),global_batch=glob,epochs=a.epochs,seed=a.seed,
              selection='validation foreground mIoU',data_root=str(a.data_root),output_root=str(a.output_root))
    if a.dry_run:
        print(json.dumps(plan,indent=2));return
    if 'WORLD_SIZE' not in os.environ and world>1 and not a.check_only:
        cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
             f'--nproc_per_node={world}',str(Path(__file__).resolve()),*argv]
        raise SystemExit(subprocess.call(cmd,cwd=ROOT))
    if family=='baseline':
        import train_10class as legacy
        import models.pretrained as pretrained
        import models.timm_backbone as timm_backbone
        pretrained.PRETRAINED_ROOT=a.weight_root.resolve()
        timm_backbone.PRETRAINED_ROOT=a.weight_root.resolve()
        cfg=json.loads((ROOT/'configs'/f'{internal}.json').read_text())
        cfg.update(model=internal,data_root=a.data_root.resolve(),output_root=a.output_root.resolve(),
                   seed=a.seed,epochs=a.epochs,global_batch_size=glob,maximum_gpus=world,
                   auto_multi_gpu=False,num_workers=a.workers,resume='auto' if a.resume=='auto' else None,
                   sam2_checkpoint=a.weight_root.resolve()/'sam2_hiera_large.pt',summary_seeds=[a.seed])
        cfg['batch_size_per_device'][internal]=micro
        legacy.CONFIG=cfg
        if a.check_only:
            legacy.resolved_config()
            from terrainseg.dino_d0b_10class import discover
            samples=discover(a.data_root.resolve())
            from models.pretrained import IMAGENET_CHECKPOINTS
            resource=IMAGENET_CHECKPOINTS.get(internal,{'sam2msnet':'sam2_hiera_large.pt',
                'sffnet':'convnext_tiny.in12k_ft_in1k_384.safetensors'}.get(internal))
            if not (a.weight_root/resource).is_file():raise FileNotFoundError(a.weight_root/resource)
            print(json.dumps(dict(plan,train=len(samples['train']),val=len(samples['val'])),indent=2))
            return
        legacy.main();return
    import importlib
    entry=importlib.import_module('train_'+family+'_10class')
    args=['--models',internal,'--data-root',str(a.data_root.resolve()),'--output-root',str(a.output_root.resolve()),
          '--weight-root',str(a.weight_root.resolve()),'--source-root',str(a.source_root.resolve()),
          '--seed',str(a.seed),'--epochs',str(a.epochs),'--global-batch-size',str(glob),
          '--batch-size-per-device',str(micro),'--workers',str(a.workers),
          '--planned-world-size',str(world),'--resume',a.resume]
    if a.check_only:args.append('--check-only')
    entry.main(args)

if __name__=='__main__':main()
