"""Isolated LapDINO-L and Mask2Former-SwinB CE+Dice experiment integration."""
from contextlib import nullcontext
import gc
import importlib.metadata
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import e1_fusion_10class as base
from . import dino_guided_reconstruction_10class as recipe
with base.optional_import_isolation():
    from models.lapdino_ce_dice_10class import LapDINOCEDice, construct_backbone, WEIGHT_FILE as LAP_WEIGHT, ARCHITECTURE as LAP_ARCH
    from models.mask2former_ce_dice_10class import Mask2FormerCEDice, WEIGHT_FILE as MASK_WEIGHT, ARCHITECTURE as MASK_ARCH

ROOT, CLASSES, PALETTE, REGIONS = base.ROOT, base.CLASSES, base.PALETTE, base.REGIONS
VERSION='external_baselines_cedice_10class_v2_l16'
VARIANTS=('lapdino_l16_ce_dice','mask2former_swin_b_ce_dice')
METHODS={VARIANTS[0]:'paper-based LapDINO-L/16 CE+Dice adaptation',VARIANTS[1]:'Mask2Former Swin-B dense CE+Dice adaptation'}
FEATURE_DIMS={VARIANTS[0]:64,VARIANTS[1]:256}
ARCHITECTURES={VARIANTS[0]:LAP_ARCH,VARIANTS[1]:MASK_ARCH}
WEIGHT_FILES={VARIANTS[0]:LAP_WEIGHT,VARIANTS[1]:MASK_WEIGHT}
MODEL_FILES=('models/lapdino_ce_dice_10class.py','models/mask2former_ce_dice_10class.py',
             'terrainseg/external_baseline_runtime.py','terrainseg/external_baselines_10class.py')
read_json,sha256,fingerprint,write_json=base.read_json,base.sha256,base.fingerprint,base.write_json
make_dataset,make_loader,train_epoch=base.make_dataset,base.make_loader,base.train_epoch
evaluate_network,save_source_report=base.evaluate_network,base.save_source_report
save_evaluation_report,write_csv=base.save_evaluation_report,base.write_csv
batch_plan,initialize,barrier=base.batch_plan,base.initialize,base.barrier
seed_everything,unwrap_model=base.seed_everything,base.unwrap_model
WarmupCosineScheduler,EarlyStop=base.WarmupCosineScheduler,base.EarlyStop
synchronize_buffers,epoch_row,commit_epoch=base.synchronize_buffers,base.epoch_row,base.commit_epoch
promote_committed_best,verify_completed=base.promote_committed_best,base.verify_completed


def validate_output(output,extra=()):
    output=Path(output).resolve()
    historical=[p.resolve() for pattern in ('runs*','inference_results*') for p in ROOT.glob(pattern)
        if p.is_dir() and p.name not in ('runs', 'runs_external_baselines_10class','inference_results_external_baselines_10class')]
    base.validate_output(output,historical+[ROOT/'reports',ROOT/'tests']+list(extra))


def resources(weight_root,source_root,models=VARIANTS):
    paths=[(model+' pretrained backbone',Path(weight_root)/WEIGHT_FILES[model]) for model in models]
    if VARIANTS[0] in models:
        paths += [('DINO official source',Path(source_root)/'dinov3/dinov3/hub/backbones.py'),
                  ('DINO source provenance',Path(source_root)/'dinov3/D0_SOURCE.json')]
    return paths


def runtime_identity(variant):
    # Cross-platform runtime uses identical model implementation, not identical
    # CUDA/PyTorch builds. Each execution separately records installed versions.
    if variant==VARIANTS[0]:return {'implementation':'local official DINOv3 + local paper adapter'}
    from .external_baseline_runtime import enable_transformers
    package=enable_transformers();directory=Path(package.__file__).parent
    files=['models/mask2former/modeling_mask2former.py','models/mask2former/configuration_mask2former.py']
    return dict(transformers=package.__version__,source_sha256={f:sha256(directory/f) for f in files})


def implementation():
    files=MODEL_FILES+('train_external_baselines_10class.py','terrainseg/dino_guided_reconstruction_10class.py','models/dino_guided_reconstruction_10class.py',
        'terrainseg/e1_fusion_10class.py','terrainseg/dataset_10class.py','terrainseg/losses.py',
        'terrainseg/metrics.py','terrainseg/engine.py','terrainseg/distributed.py',
        'terrainseg/dino_d0c_10class.py','terrainseg/dino_d0b_10class.py','terrainseg/dino_d0.py','terrainseg/utils.py')
    return {f:sha256(ROOT/f) for f in files}


def check_training(args,world):
    if not args.models or len(set(args.models))!=len(args.models) or any(n not in VARIANTS for n in args.models):raise ValueError('Invalid distinct model list')
    if min(args.global_batch_size,args.batch_size_per_device,args.dino_batch_size,args.eval_batch_size,args.epochs,args.cpu_threads,args.planned_world_size)<1:raise ValueError('Positive counts required')
    if min(args.seed,args.workers,args.warmup_updates,args.patience,args.min_epochs)<0:raise ValueError('Invalid negative count')
    if not all(math.isfinite(x) for x in (args.lr,args.weight_decay,args.min_delta)) or args.lr<=1e-6 or min(args.weight_decay,args.min_delta)<0:raise ValueError('Invalid optimizer settings')
    if args.patience and not 1<=args.min_epochs<=args.epochs:raise ValueError('Invalid early stopping')
    accumulation=batch_plan(args.global_batch_size,args.batch_size_per_device,world)
    missing=[]
    for label,path in resources(args.weight_root,args.source_root,args.models):
        if args.check_only:print(f"[{'OK' if path.is_file() else 'MISSING'}] {label}: {path}")
        if not path.is_file():missing.append(str(path))
    if missing:raise FileNotFoundError('Missing required pretrained resources (no random fallback):\n'+'\n'.join(missing))
    for variant in args.models:runtime_identity(variant)
    samples=base.discover(args.data_root)
    updates=len(samples['train'])//args.global_batch_size
    if updates<1 or args.warmup_updates>=updates*args.epochs:raise ValueError('Insufficient complete global batches / invalid warmup')
    if args.check_only:
        print(f"TRAIN={len(samples['train'])}, VAL={len(samples['val'])}; no TEST access")
        print(f'world={world}, micro={args.batch_size_per_device}, accumulation={accumulation}, global={args.global_batch_size}; seed={args.seed}')
        print(f'epochs={args.epochs}, AdamW lr={args.lr}, wd={args.weight_decay}, warmup={args.warmup_updates}; CE+original all-class Dice')
        print('LapDINO: frozen L/16 parameters WITH autograd through intra-block adapters; no feature caching/no_grad.')
        print('Mask2Former: all parameters trained; dense semantic log-scores; NO Hungarian / auxiliary losses.')
        print('Both are ADAPTATIONS, not the papers\' original training recipes. Sequence: '+', '.join(args.models))
    return samples


class BaselineNetwork(nn.Module):
    def __init__(self,student):super().__init__();self.student=student
    @property
    def dino(self):return getattr(unwrap_model(self.student),'backbone',None)
    def forward(self,images):return self.student(images)


def build_network(variant,args,device,pretrained=True):
    if variant not in VARIANTS:raise ValueError('Unknown external baseline')
    torch.manual_seed(args.seed)
    if variant==VARIANTS[0]:
        backbone=construct_backbone(args.source_root,args.weight_root if pretrained else None)
        student=LapDINOCEDice(backbone,activation_checkpointing=args.activation_checkpointing)
    else:student=Mask2FormerCEDice(args.weight_root if pretrained else None,activation_checkpointing=args.activation_checkpointing)
    return BaselineNetwork(student.to(device))


def make_protocol(variant,args,data_sha,ctx,shared):
    # Inherit the existing optimizer, augmentation, sampling and CE+Dice recipe.
    old=recipe.make_protocol('dino_guided_reconstruction_multi',args,data_sha,ctx,
        dict(dino={},implementation=shared['implementation']))
    old.update(version=VERSION,model=variant,initialization='pretrained backbone; freshly initialized task modules',
        model_implementation_sha256={f:shared['implementation'][f] for f in MODEL_FILES},
        architecture=dict(ARCHITECTURES[variant],activation_checkpointing_enabled=args.activation_checkpointing),
        pretraining=shared['pretraining'][variant],runtime_implementation=runtime_identity(variant),
        adaptation=METHODS[variant],fusion=ARCHITECTURES[variant].get('bcf','masked query decoder'),
        dino=shared['pretraining'][variant] if variant==VARIANTS[0] else None,
        swin=shared['pretraining'][variant] if variant==VARIANTS[1] else None,
        precision=dict(student_train='fp16 GradScaler',student_eval='fp32',
            dino='bf16 with gradients to adapters' if variant==VARIANTS[0] else None,tf32=False),
        sync_batchnorm=ctx.enabled and ctx.device.type=='cuda' and variant==VARIANTS[0],
        checkpoint_contains_frozen_backbone=True,deep_supervision=False)
    old['batch'].pop('dino_micro',None)
    old['sampling']='same epoch-shuffled exact global batches; omit incomplete global tail; no class-aware sampling'
    return old


def train_experiment(args,samples):
    if VARIANTS[1] in args.models:runtime_identity(VARIANTS[1])
    base.load_optimizer_runtime();torch.set_num_threads(args.cpu_threads)
    ctx=initialize(args.device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    try:
        if VARIANTS[0] in args.models and ctx.device.type=='cuda' and not torch.cuda.is_bf16_supported():raise ValueError('LapDINO needs BF16 CUDA')
        with base.experiment_lock(args.output_root) if ctx.is_main else nullcontext():
            box=[None]
            if ctx.is_main:
                data_sha=base.data_manifest(samples,args.data_root,args.output_root)
                shared=dict(implementation=implementation(),pretraining={v:dict(filename=WEIGHT_FILES[v],sha256=sha256(args.weight_root/WEIGHT_FILES[v]),
                    source=base.source_identity(args.source_root) if v==VARIANTS[0] else {'provider':'torchvision Swin_B_Weights.IMAGENET1K_V1','segmentation_pretraining':False}) for v in args.models})
                box[0]=(data_sha,shared)
            if ctx.enabled:dist.broadcast_object_list(box,src=0)
            run_sequence(args,samples,*box[0],ctx)
    finally:base.cleanup_distributed()


def load_trained_network(folder,args,device):
    cfg=read_json(folder/'config.json');p=cfg['protocol'];done=read_json(folder/'completion.json')
    if fingerprint(p)!=cfg['protocol_sha256'] or p['version']!=VERSION or p['model'] not in VARIANTS or p['class_names']!=list(CLASSES):raise ValueError('Invalid baseline config')
    if done.get('status')!='complete' or done['protocol_sha256']!=cfg['protocol_sha256']:raise ValueError('Training not complete')
    for f in ('config.json','checkpoints/best.pt'):
        if sha256(folder/f)!=done['artifacts'][f]:raise ValueError('Changed transferred artifact: '+f)
    for f,h in p['model_implementation_sha256'].items():
        if sha256(ROOT/f)!=h:raise ValueError('Model source differs from training: '+f)
    if runtime_identity(p['model'])!=p['runtime_implementation']:raise ValueError('Dependency implementation differs from training')
    if p['model']==VARIANTS[0] and base.source_identity(args.source_root)!=p['pretraining']['source']:raise ValueError('DINO source differs from training')
    if sha256(args.weight_root/p['pretraining']['filename'])!=p['pretraining']['sha256']:raise ValueError('Pretraining file differs from training')
    ckpt=torch.load(folder/'checkpoints/best.pt',map_location='cpu',weights_only=True)
    if ckpt['version']!=VERSION or ckpt['protocol_sha256']!=cfg['protocol_sha256'] or ckpt['model_name']!=p['model'] or ckpt['class_names']!=list(CLASSES):raise ValueError('Checkpoint identity mismatch')
    args.activation_checkpointing=p['architecture']['activation_checkpointing_enabled']
    network=build_network(p['model'],args,device,pretrained=False)
    network.student.load_state_dict(ckpt['student'],strict=True);network.eval()
    return network,dict(epoch=ckpt['epoch'],validation_best_foreground_mIoU=ckpt['best_score'])


def run_sequence(args, samples, data_sha, shared, ctx):
    """Durable completion reuses finished variants when resuming the sequence."""
    for index, variant in enumerate(args.models):
        if ctx.is_main:
            write_json(args.output_root/'sequence_status.json', dict(status='running',
                models=list(args.models), current=variant, index=index, seed=args.seed))
            print(f"[Baseline sequence {index+1}/{len(args.models)}] {variant}: {METHODS[variant]}", flush=True)
        run_variant(variant, args, samples, data_sha, shared, ctx)
        barrier(ctx)
    if ctx.is_main:
        write_json(args.output_root/'sequence_status.json', dict(status='complete',
            models=list(args.models), seed=args.seed, completions={
                v: sha256(args.output_root/v/f'seed_{args.seed}'/'completion.json') for v in args.models}))
    barrier(ctx)

def run_variant(variant,args,samples,data_sha,shared,ctx):
    network = build_network(variant,args,ctx.device,pretrained=True)
    protocol = make_protocol(variant,args,data_sha,ctx,shared)
    protocol['architecture'].update(trainable_parameters=sum(p.numel() for p in network.student.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in network.student.parameters()))
    digest = fingerprint(protocol)
    folder = args.output_root/variant/f"seed_{args.seed}"
    if ctx.is_main:
        cfg = folder/"config.json"
        if cfg.exists():
            if read_json(cfg)["protocol_sha256"] != digest:
                raise ValueError("external baseline training protocol changed; use a NEW --output-root")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("Unknown nonempty run folder: "+str(folder))
        else:
            write_json(cfg,dict(protocol_sha256=digest,protocol=protocol))
    barrier(ctx)
    if (folder/"completion.json").is_file():
        if ctx.is_main:
            complete = verify_completed(folder)
            if complete["protocol_sha256"]!=digest: raise ValueError("Completed protocol mismatch")
            print("[reuse completed external baseline] "+variant,flush=True)
        barrier(ctx); return
    last = folder/"checkpoints/last.pt"
    if args.resume=="none" and last.exists(): raise ValueError("Existing run; use --resume auto or new output")
    if not last.exists() and (folder/"history.csv").exists(): raise ValueError("history.csv without last.pt")
    saved = torch.load(last,map_location="cpu",weights_only=True) if last.exists() else None
    if saved is not None and saved["protocol_sha256"]!=digest: raise ValueError("Checkpoint protocol mismatch")
    if saved is not None and ctx.is_main: promote_committed_best(folder,saved)
    barrier(ctx)
    
    if saved is not None: network.student.load_state_dict(saved["student"],strict=True)
    if ctx.enabled:
        if ctx.device.type=="cuda": network.student = nn.SyncBatchNorm.convert_sync_batchnorm(network.student)
        network.student = DDP(network.student,device_ids=[ctx.local_rank] if ctx.device.type=="cuda" else None,
                              broadcast_buffers=False,find_unused_parameters=False)
    parameters = [p for p in network.student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=args.lr,betas=(.9,.999),weight_decay=args.weight_decay,foreach=False)
    updates = len(samples["train"])//args.global_batch_size
    scheduler = WarmupCosineScheduler(optimizer,base_lr=args.lr,total_steps=args.epochs*updates,
        warmup_steps=args.warmup_updates,start_lr=1e-6,min_lr=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=ctx.device.type=="cuda")
    stop = EarlyStop(max(1,args.min_epochs),max(1,args.patience),args.min_delta)
    history = []; start=0; best_score=-1.; best_epoch=0; stopped=False; best_hash=None
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"]); scaler.load_state_dict(saved["scaler"])
        stop.__dict__.update(saved["early_stopping"])
        history,start,best_score,best_epoch,stopped,best_hash = [saved[k] for k in ("history","epoch","best_score","best_epoch","stopped","best_checkpoint_sha256")]
        if ctx.is_main: write_csv(folder/"history.csv",history)
    del saved
    train_set,val_set = make_dataset(args.data_root,"train"),make_dataset(args.data_root,"val")
    val_loader,_ = make_loader(val_set,args,ctx)
    accumulation = batch_plan(args.global_batch_size,args.batch_size_per_device,ctx.world_size)
    if ctx.is_main:
        write_json(folder/"environment.json",dict(torch=str(torch.__version__),cuda=torch.version.cuda,world_size=ctx.world_size,
            torchvision=importlib.metadata.version('torchvision'),
            transformers=runtime_identity(variant).get('transformers'),
            gpu=torch.cuda.get_device_name(ctx.device) if ctx.device.type=="cuda" else "CPU"))
        print(f"[External baseline] {variant}; trainable={sum(p.numel() for p in parameters):,}; frozen DINO={sum(p.numel() for p in network.dino.parameters()) if network.dino is not None else 0:,}; global={args.global_batch_size}; micro={args.batch_size_per_device}; accumulation={accumulation}; resume epoch={start}",flush=True)
    for epoch in range(start+1,args.epochs+1):
        if stopped: break
        seed_everything(args.seed+10007*epoch,ctx.rank,False)
        torch.backends.cudnn.benchmark=False
        train_loader,_ = make_loader(train_set,args,ctx,epoch=epoch)
        stamp=time.perf_counter(); lr=scheduler.get_last_lr()[0]
        train = train_epoch(network,train_loader,optimizer,scheduler,scaler,ctx,accumulation,epoch)
        synchronize_buffers(network,ctx)
        val = evaluate_network(network,val_loader,ctx)
        score = val["mIoU_foreground"]
        if score is None or not math.isfinite(score): raise ValueError("Invalid foreground validation score")
        improved = score>best_score
        if improved: best_score,best_epoch=score,epoch
        stopped = stop.update(epoch,score) if args.patience else False
        history.append(epoch_row(epoch,lr,train,val,time.perf_counter()-stamp))
        if ctx.is_main:
            state = dict(version=VERSION,protocol_sha256=digest,model_name=variant,num_classes=10,class_names=list(CLASSES),
                student={k:v.detach().cpu() for k,v in unwrap_model(network.student).state_dict().items()},
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                epoch=epoch,best_score=best_score,best_epoch=best_epoch,history=history,early_stopping=dict(stop.__dict__),
                stopped=stopped,best_checkpoint_sha256=best_hash)
            best_hash = commit_epoch(folder,state,improved); del state
            print(f"{variant} epoch={epoch} train={train['loss']:.4f} val={val['loss']:.4f} fg_mIoU={score:.4%} road={val['offroad_IoU']:.4%} best={best_epoch}",flush=True)
            print("val IoU: "+" ".join(f"{c['name']}={c['IoU']:.2%}" if c['IoU'] is not None else c['name']+"=NA" for c in val["per_class"]),flush=True)
            print("val Acc/recall: "+" ".join(f"{c['name']}={c['Acc']:.2%}" if c['Acc'] is not None else c['name']+"=NA" for c in val["per_class"]),flush=True)
        del train_loader
        barrier(ctx)
    best = torch.load(folder/"checkpoints/best.pt",map_location="cpu",weights_only=True)
    unwrap_model(network.student).load_state_dict(best["student"],strict=True); del best
    synchronize_buffers(network,ctx)
    metrics,matrices,boundaries = evaluate_network(network,val_loader,ctx,detailed=True,description="external baseline best validation")
    if abs(metrics["mIoU_foreground"]-best_score)>1e-6: raise ValueError("Best checkpoint reevaluation mismatch")
    if ctx.is_main:
        save_evaluation_report(metrics,folder/"val_best",stem="val",class_names=CLASSES)
        save_source_report(folder/"val_best",metrics,matrices,boundaries,"FULL validation; foreground-selected best; no test access")
        write_json(folder/"summary.json",dict(model=variant,seed=args.seed,adaptation=METHODS[variant],best_epoch=best_epoch,completed_epochs=history[-1]["epoch"],
            early_stopped=stopped,best_val_mIoU_foreground=best_score,best_val_mIoU=metrics["mIoU"],best_val_offroad_IoU=metrics["offroad_IoU"],
            trainable_parameters=sum(p.numel() for p in parameters),frozen_dino_parameters=sum(p.numel() for p in network.dino.parameters()) if network.dino else 0,
            global_batch=args.global_batch_size,micro_batch=args.batch_size_per_device,accumulation=accumulation))
        files = ["config.json","history.csv","summary.json","checkpoints/best.pt","checkpoints/last.pt"]
        files += [p.relative_to(folder).as_posix() for p in sorted((folder/"val_best").glob("*")) if p.is_file()]
        write_json(folder/"completion.json",dict(status="complete",protocol_sha256=digest,artifacts={f:sha256(folder/f) for f in files}))
    barrier(ctx)
    del network,optimizer,parameters,train_set,val_set,val_loader
    gc.collect()
    if ctx.device.type=="cuda": torch.cuda.empty_cache()
