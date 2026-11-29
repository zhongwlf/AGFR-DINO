"""Native set-loss baseline; isolated outputs and unchanged shared training code."""
from contextlib import nullcontext
from pathlib import Path
import gc
import math
import time
import importlib.metadata
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm
from .external_baseline_runtime import enable_transformers
enable_transformers()
from . import external_baselines_10class as old
from models.mask2former_native_10class import Mask2FormerNative,MODEL,ARCHITECTURE,LOSS_CONFIG,WEIGHT_FILE

base=old.base
ROOT,CLASSES,PALETTE,REGIONS=old.ROOT,old.CLASSES,old.PALETTE,old.REGIONS
VERSION='mask2former_native_set_loss_10class_v1'
VARIANTS=(MODEL,)
METHODS={MODEL:'original Mask2Former set loss and auxiliary supervision; project training budget'}
FEATURE_DIMS={MODEL:256}
MODEL_FILES=('models/mask2former_native_10class.py','models/mask2former_ce_dice_10class.py',
    'terrainseg/external_baseline_runtime.py','terrainseg/mask2former_native_10class.py')
WEIGHT_FILES={MODEL:WEIGHT_FILE}
read_json,sha256,fingerprint,write_json=base.read_json,base.sha256,base.fingerprint,base.write_json
make_dataset,make_loader=base.make_dataset,base.make_loader
evaluate_network=base.evaluate_network  # dense CE+Dice is an evaluation diagnostic ONLY
save_source_report,save_evaluation_report,write_csv=base.save_source_report,base.save_evaluation_report,base.write_csv
batch_plan,initialize,barrier=base.batch_plan,base.initialize,base.barrier
seed_everything,unwrap_model=base.seed_everything,base.unwrap_model
WarmupCosineScheduler,EarlyStop=base.WarmupCosineScheduler,base.EarlyStop
synchronize_buffers,commit_epoch=base.synchronize_buffers,base.commit_epoch
promote_committed_best,verify_completed=base.promote_committed_best,base.verify_completed


def validate_output(output,extra=()):
    output=Path(output).resolve()
    historical=[p.resolve() for pattern in ('runs*','inference_results*') for p in ROOT.glob(pattern)
        if p.is_dir() and p.name not in ('runs', 'runs_mask2former_native_10class','inference_results_mask2former_native_10class')]
    base.validate_output(output,historical+[ROOT/'reports',ROOT/'tests']+list(extra))


def resources(weight_root,source_root,models=VARIANTS):
    return [('Swin-B IN1K pretraining',Path(weight_root)/WEIGHT_FILE)]


def runtime_identity(variant):
    if variant!=MODEL:raise ValueError('Unknown model')
    value=old.runtime_identity(old.VARIANTS[1])
    importlib.metadata.version('scipy')  # Required by training matcher, not an inference identity constraint.
    return value


def implementation():
    files=MODEL_FILES+old.MODEL_FILES+('train_mask2former_native_10class.py','terrainseg/external_baselines_10class.py',
        'terrainseg/dino_guided_reconstruction_10class.py','models/dino_guided_reconstruction_10class.py',
        'terrainseg/e1_fusion_10class.py','terrainseg/dataset_10class.py','terrainseg/losses.py',
        'terrainseg/metrics.py','terrainseg/engine.py','terrainseg/distributed.py',
        'terrainseg/dino_d0c_10class.py','terrainseg/dino_d0b_10class.py','terrainseg/dino_d0.py','terrainseg/utils.py')
    return {f:sha256(ROOT/f) for f in files}


def check_training(args,world):
    if args.models!=[MODEL]:raise ValueError('Only native-loss model is supported')
    if min(args.global_batch_size,args.batch_size_per_device,args.eval_batch_size,args.epochs,args.cpu_threads,world)<1:
        raise ValueError('Positive batch/epoch/thread/world values required')
    if min(args.seed,args.workers,args.warmup_updates,args.patience,args.min_epochs)<0:raise ValueError('Negative count')
    if not all(math.isfinite(x) for x in (args.lr,args.weight_decay,args.min_delta)) or args.lr<=1e-6 or min(args.weight_decay,args.min_delta)<0:
        raise ValueError('Invalid optimizer settings')
    if args.patience and not 1<=args.min_epochs<=args.epochs:raise ValueError('Invalid stopping settings')
    if batch_plan(args.global_batch_size,args.batch_size_per_device,world)!=1:
        raise ValueError('Native set-loss normalization requires accumulation=1; default8 GPUs x10=80. Do not silently change batch budget.')
    for label,path in resources(args.weight_root,args.source_root):
        if args.check_only:print(f"[{'OK' if path.is_file() else 'MISSING'}] {label}: {path}")
        if not path.is_file():raise FileNotFoundError(path)
    runtime_identity(MODEL)
    samples=base.discover(args.data_root);updates=len(samples['train'])//args.global_batch_size
    if updates<1 or args.warmup_updates>=args.epochs*updates:raise ValueError('Invalid warmup/budget')
    if args.check_only:
        print(f"TRAIN={len(samples['train'])}; VAL={len(samples['val'])}; no TEST access")
        print(f'world={world}, micro={args.batch_size_per_device}, global={args.global_batch_size}, accumulation=1')
        print(f'epochs={args.epochs}, seed={args.seed}, AdamW lr={args.lr}, wd={args.weight_decay}, warmup={args.warmup_updates}')
        print('NATIVE SET LOSS:',LOSS_CONFIG)
        print('FP16 network, FP32 set loss. VAL dense CE+Dice diagnostic only; selection=VAL foreground mIoU.')
    return samples


class NativeNetwork(nn.Module):
    def __init__(self,student):super().__init__();self.student=student
    @property
    def dino(self):return None
    def forward(self,images,target=None):return self.student(images,target)


def build_network(variant,args,device,pretrained=True):
    if variant!=MODEL:raise ValueError('Unknown native-loss model')
    torch.manual_seed(args.seed)
    return NativeNetwork(Mask2FormerNative(args.weight_root if pretrained else None,args.activation_checkpointing).to(device))


def make_protocol(variant,args,data_sha,ctx,shared):
    p=old.make_protocol(old.VARIANTS[1],args,data_sha,ctx,dict(implementation=shared['implementation'],
        pretraining={old.VARIANTS[1]:shared['pretraining'][variant]}))
    p.update(version=VERSION,model=variant,architecture=dict(ARCHITECTURE,activation_checkpointing_enabled=args.activation_checkpointing),
        model_implementation_sha256={f:shared['implementation'][f] for f in MODEL_FILES},
        runtime_implementation=runtime_identity(variant),adaptation=METHODS[variant],
        initialization='identical Swin-B and decoder initialization to CE+Dice baseline at same seed; fresh training',
        loss=dict(name='native Mask2Former set criterion',**LOSS_CONFIG),deep_supervision=True,
        evaluation_loss='dense pixel CE + original ten-class Dice, diagnostic only; never optimized',
        controlled_change='set objective + Hungarian assignment + original auxiliary supervision; optimizer/data/budget unchanged')
    p['precision'].update(loss='FP32 including Hungarian costs and sampled-point losses')
    return p


def train_experiment(args,samples):
    base.load_optimizer_runtime();torch.set_num_threads(args.cpu_threads)
    ctx=initialize(args.device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    try:
        with base.experiment_lock(args.output_root) if ctx.is_main else nullcontext():
            box=[None]
            if ctx.is_main:
                data_sha=base.data_manifest(samples,args.data_root,args.output_root)
                pretrain=dict(filename=WEIGHT_FILE,sha256=sha256(args.weight_root/WEIGHT_FILE),
                    source={'provider':'torchvision Swin_B_Weights.IMAGENET1K_V1','segmentation_pretraining':False})
                box[0]=(data_sha,dict(implementation=implementation(),pretraining={MODEL:pretrain}))
            if ctx.enabled:dist.broadcast_object_list(box,src=0)
            run_sequence(args,samples,*box[0],ctx)
    finally:base.cleanup_distributed()


def load_trained_network(folder,args,device):
    cfg=read_json(folder/'config.json');p=cfg['protocol'];done=read_json(folder/'completion.json')
    if fingerprint(p)!=cfg['protocol_sha256'] or p['version']!=VERSION or p['model']!=MODEL or p['class_names']!=list(CLASSES):raise ValueError('Invalid native config')
    if done.get('status')!='complete' or done['protocol_sha256']!=cfg['protocol_sha256']:raise ValueError('Training not complete')
    for f in ('config.json','checkpoints/best.pt'):
        if sha256(folder/f)!=done['artifacts'][f]:raise ValueError('Changed artifact: '+f)
    for f,h in p['model_implementation_sha256'].items():
        if sha256(ROOT/f)!=h:raise ValueError('Model source differs from training: '+f)
    if runtime_identity(MODEL)!=p['runtime_implementation']:raise ValueError('Dependency implementation differs')
    if sha256(args.weight_root/WEIGHT_FILE)!=p['pretraining']['sha256']:raise ValueError('Pretraining differs')
    ckpt=torch.load(folder/'checkpoints/best.pt',map_location='cpu',weights_only=True)
    if ckpt['version']!=VERSION or ckpt['protocol_sha256']!=cfg['protocol_sha256'] or ckpt['model_name']!=MODEL or ckpt['class_names']!=list(CLASSES):raise ValueError('Checkpoint identity mismatch')
    args.activation_checkpointing=p['architecture']['activation_checkpointing_enabled']
    net=build_network(MODEL,args,device,pretrained=False)
    net.student.load_state_dict(ckpt['student'],strict=True);net.eval()
    return net,dict(epoch=ckpt['epoch'],validation_best_foreground_mIoU=ckpt['best_score'])


def train_epoch(network,loader,optimizer,scheduler,scaler,ctx,accumulation,epoch):
    if accumulation!=1:raise ValueError('Native normalization requires accumulation=1')
    network.train();meter=base.SegmentationMetrics(10,class_names=CLASSES)
    totals=torch.zeros(5,dtype=torch.float64,device=ctx.device)
    progress=tqdm(loader,desc=f'Native train {epoch:03}',disable=not ctx.is_main)
    for batch in progress:
        images,target=batch['image'].to(ctx.device),batch['mask'].to(ctx.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16) if ctx.device.type=='cuda' else nullcontext():
            logits,parts=network(images,target)
        if not all(torch.isfinite(v) for v in parts.values()):raise FloatingPointError('Non-finite native loss')
        scaler.scale(parts['loss']).backward();scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(network.student.parameters(),1.)
        old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
        if scaler.get_scale()>=old_scale:scheduler.step()
        n=images.shape[0]
        for i,prefix in enumerate(('loss_cross_entropy','loss_mask','loss_dice')):
            totals[i]+=sum(v.detach().double() for k,v in parts.items() if k.startswith(prefix))*n
        totals[3]+=sum(v.detach().double() for k,v in parts.items() if k.rsplit('_',1)[-1].isdigit())*n
        totals[4]+=n;meter.update(logits,target)
        if ctx.is_main:progress.set_postfix(loss=f"{float(parts['loss']):.4f}",lr=f'{scheduler.get_last_lr()[0]:.2g}')
    base.all_sum(totals,ctx);meter.synchronize_between_processes();result=meter.compute()
    denom=totals[4].clamp_min(1)
    result.update(query_ce=float(totals[0]/denom),mask_bce=float(totals[1]/denom),mask_dice=float(totals[2]/denom),
        auxiliary_loss=float(totals[3]/denom),loss=float(totals[:3].sum()/denom))
    fg=[r['IoU'] for r in result['per_class'][1:] if r['IoU'] is not None]
    result['mIoU_foreground']=sum(fg)/len(fg) if fg else None
    result['offroad_IoU']=result['per_class'][6]['IoU']
    optimizer.zero_grad(set_to_none=True)
    return result


def epoch_row(epoch,lr,train,val,seconds):
    row=dict(epoch=epoch,learning_rate=lr,elapsed_seconds=seconds)
    for k in ('loss','query_ce','mask_bce','mask_dice','auxiliary_loss','mIoU','mIoU_foreground','mF1','mAcc','OA','offroad_IoU'):
        row['train_'+k]=train[k]
    for k in ('loss','ce','dice','mIoU','mIoU_foreground','mF1','mAcc','OA','offroad_IoU'):row['val_'+k]=val[k]
    row['val_dense_ce_dice_loss']=val['loss']
    for split,m in (('train',train),('val',val)):
        for c in m['per_class']:row.update({f"{split}_IoU_{c['name']}":c['IoU'],f"{split}_Acc_{c['name']}":c['Acc']})
    return row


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
                raise ValueError("native-loss baseline training protocol changed; use a NEW --output-root")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("Unknown nonempty run folder: "+str(folder))
        else:
            write_json(cfg,dict(protocol_sha256=digest,protocol=protocol))
    barrier(ctx)
    if (folder/"completion.json").is_file():
        if ctx.is_main:
            complete = verify_completed(folder)
            if complete["protocol_sha256"]!=digest: raise ValueError("Completed protocol mismatch")
            print("[reuse completed native-loss baseline] "+variant,flush=True)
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
            scipy=importlib.metadata.version('scipy'),
            transformers=runtime_identity(variant).get('transformers'),
            gpu=torch.cuda.get_device_name(ctx.device) if ctx.device.type=="cuda" else "CPU"))
        print(f"[Native-loss baseline] {variant}; trainable={sum(p.numel() for p in parameters):,}; frozen DINO={sum(p.numel() for p in network.dino.parameters()) if network.dino is not None else 0:,}; global={args.global_batch_size}; micro={args.batch_size_per_device}; accumulation={accumulation}; resume epoch={start}",flush=True)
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
    metrics,matrices,boundaries = evaluate_network(network,val_loader,ctx,detailed=True,description="native-loss baseline best validation")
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

