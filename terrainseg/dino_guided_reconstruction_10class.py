"""Sequential Two-arm DINO guided reconstruction experiment, unchanged Demo2 training recipe.

New entry and independent output identities; shared E1 training/eval kernels.
"""
from contextlib import nullcontext
import gc
import math
from pathlib import Path
import time

import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import e1_fusion_10class as base
with base.optional_import_isolation():
    from models.dino_guided_reconstruction_10class import DinoGuidedReconstruction, METHODS, LAYERS

ROOT, CLASSES, SPECS = base.ROOT, base.CLASSES, base.SPECS
DINO = base.DINO
VERSION = 'dino_guided_reconstruction_10class_v1'
VARIANTS = tuple(METHODS)
MODEL_FILES = ('models/dino_guided_reconstruction_10class.py',
    'terrainseg/dino_d0.py', 'terrainseg/dino_guided_reconstruction_10class.py')
read_json, sha256, fingerprint, write_json = base.read_json, base.sha256, base.fingerprint, base.write_json
make_dataset, make_loader, train_epoch = base.make_dataset, base.make_loader, base.train_epoch
evaluate_network, save_source_report = base.evaluate_network, base.save_source_report
save_evaluation_report, write_csv = base.save_evaluation_report, base.write_csv
batch_plan, initialize, barrier = base.batch_plan, base.initialize, base.barrier
seed_everything, unwrap_model = base.seed_everything, base.unwrap_model
WarmupCosineScheduler, EarlyStop = base.WarmupCosineScheduler, base.EarlyStop
synchronize_buffers, epoch_row, commit_epoch = base.synchronize_buffers, base.epoch_row, base.commit_epoch
promote_committed_best, verify_completed = base.promote_committed_best, base.verify_completed
REGIONS, PALETTE = base.REGIONS, base.PALETTE


def validate_output(output, extra=()):
    output = Path(output).resolve()
    # Protect every historical experiment, including newer directories.
    historical = [p.resolve() for pattern in ('runs*', 'inference_results*')
                  for p in ROOT.glob(pattern) if p.is_dir()
                  and p.name not in ('runs', 'runs_dino_guided_reconstruction_10class',
                                     'inference_results_dino_guided_reconstruction_10class')]
    base.validate_output(output, historical + [ROOT/'reports', ROOT/'report_templates',
                                              ROOT/'tests'] + list(extra))


def resources(weight_root, source_root):
    return base.resources(weight_root, source_root, fusion=True, training=False)


def check_training(args, world):
    if not args.models or len(set(args.models)) != len(args.models) or any(v not in VARIANTS for v in args.models):
        raise ValueError('Choose distinct multi / last reconstruction variants')
    if min(args.global_batch_size, args.batch_size_per_device, args.dino_batch_size,
           args.eval_batch_size, args.epochs, args.cpu_threads, args.planned_world_size) < 1:
        raise ValueError('Batch/epoch/thread counts must be positive')
    if min(args.seed, args.workers, args.warmup_updates, args.patience, args.min_epochs) < 0:
        raise ValueError('Invalid negative count')
    if not all(math.isfinite(x) for x in (args.lr, args.weight_decay, args.min_delta)) or args.lr <= 1e-6 or min(args.weight_decay, args.min_delta) < 0:
        raise ValueError('Require finite lr > 1e-6 and nonnegative decay/delta')
    if args.patience and not 1 <= args.min_epochs <= args.epochs:
        raise ValueError('Invalid early-stopping budget')
    accumulation = batch_plan(args.global_batch_size, args.batch_size_per_device, world)
    for label, path in resources(args.weight_root, args.source_root):
        if args.check_only: print(f"[{'OK' if path.is_file() else 'MISSING'}] {label}: {path}")
        if not path.is_file(): raise FileNotFoundError('Missing offline resource: '+str(path))
    samples = base.discover(args.data_root)
    updates = len(samples['train'])//args.global_batch_size
    if updates < 1 or args.warmup_updates >= updates*args.epochs:
        raise ValueError('Need full global batches and warmup below total updates')
    if args.check_only:
        print(f"TRAIN={len(samples['train'])}, VAL={len(samples['val'])}; source-disjoint; mask10; no TEST access")
        print(f"world={world}, micro={args.batch_size_per_device}, accumulation={accumulation}, global={args.global_batch_size}; seed={args.seed}")
        print(f"{updates} updates/epoch; frozen DINO multi={LAYERS}, last=(23,); shared 128-channel reconstruction")
        print(f"AdamW lr={args.lr}, wd={args.weight_decay}; epochs={args.epochs}, warmup={args.warmup_updates} updates, patience={args.patience}")
        print('CE + ORIGINAL all-class Dice; FP16 student/FP32 loss+eval; BF16 frozen DINO; local DINO pretraining only')
        print('Sequence: '+ ' -> '.join(args.models)+'; each variant uses all GPUs; same guide/reconstruction/head initialization')
        print('Two 2x guided stages; Haar detail pyramid; 64-channel classifier input')
        print('Output:', args.output_root)
    return samples


def implementation():
    files = MODEL_FILES + ('train_dino_guided_reconstruction_10class.py', 'terrainseg/dino_guided_reconstruction_10class.py',
        'terrainseg/e1_fusion_10class.py', 'terrainseg/dataset_10class.py', 'terrainseg/losses.py',
        'terrainseg/metrics.py', 'terrainseg/engine.py', 'terrainseg/distributed.py',
        'terrainseg/dino_d0c_10class.py', 'terrainseg/dino_d0b_10class.py', 'terrainseg/utils.py')
    return {file: sha256(ROOT/file) for file in files}


def make_protocol(variant, args, data_sha, ctx, shared):
    if variant not in VARIANTS: raise ValueError('Unknown guided reconstruction variant')
    p = dict(seed=args.seed, data_sha256=data_sha, class_names=list(CLASSES), palette=PALETTE,
        num_classes=10, mask_folder='mask10', ignore_index=255, image_size=512,
        augmentation=base.AUGMENTATION, input_mean=list(base.MEAN), input_std=list(base.STD),
        dino=shared['dino'], implementation_sha256=shared['implementation'],
        batch=dict(global_size=args.global_batch_size, micro=args.batch_size_per_device, world_size=ctx.world_size,
            accumulation=batch_plan(args.global_batch_size,args.batch_size_per_device,ctx.world_size),
            dino_micro=args.dino_batch_size, eval_micro=args.eval_batch_size),
        sampling='same epoch-shuffled exact global batches in both arms; omit incomplete global tail; no class-aware sampling',
        random_stream='same seed+rank; reseed by seed+10007*epoch at epoch boundaries; new deterministic worker generator per epoch',
        loss=dict(ce=1., dice=1., dice_present_classes_only=False, include_background=True, smooth=1.,
            reduction='CE global valid-pixel mean + per-image ten-class Dice mean', computation='FP32'),
        precision=dict(student_train='fp16 GradScaler', student_eval='fp32', dino='bf16 frozen/eval/no_grad', tf32=False),
        optimizer=dict(name='AdamW',lr=args.lr,weight_decay=args.weight_decay,betas=[.9,.999],clip_norm=1.,foreach=False),
        schedule=dict(epochs=args.epochs,warmup_updates=args.warmup_updates,start_lr=1e-6,minimum_lr=1e-6),
        early_stopping=dict(patience=args.patience,min_epochs=args.min_epochs,min_delta=args.min_delta),
        selection='exact maximum validation foreground mIoU; includes BG confusions; never minimum loss or test metric',
        sync_batchnorm=ctx.enabled and ctx.device.type=='cuda',deep_supervision=False)
    layers = LAYERS if METHODS[variant] == 'multi' else (23,)
    p['dino'] = dict(p['dino'], layers=list(layers),
        feature='official-normalized patch maps; no CLS/register tokens; frozen output adapter')
    p.update(version=VERSION, model=variant, swin=None,
        initialization='fresh student; identical shared guide/reconstruction/head and last-layer projection at same seed',
        fusion='semantic-conditioned local reassembly plus gated detail residual, at 1/8 and 1/4',
        model_implementation_sha256={file: shared['implementation'][file] for file in MODEL_FILES},
        architecture=dict(dino_layers=list(layers), semantic_channels=128,
            trainable_parameters=944146 if len(layers)==4 else 484370,
            layer_aggregation='four separate 1024->128 projections, cat512->128' if len(layers)==4 else 'last layer only; 1024->128 projection; no aggregation',
            guide_channels=[32,64,128], wavelet='fixed three-level Haar on same augmented normalized RGB',
            wavelet_high_channels=9, wavelet_embedding_channels=16, wavelet_arithmetic='FP32',
            normalization='BatchNorm2d; SyncBatchNorm on distributed CUDA',
            reassembly='3x3 coarse neighbors, nearest-parent anchor, replicate padding, shared channel weights, softmax/accumulation FP32',
            reconstruction_scales=[8,4], reconstruction_hidden_channels=64,
            residual_scale_init=.01, gate='spatial scalar sigmoid',
            output='Conv3x3 128->64, classifier1x1 64->10, bilinear x4 align_corners=False',
            activation_checkpointing=False, dropout=0., custom_cuda=False))
    return p


class DinoGuidedNetwork(nn.Module):
    def __init__(self, student, dino, dino_batch_size=1):
        super().__init__()
        if dino_batch_size < 1: raise ValueError('DINO micro must be positive')
        self.student, self.dino = student, dino.eval().requires_grad_(False)
        self.dino_batch_size = dino_batch_size

    def train(self, mode=True):
        super().train(mode); self.dino.eval()
        return self

    def forward(self, images):
        layers = self.student.module.dino_layers if hasattr(self.student, "module") else self.student.dino_layers
        pieces = [[] for _ in layers]
        with torch.no_grad(), torch.autocast(images.device.type, enabled=images.is_cuda, dtype=torch.bfloat16):
            for part in images.split(self.dino_batch_size):
                maps = self.dino.get_intermediate_layers(part.float(), n=layers, reshape=True, norm=True)
                for bucket, value in zip(pieces, maps): bucket.append(value)
        features = tuple(torch.cat(bucket).float() for bucket in pieces)
        return self.student(images, features)


def build_network(variant, args, device, pretrained=True):
    if variant not in VARIANTS: raise ValueError('Unknown model')
    torch.manual_seed(args.seed)
    student = DinoGuidedReconstruction(mode=METHODS[variant]).to(device)
    # Frozen backbone always loads Pweight strictly, including resumed/inference jobs.
    with torch.random.fork_rng(devices=[]):
        dino = base.build_model(DINO, args.weight_root, args.source_root).to(device)
    return DinoGuidedNetwork(student, dino, args.dino_batch_size)


def train_experiment(args, samples):
    base.load_optimizer_runtime(); torch.set_num_threads(args.cpu_threads)
    ctx = initialize(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    try:
        if ctx.device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise ValueError('Frozen DINO requires BF16-capable CUDA')
        with base.experiment_lock(args.output_root) if ctx.is_main else nullcontext():
            box = [None]
            if ctx.is_main:
                data_sha = base.data_manifest(samples, args.data_root, args.output_root)
                shared = dict(implementation=implementation(), dino=dict(model=DINO,
                    filename=SPECS[DINO]['filename'], sha256=sha256(args.weight_root/SPECS[DINO]['filename']),
                    source=base.source_identity(args.source_root),
                    feature='per-arm official-normalized patch maps; no CLS/registers or D0-C classifier'))
                box[0] = (data_sha, shared)
            if ctx.enabled: dist.broadcast_object_list(box, src=0)
            data_sha, shared = box[0]
            run_sequence(args, samples, data_sha, shared, ctx)
    finally:
        base.cleanup_distributed()


def run_sequence(args, samples, data_sha, shared, ctx):
    """Durable completion reuses finished variants when resuming the sequence."""
    for index, variant in enumerate(args.models):
        if ctx.is_main:
            write_json(args.output_root/'sequence_status.json', dict(status='running',
                models=list(args.models), current=variant, index=index, seed=args.seed))
            print(f"[Decoder sequence {index+1}/{len(args.models)}] {variant}: {METHODS[variant]}", flush=True)
        run_variant(variant, args, samples, data_sha, shared, ctx)
        barrier(ctx)
    if ctx.is_main:
        write_json(args.output_root/'sequence_status.json', dict(status='complete',
            models=list(args.models), seed=args.seed, completions={
                v: sha256(args.output_root/v/f'seed_{args.seed}'/'completion.json') for v in args.models}))
    barrier(ctx)


def load_trained_network(folder, args, device):
    cfg = read_json(folder/'config.json'); p = cfg['protocol']
    if fingerprint(p) != cfg['protocol_sha256'] or p['version'] != VERSION or p['model'] not in VARIANTS or p['class_names'] != list(CLASSES):
        raise ValueError('Invalid guided reconstruction training config')
    complete = read_json(folder/'completion.json')
    if complete.get('status') != 'complete' or complete['protocol_sha256'] != cfg['protocol_sha256']:
        raise ValueError('Training not complete under this protocol')
    for file in ('config.json', 'checkpoints/best.pt'):
        if sha256(folder/file) != complete['artifacts'][file]: raise ValueError('Transferred artifact changed: '+file)
    for file, expected in p['model_implementation_sha256'].items():
        if sha256(ROOT/file) != expected: raise ValueError('Model source differs from training: '+file)
    if sha256(args.weight_root/p['dino']['filename']) != p['dino']['sha256']:
        raise ValueError('DINO Pweight differs from training')
    if fingerprint(base.source_identity(args.source_root)) != fingerprint(p['dino']['source']):
        raise ValueError('DINO official source differs from training')
    ckpt = torch.load(folder/'checkpoints/best.pt', map_location='cpu', weights_only=True)
    if ckpt['version'] != VERSION or ckpt['protocol_sha256'] != cfg['protocol_sha256'] or ckpt['model_name'] != p['model'] or ckpt['class_names'] != list(CLASSES):
        raise ValueError('Checkpoint/config mismatch')
    net = build_network(p['model'], args, device, pretrained=False)
    net.student.load_state_dict(ckpt['student'], strict=True); net.eval()
    return net, dict(epoch=ckpt['epoch'], validation_best_foreground_mIoU=ckpt['best_score'])


# Epoch coordinator kept equivalent to the historical E1 recipe.
def run_variant(variant,args,samples,data_sha,shared,ctx):
    protocol = make_protocol(variant,args,data_sha,ctx,shared); digest = fingerprint(protocol)
    folder = args.output_root/variant/f"seed_{args.seed}"
    if ctx.is_main:
        cfg = folder/"config.json"
        if cfg.exists():
            if read_json(cfg)["protocol_sha256"] != digest:
                raise ValueError("guided reconstruction training protocol changed; use a NEW --output-root")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("Unknown nonempty run folder: "+str(folder))
        else:
            write_json(cfg,dict(protocol_sha256=digest,protocol=protocol))
    barrier(ctx)
    if (folder/"completion.json").is_file():
        if ctx.is_main:
            complete = verify_completed(folder)
            if complete["protocol_sha256"]!=digest: raise ValueError("Completed protocol mismatch")
            print("[reuse completed guided reconstruction] "+variant,flush=True)
        barrier(ctx); return
    last = folder/"checkpoints/last.pt"
    if args.resume=="none" and last.exists(): raise ValueError("Existing run; use --resume auto or new output")
    if not last.exists() and (folder/"history.csv").exists(): raise ValueError("history.csv without last.pt")
    saved = torch.load(last,map_location="cpu",weights_only=True) if last.exists() else None
    if saved is not None and saved["protocol_sha256"]!=digest: raise ValueError("Checkpoint protocol mismatch")
    if saved is not None and ctx.is_main: promote_committed_best(folder,saved)
    barrier(ctx)
    network = build_network(variant,args,ctx.device,pretrained=saved is None)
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
            gpu=torch.cuda.get_device_name(ctx.device) if ctx.device.type=="cuda" else "CPU"))
        print(f"[DINO-guided reconstruction] {variant}; trainable={sum(p.numel() for p in parameters):,}; frozen DINO={sum(p.numel() for p in network.dino.parameters()) if network.dino is not None else 0:,}; global={args.global_batch_size}; micro={args.batch_size_per_device}; accumulation={accumulation}; resume epoch={start}",flush=True)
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
    metrics,matrices,boundaries = evaluate_network(network,val_loader,ctx,detailed=True,description="guided reconstruction best validation")
    if abs(metrics["mIoU_foreground"]-best_score)>1e-6: raise ValueError("Best checkpoint reevaluation mismatch")
    if ctx.is_main:
        save_evaluation_report(metrics,folder/"val_best",stem="val",class_names=CLASSES)
        save_source_report(folder/"val_best",metrics,matrices,boundaries,"FULL validation; foreground-selected best; no test access")
        write_json(folder/"summary.json",dict(model=variant,seed=args.seed,fusion_method="guided_reconstruction",feature_mode=METHODS[variant],best_epoch=best_epoch,completed_epochs=history[-1]["epoch"],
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

