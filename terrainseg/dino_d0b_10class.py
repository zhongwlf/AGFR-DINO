"""D0-B ten-class prototype evaluation. Original experiments remain untouched."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import csv
import gc
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from terrainseg.dataset_10class import _strict_pairs
from terrainseg.dino_d0 import (CLASSES, SPECS, MEAN, STD, build_model, dense_features,
                               fingerprint, prepare_image, sample_vectors, sha256, write_json)
from terrainseg.metrics import SegmentationMetrics

VERSION = "d0b_10class_prototype_v1"
DEFAULT_MODELS = ("dinov2_vitb14_reg", "dinov3_vitl16", "dinov3_vitl16_sat493m")
REGIONS = ("all", "core", "boundary")
BOUNDARY_FIELDS = ("boundary_pred_matched", "boundary_target_matched", "boundary_pred_total", "boundary_target_total")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_npz(path, compressed=False, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        (np.savez_compressed if compressed else np.savez)(stream, **arrays)
    temporary.replace(path)


@contextmanager
def output_lock(output):
    """OS lock releases on process exit/crash, including on Windows; no stale PID deletion."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".d0b_run.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another D0-B process is using {output}; use separate outputs for concurrent jobs") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def source_id(key):
    return Path(key).name.split("__", 1)[0]


def discover(data_root):
    """Read only train/val. Test images, labels and D0-A caches are never accessed."""
    samples = {split: _strict_pairs(data_root / split / "img", data_root / split / "mask10") for split in ("train", "val")}
    sources = {split: {source_id(s.key) for s in group} for split, group in samples.items()}
    overlap = sources["train"] & sources["val"]
    if overlap:
        raise ValueError(f"Train/val ORIGINAL sources overlap: {sorted(overlap)[:8]}")
    split_path = data_root / "source_split_10class.csv"
    if split_path.is_file():
        assignments = {}
        for row in read_csv(split_path):
            name = Path(row["source_name"]).stem
            if name in assignments and assignments[name] != row["split"]:
                raise ValueError(f"Contradictory source split: {name}")
            assignments[name] = row["split"]
        for split in sources:
            wrong = [s for s in sources[split] if assignments.get(s) != split]
            if wrong:
                raise ValueError(f"Source split manifest does not agree with {split}: {wrong[:8]}")
    schema_path = data_root / "split_stats_10class.json"
    if schema_path.is_file():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if list(schema["class_names"]) != list(CLASSES) or schema["ignore_index"] != 255 or schema["mask_folder"] != "mask10":
            raise ValueError("Dataset is not the expected ten-class mask10 schema")
    return samples


def read_mask(path):
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.ndim != 2 or np.any((mask >= 10) & (mask != 255)) or np.any(mask < 0):
        raise ValueError(f"Expected ten-class ID mask with ignore=255: {path}")
    return mask


def region_masks(mask, radius):
    """Same square-window definition as D0-A, with ignore proximity kept separate."""
    valid = mask != 255
    values = torch.from_numpy(mask.astype(np.float32)).view(1, 1, *mask.shape)
    yes = torch.from_numpy(valid).view_as(values)
    kernel = 2 * radius + 1
    maximum = F.max_pool2d(values.masked_fill(~yes, -1), kernel, stride=1, padding=radius)
    minimum = -F.max_pool2d(-values.masked_fill(~yes, 10), kernel, stride=1, padding=radius)
    boundary = ((maximum != minimum) & yes)[0, 0].numpy()
    near_ignore = F.max_pool2d((~yes).float(), kernel, stride=1, padding=radius)[0, 0].numpy() > 0
    return dict(all=valid, core=valid & ~boundary & ~near_ignore, boundary=boundary, near_ignore=near_ignore)


def file_snapshot(samples):
    return [{"split": split, "key": s.key,
             "image": [s.image_path.stat().st_size, s.image_path.stat().st_mtime_ns],
             "mask": [s.mask_path.stat().st_size, s.mask_path.stat().st_mtime_ns]}
            for split, group in samples.items() for s in group]


def make_plan(samples, *, per_class, seed, role, mode, radius, stride, per_tile, per_source):
    """Bounded reservoirs per original-source/class, then balanced round-robin quotas."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, role]))
    reservoirs = defaultdict(list)
    records, pixel_counts = [], np.zeros(10, dtype=np.int64)
    split = "train" if role == 0 else "val"
    for index, sample in enumerate(samples):
        mask = read_mask(sample.mask_path)
        with Image.open(sample.image_path) as image:
            if image.size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f"Image/mask dimensions differ: {sample.key}")
        valid = mask < 10
        pixel_counts += np.bincount(mask[valid].ravel(), minlength=10)
        offset = stride // 2
        coarse = mask[offset::stride, offset::stride]
        eligible = valid if mode == "all" else region_masks(mask, radius)["core"]
        eligible = eligible[offset::stride, offset::stride]
        source = source_id(sample.key)
        for class_id in np.unique(coarse[eligible]):
            class_id = int(class_id)
            positions = np.flatnonzero((coarse == class_id) & eligible)
            if len(positions) > per_tile:
                positions = rng.choice(positions, per_tile, replace=False)
            yy, xx = np.unravel_index(positions, coarse.shape)
            fresh = [(float(priority), sample.key, int(y*stride+offset), int(x*stride+offset)) for priority, y, x in zip(rng.random(len(yy)), yy, xx)]
            identity = (class_id, source)
            reservoirs[identity] = sorted(reservoirs[identity] + fresh)[:per_source]
        records.append(dict(split=split, key=sample.key, source_id=source, image_hw=list(mask.shape),
                            image_sha256=sha256(sample.image_path), mask_sha256=sha256(sample.mask_path)))
        if (index+1) % 300 == 0:
            print(f"[prepare {split}] {index+1}/{len(samples)} masks and input hashes", flush=True)
    selected, class_summary = [], []
    for class_id in range(10):
        sources = sorted(s for c, s in reservoirs if c == class_id)
        rng.shuffle(sources)
        group = []
        for level in range(per_source):
            for source in sources:
                candidates = reservoirs[(class_id, source)]
                if level < len(candidates):
                    _, key, y, x = candidates[level]
                    group.append(dict(key=key, source_id=source, y=y, x=x, true_id=class_id))
                    if len(group) == per_class:
                        break
            if len(group) == per_class:
                break
        if not group:
            raise ValueError(f"No {split} samples for class {CLASSES[class_id]} under mode={mode}; use a new output with a smaller grid stride/radius")
        selected.extend(group)
        class_summary.append(dict(class_id=class_id, class_name=CLASSES[class_id], requested=per_class, sampled=len(group),
                                  eligible_sources=len(sources), sampled_sources=len({p['source_id'] for p in group}),
                                  full_split_pixels=int(pixel_counts[class_id])))
    selected.sort(key=lambda p: (p['key'], p['y'], p['x']))
    points = [dict(sample_id=i, **point) for i, point in enumerate(selected)]
    return points, records, class_summary


def parse_points(path):
    points = read_csv(path)
    for p in points:
        for name in ("sample_id", "x", "y", "true_id"):
            p[name] = int(p[name])
        if p['source_id'] != source_id(p['key']) or not 0 <= p['true_id'] < 10:
            raise ValueError(f"Invalid point source/class: {path}")
    if [p['sample_id'] for p in points] != list(range(len(points))):
        raise ValueError(f"Invalid sample ID order: {path}")
    return points


def prepare_protocol(args, samples):
    settings = dict(version=VERSION, seed=args.seed, support_mode=args.support_mode,
                    support_per_class=args.support_per_class, query_per_class=args.query_per_class,
                    grid_stride=args.grid_stride, per_tile_class=args.per_tile_class,
                    max_points_per_source_class=args.max_points_per_source_class,
                    boundary_radius=args.boundary_radius, boundary_tolerance=args.boundary_tolerance,
                    boundary_f1=not args.no_boundary_f1, class_names=list(CLASSES), ignore_index=255,
                    features="last official-normalized spatial layer; bilinear sampling relative to padded input; exclude special tokens",
                    prototype="L2 pixel vectors; mean within source/class, then mean across sources, then L2",
                    preprocessing="bottom/right replicate RGB padding before official per-weight normalization; no resizing or TTA",
                    evaluation="full val pixels; target-row prediction-column confusion; region masks common to all target classes",
                    query_scope="fixed class/source-balanced val points; sample metrics are NOT full-val metrics")
    path = args.output / "protocol.json"
    snapshot = file_snapshot(samples)
    snapshot_path = args.output / "input_snapshot.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        support = parse_points(args.output / "support_pixels.csv")
        queries = parse_points(args.output / "val_query_pixels.csv")
        if saved['settings'] != settings or saved['support_points_sha256'] != fingerprint(support) or saved['query_points_sha256'] != fingerprint(queries):
            raise ValueError("D0-B settings or saved point plans changed; use a NEW --output")
        identity = {k:v for k,v in saved.items() if k != 'protocol_sha256'}
        if fingerprint(identity) != saved['protocol_sha256']:
            raise ValueError("D0-B protocol file is corrupt/edited")
        expected = {(r['split'],r['key']):r for r in saved['inputs']}
        if set(expected) != {(split,s.key) for split,group in samples.items() for s in group}:
            raise ValueError("Train/val sample membership changed; use a NEW --output")
        previous_snapshot = json.loads(snapshot_path.read_text(encoding='utf-8')) if snapshot_path.is_file() else None
        if previous_snapshot != snapshot:
            print('[protocol] Input file metadata changed; checking full SHA256 against original protocol', flush=True)
            for split, group in samples.items():
                for i,sample in enumerate(group):
                    record = expected[(split,sample.key)]
                    if sha256(sample.image_path) != record['image_sha256'] or sha256(sample.mask_path) != record['mask_sha256']:
                        raise ValueError(f"Input contents changed: {split}/{sample.key}; use a NEW --output")
                    if (i+1) % 500 == 0:
                        print(f'[protocol hash] {split} {i+1}/{len(group)}',flush=True)
            write_json(snapshot_path,snapshot)
        print('[reuse] Fixed train support / val query plans and dataset protocol',flush=True)
        return support, queries, saved
    # Split-specific RNG streams keep val queries identical between all/core support experiments.
    support, train_records, support_stats = make_plan(samples['train'], per_class=args.support_per_class,
        seed=args.seed, role=0, mode=args.support_mode, radius=args.boundary_radius, stride=args.grid_stride,
        per_tile=args.per_tile_class, per_source=args.max_points_per_source_class)
    queries, val_records, query_stats = make_plan(samples['val'], per_class=args.query_per_class,
        seed=args.seed, role=1, mode='all', radius=args.boundary_radius, stride=args.grid_stride,
        per_tile=args.per_tile_class, per_source=args.max_points_per_source_class)
    saved = dict(settings=settings, support_points_sha256=fingerprint(support), query_points_sha256=fingerprint(queries), inputs=train_records+val_records)
    saved['protocol_sha256'] = fingerprint(saved)
    write_csv(args.output/'support_pixels.csv',support)
    write_csv(args.output/'val_query_pixels.csv',queries)
    write_json(args.output/'sampling_summary.json',dict(train=support_stats,val=query_stats))
    write_json(snapshot_path,snapshot)
    write_json(path,saved)  # Commit protocol LAST; interrupted preparation can safely restart.
    print(f"[prepared] support={len(support)}, val queries={len(queries)}",flush=True)
    return support, queries, saved


def normalize_rows(values):
    values = np.asarray(values,dtype=np.float32)
    norms = np.linalg.norm(values,axis=1,keepdims=True)
    if not np.isfinite(values).all() or np.any(norms < 1e-12):
        raise ValueError("Non-finite or zero descriptor/prototype")
    return values / norms


def make_prototypes(features, labels, sources):
    features = normalize_rows(features)
    labels, sources = np.asarray(labels), np.asarray(sources)
    means, counts, concentrations = [], [], []
    for class_id in range(10):
        selected = labels == class_id
        group = np.unique(sources[selected])
        if not len(group):
            raise ValueError(f"Cannot construct missing class prototype: {class_id}")
        by_source = [features[selected & (sources==source)].mean(axis=0,dtype=np.float64) for source in group]
        mean = np.mean(by_source,axis=0)
        means.append(mean)
        concentrations.append(float(np.linalg.norm(mean)))
        counts.append(dict(class_id=class_id,class_name=CLASSES[class_id],pixels=int(selected.sum()),sources=len(group)))
    return normalize_rows(np.asarray(means)),dict(counts=counts,mean_direction_norm_before_normalization=concentrations)


def prototype_logits(features, prototypes, padded_hw, original_hw):
    # A pixel's common positive L2 denominator does not affect argmax. Applying
    # prototypes to native raw-normalized features then upsampling logits is
    # equivalent to dot products on bilinearly sampled pixel descriptors.
    scores = torch.einsum('bchw,kc->bkhw',features.float(),prototypes.float())
    scores = F.interpolate(scores,size=tuple(padded_hw),mode='bilinear',align_corners=False)
    height,width = original_hw
    return scores[...,:height,:width]


def confusion(prediction,target,valid=None):
    valid = target < 10 if valid is None else valid & (target < 10)
    return np.bincount((target[valid].astype(np.int64)*10+prediction[valid]).ravel(),minlength=100).reshape(10,10)


def mean_optional(values):
    available = [v for v in values if v is not None]
    return float(np.mean(available)) if available else None


def matrix_metrics(matrix,boundary_counts=None,tolerance=3):
    meter = SegmentationMetrics(10,class_names=CLASSES,compute_boundary=boundary_counts is not None,boundary_tolerance=tolerance)
    meter.confusion_matrix = torch.as_tensor(np.asarray(matrix).copy(),dtype=torch.int64)
    if boundary_counts is not None:
        for name,counts in zip(BOUNDARY_FIELDS,boundary_counts):
            setattr(meter,name,torch.as_tensor(np.asarray(counts).copy(),dtype=torch.int64))
    result = meter.compute()
    for metric,field in (('mIoU_foreground','IoU'),('mF1_foreground','F1'),('mAcc_foreground','Acc')):
        result[metric] = mean_optional([r[field] for r in result['per_class'][1:]])
    road = result['per_class'][6]
    result.update(offroad_IoU=road['IoU'],offroad_recall=road['Acc'],offroad_precision=road['Precision'])
    return result


def model_identity(name,args,protocol):
    spec = SPECS[name]
    weight = args.weight_root/spec['filename']
    source_record = args.source_root/spec['family']/'D0_SOURCE.json'
    if not weight.is_file() or not source_record.is_file():
        raise FileNotFoundError(f"Missing LOCAL weights/source for {name}")
    digest = sha256(weight)
    manifest_path = args.weight_root/'dino_manifest.json'
    if manifest_path.is_file():
        entry = json.loads(manifest_path.read_text(encoding='utf-8')).get('weights',{}).get(name,{})
        if entry.get('status') == 'ready' and entry.get('sha256') != digest:
            raise ValueError(f"Weight checksum differs from Pweight/dino_manifest.json: {name}")
    source = json.loads(source_record.read_text(encoding='utf-8'))
    code_root = source_record.parent/spec['family']
    code_hash = fingerprint([(p.relative_to(code_root).as_posix(),sha256(p)) for p in sorted(code_root.rglob('*.py'))])
    return dict(version=VERSION,model=name,protocol_sha256=protocol['protocol_sha256'],weight_sha256=digest,
                official_source=source,source_code_sha256=code_hash,helper_sha256=sha256(Path(__file__).with_name('dino_d0.py')),
                spec=spec,mean=spec.get('mean',MEAN),std=spec.get('std',STD),precision=args.precision)


def validate_points(mask,points):
    for p in points:
        y,x=p['y'],p['x']
        if not 0 <= y < mask.shape[0] or not 0 <= x < mask.shape[1] or int(mask[y,x]) != p['true_id']:
            raise ValueError(f"Sample point no longer matches mask: {p['key']} ({y},{x})")


def iter_batches(samples,needed,spec,batch_size):
    batch=[]
    for index,sample in enumerate(samples):
        if not needed(index,sample):
            continue
        image,hw=prepare_image(sample.image_path,spec)
        if batch and tuple(batch[0][2].shape)!=tuple(image.shape):
            yield batch
            batch=[]
        batch.append((index,sample,image,hw))
        if len(batch)==batch_size:
            yield batch
            batch=[]
    if batch:
        yield batch


def forward_batch(get_model,batch,args,spec):
    model=get_model()
    images=torch.stack([row[2] for row in batch]).to(args.device)
    autocast=torch.autocast('cuda',dtype=torch.float16 if args.precision=='fp16' else torch.bfloat16) if args.device.startswith('cuda') and args.precision!='fp32' else nullcontext()
    with torch.inference_mode(),autocast:
        dense=dense_features(model,images)
    if dense.shape[1]!=spec['channels'] or not torch.isfinite(dense).all():
        raise ValueError('Invalid DINO spatial features; for precision changes choose a NEW --output')
    return dense,images.shape[-2:]


def open_partial(path,shape,has_progress):
    if has_progress:
        if not path.is_file():
            raise ValueError(f"Missing partial feature array: {path}")
        values=np.lib.format.open_memmap(path,mode='r+')
        if values.shape!=shape or values.dtype!=np.float32:
            raise ValueError('Partial feature array shape/dtype mismatch')
        return values
    return np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=shape)


def close_partial(values,path,remove=False):
    values.flush()
    values._mmap.close()
    if remove:
        try:
            path.unlink()
        except PermissionError:
            print(f'[note] Completed features verified; temporary file is still locked: {path.name}',flush=True)


def check_complete(record_path,run_hash):
    if not record_path.is_file():
        return None
    record=json.loads(record_path.read_text(encoding='utf-8'))
    if record['run_sha256']!=run_hash:
        raise ValueError(f"Cached weights/protocol/precision differ: {record_path}; use a NEW --output")
    for name,digest in record['artifacts'].items():
        path=record_path.parent/name
        if not path.is_file() or sha256(path)!=digest:
            raise ValueError(f"Cached result missing/changed: {path}")
    return record


def commit_complete(record_path,run_hash,files,**metadata):
    write_json(record_path,dict(run_sha256=run_hash,artifacts={p.name:sha256(p) for p in files},**metadata))


def extract_support(folder,run_hash,name,args,samples,points,get_model):
    record=folder/'support_complete.json'
    target=folder/'support_features.npz'
    if check_complete(record,run_hash):
        print(f'[reuse support] {name}',flush=True)
        return target
    grouped=defaultdict(list)
    for p in points:
        grouped[p['key']].append(p)
    spec=SPECS[name]
    progress_path=folder/'support_progress.npz'
    partial=folder/'support_features.partial.npy'
    visited=np.zeros(len(points),dtype=bool)
    elapsed_before=0.
    if progress_path.is_file():
        with np.load(progress_path,allow_pickle=False) as p:
            if str(p['run_sha256'])!=run_hash or p['visited'].shape!=visited.shape:
                raise ValueError('Support progress does not match weights/protocol')
            visited[:]=p['visited']
            elapsed_before=float(p['elapsed_seconds'])
    values=open_partial(partial,(len(points),spec['channels']),progress_path.is_file())
    stamp=time.perf_counter()
    images_done=sum(all(visited[p['sample_id']] for p in group) for group in grouped.values())

    def persist():
        values.flush()  # Commit feature DATA before the visited bitmap.
        save_npz(progress_path,run_sha256=np.array(run_hash),visited=visited,
                 elapsed_seconds=np.array(elapsed_before+time.perf_counter()-stamp))

    complete=False
    try:
        persist()
        print(f'[support {name}] resume {visited.sum()}/{len(points)} pixels',flush=True)
        needed=lambda _,s:s.key in grouped and not all(visited[p['sample_id']] for p in grouped[s.key])
        for batch in iter_batches(samples,needed,spec,args.batch_size):
            dense,padded=forward_batch(get_model,batch,args,spec)
            for i,(_,sample,_,_) in enumerate(batch):
                group=grouped[sample.key]
                validate_points(read_mask(sample.mask_path),group)
                ids=[p['sample_id'] for p in group]
                with torch.inference_mode():
                    vectors=sample_vectors(dense[i:i+1],group,padded)
                if not np.isfinite(vectors).all():
                    raise ValueError('Non-finite support descriptors')
                values[ids]=vectors
                visited[ids]=True
                images_done+=1
            del dense
            if images_done % args.save_every < len(batch):
                persist()
                print(f'[support {name}] {images_done}/{len(grouped)} images; {visited.sum()}/{len(points)} pixels',flush=True)
        if not visited.all():
            raise ValueError('Missing train support descriptors')
        normalize_rows(values)  # Also validates finiteness and zero vectors before commit.
        save_npz(target,compressed=True,features=np.asarray(values),labels=np.array([p['true_id'] for p in points]),sample_ids=np.arange(len(points)))
        commit_complete(record,run_hash,[target],sample_count=len(points),images=len(grouped),
                        elapsed_seconds=elapsed_before+time.perf_counter()-stamp,
                        descriptors='FP32 raw official-normalized bilinear pixel features; L2 normalization occurs in estimators')
        complete=True
        print(f'[saved support] {name}',flush=True)
    except (Exception,KeyboardInterrupt):
        persist()
        raise
    finally:
        close_partial(values,partial,remove=complete)
        if complete and progress_path.exists():
            progress_path.unlink()
    return target


def load_descriptors(path,points):
    with np.load(path,allow_pickle=False) as data:
        if not np.array_equal(data['labels'],[p['true_id'] for p in points]) or not np.array_equal(data['sample_ids'],np.arange(len(points))):
            raise ValueError(f'Descriptor sample identities do not match plan: {path}')
        features=data['features'].astype(np.float32)
    if features.ndim!=2 or len(features)!=len(points) or not np.isfinite(features).all():
        raise ValueError(f'Invalid descriptors: {path}')
    return features


def ensure_prototypes(folder,run_hash,support_file,points):
    record=folder/'prototype_complete.json'
    target=folder/'prototypes.npz'
    prototype_hash=fingerprint(dict(run_sha256=run_hash,support_feature_sha256=sha256(support_file),estimator='source_equal_means_then_unit_v1'))
    if check_complete(record,prototype_hash):
        with np.load(target,allow_pickle=False) as data:
            return data['prototypes'].copy()
    features=load_descriptors(support_file,points)
    prototypes,meta=make_prototypes(features,np.array([p['true_id'] for p in points]),np.array([p['source_id'] for p in points]))
    save_npz(target,prototypes=prototypes,class_ids=np.arange(10))
    write_json(folder/'prototype_info.json',dict(meta,estimator='L2 pixel vectors; equal original-source means; normalize final directions',support_feature_sha256=sha256(support_file)))
    commit_complete(record,prototype_hash,[target,folder/'prototype_info.json'])
    return prototypes


def confusion_plot(folder,matrix,filename,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    totals=matrix.sum(axis=1,keepdims=True)
    values=np.divide(matrix,totals,out=np.zeros_like(matrix,dtype=float),where=totals>0)
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(values,cmap='Blues',vmin=0,vmax=1)
    for y in range(10):
        for x in range(10):
            ax.text(x,y,f'{values[y,x]*100:.1f}',ha='center',va='center',fontsize=7,color='white' if values[y,x]>.5 else 'black')
    ax.set(xticks=range(10),yticks=range(10),xticklabels=CLASSES,yticklabels=CLASSES,
           xlabel='Predicted class (row %)',ylabel='Ground truth class',title=title)
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    fig.colorbar(im,ax=ax)
    fig.tight_layout()
    save_figure(fig,folder/filename)
    plt.close(fig)


def save_figure(fig,path):
    """Atomic PNG creation; preserve numeric reports if a Windows viewer locks a PNG."""
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.stem,suffix='.png',delete=False) as stream:
        temporary=Path(stream.name)
    try:
        fig.savefig(temporary,dpi=170,bbox_inches='tight')
        try:
            temporary.replace(path)
        except OSError:
            alternative=path.with_name(path.stem+'_updated_'+str(time.time_ns())+'.png')
            temporary.replace(alternative)
            print(f'[plot locked] saved {alternative.name}',flush=True)
    finally:
        if temporary.exists():
            temporary.unlink()


def export_validation(folder,samples,matrices,boundaries,query_values,query_pred,queries,args):
    totals=matrices.sum(axis=0)
    regions={region:matrix_metrics(totals[i],boundaries.sum(axis=0) if i==0 and not args.no_boundary_f1 else None,args.boundary_tolerance)
             for i,region in enumerate(REGIONS)}
    report=folder/'val_metrics.json'
    write_json(report,dict(scope='FULL val split; prototype classification; no gradient updates',images=len(samples),
                           support_mode=args.support_mode,regions=regions,
                           interpretation='Dataset-level sums over original validation tiles, including tile overlaps as in existing project evaluation. Core/boundary IoUs use ALL target classes within common GT regions; ignore=255.'))
    files=[report]
    for i,region in enumerate(REGIONS):
        prefix='val' if region=='all' else 'val_'+region
        per_class=folder/(prefix+'_per_class.csv')
        matrix_file=folder/(prefix+'_confusion_matrix.csv')
        write_csv(per_class,regions[region]['per_class'])
        write_csv(matrix_file,[dict(class_id=c,class_name=CLASSES[c],**{name:int(totals[i,c,j]) for j,name in enumerate(CLASSES)}) for c in range(10)])
        files.extend([per_class,matrix_file])
    per_image=[]
    source_matrices=defaultdict(lambda:np.zeros((3,10,10),dtype=np.int64))
    source_boundaries=defaultdict(lambda:np.zeros((4,10),dtype=np.int64))
    for i,sample in enumerate(samples):
        metrics=matrix_metrics(matrices[i,0])
        per_image.append(dict(key=sample.key,source_id=source_id(sample.key),valid_pixels=metrics['valid_pixels'],
                              mIoU=metrics['mIoU'],mIoU_foreground=metrics['mIoU_foreground'],offroad_IoU=metrics['offroad_IoU'],
                              offroad_recall=metrics['offroad_recall'],offroad_precision=metrics['offroad_precision'],
                              **{CLASSES[c]+'_IoU':row['IoU'] for c,row in enumerate(metrics['per_class'])}))
        source_matrices[source_id(sample.key)]+=matrices[i]
        source_boundaries[source_id(sample.key)]+=boundaries[i]
    image_file=folder/'val_per_image.csv'
    write_csv(image_file,per_image)
    sources=sorted(source_matrices)
    source_file=folder/'val_per_source.npz'
    save_npz(source_file,source_ids=np.array(sources),regions=np.array(REGIONS),confusion_matrices=np.stack([source_matrices[s] for s in sources]),
             boundary_fields=np.array(BOUNDARY_FIELDS),boundary_counts=np.stack([source_boundaries[s] for s in sources]))
    query_file=folder/'val_query_features.npz'
    save_npz(query_file,compressed=True,features=np.asarray(query_values),labels=np.array([p['true_id'] for p in queries]),
             sample_ids=np.arange(len(queries)),prototype_predictions=query_pred)
    files.extend([image_file,source_file,query_file])
    return files,regions


def evaluate_prototypes(folder,run_hash,name,args,samples,queries,prototypes,get_model):
    record=folder/'validation_complete.json'
    if check_complete(record,run_hash):
        print(f'[reuse FULL val] {name}',flush=True)
        return
    progress=folder/'validation_progress.npz'
    partial=folder/'val_query_features.partial.npy'
    visited=np.zeros(len(samples),dtype=bool)
    query_visited=np.zeros(len(queries),dtype=bool)
    matrices=np.zeros((len(samples),3,10,10),dtype=np.int64)
    boundaries=np.zeros((len(samples),4,10),dtype=np.int64)
    query_pred=np.full(len(queries),-1,dtype=np.int64)
    elapsed_before=0.
    if progress.is_file():
        with np.load(progress,allow_pickle=False) as data:
            if str(data['run_sha256'])!=run_hash:
                raise ValueError('Validation progress protocol/weights differ')
            arrays=dict(visited=visited,query_visited=query_visited,matrices=matrices,boundaries=boundaries,query_predictions=query_pred)
            for key,values in arrays.items():
                if values.shape!=data[key].shape:
                    raise ValueError('Invalid validation progress shape')
                values[:]=data[key]
            elapsed_before=float(data['elapsed_seconds'])
    spec=SPECS[name]
    query_values=open_partial(partial,(len(queries),spec['channels']),progress.is_file())
    grouped=defaultdict(list)
    for p in queries:
        grouped[p['key']].append(p)
    proto_tensor=torch.as_tensor(prototypes,dtype=torch.float32,device=args.device)
    stamp=time.perf_counter()

    def persist():
        query_values.flush()
        save_npz(progress,run_sha256=np.array(run_hash),visited=visited,query_visited=query_visited,matrices=matrices,
                 boundaries=boundaries,query_predictions=query_pred,elapsed_seconds=np.array(elapsed_before+time.perf_counter()-stamp))

    complete=False
    try:
        persist()
        print(f'[FULL val {name}] resume {visited.sum()}/{len(samples)} images',flush=True)
        for batch in iter_batches(samples,lambda index,_:not visited[index],spec,args.batch_size):
            dense,padded=forward_batch(get_model,batch,args,spec)
            for row,(index,sample,_,original_hw) in enumerate(batch):
                mask=read_mask(sample.mask_path)
                with torch.inference_mode():
                    pred_tensor=prototype_logits(dense[row:row+1],proto_tensor,padded,original_hw).argmax(1)
                target=torch.as_tensor(mask.astype(np.int64),device=pred_tensor.device).unsqueeze(0)
                meter=SegmentationMetrics(10,class_names=CLASSES,compute_boundary=not args.no_boundary_f1,boundary_tolerance=args.boundary_tolerance)
                meter.update(pred_tensor,target)
                prediction=pred_tensor[0].cpu().numpy()
                masks=region_masks(mask,args.boundary_radius)
                matrices[index,0]=meter.confusion_matrix.numpy()
                for region_index,region in ((1,'core'),(2,'boundary')):
                    matrices[index,region_index]=confusion(prediction,mask,masks[region])
                if not args.no_boundary_f1:
                    boundaries[index]=np.stack([getattr(meter,key).numpy() for key in BOUNDARY_FIELDS])
                group=grouped.get(sample.key,[])
                if group:
                    validate_points(mask,group)
                    ids=[p['sample_id'] for p in group]
                    with torch.inference_mode():
                        vectors=sample_vectors(dense[row:row+1],group,padded)
                    if not np.isfinite(vectors).all():
                        raise ValueError('Non-finite validation query features')
                    query_values[ids]=vectors
                    query_pred[ids]=[prediction[p['y'],p['x']] for p in group]
                    query_visited[ids]=True
                visited[index]=True  # Commit a query and image atomically in the CPU checkpoint.
            del dense
            if int(visited.sum()) % args.save_every < len(batch):
                persist()
                print(f'[FULL val {name}] {visited.sum()}/{len(samples)} images',flush=True)
        if not visited.all() or not query_visited.all():
            raise ValueError('Incomplete full validation or query features')
        normalize_rows(query_values)
        files,regions=export_validation(folder,samples,matrices,boundaries,query_values,query_pred,queries,args)
        if not args.no_plots:
            confusion_plot(folder,matrices[:,0].sum(0),'val_confusion_matrix.png',name+' prototype: FULL validation')
        commit_complete(record,run_hash,files,images=len(samples),elapsed_seconds=elapsed_before+time.perf_counter()-stamp)
        complete=True
        print(f"[saved FULL val] {name}: fg mIoU={regions['all']['mIoU_foreground']}; road IoU={regions['all']['offroad_IoU']}",flush=True)
    except (Exception,KeyboardInterrupt):
        persist()
        raise
    finally:
        close_partial(query_values,partial,remove=complete)
        if complete and progress.exists():
            progress.unlink()


def knn_predict(support,labels,queries,k,device='cpu',chunk_size=256):
    """Exact cosine kNN. Vote ties: summed neighbor cosine, then lowest class ID."""
    if k>len(support):
        raise ValueError('k exceeds the available TRAIN support pixels')
    bank=torch.as_tensor(normalize_rows(support),device=device)
    query=normalize_rows(queries)
    train_labels=np.asarray(labels,dtype=np.int64)
    predictions,indices,similarities=[],[],[]
    for start in range(0,len(query),chunk_size):
        with torch.inference_mode():
            scores=torch.as_tensor(query[start:start+chunk_size],device=device)@bank.T
            nearest=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:k]
            cosine=scores.gather(1,nearest).cpu().numpy()
            ids=nearest.cpu().numpy()
        neighbor_labels=train_labels[ids]
        votes=np.stack([(neighbor_labels==c).sum(1) for c in range(10)],axis=1)
        total_cosine=np.stack([np.where(neighbor_labels==c,cosine,0).sum(1,dtype=np.float64) for c in range(10)],axis=1)
        total_cosine[votes!=votes.max(1,keepdims=True)]=-np.inf
        predictions.extend(total_cosine.argmax(1).tolist())
        indices.append(ids)
        similarities.append(cosine)
    return np.asarray(predictions),np.concatenate(indices),np.concatenate(similarities)


def evaluate_knn(folder,run_hash,args,support,queries):
    if {p['source_id'] for p in support} & {p['source_id'] for p in queries}:
        raise ValueError('TRAIN support and VAL queries share original sources')
    support_file,query_file=folder/'support_features.npz',folder/'val_query_features.npz'
    identity=fingerprint(dict(run_sha256=run_hash,support_sha256=sha256(support_file),query_sha256=sha256(query_file),
                              k=args.neighbors,metric='exact_raw_cosine',tie='stable_support_id; max_count_then_sum_cosine_then_class_id'))
    record=folder/'knn_complete.json'
    if check_complete(record,identity):
        print('[reuse kNN] '+folder.name,flush=True)
        return
    bank=load_descriptors(support_file,support)
    query=load_descriptors(query_file,queries)
    labels=np.array([p['true_id'] for p in support])
    predictions,ids,cosine=knn_predict(bank,labels,query,args.neighbors,args.device,args.query_chunk)
    target=np.array([p['true_id'] for p in queries])
    matrix=confusion(predictions,target)
    metrics=matrix_metrics(matrix)
    with np.load(query_file,allow_pickle=False) as data:
        prototype_pred=data['prototype_predictions'].copy()
    proto_sample_metrics=matrix_metrics(confusion(prototype_pred,target))
    report=folder/'knn_sample_metrics.json'
    write_json(report,dict(scope='ONLY class/source-balanced VAL query pixels; TRAIN-only support; not full-val segmentation IoU',
                           model_run_sha256=run_hash,support_feature_sha256=sha256(support_file),val_query_feature_sha256=sha256(query_file),
                           k=args.neighbors,support_pixels=len(support),query_pixels=len(queries),knn=metrics,prototype_on_same_query_points=proto_sample_metrics))
    per_class=folder/'knn_sample_per_class.csv'
    predictions_file=folder/'knn_sample_predictions.csv'
    neighbors_file=folder/'knn_neighbors.npz'
    write_csv(per_class,metrics['per_class'])
    write_csv(predictions_file,[dict(**point,knn_predicted_id=int(predictions[i]),prototype_predicted_id=int(prototype_pred[i]),
                                   correct=int(predictions[i]==point['true_id']),true_class_neighbor_fraction=float((labels[ids[i]]==point['true_id']).mean())) for i,point in enumerate(queries)])
    save_npz(neighbors_file,query_sample_ids=np.arange(len(queries)),train_support_sample_ids=ids,cosine_similarities=cosine)
    commit_complete(record,identity,[report,per_class,predictions_file,neighbors_file])
    print(f"[saved sampled kNN] {folder.name}: sampled fg mIoU={metrics['mIoU_foreground']}",flush=True)


def run_model(name,args,samples,support,queries,protocol):
    folder=args.output/name
    folder.mkdir(parents=True,exist_ok=True)
    identity=model_identity(name,args,protocol)
    run_hash=fingerprint(identity)
    identity_path=folder/'model_identity.json'
    if identity_path.is_file() and fingerprint(json.loads(identity_path.read_text(encoding='utf-8')))!=run_hash:
        raise ValueError(f'Model identity changed: {name}; use a NEW --output')
    write_json(identity_path,identity)
    model=None

    def get_model():
        nonlocal model
        if model is None:
            print(f'[load LOCAL Pweight] {name}: {args.weight_root/SPECS[name]["filename"]}',flush=True)
            model=build_model(name,args.weight_root,args.source_root).to(args.device)
            if model.training or any(p.requires_grad for p in model.parameters()):
                raise ValueError('D0-B backbone must be frozen and in eval mode')
        return model

    try:
        support_file=extract_support(folder,run_hash,name,args,samples['train'],support,get_model)
        prototypes=ensure_prototypes(folder,run_hash,support_file,support)
        evaluate_prototypes(folder,run_hash,name,args,samples['val'],queries,prototypes,get_model)
        if not args.no_knn:
            evaluate_knn(folder,run_hash,args,support,queries)
        write_json(folder/'completion.json',dict(status='complete',run_sha256=run_hash,model=name,protocol_sha256=protocol['protocol_sha256'],
                    full_validation_complete=True,sampled_knn_requested=not args.no_knn,k=args.neighbors if not args.no_knn else None))
    finally:
        del model
        gc.collect()
        if args.device.startswith('cuda'):
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass


def summarize(args):
    protocol_path=args.output/'protocol.json'
    if not protocol_path.is_file():
        raise FileNotFoundError('No saved D0-B protocol. Run preparation/evaluation first.')
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    summaries,classes,missing=[],[],[]
    for name in args.models:
        folder=args.output/name
        report=folder/'val_metrics.json'
        record=folder/'validation_complete.json'
        identity_path=folder/'model_identity.json'
        if not report.is_file() or not record.is_file() or not identity_path.is_file():
            missing.append(name)
            continue
        identity=json.loads(identity_path.read_text(encoding='utf-8'))
        if identity['protocol_sha256']!=protocol['protocol_sha256']:
            raise ValueError(f'Candidate belongs to a different D0-B protocol: {name}')
        check_complete(record,fingerprint(identity))
        val=json.loads(report.read_text(encoding='utf-8'))
        full,core,boundary=[val['regions'][r] for r in REGIONS]
        knn_file=folder/'knn_sample_metrics.json'
        knn_record=folder/'knn_complete.json'
        knn=None
        if knn_file.is_file() and knn_record.is_file():
            knn=json.loads(knn_file.read_text(encoding='utf-8'))
            if knn['model_run_sha256']!=fingerprint(identity):
                raise ValueError(f'kNN result belongs to another model/protocol: {name}')
            expected_knn=fingerprint(dict(run_sha256=fingerprint(identity),support_sha256=knn['support_feature_sha256'],query_sha256=knn['val_query_feature_sha256'],
                                  k=knn['k'],metric='exact_raw_cosine',tie='stable_support_id; max_count_then_sum_cosine_then_class_id'))
            check_complete(knn_record,expected_knn)
        summaries.append(dict(model=name,validation_images=val['images'],support_mode=val['support_mode'],
            prototype_FULL_val_mIoU=full['mIoU'],prototype_FULL_val_mIoU_foreground=full['mIoU_foreground'],
            prototype_FULL_val_offroad_IoU=full['offroad_IoU'],prototype_FULL_val_offroad_recall=full['offroad_recall'],
            prototype_FULL_val_offroad_precision=full['offroad_precision'],prototype_FULL_val_OA=full['OA'],
            prototype_FULL_val_mBoundaryF1=full.get('mBoundaryF1'),prototype_core_offroad_IoU=core['offroad_IoU'],
            prototype_boundary_offroad_IoU=boundary['offroad_IoU'],knn_query_pixels=knn['query_pixels'] if knn else None,
            knn_k=knn['k'] if knn else None,knn_SAMPLED_val_mIoU_foreground=knn['knn']['mIoU_foreground'] if knn else None,
            knn_SAMPLED_val_offroad_IoU=knn['knn']['offroad_IoU'] if knn else None,
            prototype_SAME_SAMPLED_val_mIoU_foreground=knn['prototype_on_same_query_points']['mIoU_foreground'] if knn else None))
        for region in REGIONS:
            classes.extend(dict(model=name,method='prototype',scope='FULL_val_'+region,**row) for row in val['regions'][region]['per_class'])
        if knn:
            classes.extend(dict(model=name,method='knn',scope='SAMPLED_val',**{**row,**{k:None for k in ('BoundaryPrecision','BoundaryRecall','BoundaryF1') if k not in row}}) for row in knn['knn']['per_class'])
    if not summaries:
        raise ValueError('No completed prototype validation results to summarize')
    write_csv(args.output/'model_comparison.csv',summaries)
    # Union of keys handles boundary-F1-disabled runs and sampled metrics uniformly.
    fields=list(dict.fromkeys(key for row in classes for key in row))
    write_csv(args.output/'per_class_comparison.csv',[{key:row.get(key) for key in fields} for row in classes])
    write_json(args.output/'comparison_scope.json',dict(protocol_sha256=protocol['protocol_sha256'],included=[r['model'] for r in summaries],missing=missing,
                 notes=['Full validation and sampled-query metrics are different denominators.','Scores are fractions 0..1; background remains a valid class.','D0-B uses TRAIN labels and is not zero-shot segmentation.','analysis-only verifies saved result hashes; does not revalidate current raw data/weights.']))
    if not args.no_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(11,max(4,len(summaries)*.85)))
        yy=np.arange(len(summaries))
        for offset,key,label,color in ((-.18,'prototype_FULL_val_mIoU_foreground','Full-val foreground mIoU','#3977A5'),(.18,'prototype_FULL_val_offroad_IoU','Full-val offroad IoU','#B97538')):
            ax.barh(yy+offset,[100*r[key] if r[key] is not None else np.nan for r in summaries],height=.34,label=label,color=color)
        ax.set(yticks=yy,yticklabels=[r['model'] for r in summaries],xlim=(0,100),xlabel='IoU (%)',title='D0-B: TRAIN prototypes, FULL validation evaluation')
        ax.invert_yaxis()
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_figure(fig,args.output/'model_comparison.png')
        plt.close(fig)
    print(f'[D0-B summary] {args.output / "model_comparison.csv"}',flush=True)
