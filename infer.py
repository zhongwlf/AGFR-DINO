"""512x512 test-tile inference, optional pooled ten-class evaluation."""
import argparse,json
from pathlib import Path
from benchmark import ROOT,MODELS

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--input',type=Path,default=ROOT/'data/test/img')
    p.add_argument('--masks',type=Path,help='Optional directory of same-name class-ID PNGs (0..9; ignore=255)')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--save-images',action=argparse.BooleanOptionalAction,default=True)
    return p

def metrics_from_matrix(cm):
    import numpy as np
    c=np.asarray(cm,dtype=np.float64);tp=np.diag(c);gt=c.sum(1);pred=c.sum(0)
    div=lambda x,y:np.divide(x,y,out=np.zeros_like(x),where=y>0)
    iou=div(tp,gt+pred-tp);f1=div(2*tp,gt+pred);acc=div(tp,gt)
    ids=[3,4,6];road_tp=c[np.ix_(ids,ids)].sum()
    denom=gt[ids].sum()+pred[ids].sum()-road_tp
    return dict(mIoU=float(iou[1:].mean()*100),mF1=float(f1[1:].mean()*100),
                OA=float(tp.sum()/max(c.sum(),1)*100),mAcc=float(acc[1:].mean()*100),
                Road=float(100*road_tp/max(denom,1)),per_class_IoU=(iou*100).tolist(),
                per_class_F1=(f1*100).tolist(),per_class_Acc=(acc*100).tolist())

def main():
    a=parser().parse_args()
    if not a.checkpoint.is_file():raise FileNotFoundError(a.checkpoint)
    paths=[a.input] if a.input.is_file() else sorted(a.input.glob('*.png'))
    if not paths:raise FileNotFoundError(f'No images in {a.input}')
    if a.output.resolve()==a.input.resolve() or (a.masks and a.output.resolve()==a.masks.resolve()):
        raise ValueError('Output must differ from inputs/masks')
    import numpy as np
    import torch
    from PIL import Image
    from benchmark import build_for_inference,restore,configure_inference,prediction_logits
    configure_inference(a.model)
    device=torch.device(a.device)
    model=restore(build_for_inference(a.model,device),a.checkpoint,a.model)
    schema=json.loads((ROOT/'configs/classes.json').read_text());palette=np.asarray(schema['palette'],dtype=np.uint8)
    a.output.mkdir(parents=True,exist_ok=True);cm=np.zeros((10,10),dtype=np.int64)
    if a.save_images:
        for name in ['mask_id','mask_color','overlay']:(a.output/name).mkdir(exist_ok=True)
    mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
    with torch.inference_mode():
        for i,path in enumerate(paths):
            rgb=np.asarray(Image.open(path).convert('RGB')).copy()
            if rgb.shape[:2]!=(512,512):raise ValueError(f'Table-II evaluation requires 512x512 tiles: {path}')
            x=(torch.from_numpy(rgb).permute(2,0,1).float()/255-mean)/std
            pred=prediction_logits(model,x[None].to(device),a.model).argmax(1)[0].cpu().numpy().astype(np.uint8)
            if a.save_images:
                color=palette[pred]
                Image.fromarray(pred).save(a.output/'mask_id'/path.with_suffix('.png').name)
                Image.fromarray(color).save(a.output/'mask_color'/path.with_suffix('.png').name)
                Image.fromarray((rgb*.5+color*.5).astype(np.uint8)).save(a.output/'overlay'/path.with_suffix('.png').name)
            if a.masks:
                mask=np.asarray(Image.open(a.masks/path.with_suffix('.png').name))
                if mask.shape!=pred.shape or not np.isin(mask,list(range(10))+[255]).all():raise ValueError('Invalid ground truth')
                valid=mask!=255
                cm+=np.bincount(10*mask[valid].astype(np.int64)+pred[valid],minlength=100).reshape(10,10)
            if (i+1)%100==0:print(f'{i+1}/{len(paths)}',flush=True)
    report=dict(model=a.model,images=len(paths),batch_size=1,TTA=False,
                metrics=metrics_from_matrix(cm) if a.masks else None)
    if a.masks:np.savetxt(a.output/'confusion_matrix.csv',cm,delimiter=',',fmt='%d')
    (a.output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
