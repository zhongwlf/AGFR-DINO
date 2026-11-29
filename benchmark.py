"""Public model IDs and unified batch-80 training defaults (no GPU import)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
MODELS = {
    'deeplabv3plus': ('deeplabv3plus_r50', 'baseline', 80, 10),
    'segformer': ('segformer_mit_b2', 'baseline', 80, 10),
    'upernet': ('upernet_swin_b', 'baseline', 80, 10),
    'unetformer': ('unetformer_r18', 'baseline', 80, 10),
    'sam2msnet': ('sam2msnet', 'baseline', 80, 10),
    'sffnet': ('sffnet', 'baseline', 80, 10),
    'mask2former': ('mask2former_swin_b_native_loss', 'mask2former_native', 80, 10),
    'lapdino': ('lapdino_l16_no_adapter_ce_dice', 'dino_adapter_controls', 80, 10),
    'agfr_dino': ('dino_guided_adapter_a_all_dual_r32', 'dino_adapter_layouts', 80, 10),
}

def model_module(family):
    import importlib
    return importlib.import_module('terrainseg.' + family + '_10class')

def build_for_inference(model_name, device, source_root=None):
    from types import SimpleNamespace
    internal, family, _, _ = MODELS[model_name]
    if family == 'baseline':
        from models import build_model
        return build_model(internal, num_classes=10, pretrained=False).to(device).eval()
    args = SimpleNamespace(seed=1024, source_root=Path(source_root or ROOT/'upstream_sources'),
                           weight_root=ROOT/'Pweight', activation_checkpointing=False)
    return model_module(family).build_network(internal, args, device, pretrained=False).eval()

def restore(model, checkpoint, public_name):
    """Load original table-II best.pt keys without removing strict shape checks."""
    import torch
    internal, family, _, _ = MODELS[public_name]
    if family == 'baseline':
        # Original training bundles contain native paths and optimizer metadata.
        # This loader is for trusted project checkpoints, including Linux -> Windows.
        from terrainseg.utils import load_checkpoint
        state = load_checkpoint(checkpoint, map_location='cpu')
    else:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if family == 'baseline':
        recorded = state.get('model_name', internal)
        if recorded != internal:
            raise ValueError(f'Checkpoint model {recorded} does not match {internal}')
        model.load_state_dict(state['model'], strict=True)
    else:
        if 'protocol' in state and state['protocol'].get('model', state['protocol'].get('variant', internal)) != internal:
            raise ValueError('Checkpoint variant mismatch')
        model.student.load_state_dict(state['student'], strict=True)
    return model.eval()

def configure_inference(public_name):
    import torch
    baseline=MODELS[public_name][1]=='baseline'
    torch.backends.cuda.matmul.allow_tf32=baseline
    torch.backends.cudnn.allow_tf32=baseline
    torch.backends.cudnn.benchmark=False

def prediction_logits(model, images, public_name):
    import torch
    from contextlib import nullcontext
    amp=MODELS[public_name][1]=='baseline' and images.device.type=='cuda'
    with torch.autocast('cuda',dtype=torch.float16) if amp else nullcontext():
        return model(images).float()
