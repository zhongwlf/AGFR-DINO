"""Pinned optional runtime, isolated from existing experiments and global Python."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def enable_transformers():
    local = ROOT / '.runtime/benchmark_transformers'
    if local.is_dir() and str(local) not in sys.path:
        sys.path.insert(0, str(local))
    import transformers
    if transformers.__version__ != '4.44.2':
        raise RuntimeError('Mask2Former adapter requires transformers==4.44.2; install '
            'requirements.txt in an isolated environment, or '
            'pip install --target .runtime/benchmark_transformers --no-deps '
            'transformers==4.44.2 tokenizers==0.19.1 huggingface-hub==0.34.4')
    return transformers
