"""Read-only source-package check; no GPU, dataset or weights required."""
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

def main():
    issues = []
    files = [p for p in ROOT.rglob('*') if p.is_file() and not any(
        x in p.relative_to(ROOT).parts for x in ('.git', '.venv', '__pycache__', '.runtime'))]
    for p in files:
        if p.suffix == '.py':
            try: ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
            except (SyntaxError, UnicodeError) as exc: issues.append(str(exc))
        if p.suffix.lower() in {'.pt', '.pth', '.ckpt', '.safetensors', '.npz', '.npy', '.onnx'}:
            issues.append('Private/binary artifact: ' + str(p.relative_to(ROOT)))
    for p in [ROOT/'README.md', ROOT/'README.zh-CN.md', *list((ROOT/'docs').glob('*.md'))]:
        for link in re.findall(r'\]\(([^)]+)\)', p.read_text(encoding='utf-8')):
            if '://' in link or link.startswith('#'): continue
            if not (p.parent/link.split('#')[0]).exists(): issues.append(f'{p.name}: missing {link}')
    for folder in ['data', 'Pweight', 'checkpoints']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and p.name not in {'.gitkeep', 'README.md'}:
                issues.append('Unexpected release data: ' + str(p.relative_to(ROOT)))
    for p in (ROOT/'configs').glob('*.json'): json.loads(p.read_text(encoding='utf-8'))
    if issues: raise SystemExit('\n'.join(issues))
    print(f'PASS: {len(files)} files; Python syntax, documentation links, placeholder folders and artifact exclusions.')

if __name__ == '__main__': main()
