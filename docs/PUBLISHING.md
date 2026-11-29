# Upload preparation / 上传准备

Repository: https://github.com/zhongwlf/AGFR-DINO

1. Repository owner/name: zhongwlf/AGFR-DINO. Add the final bibliographic citation after acceptance.
2. Keep data/weights “after acceptance”; fill downloads.json only when assets are actually public.
3. Confirm the two upstream permissions in THIRD_PARTY_NOTICES; MIT does not relicense them.
4. Run `python tools/check_release.py` and `python -m unittest discover -s tests -v`.
5. Preview both READMEs. Paper figures are intentional public previews.
6. Optional local Git setup:

```bash
git init
git add .
git status --short
git commit -m "Prepare AGFR-DINO benchmark code and results"
# Add your own remote and push only after reviewing the staged files.
```

No dataset pixels, standalone labels, checkpoints, authentication tokens, historical11-class results or unpublished model code
belong in this release. Keep generated experiments outside Git.
