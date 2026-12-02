# Reproduction

Public CLIs dispatch to existing training kernels and architectures. Unpublished model-specific code is removed;
shared helper filenames remain for import/checkpoint compatibility.
Public source fingerprints differ from historical private runs. Use infer.py for trusted released best.pt;
do not reuse old whole-run completion receipts as if the source tree were unchanged.
New public runs retain current-code fingerprint and resume checks.

All models:100 maximum epochs, seed1024, AdamW, weight decay0.01, warm-up1500 updates, cosine to1e-6.
DeepLabv3+/UNetFormer/SAM2MSNet lr1e-4; others6e-5.
All nine models: global batch 80 (8 GPUs × micro-batch 10).
Six conventional baselines: AMP and TF32 enabled.
AGFR-DINO/LapDINO/Mask2Former: TF32 disabled.
Advanced task eval FP32; DINO BF16.
AGFR-DINO:4,089,874 trainable parameters, including3,145,728 adapters;303,154,176 frozen backbone parameters.
Native Mask2Former: Hungarian matching, class/mask/Dice2/5/5 and auxiliary losses.
Other models:pixel CE + original ten-class Dice, including background.
The benchmark shares splits and metrics, not identical compute or pretraining.
LapDINO is a paper-based L/16/CE+Dice adaptation without adapters.

Pooled confusion is target-row/prediction-column. IDs0–9 valid,255 ignored.
mIoU/mF1/mAcc average1–9;OA uses0–9;Road merges3/4/6.
Absent zero-denominator classes yield0 in public metrics; all nine foreground classes occur in the full test set.
This is distinct from the GT-present nighttime mean.

The current ten-class manuscript/result directories supply Table II.
G:/inference_results/test_seed1024 was inspected and contains historical 11-class configurations;
those results are excluded from the ten-class release.
No full retraining/full-test rerun is claimed during packaging.
results/release_validation.json records command/import/checkpoint smoke checks and limits.

Native Mask2Former does not support gradient accumulation in this release. Single GPU requires micro-batch 80 to retain global batch 80 and sufficient VRAM; eight GPUs with micro-batch 10 is recommended.
All models use global batch 80; multi-GPU commands use 8 GPUs with micro-batch 10. The other eight CE+Dice models can use a single GPU with micro-batch 2 and 40 gradient accumulation steps.
