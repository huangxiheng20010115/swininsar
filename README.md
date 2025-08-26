# SwinInSAR

This repo adapts SwinIR for complex InSAR phase processing.

## Training

```bash
python main_refactored.py \
  --mode train \
  --in_chans 2 --out_chans 2 \
  --loss angular \
  --traindata_dir <train_dir> --valdata_dir <val_dir>
```

## Inference

```bash
python main_refactored.py \
  --mode test \
  --in_chans 2 --out_chans 2 \
  --loss angular \
  --testdata_dir <data_dir> \
  --model_dir <ckpt_dir>
```
