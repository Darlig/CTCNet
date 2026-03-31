# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CTCNet (Cortico-Thalamo-Cortical Network) is an audio-visual speech separation model inspired by brain circuits (TPAMI 2024). It separates overlapping speech from mixed audio using both audio signals and visual mouth ROI from video.

## Common Commands

**Training:**
```bash
python train_ctc.py -c local/lrs2_conf_64_64_3_adamw_1e-1_blocks16_pretrain.yml
```

**Batch evaluation on dataset:**
```bash
python eval.py --test_dir local/data/tt --conf_dir exp/<exp_name>/conf.yml
```

**Single video inference:**
```bash
python eval_singlevideo_test.py \
    --conf_dir local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml \
    --audio_path test_videos/interview.wav \
    --mouthroi_dir test_videos/interview/mouthroi \
    --output_dir ./test/sep_result \
    --num_speakers 2 \
    --model_path pretrained_model/vox2_best_model.pt
```

**Batch offline inference from JSONL manifest:**
```bash
python offline_infer.py \
    --jsonl_path input_manifest.jsonl \
    --model_path pretrained_model/vox2_best_model.pt \
    --output_root outputs/offline
```

**Full pipeline via shell script:**
```bash
bash run_offline_demo.sh \
    --conf_dir local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml \
    --video_path ./test_videos/interview.mp4 \
    --audio_path ./test_videos/interview.wav \
    --num_speakers 2
```

**Preprocessing (face detection, mouth ROI extraction):**
```bash
bash run_prepare_audio_mouth.sh
```

## Architecture

The model pipeline:

```
Audio (B,1,T) → Encoder (filterbank, 512 filters) → AudioVisual Masker → Decoder → Separated Audio (B,n_src,T)
                                                          ↑
Video (mouth ROI) → VideoModel (3D frontend + ResNet/ShuffleNet backbone) → mouth embeddings
```

**Key modules:**

- `nichang/models/ctcnet/ctcnet.py` — `CTCNet` class; `AudioVisual` masker with alternating audio blocks and cross-modal fusion (`ConcatFC2`). Config params: `an_repeats` (audio blocks), `fn_repeats` (final blocks), `bn_chan`, `hid_chan`.
- `nichang/models/ctcnet/videosubnetwork.py` — Video fusion subnet (FRCNN-style transformer blocks).
- `nichang/videomodels/videomodel.py` — `VideoModel`: 3D Conv frontend → ResNet/ShuffleNet backbone → temporal aggregation.
- `nichang/system/core.py` — PyTorch Lightning training system; handles PIT loss, multi-GPU (DDP), LR scheduling, gradient clipping (5.0).
- `nichang/datas/avspeech_dataset.py` — `AVSpeechDataset`; reads JSON manifests for mix/s1/s2 audio and mouth ROI.
- `nichang/losses/` — `PITLossWrapper` with `pairwise_neg_snr` (train) / `pairwise_neg_sisdr` (val).
- `nichang/metrics/allwrapper.py` — SI-SDR, SDR, SI-SNR_i, PESQ, STOI.

**Config files** are in `local/` as YAML files (e.g., `lrs2_conf_*.yml`, `lrs3_conf_*.yml`, `vox2_*_conf_*.yml`). Dataset manifests are in `Datasets/{LRS2,LRS3,Vox2}/mix_2_spk_*.scp`.

**Pretrained models** are in `pretrained_model/`: `lrs2_best_model.pt`, `lrs3_best_model.pt`, `vox2_best_model.pt`, and `frcnn_128_512.backbone.pth.tar` (video backbone).

## Data Format

- Audio: 16kHz WAV
- Video: mouth ROI, 25fps, grayscale frames in `.npy` or directory of images
- JSONL manifest for offline inference: one JSON object per line with `video_path` and `audio_path` fields
- Training manifests: JSON files listing mix/s1/s2 audio paths and mouth ROI paths

## Key Dependencies

- PyTorch 1.12.1, PyTorch Lightning
- `av`, `librosa`, `dlib`, `face_alignment`, `facenet_pytorch`
- `torch-mir-eval` for SI-SDR metrics
- Full list: `utils/requirements.txt`
