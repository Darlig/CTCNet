# Real-Time Demo 开发进度

## 文件

**`realtime_demo.py`** — 实时音视频分离 demo 的完整实现（单文件）。

运行命令：
```bash
# 分离模式（CTCNet 推理）
DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority \
python realtime_demo.py \
  -c local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml \
  --model_path pretrained_model/vox2_best_model.pt \
  --camera_id 0 \
  --mic_device 10 \
  --show_preview

# 直通模式（跳过分离，验证音画同步）
DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority \
python realtime_demo.py \
  -c local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml \
  --model_path pretrained_model/vox2_best_model.pt \
  --camera_id 0 \
  --mic_device 10 \
  --passthrough \
  --show_preview
```

查看可用音频设备：
```bash
python realtime_demo.py --list_devices
```

---

## 架构概览

```
VideoThread (webcam) ──→ video_q ──→ VideoProcessingThread
                                          │  face tracking (MTCNN+face_alignment)
                                          │  speaker selection
                                          │  mouth ROI extraction
                                          ├──→ patch_q ──→ InferenceThread
                                          └──→ preview_q ──→ main thread (cv2.imshow)

AudioCapture (sounddevice) ──→ audio_q ──→ InferenceThread
                                               │  windowed OLA (3s window, 1s hop)
                                               │  CTCNet separation
                                               └──→ output_q ──→ OutputPlayer (sounddevice)
```

**passthrough 模式下：**
- `VideoProcessingThread` 跳过所有人脸检测，直接转发帧到 preview_q（接近零延迟）
- `InferenceThread` 跳过 OLA buffer，直接转发音频块到 output_q（接近零延迟）

---

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--window_sec` | 3.0 | CTCNet 处理窗口长度（秒），决定分离模式延迟 |
| `--hop_sec` | 1.0 | OLA 推进步长（秒） |
| `--detect_every_n` | 8 | 每 N 帧运行一次 MTCNN 检测（其余帧复用缓存关键点） |
| `--switch_threshold` | 0.15 | 主说话人切换所需分数差 |
| `--min_switch_sec` | 3.0 | 挑战者连续领先多少秒才切换 |
| `--passthrough` | False | 跳过 CTCNet，输出原始混合音频 |
| `--show_preview` | False | 显示摄像头预览窗口（带人脸框） |
| `--no_playback` | False | 禁止音频输出 |

---

## 已修复的 Bug

### 1. Python 3.9 类型语法错误
`X | None` 语法需要 Python 3.10+，在文件顶部添加：
```python
from __future__ import annotations
```

### 2. VideoModel.eval().to(device) 返回 None
`VideoModel.train()` 重写了 `nn.Module.train()` 但没有 `return self`，导致链式调用失败。
修复：拆开两行调用：
```python
self.videomodel.eval()
self.videomodel.to(device)
```

### 3. GPU OOM（推理线程梯度未关闭）
`torch.no_grad()` 是线程局部的，在主线程调用对推理线程无效。GPU 占用从 3775 MiB 飙升到 OOM。
修复：在 `ModelBundle.separate()` 内部使用 `with torch.no_grad():`。

### 4. 人脸检测/关键点模型 OOM
`MTCNN` 和 `face_alignment` 默认使用 GPU，与 CTCNet 争抢显存。
修复：强制使用 CPU：
```python
self.mtcnn = MTCNN(keep_all=True, device=torch.device("cpu"))
self.fa = face_alignment.FaceAlignment(..., device="cpu")
```

### 5. 音画不同步（视频延迟过大）
**原因 A**：`fa.get_landmarks()` 在 CPU 上每帧约 125ms，导致 VideoProcessingThread 只能跑约 8fps，video_q（maxsize=300）积压最多 12 秒视频。
**修复 A**：关键点检测缓存，每 `detect_every_n=8` 帧才调用一次，其余帧复用上次结果，平均帧处理时间降至 ~16ms（约 62fps）。

**原因 B（passthrough 模式）**：即使不需要分离，`InferenceThread` 仍然把音频送入 3 秒 OLA buffer，造成 ~3 秒音频延迟；而 `VideoProcessingThread` 仍然跑完整的人脸检测流程。
**修复 B**：passthrough 模式下两个线程都走快速路径，直接转发数据，延迟接近零。

---

## 性能参考（本机）

- GPU：分离模式推理 RTF ≈ 0.22（1 秒音频约 220ms 推理时间），实时可行
- 人脸检测（CPU MTCNN + face_alignment，detect_every_n=8）：平均约 16ms/帧
- 分离模式端到端延迟：约 3s（OLA window_sec）
- passthrough 模式延迟：约 0.1s（sounddevice 缓冲）

---

## 待办 / 可继续的方向

- [x] 验证 passthrough + show_preview 模式下音画同步是否已改善 ✅ 已确认：音画基本同步（2026-03-31 实测）
- [ ] 非 passthrough（分离）模式下，音频比视频早约 3s 播放 —— 需要将 preview_q 的视频延迟到与 OLA 输出时间戳对齐（或接受此差异，因为分离模式本身就有固有延迟）
- [ ] 将分离后音频输出到 ASR 管道（`--no_playback` 配合 stdout/socket）
- [ ] 多说话人场景验证（摄像头边缘有第二人时主说话人保持稳定）

---

## 已知环境问题

- 摄像头：`/dev/video0`，`camera_id=0`
- 麦克风：`--mic_device 17`（2K USB Camera: Audio，1 声道，16kHz）
- 输出：`--out_device 27`（pulse，自动路由到 3.5mm 耳机，支持采样率转换）
- 显示：需要 `DISPLAY=:2 XAUTHORITY=/run/user/1008/gdm/Xauthority`（用户 UID=1008）
- Qt 字体警告（无害）：cv2 找不到字体目录，不影响运行
