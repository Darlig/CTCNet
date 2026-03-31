#!/usr/bin/env python
"""
Real-time audio-visual speech separation demo using CTCNet.

Captures webcam + microphone, selects the primary speaker by face position and lip
activity (with hysteresis), and outputs their separated voice using windowed
overlap-add inference (~2-3s latency).

Usage:
    python realtime_demo.py \\
        -c local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml \\
        --model_path pretrained_model/vox2_best_model.pt \\
        [--show_preview] [--no_playback]
"""

from __future__ import annotations

import os
import sys
import math
import time
import queue
import threading
import warnings
import argparse
from collections import deque

import cv2
import numpy as np
import torch
import yaml
import sounddevice as sd
from PIL import Image
import face_alignment
from facenet_pytorch import MTCNN

warnings.filterwarnings("ignore")

# ── Path setup for local utils ────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "utils"))

from transform import warp_img, cut_patch  # noqa: E402  (from utils/transform.py)
from nichang.datas.transform import get_preprocessing_pipelines
from nichang.videomodels import VideoModel
from nichang.models.ctcnet import CTCNet

# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
VIDEO_FPS      = 25
STD_SIZE       = (256, 256)
STABLE_PTS     = [33, 36, 39, 42, 45]
MOUTH_START    = 48
MOUTH_STOP     = 68
CROP_H         = 96
CROP_W         = 96
LMARK_WIN      = 12    # landmark smoothing window (frames)
FACE_CROP_SIZE = 224   # face-alignment input size


# ─────────────────────────────────────────────────────────────────────────────
# Model bundle
# ─────────────────────────────────────────────────────────────────────────────

class ModelBundle:
    """Loads CTCNet + VideoModel and provides a single separate() call."""

    def __init__(self, conf_path: str, model_path: str, device: torch.device):
        self.device = device
        with open(conf_path) as f:
            conf = yaml.safe_load(f)
        conf["audionet"].update({"n_src": 1})

        self.audiomodel = CTCNet(
            sample_rate=conf["data"]["sample_rate"], **conf["audionet"])
        ckpt = torch.load(model_path, map_location="cpu")["state_dict"]
        self.audiomodel.load_state_dict(ckpt)
        self.videomodel = VideoModel(**conf["videonet"])

        self.audiomodel.eval()
        self.audiomodel.to(device)
        self.videomodel.eval()
        self.videomodel.to(device)
        self.val_pipeline = get_preprocessing_pipelines()["val"]

    def separate(self, audio_np: np.ndarray, mouth_roi: np.ndarray) -> np.ndarray:
        """
        audio_np : float32 ndarray [T_samples]
        mouth_roi: uint8  ndarray [T_frames, 96, 96]  (grayscale)
        Returns  : float32 ndarray [T_samples]
        """
        with torch.no_grad():
            mouth   = self.val_pipeline(mouth_roi)                              # [T, 88, 88] float
            mouth_t = torch.from_numpy(mouth).unsqueeze(0).unsqueeze(1).float().to(self.device)
            audio_t = torch.from_numpy(audio_np).to(self.device)
            mouth_emb   = self.videomodel(mouth_t)                              # [1, 256, T]
            est_sources = self.audiomodel(audio_t[None, None], mouth_emb)      # [1, 1, T]
            return est_sources.squeeze(0).squeeze(0).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Face tracking helpers (inlined from utils/detectFaces.py)
# ─────────────────────────────────────────────────────────────────────────────

def _bb_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    aA = (boxA[2]-boxA[0]+1) * (boxA[3]-boxA[1]+1)
    aB = (boxB[2]-boxB[0]+1) * (boxB[3]-boxB[1]+1)
    return inter / float(aA + aB - inter)


def _clamp_box(box, w, h):
    x1, y1, x2, y2 = box
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w), x2), min(float(h), y2)
    if x2 <= x1: x2 = min(float(w), x1 + 1)
    if y2 <= y1: y2 = min(float(h), y1 + 1)
    return [x1, y1, x2, y2]


# ─────────────────────────────────────────────────────────────────────────────
# Face tracker
# ─────────────────────────────────────────────────────────────────────────────

class FaceTracker:
    """
    MTCNN-based face detection every N frames, IOU tracking between frames,
    face_alignment 68-pt landmarks on each face crop.

    Two modes:
      - Search mode (initial / after primary silence): landmark all faces to enable
        full speaker re-selection.
      - Tracking mode (normal): landmark only the current primary speaker's face.
        Monitors primary lip activity; reverts to search mode after silence_sec of
        inactivity (lip_s < silence_threshold).

    update() returns list of dicts:
      {"box": [x1,y1,x2,y2], "landmarks": ndarray[68,2], "face_crop_bgr": ndarray[224,224,3]}
    """

    def __init__(self, device: torch.device, detect_every_n: int = 8, max_faces: int = 2,
                 silence_sec: float = 2.0, silence_threshold: float = 0.5):
        self.detect_every_n      = detect_every_n
        self.max_faces           = max_faces
        self.silence_sec         = silence_sec
        self.silence_threshold   = silence_threshold
        # Force CPU for face detection/landmark models to save GPU memory for CTCNet
        cpu = torch.device("cpu")
        self.mtcnn = MTCNN(keep_all=True, device=cpu)
        self.fa    = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, flip_input=False, device="cpu")
        self._frame_idx        = 0
        self._prev_boxes       = []   # list of [x1,y1,x2,y2]
        self._cached_landmarks = []   # cached per-slot landmarks (reused between detections)
        self._search_mode      = True   # start in search mode until primary is known
        self._silence_start    = None
        self._primary_lip_hist = deque(maxlen=8)

    def update(self, bgr_frame: np.ndarray, primary_slot: int = -1):
        h, w = bgr_frame.shape[:2]
        run_landmarks = (self._frame_idx % self.detect_every_n == 0)

        if run_landmarks:
            pil = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            det, _ = self.mtcnn.detect(pil)
            if det is not None and len(det) > 0:
                new_boxes = [_clamp_box(b, w, h) for b in det.tolist()]
                # Keep only the max_faces closest to the center to bound landmark cost
                if len(new_boxes) > self.max_faces:
                    cx, cy = w / 2, h / 2
                    new_boxes = sorted(new_boxes,
                        key=lambda b: ((b[0]+b[2])/2 - cx)**2 + ((b[1]+b[3])/2 - cy)**2
                    )[:self.max_faces]
                if self._prev_boxes:
                    new_boxes = self._match(new_boxes, self._prev_boxes)
                self._prev_boxes = new_boxes
        self._frame_idx += 1

        # Determine which faces need fresh landmark detection this frame.
        # Search mode: all faces (so SpeakerSelector can do full re-evaluation).
        # Tracking mode: only the primary speaker's face.
        if run_landmarks and self._prev_boxes:
            valid_primary = (0 <= primary_slot < len(self._prev_boxes))
            if self._search_mode or not valid_primary:
                lm_targets = set(range(len(self._prev_boxes)))
            else:
                lm_targets = {primary_slot}
        else:
            lm_targets = set()

        results = []
        for i, box in enumerate(self._prev_boxes):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop_bgr         = bgr_frame[y1:y2, x1:x2]
            crop_bgr_resized = cv2.resize(crop_bgr, (FACE_CROP_SIZE, FACE_CROP_SIZE))
            if i in lm_targets:
                crop_rgb = cv2.cvtColor(crop_bgr_resized, cv2.COLOR_BGR2RGB)
                preds    = self.fa.get_landmarks(crop_rgb)
                lm = np.zeros((68, 2), dtype=np.float32) if preds is None \
                     else preds[0].astype(np.float32)
                if i < len(self._cached_landmarks):
                    self._cached_landmarks[i] = lm
                else:
                    self._cached_landmarks.append(lm)
            else:
                lm = self._cached_landmarks[i] if i < len(self._cached_landmarks) \
                     else np.zeros((68, 2), dtype=np.float32)
            results.append({
                "box":           box,
                "landmarks":     lm,
                "face_crop_bgr": crop_bgr_resized,  # 224×224 BGR, for warp_img
            })

        # Update silence detection and mode switching based on primary lip activity.
        valid_primary = (0 <= primary_slot < len(results))
        if valid_primary:
            mouth_y = results[primary_slot]["landmarks"][MOUTH_START:MOUTH_STOP, 1]
            self._primary_lip_hist.append(mouth_y)
            lip_s = float(np.std(list(self._primary_lip_hist))) \
                    if len(self._primary_lip_hist) >= 2 else 0.0

            if self._search_mode:
                # Exit search mode once the primary speaker shows lip activity
                if lip_s > self.silence_threshold:
                    self._search_mode  = False
                    self._silence_start = None
                    self._primary_lip_hist.clear()
            else:
                # Tracking mode: watch for silence
                if lip_s < self.silence_threshold:
                    if self._silence_start is None:
                        self._silence_start = time.monotonic()
                    elif time.monotonic() - self._silence_start >= self.silence_sec:
                        # Primary has been silent long enough — trigger re-selection
                        self._search_mode       = True
                        self._silence_start     = None
                        self._primary_lip_hist.clear()
                else:
                    self._silence_start = None
        else:
            # No valid primary — stay in search mode
            self._search_mode   = True
            self._silence_start = None

        return results

    @staticmethod
    def _match(new_boxes, prev_boxes):
        """Reorder new_boxes to best match prev_boxes by IOU (greedy)."""
        used    = set()
        ordered = []
        for pb in prev_boxes:
            best_iou, best_idx = -1, -1
            for i, nb in enumerate(new_boxes):
                if i in used:
                    continue
                iou = _bb_iou(pb, nb)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_idx >= 0:
                ordered.append(new_boxes[best_idx])
                used.add(best_idx)
        for i, nb in enumerate(new_boxes):
            if i not in used:
                ordered.append(nb)
        return ordered


# ─────────────────────────────────────────────────────────────────────────────
# Speaker selector with time-based hysteresis
# ─────────────────────────────────────────────────────────────────────────────

class SpeakerSelector:
    """
    Scores faces by center position, size, and lip activity.
    A challenger must continuously outscore the incumbent by switch_threshold
    for at least min_switch_sec seconds before the switch is committed.
    """

    def __init__(self, switch_threshold: float = 0.15, min_switch_sec: float = 3.0,
                 lip_history: int = 8):
        self.switch_threshold = switch_threshold
        self.min_switch_sec   = min_switch_sec
        self.current_slot     = -1
        self._challenger      = -1
        self._streak_start    = None
        self._lip_hist        = {}          # slot → deque of mouth-y arrays
        self._lip_hist_len    = lip_history

    def select(self, faces, frame_w: int, frame_h: int, mouth_extractor=None) -> int:
        """Returns selected slot index (-1 if no faces)."""
        if not faces:
            self.current_slot = -1
            self._challenger  = -1
            self._streak_start = None
            return -1

        scores = [self._score(i, f, frame_w, frame_h) for i, f in enumerate(faces)]
        best   = int(np.argmax(scores))

        if self.current_slot == -1:
            self.current_slot = best
            self._challenger  = -1
            self._streak_start = None
            return self.current_slot

        cur_score  = scores[self.current_slot] if self.current_slot < len(scores) else 0.0
        best_score = scores[best]

        if best == self.current_slot:
            # Incumbent still best — reset challenger streak
            self._challenger   = -1
            self._streak_start = None
        elif best_score > cur_score + self.switch_threshold:
            now = time.monotonic()
            if best == self._challenger:
                if now - self._streak_start >= self.min_switch_sec:
                    # Commit switch
                    self.current_slot  = best
                    self._challenger   = -1
                    self._streak_start = None
                    if mouth_extractor is not None:
                        mouth_extractor.reset()
            else:
                self._challenger   = best
                self._streak_start = time.monotonic()
        else:
            # Challenger doesn't meet threshold — reset
            self._challenger   = -1
            self._streak_start = None

        return self.current_slot

    def _score(self, slot: int, face: dict, frame_w: int, frame_h: int) -> float:
        box = face["box"]
        lm  = face["landmarks"]

        # Center score: face closest to frame center scores highest
        cx, cy   = (box[0]+box[2])/2, (box[1]+box[3])/2
        diag     = math.sqrt(frame_w**2 + frame_h**2)
        dist_n   = math.sqrt((cx - frame_w/2)**2 + (cy - frame_h/2)**2) / diag
        center_s = math.exp(-dist_n**2 / (2 * 0.15**2))

        # Size score: larger face = closer = foreground
        area   = (box[2]-box[0]) * (box[3]-box[1])
        size_s = min(area / (frame_w * frame_h) * 20.0, 1.0)

        # Lip activity score: std of mouth-landmark y-coords over history
        if slot not in self._lip_hist:
            self._lip_hist[slot] = deque(maxlen=self._lip_hist_len)
        mouth_y = lm[MOUTH_START:MOUTH_STOP, 1]
        self._lip_hist[slot].append(mouth_y)
        if len(self._lip_hist[slot]) >= 2:
            lip_s = min(float(np.std(list(self._lip_hist[slot]))) / 10.0, 1.0)
        else:
            lip_s = 0.0

        return 0.3 * center_s + 0.4 * size_s + 0.3 * lip_s


# ─────────────────────────────────────────────────────────────────────────────
# Mouth ROI extractor
# ─────────────────────────────────────────────────────────────────────────────

class MouthROIExtractor:
    """
    Stateful streaming mouth ROI extractor.
    Mirrors the deque-based sliding-window logic in utils/crop_mouth_from_video.py.
    """

    def __init__(self, mean_face_path: str):
        self.mean_face = np.load(mean_face_path)
        self._q_frame  = deque()   # 224×224 BGR face crops
        self._q_lm     = deque()   # [68, 2] landmarks

    def reset(self):
        self._q_frame.clear()
        self._q_lm.clear()

    def extract_frame(self, face_crop_bgr: np.ndarray,
                      landmarks_68: np.ndarray) -> np.ndarray | None:
        """
        face_crop_bgr : uint8 BGR  (224×224)
        landmarks_68  : float32 [68, 2]  (in 224×224 space)
        Returns       : uint8 grayscale [96, 96], or None if window not yet full.
        """
        if np.all(landmarks_68 == 0):
            return None

        self._q_frame.append(face_crop_bgr)
        self._q_lm.append(landmarks_68)

        if len(self._q_frame) < LMARK_WIN:
            return None

        smoothed_lm  = np.mean(self._q_lm, axis=0)   # [68, 2]
        cur_lm       = self._q_lm.popleft()
        cur_frame    = self._q_frame.popleft()         # BGR 224×224

        try:
            trans_frame, trans = warp_img(
                smoothed_lm[STABLE_PTS],
                self.mean_face[STABLE_PTS],
                cur_frame,
                STD_SIZE,
            )
            trans_lm = trans(cur_lm)
            patch    = cut_patch(
                trans_frame,
                trans_lm[MOUTH_START:MOUTH_STOP],
                CROP_H // 2,
                CROP_W // 2,
            )
        except Exception:
            return np.zeros((CROP_H, CROP_W), dtype=np.uint8)

        return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)   # uint8 [96, 96]


# ─────────────────────────────────────────────────────────────────────────────
# Overlap-add buffer
# ─────────────────────────────────────────────────────────────────────────────

class OverlapAddBuffer:
    """Hann-windowed overlap-add reconstruction buffer."""

    def __init__(self, window_samples: int, hop_samples: int):
        self._hann   = np.hanning(window_samples).astype(np.float32)
        self._hop    = hop_samples
        self._wlen   = window_samples
        buf          = window_samples * 2
        self._accum  = np.zeros(buf, dtype=np.float32)
        self._weight = np.zeros(buf, dtype=np.float32)

    def add_chunk(self, audio: np.ndarray):
        """audio: float32, length <= window_samples (zero-padded if shorter)."""
        chunk = np.zeros(self._wlen, dtype=np.float32)
        n     = min(len(audio), self._wlen)
        chunk[:n]            = audio[:n]
        windowed             = chunk * self._hann
        self._accum [:self._wlen] += windowed
        self._weight[:self._wlen] += self._hann

    def read_hop(self) -> np.ndarray:
        """Returns next hop_samples of normalized audio and advances the buffer."""
        w       = self._weight[:self._hop]
        a       = self._accum [:self._hop]
        safe_w  = np.where(w > 1e-8, w, 1.0)
        out     = (a / safe_w).clip(-1.0, 1.0)
        self._accum  = np.roll(self._accum,  -self._hop)
        self._weight = np.roll(self._weight, -self._hop)
        self._accum [-self._hop:] = 0.0
        self._weight[-self._hop:] = 0.0
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Video capture thread
# ─────────────────────────────────────────────────────────────────────────────

class VideoThread(threading.Thread):
    def __init__(self, camera_id: int, video_q: queue.Queue, stop_event: threading.Event):
        super().__init__(daemon=True)
        self.camera_id  = camera_id
        self.video_q    = video_q
        self.stop_event = stop_event

    def run(self):
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, VIDEO_FPS)
        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            ts = time.monotonic()
            _q_put_drop(self.video_q, (ts, frame))
        cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# Audio capture (sounddevice InputStream callback)
# ─────────────────────────────────────────────────────────────────────────────

class AudioCapture:
    def __init__(self, audio_q: queue.Queue, device=None, blocksize: int = 1600):
        self._audio_q = audio_q
        self._stream  = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=blocksize, device=device, callback=self._callback)

    def _callback(self, indata, frames, time_info, status):
        _q_put_drop(self._audio_q, (time.monotonic(), indata[:, 0].copy()))

    def start(self):  self._stream.start()
    def stop(self):   self._stream.stop(); self._stream.close()


# ─────────────────────────────────────────────────────────────────────────────
# Video processing thread
# ─────────────────────────────────────────────────────────────────────────────

class VideoProcessingThread(threading.Thread):
    """
    Reads raw frames, runs FaceTracker → SpeakerSelector → MouthROIExtractor,
    emits (timestamp, patch_or_None) to patch_q.
    """

    def __init__(self, video_q, patch_q, face_tracker: FaceTracker,
                 speaker_sel: SpeakerSelector, mouth_extractor: MouthROIExtractor,
                 stop_event, show_preview: bool = False, preview_q=None,
                 passthrough: bool = False):
        super().__init__(daemon=True)
        self.video_q         = video_q
        self.patch_q         = patch_q
        self.face_tracker    = face_tracker
        self.speaker_sel     = speaker_sel
        self.mouth_extractor = mouth_extractor
        self.stop_event      = stop_event
        self.show_preview    = show_preview
        self.preview_q       = preview_q
        self.passthrough     = passthrough

    def run(self):
        while not self.stop_event.is_set():
            try:
                ts, frame = self.video_q.get(timeout=0.1)
            except queue.Empty:
                continue

            # In passthrough mode skip all face-tracking overhead — just forward frames
            if self.passthrough:
                if self.show_preview and self.preview_q is not None:
                    _q_put_drop(self.preview_q, frame)
                _q_put_drop(self.patch_q, (ts, None))
                continue

            h, w  = frame.shape[:2]
            faces = self.face_tracker.update(frame, self.speaker_sel.current_slot)
            slot  = self.speaker_sel.select(faces, w, h, self.mouth_extractor)

            patch  = None
            if slot >= 0 and slot < len(faces):
                face  = faces[slot]
                patch = self.mouth_extractor.extract_frame(
                    face["face_crop_bgr"], face["landmarks"])

                if self.show_preview and self.preview_q is not None:
                    preview = frame.copy()
                    box     = face["box"]
                    x1, y1  = int(box[0]), int(box[1])
                    x2, y2  = int(box[2]), int(box[3])
                    cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(preview, "Primary", (x1, max(0, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    _q_put_drop(self.preview_q, preview)
            elif self.show_preview and self.preview_q is not None:
                _q_put_drop(self.preview_q, frame)

            _q_put_drop(self.patch_q, (ts, patch))


# ─────────────────────────────────────────────────────────────────────────────
# Inference thread
# ─────────────────────────────────────────────────────────────────────────────

class InferenceThread(threading.Thread):
    """
    Buffers audio and mouth patches, runs CTCNet every hop_sec seconds,
    reconstructs output via Hann-windowed overlap-add.
    """

    def __init__(self, audio_q, patch_q, output_q, model: ModelBundle,
                 stop_event, window_sec: float = 3.0, hop_sec: float = 1.0,
                 passthrough: bool = False):
        super().__init__(daemon=True)
        self.audio_q    = audio_q
        self.patch_q    = patch_q
        self.output_q   = output_q
        self.model      = model
        self.stop_event = stop_event
        self.win_sam    = int(window_sec * SAMPLE_RATE)
        self.hop_sam    = int(hop_sec    * SAMPLE_RATE)
        self.win_fr     = int(window_sec * VIDEO_FPS)
        self.passthrough = passthrough
        self._audio_buf = np.zeros(0, dtype=np.float32)
        self._patch_buf = deque()   # (timestamp, patch_or_None)
        self._oa        = OverlapAddBuffer(self.win_sam, self.hop_sam)

    def run(self):
        if self.passthrough:
            # Direct passthrough: bypass OLA entirely, forward audio with minimal latency
            while not self.stop_event.is_set():
                try:
                    _, samples = self.audio_q.get(timeout=0.05)
                    _q_put_drop(self.output_q, samples)
                except queue.Empty:
                    continue
            return

        while not self.stop_event.is_set():
            self._drain_audio()
            self._drain_patches()

            if len(self._audio_buf) < self.win_sam:
                time.sleep(0.01)
                continue

            # Take next window, advance by one hop
            audio_window         = self._audio_buf[:self.win_sam].copy()
            self._audio_buf      = self._audio_buf[self.hop_sam:]

            mouth_roi = self._build_mouth_roi()
            if mouth_roi is None:
                self._oa.add_chunk(np.zeros(self.win_sam, dtype=np.float32))
            else:
                try:
                    separated = self.model.separate(audio_window, mouth_roi)
                except Exception as e:
                    print(f"[Inference] model error: {e}")
                    separated = np.zeros(self.win_sam, dtype=np.float32)
                self._oa.add_chunk(separated)

            _q_put_drop(self.output_q, self._oa.read_hop())

    def _drain_audio(self):
        while True:
            try:
                _, samples = self.audio_q.get_nowait()
                self._audio_buf = np.concatenate([self._audio_buf, samples])
            except queue.Empty:
                break
        # Cap buffer to avoid unbounded memory growth
        cap = self.win_sam * 4
        if len(self._audio_buf) > cap:
            self._audio_buf = self._audio_buf[-cap:]

    def _drain_patches(self):
        while True:
            try:
                self._patch_buf.append(self.patch_q.get_nowait())
            except queue.Empty:
                break
        # Keep only recent patches
        cap = self.win_fr * 4
        while len(self._patch_buf) > cap:
            self._patch_buf.popleft()

    def _build_mouth_roi(self) -> np.ndarray | None:
        """Returns uint8 [win_fr, 96, 96] from the most recent valid patches, or None."""
        valid = [p for _, p in self._patch_buf if p is not None]
        if len(valid) < self.win_fr // 2:
            return None
        if len(valid) >= self.win_fr:
            valid = valid[-self.win_fr:]
        else:
            # Pad by repeating the last available patch
            while len(valid) < self.win_fr:
                valid.append(valid[-1])
        return np.stack(valid, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Audio output player (sounddevice OutputStream callback)
# ─────────────────────────────────────────────────────────────────────────────

class OutputPlayer:
    def __init__(self, output_q: queue.Queue, device=None, blocksize: int = 1024):
        self._output_q = output_q
        self._residual = np.zeros(0, dtype=np.float32)
        self._stream   = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=blocksize, device=device, callback=self._callback)

    def _callback(self, outdata, frames, time_info, status):
        buf = np.zeros(frames, dtype=np.float32)
        pos = 0
        if len(self._residual) > 0:
            take = min(len(self._residual), frames)
            buf[:take] = self._residual[:take]
            self._residual = self._residual[take:]
            pos = take
        while pos < frames:
            try:
                chunk = self._output_q.get_nowait()
            except queue.Empty:
                break
            take = min(len(chunk), frames - pos)
            buf[pos:pos + take] = chunk[:take]
            if take < len(chunk):
                self._residual = np.concatenate([self._residual, chunk[take:]])
            pos += take
        outdata[:, 0] = buf

    def start(self):  self._stream.start()
    def stop(self):   self._stream.stop(); self._stream.close()


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _q_put_drop(q: queue.Queue, item):
    """Non-blocking put; drops the oldest item if queue is full."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(item)


# ─────────────────────────────────────────────────────────────────────────────
# CLI and entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Real-time AV speech separation demo")
    p.add_argument("-c", "--conf_dir",
        default="local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml",
        help="Path to model config YAML")
    p.add_argument("--model_path",
        default="pretrained_model/vox2_best_model.pt",
        help="Path to pretrained checkpoint")
    p.add_argument("--mean_face",
        default="utils/20words_mean_face.npy",
        help="Path to mean face landmarks npy file")
    p.add_argument("--camera_id",      type=int,   default=0,
        help="Webcam device index")
    p.add_argument("--mic_device",     type=int,   default=None,
        help="sounddevice microphone index (default: system default)")
    p.add_argument("--out_device",     type=int,   default=None,
        help="sounddevice output device index")
    p.add_argument("--detect_every_n", type=int,   default=8,
        help="Run MTCNN face detection every N frames")
    p.add_argument("--max_faces",      type=int,   default=2,
        help="Max faces to track (keeps closest to center); bounds landmark detection cost")
    p.add_argument("--silence_sec",   type=float, default=2.0,
        help="Seconds of primary-speaker silence before triggering re-selection")
    p.add_argument("--silence_threshold", type=float, default=0.5,
        help="Lip-activity std threshold below which primary is considered silent")
    p.add_argument("--window_sec",     type=float, default=3.0,
        help="CTCNet processing window length in seconds")
    p.add_argument("--hop_sec",        type=float, default=1.0,
        help="Inference hop size in seconds (output latency ≈ window_sec)")
    p.add_argument("--switch_threshold", type=float, default=0.15,
        help="Score gap required for a challenger to start overtaking the primary speaker")
    p.add_argument("--min_switch_sec", type=float, default=3.0,
        help="Seconds challenger must continuously outscore incumbent before switching")
    p.add_argument("--show_preview", action="store_true",
        help="Show webcam window with face-box overlay (press q to quit)")
    p.add_argument("--no_playback", action="store_true",
        help="Suppress audio output (useful when piping to ASR)")
    p.add_argument("--passthrough", action="store_true",
        help="Output raw mixed audio without separation (bypass CTCNet)")
    p.add_argument("--list_devices", action="store_true",
        help="Print available audio devices and exit")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] Device: {device}")
    print(f"[main] Loading models from {args.model_path} ...")
    model_bundle = ModelBundle(args.conf_dir, args.model_path, device)
    print("[main] Models loaded. Starting capture threads.")

    stop_event = threading.Event()
    audio_q    = queue.Queue(maxsize=500)
    video_q    = queue.Queue(maxsize=300)
    patch_q    = queue.Queue(maxsize=300)
    output_q   = queue.Queue(maxsize=20)
    preview_q  = queue.Queue(maxsize=5) if args.show_preview else None

    face_tracker    = FaceTracker(device, detect_every_n=args.detect_every_n,
                                  max_faces=args.max_faces,
                                  silence_sec=args.silence_sec,
                                  silence_threshold=args.silence_threshold)
    speaker_sel     = SpeakerSelector(
        switch_threshold=args.switch_threshold,
        min_switch_sec=args.min_switch_sec)
    mouth_extractor = MouthROIExtractor(args.mean_face)

    video_thread = VideoThread(args.camera_id, video_q, stop_event)
    audio_cap    = AudioCapture(audio_q, device=args.mic_device)
    vproc_thread = VideoProcessingThread(
        video_q, patch_q, face_tracker, speaker_sel, mouth_extractor,
        stop_event, show_preview=args.show_preview, preview_q=preview_q,
        passthrough=args.passthrough)
    inf_thread   = InferenceThread(
        audio_q, patch_q, output_q, model_bundle, stop_event,
        window_sec=args.window_sec, hop_sec=args.hop_sec,
        passthrough=args.passthrough)

    player = None
    if not args.no_playback:
        player = OutputPlayer(output_q, device=args.out_device)
        player.start()

    video_thread.start()
    vproc_thread.start()
    inf_thread.start()
    audio_cap.start()

    print(f"[main] Running — window={args.window_sec}s  hop={args.hop_sec}s  "
          f"latency≈{args.window_sec}s. Press Ctrl+C to stop.")

    try:
        while True:
            if args.show_preview and preview_q is not None:
                try:
                    frame = preview_q.get(timeout=0.05)
                    cv2.imshow("CTCNet Real-Time Demo", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except queue.Empty:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        print("[main] Stopping...")
        stop_event.set()
        inf_thread.join(timeout=5)
        audio_cap.stop()
        if player:
            player.stop()
        if args.show_preview:
            cv2.destroyAllWindows()
        print("[main] Done.")


if __name__ == "__main__":
    main()
