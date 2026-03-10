import argparse
import json
import shutil
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Batch offline inference from a jsonl manifest")
    parser.add_argument(
        "--jsonl_path",
        required=True,
        help="Path to the jsonl manifest with video_path and audio_path fields",
    )
    parser.add_argument(
        "-c",
        "--conf_dir",
        default="local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml",
        help="Config file path",
    )
    parser.add_argument(
        "--output_root",
        default="outputs/offline",
        help="Root directory for all offline outputs",
    )
    parser.add_argument(
        "--num_speakers",
        type=int,
        default=2,
        help="Number of speakers to separate",
    )
    parser.add_argument(
        "--model_path",
        default="pretrained_model/vox2_best_model.pt",
        help="Path to the pretrained checkpoint file",
    )
    parser.add_argument(
        "--scalar_face_detection",
        default="1.5",
        help="Face detection scale factor",
    )
    parser.add_argument(
        "--detect_every_N_frame",
        default="8",
        help="Run face detection every N frames",
    )
    return parser.parse_args()


def load_manifest(jsonl_path: Path):
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            video_path = item.get("video_path")
            audio_path = item.get("audio_path")
            if not video_path or not audio_path:
                raise ValueError(
                    f"Invalid jsonl line {line_no}: expected video_path and audio_path"
                )
            yield video_path, audio_path


def main():
    args = parse_args()
    jsonl_path = Path(args.jsonl_path)
    output_root = Path(args.output_root)
    script_path = Path(__file__).with_name("run_offline_demo.sh")

    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
    if not script_path.is_file():
        raise FileNotFoundError(f"Single-sample script not found: {script_path}")

    bash_path = shutil.which("bash")
    if bash_path is None:
        raise RuntimeError("bash not found in PATH")

    manifest_name = jsonl_path.stem
    for video_path, audio_path in load_manifest(jsonl_path):
        sample_name = Path(video_path).stem
        sample_output_dir = output_root / manifest_name / sample_name
        cmd = [
            bash_path,
            str(script_path),
            "--conf_dir",
            args.conf_dir,
            "--video_path",
            video_path,
            "--audio_path",
            audio_path,
            "--output_dir",
            str(sample_output_dir),
            "--num_speakers",
            str(args.num_speakers),
            "--model_path",
            args.model_path,
            "--scalar_face_detection",
            str(args.scalar_face_detection),
            "--detect_every_N_frame",
            str(args.detect_every_N_frame),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
