#!/bin/bash

set -euo pipefail

CONF_DIR="local/vox2_10w_conf_64_64_3_adamw_1e-1_blocks16_pretrain_test.yml"
VIDEO_PATH="./test_videos/interview.mp4"
OUTPUT_DIR="outputs/offline/interview"
AUDIO_PATH="./test_videos/interview.wav"
MOUTHROI_DIR=""
NUM_SPEAKERS=2
MODEL_PATH="pretrained_model/vox2_best_model.pt"
SCALAR_FACE_DETECTION="1.5"
DETECT_EVERY_N_FRAME="8"

usage() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -c, --conf_dir PATH       Config file path"
    echo "      --video_path PATH     Input video path for face and mouth preprocessing"
    echo "      --output_dir PATH     Directory for preprocessing and separated outputs"
    echo "      --audio_path PATH     Mixed audio wav path"
    echo "      --mouthroi_dir PATH   Directory containing speaker<N>.npz files"
    echo "      --num_speakers N      Number of speakers to separate"
    echo "      --model_path PATH     Pretrained checkpoint path"
    echo "      --scalar_face_detection FLOAT"
    echo "                            Face detection scale factor"
    echo "      --detect_every_N_frame N"
    echo "                            Run face detection every N frames"
    echo "  -h, --help                Show this help message"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--conf_dir)
            CONF_DIR="$2"
            shift 2
            ;;
        --video_path)
            VIDEO_PATH="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --audio_path)
            AUDIO_PATH="$2"
            shift 2
            ;;
        --mouthroi_dir)
            MOUTHROI_DIR="$2"
            shift 2
            ;;
        --num_speakers)
            NUM_SPEAKERS="$2"
            shift 2
            ;;
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --scalar_face_detection)
            SCALAR_FACE_DETECTION="$2"
            shift 2
            ;;
        --detect_every_N_frame)
            DETECT_EVERY_N_FRAME="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "$MOUTHROI_DIR" ]]; then
    MOUTHROI_DIR="$OUTPUT_DIR/mouthroi"
fi

TMP_VIDEO_PATH="${VIDEO_PATH%.*}25fps.${VIDEO_PATH##*.}"

mkdir -p "$OUTPUT_DIR"

ffmpeg -i "$VIDEO_PATH" -filter:v fps=fps=25 "$TMP_VIDEO_PATH"
mv "$TMP_VIDEO_PATH" "$VIDEO_PATH"
python ./utils/detectFaces.py \
    --video_input_path "$VIDEO_PATH" \
    --output_path "$OUTPUT_DIR/" \
    --number_of_speakers "$NUM_SPEAKERS" \
    --scalar_face_detection "$SCALAR_FACE_DETECTION" \
    --detect_every_N_frame "$DETECT_EVERY_N_FRAME"
python ./utils/crop_mouth_from_video.py \
    --video-direc "$OUTPUT_DIR/faces/" \
    --landmark-direc "$OUTPUT_DIR/landmark/" \
    --save-direc "$MOUTHROI_DIR/" \
    --convert-gray \
    --filename-path "$OUTPUT_DIR/filename_input/$(basename "${VIDEO_PATH%.*}").csv"

python eval_singlevideo_test.py \
    --conf_dir "$CONF_DIR" \
    --audio_path "$AUDIO_PATH" \
    --mouthroi_dir "$MOUTHROI_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --num_speakers "$NUM_SPEAKERS" \
    --model_path "$MODEL_PATH"
