#!/bin/bash
# MusePose 통합 실행 스크립트
# 사용법: ./run_musepose.sh <참조이미지> <포즈영상> [추가옵션]
# 예시:
#   ./run_musepose.sh assets/images/photo.jpg assets/videos/dance.mp4
#   ./run_musepose.sh assets/images/photo.jpg assets/videos/dance.mp4 -W 768 -H 768

set -e
cd "$(dirname "$0")"

REF_IMAGE="$1"
POSE_VIDEO="$2"
shift 2  # 나머지는 test_stage_2.py로 전달

if [ -z "$REF_IMAGE" ] || [ -z "$POSE_VIDEO" ]; then
    echo "사용법: $0 <참조이미지> <포즈영상> [옵션]"
    echo ""
    echo "옵션 (test_stage_2.py에 전달됨):"
    echo "  -W 512         너비 (기본: 512)"
    echo "  -H 512         높이 (기본: 512)"
    echo "  -L 300         최대 프레임 수 (기본: 300)"
    echo "  -S 48          슬라이딩 윈도우 크기 (기본: 48)"
    echo "  -O 4           윈도우 오버랩 (기본: 4)"
    echo "  --cfg 3.5      CFG scale (기본: 3.5)"
    echo "  --steps 20     디노이징 스텝 (기본: 20)"
    echo "  --skip 1       프레임 건너뛰기 (기본: 1, 2배속 샘플)"
    exit 1
fi

IMG_NAME=$(basename "$REF_IMAGE" | sed 's/\.[^.]*$//')
VID_NAME=$(basename "$POSE_VIDEO" | sed 's/\.[^.]*$//')
ALIGN_OUT="./assets/poses/align/img_${IMG_NAME}_video_${VID_NAME}.mp4"

echo "================================================="
echo "  MusePose 실행"
echo "  참조 이미지: $REF_IMAGE"
echo "  포즈 영상:   $POSE_VIDEO"
echo "  (추가 옵션:  $@)"
echo "================================================="

# 1. Pose Alignment (정렬된 포즈가 없으면 실행)
if [ -f "$ALIGN_OUT" ]; then
    echo "[1/2] 정렬된 포즈 재사용: $ALIGN_OUT"
else
    echo "[1/2] 포즈 정렬 시작..."
    python3 pose_align.py \
        --imgfn_refer "$REF_IMAGE" \
        --vidfn "$POSE_VIDEO" \
        --scale_adjust "${SCALE_ADJUST:-1.0}"
    echo "    → 완료: $ALIGN_OUT"
fi

# 2. 임시 config 생성
TMP_CONFIG=$(mktemp /tmp/musepose_config_XXXX.yaml)
cat configs/test_stage_2.yaml | grep -v "^test_cases" | grep -v "^  " > "$TMP_CONFIG"
cat >> "$TMP_CONFIG" << EOF

test_cases:
  "$REF_IMAGE":
    - "$ALIGN_OUT"
EOF

echo "[2/2] 영상 생성 시작..."
python3 test_stage_2.py \
    --config "$TMP_CONFIG" \
    -W 512 -H 512 -L 300 -S 48 -O 4 \
    --cfg 3.5 --steps 20 \
    "$@"

rm -f "$TMP_CONFIG"

echo "================================================="
echo "  완료! 결과물 위치:"
ls -t output/video-*/*/  2>/dev/null | head -10
echo "================================================="
