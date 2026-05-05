#!/bin/bash
# ================================================================
#  MusePose 통합 파이프라인
#  ── 수정이 필요한 부분은 아래 [설정] 섹션뿐입니다 ──
# ================================================================

# ───────────── [설정] 여기만 수정하세요 ─────────────

# 내 얼굴 사진 경로
REF_IMAGE="assets/images/user_ref.jpg"

# ── 영상 소스 모드 선택 ──
# "local"   → 아래 LOCAL_VIDEO 경로의 저장된 영상을 사용
# "youtube" → 아래 YOUTUBE_URL에서 영상을 다운로드해 사용
SOURCE_MODE="local"

# [local 모드] 사용할 로컬 영상 파일 경로
LOCAL_VIDEO="assets/videos/yt_tJTZ5LArZJI_s3_d10.mp4"

# [youtube 모드] 유튜브 링크
YOUTUBE_URL="https://youtube.com/shorts/tJTZ5LArZJI?si=AXDN_DNuukzF43pa"

# [youtube 모드] 원하는 구간 (초 단위)
START_SEC=3        # 시작 시간 (예: 30 → 30초부터)
DURATION_SEC=10    # 길이 (예: 10 → 10초치만 처리)

# MusePose 해상도 (보통 512 그대로 두면 됨)
WIDTH=512
HEIGHT=512

# 인물 크기 배율 조절 (1.0 = 기본값)
# 결과물 인물이 너무 크게 확대되면 0.7~0.9 로 줄여보세요
# 결과물 인물이 너무 작으면 1.1~1.3 으로 키워보세요
SCALE_ADJUST=1.0

# 얼굴 후처리 적용 여부 (1=적용, 0=스킵)
APPLY_FACESWAP=1

# 손 복원 적용 여부 (1=적용, 0=스킵)
APPLY_HANDRESTORE=1

# ────────────────────────────────────────────────────

set -e
cd "$(dirname "$0")"

TOTAL_STEPS=4
[ "$APPLY_HANDRESTORE" = "1" ] && TOTAL_STEPS=$((TOTAL_STEPS+1))

# ─── 소스 모드에 따라 포즈 영상 결정 ───
if [ "$SOURCE_MODE" = "local" ]; then
    # ── 로컬 영상 모드 ──
    if [ ! -f "$LOCAL_VIDEO" ]; then
        echo "[오류] 로컬 영상 파일을 찾을 수 없습니다: $LOCAL_VIDEO"
        exit 1
    fi
    POSE_VIDEO="$LOCAL_VIDEO"
    TOTAL_STEPS=3

    echo "================================================="
    echo "  MusePose 통합 파이프라인 (로컬 영상 모드)"
    echo "  참조 이미지: $REF_IMAGE"
    echo "  포즈 영상:   $POSE_VIDEO"
    echo "================================================="

elif [ "$SOURCE_MODE" = "youtube" ]; then
    # ── 유튜브 모드 ──
    if ! command -v yt-dlp &> /dev/null; then
        echo "[오류] yt-dlp가 없습니다. 설치 중..."
        pip install yt-dlp -q
    fi

    echo "================================================="
    echo "  MusePose 통합 파이프라인 (유튜브 모드)"
    echo "  참조 이미지: $REF_IMAGE"
    echo "  유튜브 URL:  $YOUTUBE_URL"
    echo "  구간:        ${START_SEC}초부터 ${DURATION_SEC}초 동안"
    echo "================================================="

    # 1. 유튜브 다운로드
    echo ""
    echo "  [1/$TOTAL_STEPS] 유튜브 영상 다운로드 중..."

    VIDEO_ID=$(yt-dlp --get-id "$YOUTUBE_URL" 2>/dev/null | head -1)
    [ -z "$VIDEO_ID" ] && VIDEO_ID="yt_$(date +%Y%m%d_%H%M%S)"

    RAW_PATH="./assets/videos/.yt_raw_${VIDEO_ID}.mp4"
    TRIMMED_PATH="./assets/videos/yt_${VIDEO_ID}_s${START_SEC}_d${DURATION_SEC}.mp4"

    EXISTING=$(find "./assets/videos" -name ".yt_raw_${VIDEO_ID}.mp4" -o -name ".yt_raw_${VIDEO_ID}.f*.mp4" 2>/dev/null | grep -E '\.mp4$' | head -1)

    if [ -n "$EXISTING" ]; then
        RAW_PATH="$EXISTING"
        echo "  → 캐시 재사용: $RAW_PATH"
    else
        yt-dlp \
            -f "bestvideo[ext=mp4][height<=1080]/best[ext=mp4]" \
            -o "$RAW_PATH" \
            "$YOUTUBE_URL"
        ACTUAL=$(find "./assets/videos" -name ".yt_raw_${VIDEO_ID}*.mp4" 2>/dev/null | head -1)
        [ -n "$ACTUAL" ] && RAW_PATH="$ACTUAL"
        echo "  → 다운로드 완료: $RAW_PATH"
    fi

    # 2. 구간 자르기
    echo ""
    echo "  [2/$TOTAL_STEPS] 구간 자르기 (${START_SEC}초 ~ $((START_SEC + DURATION_SEC))초)..."

    python3 - <<PYEOF
import imageio

reader = imageio.get_reader("$RAW_PATH")
meta = reader.get_meta_data()
fps = meta.get('fps', 24)

start_frame = int(${START_SEC} * fps)
end_frame   = start_frame + int(${DURATION_SEC} * fps)

writer = imageio.get_writer(
    "$TRIMMED_PATH",
    fps=fps,
    codec='libx264',
    macro_block_size=None,
    pixelformat='yuv420p',
    ffmpeg_params=["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
)

count = 0
for i, frame in enumerate(reader):
    if i < start_frame:
        continue
    if i >= end_frame:
        break
    writer.append_data(frame)
    count += 1

writer.close()
print(f"  → 저장 완료: $TRIMMED_PATH  ({count}프레임 / {count/fps:.1f}초)")
PYEOF

    POSE_VIDEO="$TRIMMED_PATH"

else
    echo "[오류] SOURCE_MODE는 'local' 또는 'youtube'만 가능합니다."
    exit 1
fi

# ─── MusePose 실행 ───
STEP_MUSEPOSE=2
[ "$SOURCE_MODE" = "youtube" ] && STEP_MUSEPOSE=3

echo ""
echo "================================================="
echo "  [$STEP_MUSEPOSE/$TOTAL_STEPS] MusePose 파이프라인 실행"
echo "================================================="
bash run_musepose.sh "$REF_IMAGE" "$POSE_VIDEO" -W $WIDTH -H $HEIGHT

# ─── 얼굴 후처리 (Inswapper + CodeFormer + 4K) ───
if [ "$APPLY_FACESWAP" = "1" ]; then
    STEP_FACESWAP=3
    [ "$SOURCE_MODE" = "youtube" ] && STEP_FACESWAP=4

    echo ""
    echo "================================================="
    echo "  [$STEP_FACESWAP/$TOTAL_STEPS] 얼굴 후처리 (Inswapper + CodeFormer + 4K)"
    echo "================================================="

    LATEST_VIDEO=$(find output/ -name "*.mp4" \
        ! -name "*INSWAP*" ! -name "*__*" \
        -printf "%T@ %p\n" 2>/dev/null \
        | sort -rn | head -1 | awk '{print $2}')

    if [ -z "$LATEST_VIDEO" ]; then
        echo "  [경고] output 폴더에서 생성된 영상을 찾지 못했습니다. 후처리를 건너뜁니다."
        exit 0
    fi

    FACESWAP_OUT="${LATEST_VIDEO%.mp4}_INSWAP_4K.mp4"

    echo "  대상: $LATEST_VIDEO"
    echo "  저장: $FACESWAP_OUT"

    python3 postprocess_inswapper.py \
        --video "$LATEST_VIDEO" \
        --ref_image "$REF_IMAGE" \
        --output "$FACESWAP_OUT" \
        --bg_upscale \
        --fidelity 0.5 \
        --match_luma

    echo ""
    echo "================================================="
    echo "  ✅ 얼굴 후처리 완료!"
    echo "  출력물: $FACESWAP_OUT"
    echo "================================================="
else
    echo ""
    echo "  ✅ 얼굴 후처리 스킵됨"
    # FACESWAP_OUT 미설정 시 최신 RAW 영상 사용
    FACESWAP_OUT=$(find output/ -name "*.mp4" \
        ! -name "*INSWAP*" ! -name "*__*" ! -name "*HANDS*" \
        -printf "%T@ %p\n" 2>/dev/null \
        | sort -rn | head -1 | awk '{print $2}')
fi

# ─── 손 복원 (3-Track Triage) ───
if [ "$APPLY_HANDRESTORE" = "1" ] && [ -n "$FACESWAP_OUT" ]; then
    STEP_HAND=$TOTAL_STEPS

    echo ""
    echo "================================================="
    echo "  [$STEP_HAND/$TOTAL_STEPS] 손 복원 (3-Track: RealESRGAN / EMA / TPS)"
    echo "================================================="

    HAND_OUT="${FACESWAP_OUT%.mp4}_HANDS.mp4"
    echo "  대상: $FACESWAP_OUT"
    echo "  저장: $HAND_OUT"

    python3 postprocess_hand_restore.py \
        --video "$FACESWAP_OUT" \
        --ref_image "$REF_IMAGE" \
        --output "$HAND_OUT"

    echo ""
    echo "================================================="
    echo "  ✅ 최종 완료!"
    echo "  최종 출력물: $HAND_OUT"
    echo "================================================="
elif [ "$APPLY_HANDRESTORE" = "0" ]; then
    echo ""
    echo "================================================="
    echo "  ✅ 완료! (손 복원 스킵됨)"
    echo "  최종 출력물: $FACESWAP_OUT"
    echo "================================================="
fi
