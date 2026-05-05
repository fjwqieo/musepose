#!/usr/bin/env python3
import sys, os, cv2, torch, imageio, argparse
import numpy as np
import mediapipe as mp
from diffusers import StableDiffusionImg2ImgPipeline
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image
from tqdm import tqdm

def create_mask(size, feather_amount):
    """중앙은 1, 외곽은 0으로 부드럽게 떨어지는 마스크 생성"""
    mask = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    radius = size // 2 - feather_amount
    cv2.circle(mask, (center, center), radius, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (feather_amount*2+1, feather_amount*2+1), 0)
    return mask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--ref_image", required=True, help="Not directly used in SD approach but kept for arg compatibility") 
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = "cuda"
    print("Loading Stable Diffusion Pipeline...")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    print("Loading MediaPipe Hand Detector...")
    hand_model_path = os.path.expanduser("~/hand_landmarker.task")
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hand_model_path),
        num_hands=2, min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3, min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.IMAGE
    )
    detector = mp_vision.HandLandmarker.create_from_options(opts)

    reader = imageio.get_reader(args.video)
    meta = reader.get_meta_data()
    fps = meta.get('fps', 24)
    total_frames = reader.count_frames()

    writer = imageio.get_writer(
        args.output, fps=fps, codec='libx264',
        macro_block_size=None, pixelformat='yuv420p'
    )

    pad_ratio = 1.0 # 100% 여백
    mask_512 = create_mask(512, 50)
    mask_3d = np.stack([mask_512]*3, axis=-1)

    prev_hands = [] # 이전 프레임 손의 중심점과 결과 이미지를 기록

    print(f"Starting frame processing (Total: {total_frames})...")
    for i, frame in enumerate(tqdm(reader, total=total_frames, desc="SD Hand Restore")):
        fh, fw = frame.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = detector.detect(mp_img)
        
        out_frame = frame.copy().astype(np.float32)
        new_prev_hands = []

        if result.hand_landmarks:
            for lm_list in result.hand_landmarks:
                kps = np.array([[l.x*fw, l.y*fh] for l in lm_list])
                x1, y1 = np.min(kps, axis=0).astype(int)
                x2, y2 = np.max(kps, axis=0).astype(int)
                cx, cy = (x1+x2)//2, (y1+y2)//2
                w, h = x2-x1, y2-y1
                
                size = int(max(w, h) * (1 + pad_ratio))
                size = max(size, 64)
                
                cx1 = max(0, cx - size//2)
                cy1 = max(0, cy - size//2)
                cx2 = min(fw, cx1 + size)
                cy2 = min(fh, cy1 + size)
                # 경계를 넘었을 때 사이즈 유지
                cx1 = max(0, cx2 - size)
                cy1 = max(0, cy2 - size)
                
                crop = frame[cy1:cy2, cx1:cx2]
                if crop.shape[0] < 10 or crop.shape[1] < 10:
                    continue
                    
                crop_512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LANCZOS4)
                pil_crop = Image.fromarray(crop_512)
                
                # SD Img2Img (강도 0.35로 원본 텍스처 보존 + 피부/디테일 새로 생성)
                gen_pil = pipe(
                    prompt="photorealistic perfect human hand, 8k resolution, highly detailed, sharp rendering",
                    negative_prompt="mutated, extra fingers, malformed, fuzzy, ugly, distorted, deformed, extra limbs",
                    image=pil_crop,
                    strength=0.35,
                    guidance_scale=7.5,
                    num_inference_steps=20
                ).images[0]
                
                gen_cv = np.array(gen_pil).astype(np.float32)
                
                # EMA (프레임 간 깜빡임 방지용 가중치 블렌딩)
                best_match = None
                best_dist = 100
                for ph in prev_hands:
                    dist = np.hypot(ph['center'][0]-cx, ph['center'][1]-cy)
                    if dist < best_dist:
                        best_dist = dist
                        best_match = ph
                
                if best_match is not None:
                    # 새로운 생성 결과 80% + 이전 결과 20%
                    gen_cv = gen_cv * 0.8 + best_match['img_512'].astype(np.float32) * 0.2
                
                new_prev_hands.append({"center": (cx,cy), "img_512": gen_cv})
                
                # 원본 크롭과 마스크 합체 후 다시 축소 (테두리 부드럽게)
                gen_cv_blended = gen_cv * mask_3d + crop_512.astype(np.float32) * (1 - mask_3d)
                gen_restored_small = cv2.resize(gen_cv_blended, (cx2-cx1, cy2-cy1), interpolation=cv2.INTER_AREA)
                
                out_frame[cy1:cy2, cx1:cx2] = gen_restored_small

        prev_hands = new_prev_hands
        writer.append_data(out_frame.clip(0,255).astype(np.uint8))

    writer.close()
    print(f"Hand restoration done. Saved to {args.output}")

if __name__ == "__main__":
    main()
