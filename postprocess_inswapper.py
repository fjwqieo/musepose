import sys
import os
import cv2
import argparse
import imageio
from tqdm import tqdm
import numpy as np
import torch

CODEFORMER_PATH = '/home/hss9103/CodeFormer'
if CODEFORMER_PATH not in sys.path:
    sys.path.insert(0, CODEFORMER_PATH)

_original_load = torch.load
def _safe_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _safe_load

from basicsr.utils.registry import ARCH_REGISTRY
from facelib.utils.face_restoration_helper import FaceRestoreHelper
from basicsr.utils.download_util import load_file_from_url
import insightface
from insightface.app import FaceAnalysis

def load_codeformer(device):
    weight_path = os.path.join(CODEFORMER_PATH, 'weights/CodeFormer/codeformer.pth')
    if not os.path.exists(weight_path):
        url = 'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth'
        load_file_from_url(url=url, model_dir=os.path.dirname(weight_path), progress=True, file_name=None)
    net = ARCH_REGISTRY.get('CodeFormer')(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=['32', '64', '128', '256']).to(device)
    ckpt = torch.load(weight_path, map_location=device)['params_ema']
    net.load_state_dict(ckpt)
    net.eval()
    return net

def set_realesrgan(device):
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils.realesrgan_utils import RealESRGANer
    use_half = False
    if torch.cuda.is_available():
        use_half = True
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
    upsampler = RealESRGANer(
        scale=2,
        model_path="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/RealESRGAN_x2plus.pth",
        model=model,
        tile=400,
        tile_pad=40,
        pre_pad=0,
        half=use_half,
        device=device
    )
    return upsampler

def process_video(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("Loading InsightFace FaceAnalysis...")
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=0 if device.type == 'cuda' else -1, det_size=(640, 640))
    
    print("Loading INSwapper...")
    swapper_path = './pretrained_weights/inswapper_128.onnx'
    if not os.path.exists(swapper_path):
        raise FileNotFoundError(f"Inswapper model not found at {swapper_path}")
    swapper = insightface.model_zoo.get_model(swapper_path, download=False, download_zip=False)

    ref_bgr = cv2.imread(args.ref_image)
    if ref_bgr is None:
        raise ValueError("Cannot load reference image")
    ref_faces = app.get(ref_bgr)
    if not ref_faces:
        app.prepare(ctx_id=0 if device.type == 'cuda' else -1, det_size=(1024, 1024))
        ref_faces = app.get(ref_bgr)
    if not ref_faces:
        raise ValueError("No face detected in reference image")
    
    ref_faces = sorted(ref_faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
    ref_face = ref_faces[0]

    print("Loading CodeFormer & RealESRGAN...")
    codeformer_net = load_codeformer(device)
    bg_upsampler = set_realesrgan(device) if args.bg_upscale else None
    upscale_factor = 2 if args.bg_upscale else 1
    
    face_helper = FaceRestoreHelper(
        upscale_factor=upscale_factor, face_size=512, crop_ratio=(1, 1),
        det_model='retinaface_resnet50', save_ext='png',
        use_parse=True, device=device
    )

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = imageio.get_writer(
        args.output, 
        fps=fps, 
        codec='libx264', 
        macro_block_size=None,
        pixelformat='yuv420p',
        ffmpeg_params=[
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709"
        ]
    )

    print(f"DeepFaceSwapping {total} frames (CodeFormer fidelity={args.fidelity})...")
    app.prepare(ctx_id=0 if device.type == 'cuda' else -1, det_size=(640, 640))

    def bbox_iou(a, b):
        """두 bbox(x1,y1,x2,y2)의 IoU 계산"""
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        ix1,iy1 = max(ax1,bx1), max(ay1,by1)
        ix2,iy2 = min(ax2,bx2), min(ay2,by2)
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / ua if ua > 0 else 0.0

    def pick_target_face(faces, frame_w, frame_h, anchor_bbox=None):
        """IoU 기반 앵커 추적. 앵커 없으면 화면 중앙에 가장 가까운 얼굴 선택"""
        if not faces:
            return None
        if anchor_bbox is not None:
            # 이전 프레임 위치와 가장 많이 겹치는 얼굴 선택
            best, best_iou = None, -1
            for f in faces:
                iou = bbox_iou(anchor_bbox, f.bbox)
                if iou > best_iou:
                    best_iou, best = iou, f
            # IoU가 0이어도(잠깐 화면 밖) 가장 가까운 걸 선택
            return best
        else:
            # 첫 프레임: 화면 중앙에 가장 가까운 얼굴
            cx, cy = frame_w / 2, frame_h / 2
            def center_dist(f):
                bx = (f.bbox[0]+f.bbox[2]) / 2
                by = (f.bbox[1]+f.bbox[3]) / 2
                return (bx-cx)**2 + (by-cy)**2
            return min(faces, key=center_dist)

    anchor_bbox = None  # 첫 프레임은 None → 중앙 기준으로 초기화

    for _ in tqdm(range(total)):
        ret, frame = cap.read()
        if not ret:
            break

        if args.gen_only:
            gen_w = w // 3
            gen_frame = frame[:, w - gen_w:].copy()
        else:
            gen_frame = frame.copy()

        target_faces = app.get(gen_frame)
        if target_faces:
            target_face = pick_target_face(target_faces, w, h, anchor_bbox)
            anchor_bbox = target_face.bbox  # 다음 프레임의 앵커로 저장
            
            # DeepFaceSwap (Inswapper automatically renders at correct 3D pose)
            swapped_frame = swapper.get(gen_frame, target_face, ref_face, paste_back=True)
            
            try:
                face_helper.clean_all()
                face_helper.read_image(swapped_frame)
                face_helper.get_face_landmarks_5(only_center_face=True, resize=640)
                face_helper.align_warp_face()
                
                if len(face_helper.cropped_faces) > 0:
                    cropped = face_helper.cropped_faces[0]
                    cropped_t = (torch.from_numpy(cropped.transpose(2, 0, 1)) / 255.0).unsqueeze(0).to(device)
                    cropped_t = cropped_t * 2 - 1

                    with torch.no_grad():
                        out = codeformer_net(cropped_t, w=args.fidelity, adain=True)[0]
                        out = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
                        out = ((out + 1) / 2 * 255).clip(0, 255).astype(np.uint8)

                    face_helper.add_restored_face(out)
                    face_helper.get_inverse_affine(None)
                    
                    bg_img = bg_upsampler.enhance(swapped_frame, outscale=2)[0] if args.bg_upscale else None
                    restored_img = face_helper.paste_faces_to_input_image(upsample_img=bg_img)
                    if restored_img is not None:
                        restored = restored_img
                    else:
                        restored = bg_img if bg_img is not None else swapped_frame
                else:
                    bg_img = bg_upsampler.enhance(swapped_frame, outscale=2)[0] if args.bg_upscale else None
                    restored = bg_img if bg_img is not None else swapped_frame
            except Exception as e:
                print(f"CodeFormer err: {e}")
                bg_img = bg_upsampler.enhance(swapped_frame, outscale=2)[0] if args.bg_upscale else None
                restored = bg_img if bg_img is not None else swapped_frame
        else:
            bg_img = bg_upsampler.enhance(gen_frame, outscale=2)[0] if args.bg_upscale else None
            restored = bg_img if bg_img is not None else gen_frame

        if getattr(args, 'match_luma', True):
            # Match the brightness (Mean L of LAB) without changing contrast (Std)
            lab_gen = cv2.cvtColor(gen_frame, cv2.COLOR_BGR2LAB)
            lab_rest = cv2.cvtColor(restored, cv2.COLOR_BGR2LAB)
            l_gen = lab_gen[:,:,0].astype(np.float32)
            l_rest = lab_rest[:,:,0].astype(np.float32)
            
            mean_rest = np.mean(l_rest)
            mean_gen = np.mean(l_gen)
            
            # Shift the brightness dynamically
            l_rest = np.clip(l_rest - mean_rest + mean_gen, 0, 255).astype(np.uint8)
            lab_rest[:,:,0] = l_rest
            restored = cv2.cvtColor(lab_rest, cv2.COLOR_LAB2BGR)

        if args.gen_only:
            frame[:, w - gen_w:] = restored
            restored_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
            
        writer.append_data(restored_rgb)

    cap.release()
    writer.close()
    print(f"Saved to: {args.output}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--ref_image', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--fidelity', type=float, default=0.5, help="0~1 (Lower=Sharper Hallucination, Higher=Softer Fidelity)")
    p.add_argument('--gen_only', action='store_true')
    p.add_argument('--bg_upscale', action='store_true', help="Use RealESRGAN to 2x upscale the whole video background")
    p.add_argument('--match_luma', action='store_true', default=True, help="Match the output brightness exactly to the original frame")
    args = p.parse_args()
    process_video(args)
