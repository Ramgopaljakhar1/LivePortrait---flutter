import io
import os
import tempfile
import threading
import base64
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from src.config.argument_config import ArgumentConfig
from src.config.crop_config import CropConfig
from src.config.inference_config import InferenceConfig
from src.gradio_pipeline import GradioPipeline
import torch
torch.set_num_threads(os.cpu_count() or 4)

def _execute_image_retargeting_from_prepared_source(
    self,
    prepared_source,
    input_eye_ratio: float,
    input_lip_ratio: float,
    input_head_pitch_variation: float,
    input_head_yaw_variation: float,
    input_head_roll_variation: float,
    mov_x: float,
    mov_y: float,
    mov_z: float,
    lip_variation_zero: float,
    lip_variation_one: float,
    lip_variation_two: float,
    lip_variation_three: float,
    smile: float,
    wink: float,
    eyebrow: float,
    eyeball_direction_x: float,
    eyeball_direction_y: float,
    flag_stitching_retargeting_input=True,
    flag_do_crop_input_retargeting_image=True,
):
    f_s_user, x_s_user, R_s_user, _, x_s_info, source_lmk_user, crop_M_c2o, mask_ori, img_rgb, *rest = prepared_source
    if len(rest) >= 2:
        source_eye_ratio, source_lip_ratio = rest[-2:]
    else:
        source_eye_ratio = getattr(self, 'source_eye_ratio', 0.0)
        source_lip_ratio = getattr(self, 'source_lip_ratio', 0.0)

    device = self.live_portrait_wrapper.device
    x_s_user = x_s_user.to(device)
    f_s_user = f_s_user.to(device)
    R_s_user = R_s_user.to(device)
    mov_x = torch.tensor(mov_x).to(device)
    mov_y = torch.tensor(mov_y).to(device)
    mov_z = torch.tensor(mov_z).to(device)
    eyeball_direction_x = torch.tensor(eyeball_direction_x).to(device)
    eyeball_direction_y = torch.tensor(eyeball_direction_y).to(device)
    smile = torch.tensor(smile).to(device)
    wink = torch.tensor(wink).to(device)
    eyebrow = torch.tensor(eyebrow).to(device)
    lip_variation_zero = torch.tensor(lip_variation_zero).to(device)
    lip_variation_one = torch.tensor(lip_variation_one).to(device)
    lip_variation_two = torch.tensor(lip_variation_two).to(device)
    lip_variation_three = torch.tensor(lip_variation_three).to(device)

    from src.utils.camera import get_rotation_matrix
    from src.utils.crop import paste_back

    x_d_info_user_pitch = x_s_info['pitch'] + input_head_pitch_variation
    x_d_info_user_yaw = x_s_info['yaw'] + input_head_yaw_variation
    x_d_info_user_roll = x_s_info['roll'] + input_head_roll_variation
    R_d_user = get_rotation_matrix(x_d_info_user_pitch, x_d_info_user_yaw, x_d_info_user_roll)

    x_c_s = x_s_info['kp'].to(device).clone()
    delta_new = x_s_info['exp'].to(device).clone()
    scale_new = x_s_info['scale'].to(device).clone()
    t_new = x_s_info['t'].to(device).clone()
    R_d_new = (R_d_user @ R_s_user.permute(0, 2, 1)) @ R_s_user

    if eyeball_direction_x != 0 or eyeball_direction_y != 0:
        delta_new = self.update_delta_new_eyeball_direction(eyeball_direction_x, eyeball_direction_y, delta_new)
    if smile != 0:
        delta_new = self.update_delta_new_smile(smile, delta_new)
    if wink != 0:
        delta_new = self.update_delta_new_wink(wink, delta_new)
    if eyebrow != 0:
        delta_new = self.update_delta_new_eyebrow(eyebrow, delta_new)
    if lip_variation_zero != 0:
        delta_new = self.update_delta_new_lip_variation_zero(lip_variation_zero, delta_new)
    if lip_variation_one !=  0:
        delta_new = self.update_delta_new_lip_variation_one(lip_variation_one, delta_new)
    if lip_variation_two != 0:
        delta_new = self.update_delta_new_lip_variation_two(lip_variation_two, delta_new)
    if lip_variation_three != 0:
        delta_new = self.update_delta_new_lip_variation_three(lip_variation_three, delta_new)
    if mov_x != 0:
        delta_new = self.update_delta_new_mov_x(-mov_x, delta_new)
    if mov_y !=0 :
        delta_new = self.update_delta_new_mov_y(mov_y, delta_new)

    x_d_new = mov_z * scale_new * (x_c_s @ R_d_new + delta_new) + t_new
    eyes_delta, lip_delta = None, None
    if abs(input_eye_ratio - source_eye_ratio) > 0.05 and input_eye_ratio != source_eye_ratio:
        combined_eye_ratio_tensor = self.live_portrait_wrapper.calc_combined_eye_ratio([[float(input_eye_ratio)]], source_lmk_user)
        eyes_delta = self.live_portrait_wrapper.retarget_eye(x_s_user, combined_eye_ratio_tensor)
    if abs(input_lip_ratio - source_lip_ratio) > 0.05 and input_lip_ratio != source_lip_ratio:
        combined_lip_ratio_tensor = self.live_portrait_wrapper.calc_combined_lip_ratio([[float(input_lip_ratio)]], source_lmk_user)
        lip_delta = self.live_portrait_wrapper.retarget_lip(x_s_user, combined_lip_ratio_tensor)

    x_d_new = x_d_new + (eyes_delta if eyes_delta is not None else 0) + (lip_delta if lip_delta is not None else 0)

    if flag_stitching_retargeting_input:
        x_d_new = self.live_portrait_wrapper.stitching(x_s_user, x_d_new)
    out = self.live_portrait_wrapper.warp_decode(f_s_user, x_s_user, x_d_new)
    out = self.live_portrait_wrapper.parse_output(out['out'])[0]
    if flag_do_crop_input_retargeting_image:
        out_to_ori_blend = paste_back(out, crop_M_c2o, img_rgb, mask_ori)
        return out_to_ori_blend
    return out

GradioPipeline.execute_image_retargeting_from_prepared_source = _execute_image_retargeting_from_prepared_source

ROOT = Path(__file__).resolve().parent
_pipeline = None
_pipeline_lock = threading.RLock()
_prepared_source = None
_prepared_source_hash = None

def _clean_frame(frame: np.ndarray) -> np.ndarray:
    return frame

def _save_h264_video(frames: list[np.ndarray], output_path: str, fps: int = 15) -> None:
    h, w, _ = frames[0].shape
    h = (h // 2) * 2
    w = (w // 2) * 2
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "0",
        "-pix_fmt", "yuv420p",
        output_path
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in frames:
        f_rgb = f
        if f_rgb.shape[1] != w or f_rgb.shape[0] != h:
            f_rgb = cv2.resize(f_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        process.stdin.write(f_rgb.tobytes())
    process.stdin.close()
    process.wait()

def _hash_image_bytes(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _raw_image_response(data: bytes, filename: str) -> Response:
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")
    suffix = Path(filename or "image.jpg").suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        content_type = "image/jpeg"
    elif suffix == ".png":
        content_type = "image/png"
    elif suffix == ".webp":
        content_type = "image/webp"
    else:
        content_type = "application/octet-stream"
    return Response(
        content=data,
        media_type=content_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f"inline; filename=\"{Path(filename).name if filename else 'image'}\"",
        },
    )


def _build_pipeline() -> GradioPipeline:
    use_cpu = not torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (NO GPU)"
    print(f"[SERVER] Device detected: {device_name} (use_cpu={use_cpu})")
    args = ArgumentConfig(
        flag_force_cpu=use_cpu,
        flag_use_half_precision=not use_cpu,
        server_name="127.0.0.1",
        server_port=8891,
    )
    inference_cfg = InferenceConfig(
        flag_force_cpu=use_cpu,
        flag_use_half_precision=not use_cpu,
    )
    crop_cfg = CropConfig(flag_force_cpu=use_cpu)
    return GradioPipeline(inference_cfg=inference_cfg, crop_cfg=crop_cfg, args=args)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = _build_pipeline()
    yield
    _pipeline = None

app = FastAPI(title="HeadMotion LivePortrait API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _controls(action: str, intensity: float) -> dict[str, float]:
    intensity = max(0.0, min(1.0, intensity))
    controls = {
        "input_eye_ratio": 0.0,
        "input_lip_ratio": 0.0,
        "input_head_pitch_variation": 0.0,
        "input_head_yaw_variation": 0.0,
        "input_head_roll_variation": 0.0,
        "mov_x": 0.0,
        "mov_y": 0.0,
        "mov_z": 1.0,
        "lip_variation_zero": 0.0,
        "lip_variation_one": 0.0,
        "lip_variation_two": 0.0,
        "lip_variation_three": 0.0,
        "smile": 0.0,
        "wink": 0.0,
        "eyebrow": 0.0,
        "eyeball_direction_x": 0.0,
        "eyeball_direction_y": 0.0,
    }
    base_action = action.replace("_return", "")
    if base_action == "left":
        controls["input_head_yaw_variation"] = -5.0 * intensity
        controls["eyeball_direction_x"] = -0.2 * intensity
    elif base_action == "right":
        controls["input_head_yaw_variation"] = 5.0 * intensity
        controls["eyeball_direction_x"] = 0.2 * intensity
    elif base_action == "up":
        controls["input_head_pitch_variation"] = -4.5 * intensity
        controls["eyeball_direction_y"] = 0.2 * intensity
    elif base_action == "down":
        controls["input_head_pitch_variation"] = 4.5 * intensity
        controls["eyeball_direction_y"] = -0.2 * intensity
    elif base_action == "smile":
        controls["smile"] = 0.6 * intensity
    elif base_action == "blink":
        controls["input_eye_ratio"] = 0.0
    else:
        raise HTTPException(status_code=400, detail="action must be left, right, up, down, smile, or blink")
    return controls

def _build_action_frames(action: str, intensity: float, source_eye_ratio: float, source_lip_ratio: float) -> list[dict[str, float]]:
    thumbnails = []
    if action in ("left", "right", "up", "down"):
        fractions = [0.0, 0.5, 1.0]
        for fraction in fractions:
            controls = _controls(action, intensity * fraction)
            controls["input_eye_ratio"] = source_eye_ratio
            controls["input_lip_ratio"] = source_lip_ratio
            thumbnails.append(controls)
    elif action in ("left_return", "right_return", "up_return", "down_return"):
        fractions = [1.0, 0.5, 0.0]
        for fraction in fractions:
            controls = _controls(action, intensity * fraction)
            controls["input_eye_ratio"] = source_eye_ratio
            controls["input_lip_ratio"] = source_lip_ratio
            thumbnails.append(controls)
    elif action == "smile":
        fractions = [0.0, 0.5, 1.0]
        for fraction in fractions:
            controls = _controls(action, intensity * fraction)
            controls["input_eye_ratio"] = source_eye_ratio
            controls["input_lip_ratio"] = source_lip_ratio
            thumbnails.append(controls)
    elif action == "smile_return":
        fractions = [1.0, 0.5, 0.0]
        for fraction in fractions:
            controls = _controls(action, intensity * fraction)
            controls["input_eye_ratio"] = source_eye_ratio
            controls["input_lip_ratio"] = source_lip_ratio
            thumbnails.append(controls)
    elif action in ("blink", "blink_return"):
        b1 = [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0]
        b2 = [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0]
        full_fractions = b1 + b2
        for fraction in full_fractions:
            controls = _controls(action, intensity)
            target_eye = source_eye_ratio * (1.0 - fraction)
            controls["input_eye_ratio"] = float(target_eye)
            controls["wink"] = float(22.0 * fraction)
            controls["input_lip_ratio"] = source_lip_ratio
            thumbnails.append(controls)
    else:
        raise HTTPException(status_code=400, detail="Unsupported animation action")
    return thumbnails

@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "headmotion"}

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "headmotion"}

def _prepare_source_from_bytes(data: bytes, extension: str) -> None:
    global _prepared_source, _prepared_source_hash
    _prepared_source = None
    _prepared_source_hash = None
    source_hash = _hash_image_bytes(data) + "_v4_nocrop"
    source_path = None
    try:
        try:
            from PIL import Image, ImageOps
            pil_img = Image.open(io.BytesIO(data))
            pil_img = ImageOps.exif_transpose(pil_img)
            img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image bytes")
        h, w = img.shape[:2]
        max_dim = 1920
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            new_w, new_h = (int(w * scale) // 16) * 16, (int(h * scale) // 16) * 16
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = (w // 16) * 16, (h // 16) * 16
            if new_w != w or new_h != h:
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
            source_path = temp_file.name
        cv2.imwrite(source_path, img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

        with _pipeline_lock:
            prepared = _pipeline.prepare_retargeting_image(
                input_image=source_path,
                input_head_pitch_variation=0.0,
                input_head_yaw_variation=0.0,
                input_head_roll_variation=0.0,
                retargeting_source_scale=1.4,
                flag_do_crop=False,
            )
            try:
                s_eye, s_lip = _pipeline.init_retargeting_image(
                    retargeting_source_scale=1.4,
                    source_eye_ratio=0.0,
                    source_lip_ratio=0.0,
                    input_image=source_path,
                )
            except Exception:
                s_eye, s_lip = 0.0, 0.0
            p_list = list(prepared)
            p_list[8] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            prepared = tuple(p_list)
            _prepared_source = (prepared, float(s_eye), float(s_lip))
            _prepared_source_hash = source_hash
    finally:
        if source_path:
            try:
                os.unlink(source_path)
            except OSError:
                pass

@app.post("/prepare-source")
async def prepare_source(image: UploadFile = File(...)) -> dict[str, str]:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="LivePortrait is still loading")
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")
    extension = Path(image.filename or "portrait.jpg").suffix or ".jpg"
    try:
        _prepare_source_from_bytes(data, extension)
        return {"status": "prepared"}
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Source preparation failed: {error}") from error

@app.post("/original-image")
async def original_image(image: UploadFile = File(...)) -> Response:
    data = await image.read()
    return _raw_image_response(data, image.filename)

@app.post("/animate-action-video")
async def animate_action_video(
    image: UploadFile = File(...),
    action: str = Form(...),
    intensity: float = Form(0.8),
) -> Response:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="LivePortrait is still loading")
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")

    action = action.lower().strip()
    peak = max(0.0, min(1.0, intensity))
    image_suffix = Path(image.filename or "portrait.jpg").suffix or ".jpg"
    try:
        source_hash = _hash_image_bytes(data)
        with _pipeline_lock:
            if _prepared_source_hash != source_hash or _prepared_source is None:
                _prepare_source_from_bytes(data, image_suffix)
            if _prepared_source is None:
                raise HTTPException(status_code=500, detail="Failed to prepare source image")
            prepared_tuple, s_eye, s_lip = _prepared_source
            frames_controls = _build_action_frames(
                action,
                peak,
                source_eye_ratio=s_eye,
                source_lip_ratio=s_lip,
            )
            frames = []
            for controls in frames_controls:
                frame = _pipeline.execute_image_retargeting_from_prepared_source(
                    prepared_source=prepared_tuple,
                    **controls,
                    flag_stitching_retargeting_input=True,
                    flag_do_crop_input_retargeting_image=False,
                )
                frames.append(_clean_frame(frame))

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            video_path = temp_video.name
        _save_h264_video(frames, video_path, fps=10)
        with open(video_path, "rb") as vf:
            video_bytes = vf.read()
        try:
            os.unlink(video_path)
        except OSError:
            pass
        return Response(
            content=video_bytes,
            media_type="video/mp4",
            headers={"Cache-Control": "no-store"},
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Action animation failed: {error}") from error

@app.post("/animate-action-image")
async def animate_action_image(
    image: UploadFile = File(...),
    action: str = Form(None),
    intensity: float = Form(0.8),
) -> Response:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="LivePortrait is still loading")
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")
    if not action:
        return _raw_image_response(data, image.filename)

    action = action.lower().strip()
    peak = max(0.0, min(1.0, intensity))
    image_suffix = Path(image.filename or "portrait.jpg").suffix or ".jpg"
    try:
        source_hash = _hash_image_bytes(data)
        with _pipeline_lock:
            if _prepared_source_hash != source_hash or _prepared_source is None:
                _prepare_source_from_bytes(data, image_suffix)
            if _prepared_source is None:
                raise HTTPException(status_code=500, detail="Failed to prepare source image")
            prepared_tuple, s_eye, s_lip = _prepared_source
            frames_data = _build_action_frames(
                action,
                peak,
                source_eye_ratio=s_eye,
                source_lip_ratio=s_lip,
            )
            controls = frames_data[-1]
            frame = _pipeline.execute_image_retargeting_from_prepared_source(
                prepared_source=prepared_tuple,
                **controls,
                flag_stitching_retargeting_input=True,
                flag_do_crop_input_retargeting_image=False,
            )
            cleaned = _clean_frame(frame)
        success, encoded = cv2.imencode(".png", cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR))
        if not success:
            raise HTTPException(status_code=500, detail="Could not encode final pose")
        return Response(
            content=encoded.tobytes(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Action animation failed: {error}") from error

@app.post("/preserve-original-action")
async def preserve_original_action(
    image: UploadFile = File(...),
    action: str = Form(...),
    intensity: float = Form(0.8),
) -> Response:
    # This endpoint accepts action parameters but always returns the raw original image.
    data = await image.read()
    return _raw_image_response(data, image.filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8891, reload=False)
