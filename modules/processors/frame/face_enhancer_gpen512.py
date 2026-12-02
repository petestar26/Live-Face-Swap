"""GPEN-BFR-512 face enhancer — ONNX-based face restoration at 512x512."""

from typing import Any, List
import os
import threading

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.core import update_status
from modules.face_analyser import get_one_face, get_many_faces
from modules.typing import Frame, Face
from modules.utilities import (
    is_image,
    is_video,
)
from modules.processors.frame._onnx_enhancer import (
    create_onnx_session,
    warmup_session,
    enhance_face_onnx,
)

NAME = "DLC.FACE-ENHANCER-GPEN512"
INPUT_SIZE = 512
MODEL_URL = "https://github.com/harisreedhar/Face-Upscalers-ONNX/releases/download/GPEN-BFR/GPEN-BFR-512.onnx"
MODEL_FILE = "GPEN-BFR-512.onnx"

ENHANCER = None
THREAD_LOCK = threading.Lock()
# Set True once a model download/load fails, so we stop retrying the (dead)
# download on every single frame — that floods the log with 404s and tanks FPS.
_LOAD_FAILED = False

abs_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(abs_dir))), "models"
)


def pre_check() -> bool:
    model_path = os.path.join(models_dir, MODEL_FILE)
    if not os.path.exists(model_path):
        update_status(f"Downloading {MODEL_FILE}...", NAME)
        from modules.utilities import conditional_download
        conditional_download(models_dir, [MODEL_URL])
    return True


def pre_start() -> bool:
    if not is_image(modules.globals.target_path) and not is_video(modules.globals.target_path):
        update_status("Select an image or video for target path.", NAME)
        return False
    return True


def get_enhancer() -> Any:
    global ENHANCER, _LOAD_FAILED
    if _LOAD_FAILED:
        return None
    with THREAD_LOCK:
        if _LOAD_FAILED:
            return None
        if ENHANCER is None:
            model_path = os.path.join(models_dir, MODEL_FILE)
            try:
                if not os.path.exists(model_path):
                    from modules.utilities import conditional_download
                    conditional_download(models_dir, [MODEL_URL])
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"Model file not found: {model_path}")
                print(f"{NAME}: Loading ONNX model from {model_path}")
                ENHANCER = create_onnx_session(model_path)
                warmup_session(ENHANCER)
                print(f"{NAME}: Model loaded successfully.")
            except Exception as e:
                # Disable this enhancer for the rest of the session instead of
                # retrying the download every frame. The swap still runs fine.
                _LOAD_FAILED = True
                update_status(
                    f"{MODEL_FILE} unavailable — face enhancer disabled, swap continues without it.",
                    NAME,
                )
                print(f"{NAME}: disabled (model load failed): {e}")
                return None
    return ENHANCER


def enhance_face(temp_frame: Frame, face: Face) -> Frame:
    if getattr(modules.globals, "enhancement_strength", 0.65) <= 0:
        return temp_frame
    session = get_enhancer()
    if session is None:
        return temp_frame
    try:
        return enhance_face_onnx(temp_frame, face, session, INPUT_SIZE)
    except Exception as e:
        print(f"{NAME}: Error during face enhancement: {e}")
        return temp_frame


def process_frame(source_face: Face | None, temp_frame: Frame, detected_faces=None) -> Frame:
    if getattr(modules.globals, "enhancement_strength", 0.65) <= 0:
        return temp_frame
    if detected_faces is not None:
        faces = list(detected_faces)
    elif modules.globals.many_faces:
        faces = get_many_faces(temp_frame) or []
    else:
        target_face = get_one_face(temp_frame)
        faces = [target_face] if target_face is not None else []
    for face in (faces if modules.globals.many_faces else faces[:1]):
        temp_frame = enhance_face(temp_frame, face)
    return temp_frame


def process_frame_v2(temp_frame: Frame) -> Frame:
    target_face = get_one_face(temp_frame)
    if target_face:
        temp_frame = enhance_face(temp_frame, target_face)
    return temp_frame


def process_frames(
    source_path: str | None, temp_frame_paths: List[str], progress: Any = None
) -> None:
    for temp_frame_path in temp_frame_paths:
        temp_frame = imread_unicode(temp_frame_path)
        if temp_frame is None:
            if progress:
                progress.update(1)
            continue
        result = process_frame(None, temp_frame)
        imwrite_unicode(temp_frame_path, result)
        if progress:
            progress.update(1)


def process_image(source_path: str | None, target_path: str, output_path: str) -> None:
    target_frame = imread_unicode(target_path)
    if target_frame is None:
        print(f"{NAME}: Error: Failed to read target image {target_path}")
        return
    result_frame = process_frame(None, target_frame)
    imwrite_unicode(output_path, result_frame)
    print(f"{NAME}: Enhanced image saved to {output_path}")


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
