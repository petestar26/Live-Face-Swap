"""Manual GPU smoke test using existing local sample photos; no downloads/camera."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Register the installed GPU DLL locations without starting the app.
handles = []
if sys.platform == 'win32':
    site = Path(sys.prefix) / 'Lib/site-packages'
    for directory in [site / 'torch/lib', *list((site / 'nvidia').glob('*/bin'))]:
        if directory.is_dir():
            os.environ['PATH'] = str(directory) + os.pathsep + os.environ.get('PATH', '')
            handles.append(os.add_dll_directory(str(directory)))
import cv2
import numpy as np
import onnxruntime as ort
import modules.globals as settings
from modules.face_analyser import get_one_face, ensure_landmarks, get_face_analyser
from modules.processors.frame import face_swapper as swapper
from modules.processors.frame import face_enhancer_gpen256 as enhancer

assert 'CUDAExecutionProvider' in ort.get_available_providers()
assert (Path.home() / '.insightface/models/buffalo_l/2d106det.onnx').is_file(), 'Local landmark model required'
settings.execution_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
settings.face_color_match = True
settings.source_skin_tone = False
settings.face_color_match_strength = 0.8
settings.enhancement_strength = 0.55
settings.adaptive_face_mask = True
settings.teeth_effect = 'None'
settings.poisson_blend = False
source = cv2.imread(str(ROOT / 'new_face.jpg'))
target = cv2.imread(str(ROOT / 'test_face_padded.jpg'))
assert source is not None and target is not None, 'Existing sample photos required'
source_face = get_one_face(source)
target_face = get_one_face(target)
assert source_face is not None and target_face is not None, 'No face in sample'
ensure_landmarks(target, [target_face])
model = swapper.get_face_swapper()
assert model is not None
assert 'CUDAExecutionProvider' in model.session.get_providers(), 'Swapper fell back to CPU'
outputs = []
for mode in ['Classic', 'Robust']:
    settings.color_match_method = mode
    start = time.perf_counter()
    result = swapper.swap_face(source_face, target_face, target.copy())
    assert result.shape == target.shape and result.dtype == np.uint8
    assert np.mean(np.abs(result.astype(float) - target)) > 0.01, 'Swap was a no-op'
    outputs.append(result)
    print(mode, 'swap completed in', round(time.perf_counter() - start, 3), 's')
session = enhancer.get_enhancer()
assert session is not None and 'CUDAExecutionProvider' in session.get_providers()
enhanced = enhancer.enhance_face(outputs[-1].copy(), target_face)
assert enhanced.shape == target.shape
assert not np.array_equal(enhanced, outputs[-1]), 'Enhancement was a no-op'
outputs = [target, *outputs, enhanced]
labels = ['Camera sample', 'Classic color', 'Robust color', 'Robust + GPEN 55%']
panels = []
for label, frame in zip(labels, outputs):
    x1, y1, x2, y2 = target_face.bbox.astype(int)
    pad = int((x2 - x1) * 0.25)
    crop = frame[max(0, y1-pad):min(frame.shape[0], y2+pad), max(0, x1-pad):min(frame.shape[1], x2+pad)]
    panel = cv2.resize(crop, (320, 360))
    panel = cv2.copyMakeBorder(panel, 35, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    panels.append(panel)
destination = ROOT / '.tmp' / 'quality-comparison.jpg'
destination.parent.mkdir(exist_ok=True)
assert cv2.imwrite(str(destination), np.concatenate(panels, axis=1))
print('Real CUDA swap and GPEN passed. Comparison:', destination)
