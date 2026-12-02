import unittest
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from modules.quality import normalized_settings, robust_color_match


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.source = np.full((128, 128, 3), (95, 130, 170), np.uint8)
        self.target = np.full_like(self.source, (110, 145, 180))
        self.mask = np.full((128, 128), 255, np.uint8)

    def test_zero_strength_is_exact_noop(self):
        self.assertIs(robust_color_match(self.source, self.target, self.mask, 0), self.source)

    def test_match_reduces_color_distance(self):
        result = robust_color_match(self.source, self.target, self.mask)
        before = np.linalg.norm(self.source.astype(float) - self.target)
        after = np.linalg.norm(result.astype(float) - self.target)
        self.assertLess(after, before * 0.2)

    def test_small_highlight_does_not_recolor_face(self):
        highlighted = self.target.copy()
        highlighted[:10] = 255
        regular = robust_color_match(self.source, self.target, self.mask)
        changed = robust_color_match(self.source, highlighted, self.mask)
        np.testing.assert_array_equal(regular, changed)

    def test_brightness_only_preserves_generated_chroma(self):
        result = robust_color_match(self.source, self.target, self.mask, keep_chroma=True)
        a = cv2.cvtColor(self.source, cv2.COLOR_BGR2LAB).astype(float)
        b = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(float)
        self.assertLessEqual(float(np.max(np.abs(a[:, :, 1:] - b[:, :, 1:]))), 2)

    def test_preserves_spatial_shading_and_inputs(self):
        original = self.source.copy()
        original[:, :, :] += np.arange(128, dtype=np.uint8)[None, :, None] // 8
        before = original.copy()
        result = robust_color_match(original, self.target, self.mask)
        self.assertGreater(float(result[:, -1].mean() - result[:, 0].mean()), 5)
        np.testing.assert_array_equal(original, before)

    def test_invalid_or_empty_mask_is_noop(self):
        self.assertIs(robust_color_match(self.source, self.target, self.mask[:2]), self.source)
        self.assertIs(robust_color_match(self.source, self.target, self.mask * 0), self.source)

    def test_settings_reject_nonfinite_and_clamp(self):
        settings = normalized_settings(dict(opacity=float('nan'), sharpness=99,
            enhancement_strength=-1, edge_softness='bad', color_match_method='invalid'))
        self.assertEqual(settings['opacity'], 1)
        self.assertEqual(settings['sharpness'], 5)
        self.assertEqual(settings['enhancement_strength'], 0)
        self.assertEqual(settings['edge_softness'], 0.13)
        self.assertEqual(settings['color_match_method'], 'Robust')

    def test_gpen_respects_many_faces_empty_detection_and_zero_strength(self):
        for size in ('256', '512'):
            path = Path(__file__).resolve().parents[1] / f'modules/processors/frame/face_enhancer_gpen{size}.py'
            tree = ast.parse(path.read_text(encoding='utf-8-sig'))
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'process_frame')
            settings = SimpleNamespace(many_faces=True, enhancement_strength=0.65)
            enhance = Mock(side_effect=lambda frame, face: frame)
            detect = Mock(side_effect=AssertionError('Must use supplied detections'))
            scope = dict(Frame=np.ndarray, Face=object, modules=SimpleNamespace(globals=settings),
                         enhance_face=enhance, get_one_face=detect, get_many_faces=detect)
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
            process = scope['process_frame']
            faces = [object(), object()]
            process(None, self.source, faces)
            self.assertEqual(enhance.call_count, 2)
            enhance.reset_mock()
            process(None, self.source, [])
            enhance.assert_not_called()
            settings.many_faces = False
            process(None, self.source, faces)
            self.assertEqual(enhance.call_count, 1)
            enhance.reset_mock()
            settings.enhancement_strength = 0
            self.assertIs(process(None, self.source), self.source)
            enhance.assert_not_called()


if __name__ == '__main__':
    unittest.main()
