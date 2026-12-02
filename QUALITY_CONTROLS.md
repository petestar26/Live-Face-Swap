# Quality controls

Restart the app after updating. Under **Refinement**, choose **Natural** and
click **Apply preset** as a starting point. Saved settings are retained across
restarts; merely selecting a preset does not apply it.

| Preset | Enhancer | Strength | Color match | Sharpness |
| --- | --- | --- | --- | --- |
| Natural | GPEN-256 | 55% | 80% | 0 |
| Low latency | None | 0% | 70% | 0 |
| Detail | GPEN-512 | 70% | 85% | 0.2 |

Presets enable Match Face Color and Auto-fit Face, use Robust color matching,
disable Keep Source Skin Tone and Poisson blending, and set swap strength to
100%. They leave camera, streaming, face mapping, teeth and mouth masking alone.
You can adjust the individual controls after applying a preset.

- **Robust color method:** matches midtone LAB statistics with bounded changes,
  limiting the influence of small highlights and dark areas. It does not use a
  skin-segmentation model. **Classic** retains the previous transfer method.
- **Color Match:** 0% now leaves color unchanged in both methods. Turn on Match
  Face Color to use it. Keep Source Skin Tone switches to brightness-only
  matching and preserves the generated face's color, not measured source-photo
  color. Leave it off when blending into the camera subject's skin is the goal.
- **GPEN strength:** lower values retain more unenhanced texture. Higher values
  restore more detail but can change likeness. Zero bypasses GPEN processing.
  This control does not apply to GFPGAN. GPEN now processes all supplied faces
  when Many faces is enabled; this costs more GPU time.
- **Edge softness:** feather width relative to face width, effective with
  Auto-fit Face. Start at 13%. Excessive softness can reveal the original face
  around the boundary; it cannot reconstruct a different head shape.
- **Swap strength, Sharpness and Color Match** now persist, along with the new
  controls. Numeric readouts make settings repeatable.

Use even light and clear source photos for the best starting point. This update
does not change the 128-pixel swap model or guarantee an exact likeness,
artifact-free forehead/hairline, or stable frame rate on every computer.

## Verification

Run from the project root with the project's Python environment:

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests
.\venv\Scripts\python.exe -B tests/quality_ui_smoke.py
.\venv\Scripts\python.exe -B tests/quality_cuda_smoke.py
```

The UI check uses an offscreen window and mocked settings I/O, leaving the
camera and saved preferences alone. The CUDA check requires installed models
and the existing local `new_face.jpg` / `test_face_padded.jpg` sample files;
these photos are not distributed with the repository. Neither check uploads
photos. Local comparison images go in ignored `.tmp/`.
