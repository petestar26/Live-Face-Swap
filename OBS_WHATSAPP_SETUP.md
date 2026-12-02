# Live Face Swap → OBS → WhatsApp — complete setup

How to get the face swap into a WhatsApp (or Zoom / Meet / Teams) video call,
and why each setting is what it is. Written for this PC, after the fixes we made.

---

## 0. How the video actually travels

```
   camera  →  Live Face Swap  →  web stream  →  OBS browser source
 (phone or      (does the        (MJPEG on         (Browser 2)
  laptop)        swapping)       port 8765)              │
                                                         ▼
                                                    OBS canvas
                                                   (1280 × 720)
                                                         │
                                                         ▼
                                           DroidCam Virtual Output
                                                         │
                                                         ▼
                                           DroidCam Video → WhatsApp
```

This guide uses a 16:9 landscape output. Match the browser source to the OBS
canvas and fill it without stretching faces. The receiving app may negotiate
another camera resolution and controls how the video is displayed.

---

## 1. One-time OBS setup

Do this once. It sticks as long as you **close OBS properly** (see §5).

### 1a. Canvas — Settings → Video
| Field | Value |
|---|---|
| Base (Canvas) Resolution | **1280x720** |
| Output (Scaled) Resolution | **1280x720** |
| FPS | 30 |

> If the fields are greyed out with *"Video output is currently active"*,
> stop active outputs first (including Tools → DroidCam Virtual Output → Active),
> change the settings, then enable the outputs again. Do this outside a call.

### 1b. The source — Sources → Browser (or Browser 2) → Properties
| Field | Value |
|---|---|
| URL | `http://127.0.0.1:8765/?k=YOUR_PRIVATE_STREAM_KEY` |
| Width | **1280** |
| Height | **720** |
| Custom CSS | *(replace everything with the block below)* |

```css
html,body{background:transparent!important;margin:0!important;padding:0!important;overflow:hidden!important;width:100%!important;height:100%!important}
img{position:absolute!important;inset:0!important;width:100%!important;height:100%!important;object-fit:cover!important}
#fs{display:none!important}
```

What each part does:
- `object-fit:cover` — the video **fills** the source instead of being fitted
  inside it. Different source proportions will be cropped to fill the frame.
- `background:transparent` — the page background is transparent; this cannot
  remove black borders already contained in the incoming video pixels.
- `#fs{display:none}` — hides the fullscreen button (that button is for the
  phone view; it must not appear in the call).

> ⚠️ OBS resets Custom CSS to its default if you ever click **Defaults** in
> this dialog. If the black frame comes back, this is the first thing to check.

### 1c. Make the source fill the canvas
Click the source in the preview (or in the Sources list) → press **Ctrl + F**
("Fit to screen"). The picture should now touch all four edges.

Check **Edit Transform (Ctrl+E)**: position X=0, Y=0, width=1280, height=720,
and no unintended crop. Lock the source after fitting it to avoid dragging it.
Set the preview zoom to **Scale to Window**. A 100% canvas view can be zoomed
and scrollable even when the actual output is correctly framed.

### 1d. Start the output
For this computer, use **Tools → DroidCam Virtual Output → Active**, and enable
**Auto-Start When OBS Loads**. This is a separate plugin from the DroidCam input
source and from OBS's built-in Start Virtual Camera button.

If another calling app supports OBS Virtual Camera directly, that is an
alternative output route; it does not need the DroidCam output bridge.

---

## 2. Connect WhatsApp

1. Open **WhatsApp → Settings → Video** (or the ⚙ during a call).
2. Set **Camera → DroidCam Video** for the output route above.
3. After changing resolution, reselect the camera or restart the call if the
   application continues to show the old framing.

Same procedure for Zoom / Google Meet / Teams — just pick *OBS Virtual Camera*.

---

## 3. Every time you want to use it (order matters)

1. **Start the swap app** — `START_HOST.bat` (or `START.bat`).
2. **Select a face** → click **Live**. The console/status bar prints the
   stream URL. The swap must be live *before* OBS can show anything.
3. **Open OBS** → confirm **Tools → DroidCam Virtual Output → Active** is checked.
   - If the source is blank/black: right-click it → **Refresh**.
4. **Open WhatsApp** and make the call.

If you open OBS before the swap is live, the browser source loads an error
page — just hit **Refresh** on the source once the swap is running.

---

## 4. Camera choice — this matters more than any setting

| Source camera | Shape | Result |
|---|---|---|
| Laptop "Integrated Camera" | Depends on selected capture mode | Select a landscape mode if available |
| Phone held sideways (landscape) | Depends on capture mode | Usually requires less cropping for a wide output |
| Phone held upright (portrait) | Depends on capture mode | Cropping to fill a wide canvas removes top/bottom content |

For DroidCam: turn on **HD mode** in the phone app for 720p instead of 480p,
and hold/mount the phone **sideways**. Available modes depend on phone and client.
In Live Face Swap select the connected phone input (for example DroidCam
Source 3 on the classic client). Do not select the OBS-fed DroidCam Video as
the swap input: that would create a feedback loop.

---

## 5. Things that will bite you (all of these actually happened)

**The black frame came back**
→ Check source dimensions, transform and CSS. Borders may also already exist
in the incoming stream; inspect the swap preview before changing OBS.

**Small picture on the other side**
→ Check canvas (§1a), source Width/Height (§1b), and source transform (§1c).
If OBS and the virtual-camera output fill their frames, the remaining layout
may come from the receiving app rather than the scene.

**Settings don't survive a restart**
→ OBS writes its config **when it exits**. Always close it with **File → Exit**.
Force-closing (or killing it) throws the changes away, and you'll also get the
*"OBS Studio did not properly shut down"* dialog next launch.

**"OBS is already running"**
→ Click **Cancel**. Two instances fight over the config and the virtual camera.
Only ever run one.

**Virtual Camera isn't on after restart**
→ Check **Tools → DroidCam Virtual Output → Auto-Start When OBS Loads**.

**WhatsApp still shows the old/raw camera**
→ Verify the output plugin is active and select **DroidCam Video** in WhatsApp.
Do not run another DroidCam client that also writes to that same output device.

---

## 6. What can NOT be fixed (honest limits)

**The far side still sees black above and below on their phone.**
The outgoing frame and the recipient's display layout are separate. A wide
image may have space above and below on an upright phone. A correctly filled
OBS canvas does not guarantee automatic fullscreen on the other device.

What genuinely helps:
- Try rotating the receiving phone sideways, if its call view supports rotation.
- Try the receiving app's fullscreen or zoom controls, if available.
- Fill the frame with yourself so it reads as a normal close-up.

Do not assume that every WhatsApp version forces one aspect ratio. Confirm
the negotiated output and receiving layout with a test call.

---

## 7. Quick reference

| Item | Value |
|---|---|
| Stream URL (OBS) | `http://127.0.0.1:8765/?k=YOUR_PRIVATE_STREAM_KEY` |
| Stream URL (phone) | `http://<your-LAN-IP>:8765/?k=YOUR_PRIVATE_STREAM_KEY` |
| Access key | Use your locally configured private key; never commit it to GitHub. |
| Port | 8765 |
| OBS canvas | 1280 × 720 |
| Browser source | 1280 × 720 + the CSS in §1b |
| WhatsApp camera | DroidCam Video (from OBS Virtual Output) |

## Verified local correction — December 2, 2026

The browser source was 1200×600 and offset left on a 1280×720 canvas. It was
changed to 1280×720, fitted at X=0/Y=0, and locked. The preview was set to Scale
to Window. DroidCam Virtual Output was active with auto-start enabled. A local
camera read received 20 frames at 1280×720 with no large black border. OBS was
closed normally and reopened to verify the saved layout. A remote WhatsApp call
was not tested. These are setup instructions; pulling this repository does not
automatically replace your personal OBS configuration or install its plugins.
