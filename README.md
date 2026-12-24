# Phone Scan for ComfyUI: 2-4 phone photos → textured 3D model

A ComfyUI workflow and a small node pack built on **Pixal3D multi-view** (TRELLIS.2 based). It extends the stock
"Pixal3D & TRELLIS.2: Image to Model" template, which sees one photo and has to invent the back.

![workflow](docs/workflow.png)

## Why not just use the stock multi-view template?

It assumes a perfect studio rig: exactly 90° between views, level camera, identical scale. Handheld photos never are.
This pack drops that assumption:

1. **Cut out and solve the rig**: how high, how far away and at which angle each photo was taken is worked out from the outlines alone, because all of them have to belong to one object. The phone's focal length gives the true perspective.
2. **Scout pass**: a quick, rough shape is generated. Each photo's camera is then *solved*: its outline has to fit that shape, and the surface it shares with the other photos has to look the same in both.
3. **Main pass**: the structure is generated again with the solved cameras, the cameras are refined on it, and shape and texture follow from there.
4. **Photo projection**: the photos are matched once more, to the finished mesh, evened out in exposure and lighting, and projected onto the texture. The generated texture only fills what no photo saw.

## Test results

![result](docs/result.png)

Four *simulated* phone photos of a known 3D model: handheld angles up to 13° off, tilted, off-centre, with different exposure and
white balance, and lit from one side. Run on a CPU with reduced settings (12/12/8/8 steps, 1024 resolution, 1K texture, 60k faces).

- **Shape**: outlines overlap 87 to 93% with the real object from eight directions, four of them not photographed.
- **Colour**: projecting the photos removes the generated texture's purple cast (0.034 → 0.006) and brings back real details.
  It also brings in some of the photos' shading and exposure, so the plain colour error is a little *higher* than without them (0.156 against 0.136) in this test.
  Even, bright light when taking the photos matters.
- **Cameras**: within about 2° (left), 8° (back) and 5° (right) of the truth. Very thin parts, like the antenna, can get a colour tint.
  The first steps have changed since that run: cameras now start from the outlines. On this roundish object that start is about as good as the old one.

**A real object**: four phone photos of a hand brush, seen from about 45° above, at the same reduced settings. The outlines of the finished model match the
photos by 93 to 97%. Before the cameras were solved from the outlines, long objects like this came out distorted.

Not measured yet: the full default settings on a GPU, and complete runs with 2 or 3 photos.

## Install

1. Update ComfyUI. **0.46 or later** is required (developed on 0.50).
2. Install the nodes and restart ComfyUI. There are no extra Python packages.

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/inimodo/Trellis2-Multi-Image-.git
   ```
3. Download the one new model, the multi-view version of the model you already have, into `ComfyUI/models/diffusion_models/`:
   [pixal3d_multiview_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/diffusion_models/pixal3d_multiview_int8_convrot.safetensors) (5.6 GB)
4. Open `example_workflows/phone_scan_multiview.json` (drag it into ComfyUI, or Templates → Trellis2-Multi-Image-).

The rest is the same as in the stock template:

| Folder in `models/` | File |
|---|---|
| `clip_vision` | [dino_v3_L_naf_fp32.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors) |
| `vae` | [trellis_2_shape_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors), [trellis_2_texture_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors) |
| `background_removal` | [birefnet.safetensors](https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors) |

MoGe is no longer needed: the focal length of a phone is known, so it does not have to be guessed.

Optional heavier models:

- [pixal3d_multiview_bf16.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/diffusion_models/pixal3d_multiview_bf16.safetensors) (11 GB): the unquantized model.
- [birefnet_v2_dis5k_bf16.safetensors](https://huggingface.co/Comfy-Org/BiRefNet-v2/resolve/main/background_removal/birefnet_v2_dis5k_bf16.safetensors) (0.6 GB): newer matting model, worth trying when cut-outs of thin parts fail.

## Taking the photos

This matters more than any setting.

- **Walk around the object, don't turn it.** Turning it moves the shadows with it. If you have to turn it, use soft, even light.
- **Slots:** `front` first. Walk to **your right** a quarter turn for `left`, another quarter for `back`, another for `right`.
  (`left` is the object's own left side, like a person facing you.) It need not be exact, the cameras are solved. If the sides come out mirrored, these two are swapped.
- **Keep about the same height and distance** in all photos, looking down 15 to 40°. The exact values are solved, nothing to enter.
- Fill about two thirds of the frame, with **space on every side**. A cut-off object cannot be aligned.
- Step back and use the 1x camera, not the ultra-wide one. No portrait mode, no flash. **Do not crop** the photos.
- Even light and a plain background that differs from the object. Avoid glass, chrome and very glossy things.
- iPhone: set Settings → Camera → Formats → **Most Compatible**, so you get JPG instead of HEIC.

**How many?** 4 is best. With 3, use front / left / back / right minus one, or a triangle: set `left_angle` 120 and `back_angle` 240.
With 2, use front and back. Bypass unused Load Image nodes with **Ctrl+B**.

## Check these while it runs

- **Sensible camera heights?** (*Phone Photos to Views* prints them) They should be close to how you held the phone, and the outlines should disagree by less than 1%.
- **Clean cut-outs?** (group 3) Missing parts or leftover background ruin everything after it.
- **Green outline hugs the object?** (groups 4 and 9) The node also prints the angle it found and a match score per photo. `POOR` usually means a photo in the wrong slot or a bad cut-out.
- **Are the angles plausible?** On roundish or plain objects the outline can match well at a slightly wrong angle. If a printed angle is far from where you stood, set the real one in *Phone Photos to Views* and lower `search_degrees`.

## Settings worth touching

| Setting | Default | Change it when |
|---|---|---|
| `focal_length_35mm` | 28 | Your phone differs. The photo's info shows it. iPhone up to X/XR: about 28, 11 to 14: 26, 14 Pro and later: 24 |
| `remove_lighting` | 0.6 | Lower for the photos' exact brightness and colours, higher if the model is too dark or shadows are baked in |
| `elastic_snap` | 0.03 | Raise to 0.06 if details are doubled where photos meet, 0 to disable |
| seed in **both** KSamplers (scout) and (structure) | 56 | The overall shape is wrong. Keep the two equal |
| `target_resolution` | 1536 | 1024 when you run out of VRAM or want it faster |
| `target_face_count` | 500000 | 50000 to 100000 for games and web. The normal map keeps the detail |

### Changed from your original workflow

| | Original | Here |
|---|---|---|
| Structure / shape / HD shape / texture steps | 12 / 20 / 12 / 12 | 25 / 25 / 20 / 20, plus a 12 step scout |
| Remesh resolution | 768 | 1024 |
| Normal map / ambient occlusion | 2048 / 1024 | 4096 / 2048 |
| Faces | 700k | 500k |
| Feature maps for conditioning | all made up front, about 13 GB RAM for 4 views | made one view at a time |

## Limits

- What no photo shows (usually the underside) is still invented.
- The shape is generated, not measured. It looks right, but is not accurate to the millimetre.

## Development

```bash
cd tests
COMFYUI=/path/to/ComfyUI python -m pytest
```
