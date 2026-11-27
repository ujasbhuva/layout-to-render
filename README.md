# Layout-to-Render

This project restyles a video in the look of one styled frame per scene. The camera move, blocking and gestures stay the same as the source.

It uses the [LTX-2.5 Layout-to-Render IC-LoRA](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render). Each scene takes two inputs:

- **Layout:** the source scene in greyscale. It sets the motion.
- **Keyframe:** a styled still that you make. It sets the look.

Rendering runs on Apple Silicon through the [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) port. A Colab notebook for NVIDIA GPUs is in `colab/`.

## Contents

| Path | What it is |
|---|---|
| `inputs/source.mp4` | Source video: 720×1280, 24 fps, 20 s, two 10 s scenes split at frame 240. |
| `inputs/keyframe_scene1.png` | Styled first frame of scene 1. |
| `inputs/scene2_first_frame.png` | Unstyled first frame of scene 2. Style it into `inputs/keyframe_scene2.png`. |
| `config.json` | Scene frame ranges, keyframes and prompts. |
| `scripts/setup.sh` | One-time setup: the pinned and patched port, plus the model weights. |
| `scripts/pipeline.py` | The render pipeline: chunked, resumable, writes timing logs. |
| `patches/ltx-2-mlx-ic-lora.patch` | Two fixes to the port (see [Port patches](#port-patches)). |
| `colab/ltx_layout_to_render.ipynb` | The same job using the official CUDA pipeline at 1088×1920 on an H100. |

## Setup (Apple Silicon Mac)

You need Homebrew, at least 16 GB RAM (32 GB+ is better), and 40–60 GB of free disk.

1. Install the tools:

   ```bash
   brew install uv ffmpeg git
   ```

2. On Hugging Face, accept the terms for:
   - [Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render)
   - the model pack this Mac will use: [dgrauet/ltx-2.5-mlx-q8](https://huggingface.co/dgrauet/ltx-2.5-mlx-q8) on 32 GB+ RAM, or [dgrauet/ltx-2.5-mlx-q4](https://huggingface.co/dgrauet/ltx-2.5-mlx-q4) otherwise.

3. Run setup:

   ```bash
   scripts/setup.sh
   ```

   - The first run clones and patches the port, then stops and asks you to log in. Log in with a **Read** token:

     ```bash
     (cd ltx-2-mlx && uv run hf auth login)
     ```

   - Run `scripts/setup.sh` again to download the weights: about 30 GB for q4, 45 GB for q8.

## Keyframes

Each scene needs `inputs/keyframe_<scene>.png`. To make one:

1. Restyle the scene's first frame with any image model.
2. Keep the exact composition, camera angle, positions and poses.
3. Make sure the result is a vertical 9:16 image with no text or watermark.

The keyframe decides the whole look. Without one, the model just reproduces the grey layout.

Scenes with no keyframe are skipped, so you can render scene 1 alone.

## Render

1. Check the chunk plan:

   ```bash
   uv run scripts/pipeline.py --dry-run
   ```

2. Render one chunk to measure speed on this Mac. The chunk is kept and reused by the full run.

   ```bash
   uv run scripts/pipeline.py --max-chunks 1
   ```

3. Start the full run overnight. `caffeinate` keeps the Mac awake.

   ```bash
   caffeinate -dims uv run scripts/pipeline.py
   ```

**Output** goes to `outputs/<W>x<H>_seed<N>/`:

- `scene1.mp4`, `scene2.mp4`, and `final.mp4` once every scene is done. All carry the original audio.
- `timings.json`: time per chunk and peak memory.
- `logs/`: the full render log for each chunk.

**Resuming:** if a run stops, run the same command again. Finished chunks are kept.

**Options:**

| Flag | What it does |
|---|---|
| `--width` / `--height` | Output size. Default 1088×1920. Must be multiples of 64. |
| `--seed` | Random seed. Default 42. |
| `--scene scene1` | Render only the named scene. |
| `--chunk-frames` | Frames per chunk. Default 97. Must be 8k+1. |
| `--max-frames` | Cap each scene's length, for quick tests. |

### How long it takes

Measured on an M1 Pro with 16 GB, using the q4 pack, for one 4-second chunk (97 frames):

| Size | Time per chunk |
|---|---|
| 576×1024 | 20.7 min (peak GPU memory 10.9 GB) |
| 320×576 | about 2.3 min per 25-frame chunk |

At **1088×1920** the full-resolution refine handles about 3.5 times as many tokens. My estimate (not measured) is **1.5–2 h per chunk on M1 Pro-class hardware**. Both scenes come to about 5 full chunks, so expect **8–10 h**. An M4 Pro should be noticeably faster.

Run `--max-chunks 1` first to get the real number. If 1080p is too slow or runs out of memory, use `--width 704 --height 1280` (about 4–5 h for everything) and upscale afterwards.

### How chunking works

Each 10 s scene renders as 4 s chunks that overlap by one frame:

- Chunk N+1 starts on chunk N's last rendered frame (pinned with `--image … 0`), so the joins are continuous.
- Every chunk also receives the scene keyframe as a look guide placed just before the clip (`--image … -1`).
- When the scenes are joined, each repeated join frame and any padding (frame counts must be 8k+1) are dropped.

## Why these settings

These were found while getting the port to work on a 16 GB Mac:

- **`--upsample-only --refine-steps 3`:** keeps the LoRA and layout in the full-resolution refine, matching the official recipe's `--stage-2-ic-lora`. The port's default stage 2 drops both: it drifts away from the layout and crashes when a keyframe is given.
- **`LTX2_LORA_MODE=unfused`:** merging a LoRA into int4/int8 weights and re-quantizing loses most of its effect.
- **`LTX2_COMPUTE_DTYPE=float16`:** the fastest compute type on Apple GPUs.
- **`--low-ram`:** streams model weights from disk one block at a time.
- **`LTX2_REF_ENCODE_TILE`:** encodes the layout in tiles for the full-resolution refine. Untiled, 576×1024×97 ran out of GPU memory.
- **Greyscale layout:** closest to the grey 3D previews the LoRA was trained on.

## Port patches

`scripts/setup.sh` applies `patches/ltx-2-mlx-ic-lora.patch` to ltx-2-mlx at commit `5f3447d`:

1. **`ic_lora.py` upsampler lookup.** It hard-coded the LTX-2.3 file name (`spatial_upscaler_x2_v1_1`). LTX-2.5 packs only include `v1_0`, so the code silently used an untrained upsampler, and the output decoded as a coloured grid mosaic with no error.
2. **`iclora_utils.py` tiled encode.** An opt-in tiled VAE encode for the layout video, controlled by `LTX2_REF_ENCODE_TILE`.

## Licences

The model weights are under the LTX-2.x Community License and are not in this repo; `setup.sh` downloads them. ltx-2-mlx is MIT licensed.
