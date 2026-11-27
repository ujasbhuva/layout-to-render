# /// script
# requires-python = ">=3.11"
# ///
"""Overnight Layout-to-Render pipeline for Apple Silicon.

Restyles each scene of the source video in the look of its keyframe while keeping the source's
camera move and motion, using the LTX-2.5 Layout-to-Render IC-LoRA through the ltx-2-mlx port.

Each scene renders in chunks (default 97 frames, about 4 s) that overlap by one frame: chunk N+1
starts on the last rendered frame of chunk N, so the joins stay continuous, and every chunk sees
the scene's keyframe as its look guide. Finished chunks are kept, so re-running resumes.

Usage:
    uv run scripts/pipeline.py --dry-run          # show the chunk plan only
    uv run scripts/pipeline.py --max-chunks 1     # render one chunk to measure time and memory
    caffeinate -dims uv run scripts/pipeline.py   # full run, keeping the Mac awake
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = ROOT / "ltx-2-mlx"
MODELS = ROOT / "models"
LORA = MODELS / "layout-to-render" / "ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors"
PATCHED_FILE = PORT / "packages/ltx-pipelines-mlx/src/ltx_pipelines_mlx/iclora_utils.py"
PATCH_MARKER = "LTX2_REF_ENCODE_TILE"

# Why each setting is needed: see README, "Why these settings".
RENDER_ENV = {
    "LTX2_LORA_MODE": "unfused",
    "LTX2_COMPUTE_DTYPE": "float16",
    "AGX_RELAX_CDM_CTXSTORE_TIMEOUT": "1",
    "LTX2_REF_ENCODE_TILE": "512,64,48,16",
}
PROGRESS_LINE = re.compile(r"^\[|Saved to|Time:|Error|Traceback")
METAL_PEAK = re.compile(r"peak Metal memory ([\d.]+) GB")


@dataclass(frozen=True)
class Scene:
    name: str
    start_frame: int
    frames: int
    keyframe: Path
    prompt: str


@dataclass(frozen=True)
class Chunk:
    scene: Scene
    index: int
    start: int  # first frame, relative to the scene
    real_frames: int  # source frames this chunk covers
    frames: int  # frames rendered: real_frames padded up to the 8k+1 grid

    @property
    def name(self) -> str:
        return f"{self.scene.name}_chunk{self.index:02d}"


def snap_up(frames: int) -> int:
    """Smallest frame count on the model's 8k+1 grid that is >= ``frames``."""
    return frames + (-(frames - 1)) % 8


def plan_chunks(scene: Scene, chunk_frames: int) -> list[Chunk]:
    """Split a scene into chunks that overlap by one frame (the next chunk's start anchor)."""
    chunks: list[Chunk] = []
    start = 0
    while True:
        remaining = scene.frames - start
        real = min(remaining, chunk_frames)
        chunks.append(Chunk(scene, len(chunks), start, real, snap_up(real)))
        start += chunk_frames - 1
        if remaining <= chunk_frames or scene.frames - start <= 1:
            return chunks


def run(cmd: list[object], **kwargs: object) -> None:
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def ffmpeg(*args: object) -> None:
    run(["ffmpeg", "-v", "error", "-y", *args])


def frame_count(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(result.stdout.strip())


def show(path: Path) -> str:
    """Path relative to the repo when inside it, else absolute."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def is_done(path: Path, frames: int) -> bool:
    return path.exists() and frame_count(path) == frames


def fit_filter(width: int, height: int) -> str:
    """Scale to cover ``width``x``height``, then center-crop to it."""
    return f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"


def default_model() -> Path:
    for name in ("ltx-2.5-mlx-q8", "ltx-2.5-mlx-q4"):
        if (MODELS / name / "transformer-distilled.safetensors").exists():
            return MODELS / name
    raise SystemExit("No model pack in models/. Run scripts/setup.sh first.")


def check_setup() -> None:
    problems = []
    if not shutil.which("ffmpeg"):
        problems.append("ffmpeg not found (brew install ffmpeg)")
    if not PATCHED_FILE.exists():
        problems.append("ltx-2-mlx/ missing")
    elif PATCH_MARKER not in PATCHED_FILE.read_text():
        problems.append("ltx-2-mlx/ is not patched")
    if not LORA.exists():
        problems.append("Layout-to-Render LoRA missing from models/")
    if problems:
        raise SystemExit("Setup incomplete: " + "; ".join(problems) + ". Run scripts/setup.sh.")


def load_config(path: Path, max_frames: int | None) -> tuple[Path, int, list[Scene]]:
    cfg = json.loads(path.read_text())
    scenes = [
        Scene(
            name=s["name"],
            start_frame=s["start_frame"],
            frames=min(s["frames"], max_frames) if max_frames else s["frames"],
            keyframe=ROOT / s["keyframe"],
            prompt=s["prompt"],
        )
        for s in cfg["scenes"]
    ]
    return ROOT / cfg["source"], cfg["fps"], scenes


def prepare_scene(source: Path, scene: Scene, width: int, height: int, fps: int, work: Path) -> tuple[Path, Path]:
    """Greyscale, fitted layout for the whole scene, plus the keyframe fitted to the same size."""
    layout = work / f"{scene.name}_layout.mp4"
    if not is_done(layout, scene.frames):
        end = scene.start_frame + scene.frames
        ffmpeg(
            "-i",
            source,
            "-an",
            "-vf",
            f"trim=start_frame={scene.start_frame}:end_frame={end},setpts=PTS-STARTPTS,"
            f"{fit_filter(width, height)},format=gray,format=yuv420p",
            "-r",
            fps,
            "-c:v",
            "libx264",
            "-crf",
            "10",
            layout,
        )
    keyframe = work / f"{scene.name}_keyframe.png"
    if not keyframe.exists():
        ffmpeg("-i", scene.keyframe, "-vf", fit_filter(width, height), "-frames:v", "1", keyframe)
    return layout, keyframe


def chunk_layout(chunk: Chunk, scene_layout: Path, work: Path) -> Path:
    out = work / f"{chunk.name}_layout.mp4"
    if not is_done(out, chunk.frames):
        vf = f"trim=start_frame={chunk.start}:end_frame={chunk.start + chunk.real_frames},setpts=PTS-STARTPTS"
        pad = chunk.frames - chunk.real_frames
        if pad:
            vf += f",tpad=stop_mode=clone:stop={pad}"
        ffmpeg("-i", scene_layout, "-vf", vf, "-c:v", "libx264", "-crf", "10", out)
    return out


def last_real_frame(chunk: Chunk, rendered: Path, work: Path) -> Path:
    """The chunk's last source-aligned frame: the next chunk's frame-0 anchor."""
    out = work / f"{chunk.name}_last.png"
    ffmpeg("-i", rendered, "-vf", f"trim=start_frame={chunk.real_frames - 1}", "-frames:v", "1", out)
    return out


def render(
    chunk: Chunk, layout: Path, keyframe: Path, anchor: Path | None, args: argparse.Namespace, out: Path, log_path: Path
) -> tuple[float, float | None]:
    """Render one chunk with the port's IC-LoRA pipeline. Returns (seconds, peak Metal GB)."""
    cmd: list[object] = [
        "uv",
        "run",
        "--quiet",
        "ltx-2-mlx",
        "ic-lora",
        "--model",
        args.model,
        "--lora",
        LORA,
        "1.0",
        "--video-conditioning",
        layout,
        "1.0",
        "--image",
        keyframe,
        "-1",
        "1.0",  # look guide placed just before the clip
    ]
    if anchor is not None:
        cmd += ["--image", anchor, "0", "1.0"]  # continue from the previous chunk's last frame
    cmd += [
        "-p",
        chunk.scene.prompt,
        "-H",
        args.height,
        "-W",
        args.width,
        "-f",
        chunk.frames,
        "--frame-rate",
        args.fps,
        "--seed",
        args.seed,
        "--low-ram",
        # keep the LoRA and layout in the full-res refine; the port's default stage 2 drops them
        "--upsample-only",
        "--refine-steps",
        "3",
    ]
    partial = out.with_suffix(".partial.mp4")  # renamed on success, so a crash never looks finished
    cmd += ["-o", partial]
    peak = None
    start = time.time()
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=PORT,
            env={**os.environ, **RENDER_ENV},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if match := METAL_PEAK.search(line):
                peak = max(peak or 0.0, float(match.group(1)))
            if PROGRESS_LINE.search(line):
                print("   ", line.rstrip())
        code = proc.wait()
    if code != 0:
        raise SystemExit(f"{chunk.name} failed (exit {code}). Log: {log_path}")
    partial.rename(out)
    return time.time() - start, peak


def assemble(chunks: list[tuple[Chunk, Path]], source: Path, audio_start: float, out: Path) -> None:
    """Join chunks (dropping each repeated anchor frame and any padding) and add the source audio."""
    inputs: list[object] = []
    filters, labels = [], []
    for k, (chunk, path) in enumerate(chunks):
        inputs += ["-i", path]
        first = 0 if chunk.index == 0 else 1
        filters.append(f"[{k}:v]trim=start_frame={first}:end_frame={chunk.real_frames},setpts=PTS-STARTPTS[v{k}]")
        labels.append(f"[v{k}]")
    filters.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[v]")
    ffmpeg(
        *inputs,
        "-ss",
        audio_start,
        "-i",
        source,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[v]",
        "-map",
        f"{len(chunks)}:a",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        out,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.json")
    p.add_argument("--width", type=int, default=1088, help="multiple of 64 (default 1088)")
    p.add_argument("--height", type=int, default=1920, help="multiple of 64 (default 1920)")
    p.add_argument("--chunk-frames", type=int, default=97, help="frames per chunk, 8k+1 (default 97 = 4 s)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=Path, default=None, help="model pack dir (default: q8 if present, else q4)")
    p.add_argument("--scene", action="append", help="render only these scene names (repeatable)")
    p.add_argument("--max-chunks", type=int, default=None, help="stop after rendering this many new chunks")
    p.add_argument("--max-frames", type=int, default=None, help="cap each scene's length (quick tests)")
    p.add_argument("--work-dir", type=Path, default=ROOT / "work")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = p.parse_args()
    if args.width % 64 or args.height % 64:
        p.error("--width and --height must be multiples of 64")
    if args.chunk_frames < 17 or (args.chunk_frames - 1) % 8:
        p.error("--chunk-frames must be 8k+1 and at least 17 (e.g. 49, 97)")
    return args


def main() -> None:
    args = parse_args()
    source, args.fps, scenes = load_config(args.config, args.max_frames)
    if args.scene:
        scenes = [s for s in scenes if s.name in args.scene]
    tag = f"{args.width}x{args.height}_seed{args.seed}"
    work, out_dir = args.work_dir / tag, args.out_dir / tag

    plan = []
    for scene in scenes:
        if not scene.keyframe.exists():
            print(f"Skipping {scene.name}: no keyframe at {show(scene.keyframe)}")
            continue
        plan.append((scene, plan_chunks(scene, args.chunk_frames)))
    total_frames = sum(c.frames for _, chunks in plan for c in chunks)
    print(f"Plan ({tag}, {total_frames} frames to render):")
    for scene, chunks in plan:
        spans = ", ".join(f"{c.start}-{c.start + c.real_frames - 1} ({c.frames}f)" for c in chunks)
        print(f"  {scene.name}: {spans}")
    if args.dry_run or not plan:
        return

    check_setup()
    args.model = args.model or default_model()
    print(f"Model pack: {args.model.name}")
    for path in (work, out_dir, out_dir / "logs"):
        path.mkdir(parents=True, exist_ok=True)

    timings_path = out_dir / "timings.json"
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
    new_chunks = 0
    finished: list[tuple[Scene, list[tuple[Chunk, Path]]]] = []
    for scene, chunks in plan:
        layout, keyframe = prepare_scene(source, scene, args.width, args.height, args.fps, work)
        scene_outputs: list[tuple[Chunk, Path]] = []
        anchor = None
        for chunk in chunks:
            out = work / f"{chunk.name}.mp4"
            if not is_done(out, chunk.frames):
                if args.max_chunks is not None and new_chunks >= args.max_chunks:
                    print(f"Stopped after {new_chunks} new chunk(s) (--max-chunks). Re-run to continue.")
                    return
                print(f"[{time.strftime('%H:%M:%S')}] rendering {chunk.name} ({chunk.frames} frames)")
                seconds, peak = render(
                    chunk,
                    chunk_layout(chunk, layout, work),
                    keyframe,
                    anchor,
                    args,
                    out,
                    out_dir / "logs" / f"{chunk.name}.log",
                )
                timings[chunk.name] = {"frames": chunk.frames, "seconds": round(seconds), "peak_metal_gb": peak}
                timings_path.write_text(json.dumps(timings, indent=2))
                new_chunks += 1
                left = total_frames - sum(t["frames"] for t in timings.values())
                rate = sum(t["seconds"] for t in timings.values()) / sum(t["frames"] for t in timings.values())
                print(
                    f"    done in {seconds / 60:.1f} min (peak Metal {peak} GB); about {left * rate / 3600:.1f} h left"
                )
            scene_outputs.append((chunk, out))
            anchor = last_real_frame(chunk, out, work)
        scene_file = out_dir / f"{scene.name}.mp4"
        assemble(scene_outputs, source, scene.start_frame / args.fps, scene_file)
        print(f"Saved {show(scene_file)}")
        finished.append((scene, scene_outputs))

    if len(finished) == len(scenes) and len(finished) > 1:
        final = out_dir / "final.mp4"
        assemble([c for _, outs in finished for c in outs], source, finished[0][0].start_frame / args.fps, final)
        print(f"Saved {show(final)}")


if __name__ == "__main__":
    main()
