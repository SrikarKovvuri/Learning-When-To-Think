"""Format verified demo routes as a 30-second clip, with time for spoken narration."""
import io
import shutil
import subprocess
from functools import lru_cache

import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from .models import WEIGHTS

SIZE = (1920, 1080)
PAPER, INK, MUTED, LINE = "#F9FAF7", "#162942", "#52677A", "#CDDAE3"
TEAL, BLUE, BRICK = "#02685F", "#1755A4", "#A03328"
CENTERS = (1120, 1415, 1710)
DURATIONS = (2.5, 4.5, 3, 5)


@lru_cache(None)
def font(size, bold):
    prop = font_manager.FontProperties(family=["Segoe UI", "DejaVu Sans"], weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def input_photo(x):
    # Undo ImageNet channel normalization on the exact crop seen by the model.
    weights = WEIGHTS.transforms()
    rgb = x * torch.tensor(weights.std)[:, None, None] + torch.tensor(weights.mean)[:, None, None]
    pixels = (rgb.permute(1, 2, 0) * 255).round().clamp(0, 255).byte().numpy()
    return Image.fromarray(pixels).resize((610, 610), Image.Resampling.LANCZOS)


def heading(bird, stage, deepest):
    if stage == 0:
        return "Which policies will stop early?"
    if stage == 3:
        correct = [name for name, r in bird["routes"].items() if r["prediction"] == bird["truth"]]
        if correct == ["correctness", "gain"]:
            return "Both learned policies get the bird right"
        if correct == ["confidence"]:
            return "Only confidence routing gets the bird right"
        return f"Correct classifications across all policies    {len(correct)} / 3"
    if stage > len(deepest):
        return "All three policies have already stopped"
    current = deepest[stage - 1]
    name = current["exit"]
    return (f"The {name} head predicts {current['prediction'].lower()} "
            f"with {current['confidence']:.1%} confidence")


def frame(result, index, stage, photo):
    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    bird = result["examples"][index]
    routes = bird["routes"]
    deepest = max((r["stages"] for r in routes.values()), key=len)

    def text(x, y, value, size=32, color=INK, bold=False, anchor="lm"):
        draw.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)

    draw.rectangle((0, 0, 1920, 95), fill=INK)
    text(68, 46, "Learning When to Think", 38, PAPER, True)
    text(1848, 46, f"ResNet-18     /     Seed {result['seed']}     /     {result['cap']}% average compute cap",
         30, PAPER, anchor="rm")
    text(68, 166, heading(bird, stage, deepest), 51, bold=True)
    image.paste(photo, (70, 247))
    text(70, 909, bird["species"], 39, bold=True)
    text(70, 967, f"True class   {bird['truth']}     /     {bird['background'].capitalize()} background", 28, MUTED)

    text(748, 283, "Prediction", 32, MUTED, True)
    for center, name in zip(CENTERS, routes, strict=True):
        text(center, 283, name.capitalize(), 33, bold=True, anchor="mm")
    draw.line((742, 333, 1850, 333), fill=LINE, width=3)
    for i, name in enumerate(("Early", "Middle", "Final")):
        y = 414 + i * 155
        active = i < stage
        label = deepest[i]["prediction"] if i < len(deepest) else "Skipped"
        text(748, y - 22, name, 29, MUTED)
        text(748, y + 21, label if active else "—", 34, bold=True)
        for center, route in zip(CENTERS, routes.values(), strict=True):
            if not active:
                text(center, y, "—", 34, MUTED, anchor="mm")
                continue
            if len(route["stages"]) <= i:
                text(center, y, "Skipped", 30, MUTED, anchor="mm")
                continue
            step = route["stages"][i]
            if i == 2:
                text(center, y, "Return", 36, TEAL, True, "mm")
            else:
                stop = step["score"] >= step["threshold"]
                text(center, y - 25, "Stop" if stop else "Continue", 35, TEAL if stop else BLUE, True, "mm")
                if step["threshold"] == 2:
                    detail = "Always continue"
                elif step["threshold"] == 0:
                    detail = "Always stop"
                else:
                    op = "≥" if stop else "<"
                    detail = f"{step['score']:.3f}  {op}  {step['threshold']:.3f}"
                text(center, y + 24, detail, 30, MUTED, anchor="mm")
        draw.line((742, y + 76, 1850, y + 76), fill=LINE, width=2)
    text(748, 863, "Result", 32, MUTED, True)
    text(748, 924, "Compute", 32, MUTED, True)
    for center, route in zip(CENTERS, routes.values(), strict=True):
        done = len(route["stages"]) <= stage
        correct = route["prediction"] == bird["truth"]
        verdict = ("Correct" if correct else "Wrong") if done else "Pending"
        color = (TEAL if correct else BRICK) if done else MUTED
        if done:
            draw.rounded_rectangle((center - 127, 826, center + 127, 899), radius=14,
                                   fill="#D8F0E8" if correct else "#F9E3DB")
        text(center, 860, verdict, 34, color, True, "mm")
        text(center, 927, f"{route['compute']:.2%}" if done else "—", 35, INK, True, "mm")
    draw.line((70, 1012, 1850, 1012), fill=LINE, width=2)
    text(70, 1042, f"Waterbirds validation    /    Example {index + 1} of 2    /    224 × 224 input", 25, MUTED)
    text(1848, 1042, "Compute relative to direct final inference" if stage == 3 else
         "Stop when the gate score reaches its threshold", 26, MUTED, anchor="rm")
    return image


def render(result, images, destination):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Video export requires ffmpeg on PATH. Run without --video for text output.")
    args = [ffmpeg, "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", "2",
            "-vcodec", "png", "-i", "pipe:0", "-an", "-vf", "fps=30", "-c:v", "libx264",
            "-threads", "2", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for index, x in enumerate(images):
            photo = input_photo(x)
            for stage, duration in enumerate(DURATIONS):
                stream = io.BytesIO()
                frame(result, index, stage, photo).save(stream, "PNG")
                for _ in range(int(2 * duration)):
                    proc.stdin.write(stream.getbuffer())
    if proc.returncode:
        raise RuntimeError("Video export failed")
    print(destination)
