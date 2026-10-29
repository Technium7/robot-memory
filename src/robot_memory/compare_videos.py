"""Place rollout videos for several steering schedules in one frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def stitch_panels(frames: list[np.ndarray], headers: list[str], held: list[bool]) -> np.ndarray:
    """Stack RGB panels left to right under a text header.

    A panel whose source video has ended repeats its last frame. Those panels
    get a dimmer header so a finished success stays visible next to a rollout
    that is still moving.
    """
    from PIL import Image, ImageDraw

    if len(frames) != len(headers) or len(frames) != len(held):
        raise ValueError("frames, headers, and held must have the same length")
    height, width = frames[0].shape[:2]
    bar = 44
    font = _font(18)
    panels = []
    for frame, header, is_held in zip(frames, headers, held, strict=True):
        image = np.asarray(frame)
        if image.shape[0] != height or image.shape[1] != width:
            raise ValueError("comparison panels must share a height and width")
        canvas = Image.new("RGB", (width, height + bar), (0, 0, 0))
        canvas.paste(Image.fromarray(image), (0, bar))
        draw = ImageDraw.Draw(canvas)
        color = (70, 70, 70) if is_held else (16, 16, 16)
        draw.rectangle((0, 0, width, bar), fill=color)
        draw.text((8, 12), header, fill=(255, 255, 255), font=font)
        panels.append(np.asarray(canvas))
    return np.concatenate(panels, axis=1)


def write_comparison(paths: list[Path], labels: list[str], output: Path, fps: int) -> None:
    """Write one video that plays ``paths`` in lockstep, holding finished panels."""
    import av

    readers = [_FrameReader(path) for path in paths]
    output.parent.mkdir(parents=True, exist_ok=True)
    first_frames = [reader.take() for reader in readers]
    sample = stitch_panels(
        [frame for frame, _held in first_frames],
        [_header(label, 0, held) for label, (_frame, held) in zip(labels, first_frames, strict=True)],
        [held for _frame, held in first_frames],
    )
    height, width = sample.shape[:2]
    with av.open(str(output), mode="w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width if width % 2 == 0 else width - 1
        stream.height = height if height % 2 == 0 else height - 1
        stream.pix_fmt = "yuv420p"
        step = 0
        current = first_frames
        while True:
            held = [item[1] for item in current]
            if all(held) and step > 0:
                break
            image = stitch_panels(
                [frame for frame, _held in current],
                [_header(label, step, flag) for label, flag in zip(labels, held, strict=True)],
                held,
            )
            frame = av.VideoFrame.from_ndarray(image[: stream.height, : stream.width], format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
            if all(held):
                break
            step += 1
            current = [reader.take() for reader in readers]
        for packet in stream.encode():
            container.mux(packet)
    for reader in readers:
        reader.close()


class _FrameReader:
    def __init__(self, path: Path) -> None:
        import av

        self.container = av.open(str(path))
        self.frames = self.container.decode(video=0)
        self.last = None

    def take(self) -> tuple[np.ndarray, bool]:
        try:
            frame = next(self.frames)
        except StopIteration:
            if self.last is None:
                raise RuntimeError("comparison video has no frames")
            return self.last, True
        self.last = frame.to_ndarray(format="rgb24")
        return self.last, False

    def close(self) -> None:
        self.container.close()


def _header(label: str, step: int, held: bool) -> str:
    state = "held" if held else f"step {step}"
    return f"{label}   {state}"


def _font(size: int):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()
