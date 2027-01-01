"""`emmykit.media`: `set_system_volume` falling back to pactl (pulsectl and pactl faked), `find_ffmpeg`, and cutting a video."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from emmykit.media import (
    extract_and_concatenate_segments,
    find_ffmpeg,
    get_video_duration_seconds,
    set_system_volume,
)

# What `pactl get-sink-volume` prints for a sink at 50%.
PACTL_AT_50 = (
    "Volume: front-left: 32768 /  50% / -18.06 dB,   "
    "front-right: 32768 /  50% / -18.06 dB\n"
)


@pytest.fixture
def pactl_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Answer pactl commands as a sink at 50% would, and record them; run on "Linux"."""
    calls: list[list[str]] = []

    def run(cmd: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "pactl"
        calls.append(cmd)
        stdout = PACTL_AT_50 if cmd[1] == "get-sink-volume" else ""
        return subprocess.CompletedProcess(cmd, 0, stdout, "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sys, "platform", "linux")
    return calls


def test_falls_back_to_pactl_when_pulsectl_cannot_load(
    monkeypatch: pytest.MonkeyPatch, pactl_calls: list[list[str]]
) -> None:
    """pulsectl installed but libpulse missing: pactl sets the volume instead.

    Fails with UnboundLocalError if the `except PulseError` clause is reached
    before `PulseError` was imported.
    """
    def missing_libpulse(name: str) -> object:
        raise OSError("libpulse.so.0: cannot open shared object file")

    broken = types.ModuleType("pulsectl")
    broken.__getattr__ = missing_libpulse  # type: ignore[method-assign]
    monkeypatch.setitem(sys.modules, "pulsectl", broken)

    set_system_volume(50)

    assert ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "50%"] in pactl_calls


def test_falls_back_to_pactl_when_pulsectl_is_not_installed(
    monkeypatch: pytest.MonkeyPatch, pactl_calls: list[list[str]]
) -> None:
    """Without pulsectl at all, pactl sets the volume."""
    monkeypatch.setitem(sys.modules, "pulsectl", None)

    set_system_volume(50)

    assert ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "50%"] in pactl_calls


def test_stale_ffmpeg_variable_falls_through_to_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An FFMPEG variable naming a missing file is skipped with a warning.

    Fails if find_ffmpeg raises FileNotFoundError instead of trying PATH next.
    """
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\n")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("FFMPEG", os.fspath(tmp_path / "gone" / "ffmpeg"))
    for key in ("FFMPEG_PATH", "IMAGEIO_FFMPEG_EXE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", os.fspath(tmp_path))

    assert find_ffmpeg() == os.fspath(ffmpeg)
    assert "FFMPEG" in caplog.text


def test_duration_falls_back_to_the_longest_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a container duration, the longest stream's duration is used.

    The fake ffprobe, like the real one, lists streams only when asked with
    -show_streams. Fails if that flag is missing, which leaves the stream
    fallback nothing to read.
    """
    fake = tmp_path / "bin" / "ffprobe"
    fake.parent.mkdir()
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "out = {'format': {}}\n"
        "if '-show_streams' in sys.argv:\n"
        "    out['streams'] = [{'duration': '3.0'}, {'duration': '12.5'}]\n"
        "print(json.dumps(out))\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", os.fspath(fake.parent))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")

    assert get_video_duration_seconds(video) == 12.5


# ---- extract_and_concatenate_segments, with the real ffmpeg ----

WIDTH, HEIGHT, FPS = 160, 120, 10


def _ffmpeg(*args: str) -> bytes:
    """Run the real ffmpeg, and return what it writes to its output."""
    program = find_ffmpeg()
    assert program is not None
    command = [program, "-v", "error", *args]
    return subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE).stdout


@pytest.fixture
def black_video(tmp_path: Path) -> Path:
    """Six seconds of black, with a tone."""
    path = tmp_path / "black.mp4"
    _ffmpeg("-f", "lavfi", "-i", f"color=black:s={WIDTH}x{HEIGHT}:r={FPS}:d=6", "-f", "lavfi", "-i", "sine=d=6",
            "-pix_fmt", "yuv420p", os.fspath(path))
    return path


def _frames_with_text(video: Path) -> str:
    """Return a character for each frame of a black video: "#" if something bright is on it, else "."."""
    pixels = _ffmpeg("-i", os.fspath(video), "-f", "rawvideo", "-pix_fmt", "gray", "-")
    size = WIDTH * HEIGHT
    return "".join("#" if max(pixels[i:i + size]) > 128 else "." for i in range(0, len(pixels), size))


@pytest.mark.parametrize("name", ["plain.srt", r"it's [a], b;c:d\e.srt"])
def test_subtitles_are_drawn_when_the_original_shows_them(tmp_path: Path, black_video: Path, name: str) -> None:
    """A line from 4.0 to 4.5 s is on the first half of a segment that starts at 4 s.

    Fails if nothing is drawn, if the times are taken for those of the new video, or if a
    character of the file's name is read as ffmpeg's own syntax.
    """
    subtitles = tmp_path / name
    subtitles.write_text("1\n00:00:04,000 --> 00:00:04,500\nHELLO\n")
    output = tmp_path / "cut.mp4"

    extract_and_concatenate_segments(black_video, [(0, 1), (4, 5)], output, subtitles)

    assert _frames_with_text(output) == "." * 10 + "#" * 5 + "." * 5


def test_segments_need_no_subtitles(tmp_path: Path, black_video: Path) -> None:
    """Fails if a video can't be cut without a subtitle file."""
    output = tmp_path / "cut.mp4"
    extract_and_concatenate_segments(black_video, [(0, 1), (4, 5)], output)
    assert _frames_with_text(output) == "." * 20


def test_a_missing_subtitle_file_is_reported_before_any_work(tmp_path: Path, black_video: Path) -> None:
    """Fails if the caller only learns that ffmpeg failed, or gets a video without the subtitles."""
    output = tmp_path / "cut.mp4"
    with pytest.raises(FileNotFoundError, match="gone.srt"):
        extract_and_concatenate_segments(black_video, [(0, 1)], output, tmp_path / "gone.srt")
    assert not output.exists()


def test_an_ffmpeg_that_cannot_draw_subtitles_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Some builds have no libass, and so no such filter. Fails if that is left to ffmpeg's own message."""
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\necho ' .. trim              V->V       Pick one continuous section, drop subtitles .'\n")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("FFMPEG", os.fspath(ffmpeg))
    subtitles = tmp_path / "a.srt"
    subtitles.write_text("1\n00:00:00,000 --> 00:00:01,000\nHELLO\n")
    with pytest.raises(RuntimeError, match="libass"):
        extract_and_concatenate_segments(tmp_path / "in.mp4", [(0, 1)], tmp_path / "out.mp4", subtitles)
