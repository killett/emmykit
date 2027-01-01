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


# What is said in the black video: the first line from 0.5 to 1.5 s, the second from 4.0 to 4.5 s.
SRT = "1\n00:00:00,500 --> 00:00:01,500\nFIRST\n\n2\n00:00:04,000 --> 00:00:04,500\nSECOND\n"


def _streams(video: Path) -> str:
    """Return what ffmpeg says of the streams of a video."""
    program = find_ffmpeg()
    assert program is not None
    command = [program, "-hide_banner", "-i", os.fspath(video)]
    return subprocess.run(command, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True).stderr


def _track(video: Path, form: str = "srt") -> str:
    """Return the subtitle track of a video, as the text of a subtitle file."""
    return _ffmpeg("-i", os.fspath(video), "-map", "0:s", "-f", form, "-").decode()


@pytest.mark.parametrize("name", ["cut.mp4", "cut.mkv"])
def test_subtitles_are_a_track_that_follows_the_cuts(tmp_path: Path, black_video: Path, name: str) -> None:
    """Cut to 0-1 s and 4-5 s, the first line ends with its segment, and the second starts right after it.

    Fails if the text is drawn into the picture, where it can't be turned off, if it has the
    times of the original, or if a player would not show the track unless asked to.
    """
    subtitles = tmp_path / "a.srt"
    subtitles.write_text(SRT)
    output = tmp_path / name

    extract_and_concatenate_segments(black_video, [(0, 1), (4, 5)], output, subtitles)

    assert _track(output) == ("1\n00:00:00,500 --> 00:00:01,000\nFIRST\n\n"
                              "2\n00:00:01,000 --> 00:00:01,500\nSECOND\n\n")
    assert _frames_with_text(output) == "." * 20
    assert [line.endswith("(default)") for line in _streams(output).splitlines() if "Subtitle:" in line] == [True]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.srt", "black.mp4", name]


def test_subtitles_stay_in_time_after_many_cuts(tmp_path: Path, black_video: Path) -> None:
    """A cut of 0.11 s shows two frames of 0.1 s, so ten of them take 2 s.

    Fails if the new times are summed from the cuts, which gives 1.1 s and falls further
    behind with every one.
    """
    subtitles = tmp_path / "a.srt"
    subtitles.write_text(SRT)
    output = tmp_path / "cut.mkv"
    extract_and_concatenate_segments(black_video, [(0, 0.11)] * 10 + [(4, 5)], output, subtitles)
    assert _track(output) == "1\n00:00:02,000 --> 00:00:02,500\nSECOND\n\n"


def test_an_mkv_keeps_the_style_of_ass_subtitles(tmp_path: Path, black_video: Path) -> None:
    """Fails if the subtitles are reduced to plain text where the file can hold more."""
    style = "Style: Big,Courier New,40,&H0000FFFF"
    subtitles = tmp_path / "a.ass"
    subtitles.write_text("[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour\n"
                         f"{style}\n\n[Events]\nFormat: Layer, Start, End, Style, Text\n"
                         "Dialogue: 0,0:00:04.00,0:00:04.50,Big,{\\pos(10,20)}HELLO\n")
    output = tmp_path / "cut.mkv"
    extract_and_concatenate_segments(black_video, [(4, 5)], output, subtitles)
    track = _track(output, "ass")
    assert style in track
    assert [line for line in track.splitlines() if line.startswith("Dialogue:")] == [
        "Dialogue: 0,0:00:00.00,0:00:00.50,Big,{\\pos(10,20)}HELLO"]


def test_subtitles_in_an_older_encoding_keep_every_line(tmp_path: Path, black_video: Path) -> None:
    """Fails if the file goes to ffmpeg as it is, which leaves out a line that is not UTF-8."""
    subtitles = tmp_path / "a.srt"
    subtitles.write_bytes(SRT.replace("SECOND", "Café").encode("latin-1"))
    output = tmp_path / "cut.mp4"
    extract_and_concatenate_segments(black_video, [(4, 5)], output, subtitles)
    assert _track(output) == "1\n00:00:00,000 --> 00:00:00,500\nCafé\n\n"


def test_cuts_without_a_line_give_a_video_and_a_warning(
    tmp_path: Path, black_video: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails if an empty track makes ffmpeg fail, or nobody learns that the subtitles are not there."""
    subtitles = tmp_path / "a.srt"
    subtitles.write_text(SRT)
    output = tmp_path / "cut.mp4"
    extract_and_concatenate_segments(black_video, [(2, 3)], output, subtitles)
    assert _frames_with_text(output) == "." * 10
    assert "Subtitle:" not in _streams(output)
    assert [record.getMessage() for record in caplog.records if record.levelname == "WARNING"] == [
        f"No subtitle of {subtitles} falls within the segments."]


def test_segments_need_no_subtitles(tmp_path: Path, black_video: Path) -> None:
    """Fails if a video can't be cut without a subtitle file."""
    output = tmp_path / "cut.mp4"
    extract_and_concatenate_segments(black_video, [(0, 1), (4, 5)], output)
    assert _frames_with_text(output) == "." * 20
    assert "Subtitle:" not in _streams(output)


@pytest.mark.parametrize(
    ("subtitles", "output", "error", "message"),
    [
        ("gone.srt", "cut.mp4", FileNotFoundError, r"gone\.srt"),
        ("a.srt", "cut.avi", ValueError, r"\.avi .*\.mkv, \.mp4"),
        ("empty.srt", "cut.mp4", ValueError, r"^Could not read subtitles from .*empty\.srt$"),
    ],
    ids=["missing", "no-track-in-avi", "empty"],
)
def test_subtitles_that_cannot_be_added_are_reported_before_any_work(
    tmp_path: Path, black_video: Path, subtitles: str, output: str, error: type[Exception], message: str
) -> None:
    """Fails if the caller learns it only after the video was encoded, or gets one without subtitles."""
    (tmp_path / "a.srt").write_text(SRT)
    (tmp_path / "empty.srt").write_text("")
    with pytest.raises(error, match=message):
        extract_and_concatenate_segments(black_video, [(0, 1)], tmp_path / output, tmp_path / subtitles)
    assert not (tmp_path / output).exists()
