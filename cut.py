#!/usr/bin/env python3
"""Cuts pieces out of a recording by a plan, moves the chapters, takes a picture of every join.

  cut.py VIDEO PLAN [--out FOLDER] [--check]

The plan is a text file, times are those of the original recording:

  title Team meeting, part 1
  cut 0:00-0:45 setting up
  cut 21:10-21:40 a phone call
  chapter 0:45 The plan

In FOLDER: <name>.mp4, youtube.txt (the title and the chapters), joins/*.jpg.
Exit code: 0 means done and checked again, 1 means an error in the plan or in the file.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MARK = ".made-by-cut"
# Containers that hold the video themselves. HLS, DASH, concat and the like only name other files
FORMATS = "asf,avi,flv,matroska,mov,mpeg,mpegts"
CHAPTER_MIN_S = 10
TIME = r"(?:\d+:)?\d{1,2}:\d{2}(?:\.\d+)?"
FADE_S = 0.02
WORDS = {"title": "title|название", "cut": "cut|вырезать", "chapter": "chapter|глава"}


class Failure(Exception):
    """An error for the user: printed in one line, without a traceback."""


def seconds(text: str) -> float:
    total = 0.0
    parts = text.split(":")
    if any(float(p) >= 60 for p in parts[1:]):
        raise Failure(f"wrong time {text}")
    for p in parts:
        total = total * 60 + float(p)
    return total


def clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def read_plan(text: str) -> tuple[str, list[tuple[float, float]], list[tuple[float, str]]]:
    title, cuts, chapters = "", [], []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if m := re.fullmatch(rf"(?:{WORDS['title']})\s+(.+)", line):
            title = m[1].strip()
        elif m := re.fullmatch(rf"(?:{WORDS['cut']})\s+({TIME})\s*[-–—]\s*({TIME})(?:\s+.*)?", line):
            a, b = seconds(m[1]), seconds(m[2])
            if b <= a:
                raise Failure(f"line {n}: the cut ends before it starts")
            cuts.append((a, b))
        elif m := re.fullmatch(rf"(?:{WORDS['chapter']})\s+({TIME})\s+(.+)", line):
            chapters.append((seconds(m[1]), m[2].strip()))
        else:
            raise Failure(f"line {n} is not understood: {line}")
    return title, sorted(cuts), sorted(chapters)


def keep(cuts: list[tuple[float, float]], total: float) -> list[tuple[float, float]]:
    out, pos = [], 0.0
    for a, b in cuts:
        if a >= total:
            raise Failure(f"the cut at {clock(a)} is past the end of the recording ({clock(total)})")
        if a > pos:
            out.append((pos, a))
        pos = max(pos, b)
    if pos < total:
        out.append((pos, total))
    if not out:
        raise Failure("the plan cuts out the whole recording")
    return out


def moved(t: float, parts: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(t, b) - a) for a, b in parts)


def check_chapters(chapters: list[tuple[int, str]], total: float) -> None:
    if len(chapters) < 3:
        raise Failure("YouTube shows chapters when there are three or more")
    if chapters[0][0] != 0:
        raise Failure(f"the first chapter must be at 0:00, it is at {clock(chapters[0][0])}")
    ends = [t for t, _ in chapters[1:]] + [total]
    for (t, name), end in zip(chapters, ends):
        if end - t < CHAPTER_MIN_S:
            raise Failure(f"chapter «{name}» is shorter than {CHAPTER_MIN_S} s after the cuts: remove or join it")


def run_tool(*cmd: str) -> str:
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        raise Failure(f"{cmd[0]} is not installed") from None
    if r.returncode:
        why = "not a video: this kind of file is not accepted" if "not on whitelist" in r.stderr else r.stderr
        raise Failure(f"{cmd[0]}: {why.strip()[-600:] or f'failed with the code {r.returncode}'}")
    return r.stdout


def source(path: Path) -> list[str]:
    # A name like "a:b.mp4" is an address for ffmpeg. A playlist named like a recording would make it read other files
    return ["-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", f"file:{path}"]


def probe(path: Path) -> tuple[float, int, int]:
    """The length, the number of pictures and the number of sounds."""
    d = json.loads(run_tool("ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type:"
                            "stream_disposition=attached_pic",
                            "-of", "json", *source(path)))
    kinds = [s.get("codec_type") for s in d.get("streams", []) if not s.get("disposition", {}).get("attached_pic")]
    if "duration" not in d.get("format", {}):
        raise Failure(f"{path}: the length is unknown")
    return float(d["format"]["duration"]), kinds.count("video"), kinds.count("audio")


def ffmpeg(*args: str) -> None:
    run_tool("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args)


def assemble(src: Path, parts: list[tuple[float, float]], out: Path) -> None:
    inputs, graph, labels = [], [], ""
    for i, (a, b) in enumerate(parts):
        inputs += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", *source(src)]
        end = max(0.0, b - a - FADE_S)
        graph.append(f"[{i}:a:0]afade=t=in:d={FADE_S},afade=t=out:st={end:.3f}:d={FADE_S}[a{i}]")
        labels += f"[{i}:V:0][a{i}]"
    graph.append(f"{labels}concat=n={len(parts)}:v=1:a=1[whole][a]")
    # H.264 takes even sides only, and a recording of a window may have any
    graph.append("[whole]crop=trunc(iw/2)*2:trunc(ih/2)*2[v]")
    # Without -map_metadata -1 the title, the date and the place of the original would travel into the result
    ffmpeg(*inputs, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]", "-map_metadata", "-1",
           "-map_chapters", "-1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", f"file:{out}")


def picture_joins(video: Path, parts: list[tuple[float, float]], total: float, folder: Path) -> int:
    """Half a second before each join on the left, half a second after it on the right."""
    folder.mkdir()
    pos, n = 0.0, 0
    for a, b in parts[:-1]:
        pos += b - a
        n += 1
        picture = folder / f"join-{n:02d}-{clock(pos).replace(':', '-')}.jpg"
        before, after = max(0.0, pos - 0.5), min(total - 0.1, pos + 0.5)
        ffmpeg("-ss", f"{before:.3f}", *source(video), "-ss", f"{after:.3f}", *source(video),
               "-filter_complex", "[0:v][1:v]hstack,scale=1600:-2", "-frames:v", "1", "-update", "1",
               f"file:{picture}")
    return n


def own_folder(out: Path, *inputs: Path) -> None:
    """The result goes to a new folder or to one made from this very video, and never where the inputs are."""
    st = inputs[0].stat()
    mark = json.dumps([os.fsencode(inputs[0].name).decode("utf-8", "replace"), st.st_size, st.st_mtime_ns])
    if out.exists():
        if any(out.resolve() in f.resolve().parents for f in inputs):
            raise Failure(f"the original or the plan is in {out}: choose another --out")
        made = out / MARK
        if not out.is_dir() or (any(out.iterdir()) and not (made.is_file() and made.read_bytes() == mark.encode())):
            raise Failure(f"{out} holds something else or a cut of another video: choose another --out, a new folder")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARK).write_text(mark, encoding="utf-8")


def run(a: argparse.Namespace) -> None:
    if not a.video.is_file():
        raise Failure(f"no such file: {a.video}")
    try:
        text = a.plan.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise Failure(f"the plan cannot be read: {e}") from None
    total, pictures, sounds = probe(a.video)
    if not (pictures and sounds):
        raise Failure("the file has no video or no sound")
    if pictures > 1 or sounds > 1:
        print("the file has several pictures or sound tracks: the first of each is kept", file=sys.stderr)
    title, cuts, chapters = read_plan(text)
    parts = keep(cuts, total)
    expected = sum(b - s for s, b in parts)
    placed = [(int(moved(t, parts)), name) for t, name in chapters]
    if chapters:
        check_chapters(placed, expected)
    print(f"was {clock(total)}, cuts {len(cuts)}, will be {clock(expected)}, chapters {len(placed)}")
    description = "\n".join([title, "", *(f"{clock(t)} {name}" for t, name in placed)]).strip() + "\n"
    if a.check:
        print(description, end="")
        return

    out = a.out or a.video.parent / f"{a.video.stem}-cut"
    own_folder(out, a.video, a.plan)
    video = out / f"{a.video.stem}.mp4"
    # The new result takes the place of the old one only when all of it is ready
    with tempfile.TemporaryDirectory(dir=out, prefix=".new-") as new:
        made = Path(new, "video.mp4")
        assemble(a.video, parts, made)
        got, pictures, sounds = probe(made)
        if not (pictures and sounds) or abs(got - expected) > 1 + 0.1 * len(parts):
            raise Failure(f"the result is {got:.1f} s instead of {expected:.1f} s, pictures {pictures}, sounds {sounds}")
        text = Path(new, "youtube.txt")
        text.write_text(description, encoding="utf-8")
        joins = picture_joins(made, parts, got, Path(new, "joins"))
        (out / "joins").mkdir(exist_ok=True)
        for old in (out / "joins").glob("join-*.jpg"):
            old.unlink()
        for picture in Path(new, "joins").iterdir():
            picture.replace(out / "joins" / picture.name)
        text.replace(out / text.name)
        made.replace(video)
    print(f"DONE: {video} ({clock(got)}), youtube.txt, pictures of joins: {joins}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Cuts pieces out of a recording by a plan and moves the chapters.")
    ap.add_argument("video", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="folder for the result, default <name>-cut next to the video")
    ap.add_argument("--check", action="store_true", help="check the plan only, make no video")
    sys.stdout.reconfigure(errors="backslashreplace")
    try:
        run(ap.parse_args())
    except (Failure, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped: nothing is changed", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
