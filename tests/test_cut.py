"""cut.py: the plan, the chapters, and a cut of a made-up clip. Needs ffmpeg only."""
import argparse
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "cut.py"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("cut", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

PLAN = """title Trial: part 1
# a comment
cut 0:00-0:10 before the start
cut 0:30-0:35 private
chapter 0:10 First
chapter 0:25 Second
chapter 0:42 Third
"""


def clip(path, seconds, *extra, video="color=blue:s=320x180:r=25"):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"{video}:d={seconds}", "-f", "lavfi", "-i",
                    f"sine=f=440:d={seconds}", *extra, "-preset", "ultrafast", "-shortest", f"file:{path}"], check=True)


def traps(folder, inner):
    """Files that name `inner` instead of holding a recording, one per kind."""
    ts, plain = Path(inner), f"file '{inner}'"
    return {"hls": f"#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\n{ts}\n#EXT-X-ENDLIST\n",
            "hls-net": "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:9/a.ts\n#EXT-X-ENDLIST\n",
            "concat": f"ffconcat version 1.0\n{plain}\nduration 2\n",
            "sdp": "v=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=audio 9 RTP/AVP 0\n",
            "dash": '<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static"><Period><AdaptationSet '
                    f'mimeType="video/mp4"><Representation id="1" bandwidth="1"><BaseURL>{ts}</BaseURL></Representation>'
                    "</AdaptationSet></Period></MPD>"}


def cut(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


class Plan(unittest.TestCase):
    def test_chapters_move_by_the_cuts(self):
        title, cuts, chapters = m.read_plan(PLAN)
        parts = m.keep(cuts, 60)
        self.assertEqual(title, "Trial: part 1")
        self.assertEqual(parts, [(10, 30), (35, 60)])
        self.assertEqual([m.moved(t, parts) for t, _ in chapters], [0, 15, 27])

    def test_russian_words(self):
        plan = PLAN.replace("title", "название").replace("chapter", "глава").replace("cut ", "вырезать ")
        self.assertIn("вырезать 0:00", plan)
        self.assertEqual(m.read_plan(plan), m.read_plan(PLAN))

    def test_chapter_inside_a_cut_lands_on_the_join(self):
        self.assertEqual(m.moved(32, [(10, 30), (35, 60)]), 20)

    def test_overlapping_cuts(self):
        self.assertEqual(m.keep([(5, 20), (10, 15), (18, 25)], 40), [(0, 5), (25, 40)])

    def test_errors_in_the_plan(self):
        for bad in ("cut 0:20-0:10", "remove 0:10-0:20", "chapter 0:75 Name"):
            with self.assertRaises(m.Failure, msg=bad):
                m.read_plan(bad)
        with self.assertRaises(m.Failure):
            m.keep([(0, 60)], 60)
        with self.assertRaises(m.Failure):
            m.keep([(70, 80)], 60)

    def test_youtube_rules(self):
        m.check_chapters([(0, "a"), (10, "b"), (20, "c")], 30)
        for bad in ([(0, "a"), (10, "b")], [(1, "a"), (12, "b"), (25, "c")], [(0, "a"), (9, "b"), (20, "c")],
                    [(0, "a"), (10, "b"), (25, "c")]):
            with self.assertRaises(m.Failure, msg=str(bad)):
                m.check_chapters(bad, 30)


class Video(unittest.TestCase):
    def test_what_was_cut_is_gone(self):
        """Red and loud stand only inside the cuts: the result must have neither."""
        with tempfile.TemporaryDirectory() as d:
            src, plan, out = Path(d, "10:30 в.mp4"), Path(d, "plan.txt"), Path(d, "result")
            plan.write_text(PLAN, encoding="utf-8")
            bad = "between(t,0,9.9)+between(t,30.1,34.9)"
            clip(src, 60, "-vf", f"drawbox=c=red:t=fill:enable='{bad}'",
                 "-af", f"volume='if({bad},1,0.01)':eval=frame", "-metadata", "title=SECRET-TITLE")
            before = src.read_bytes()
            self.assertIn(b"SECRET-TITLE", before)
            r = cut(src, plan, "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(src.read_bytes(), before)
            made = out / src.name
            self.assertNotIn(b"SECRET-TITLE", made.read_bytes())
            self.assertAlmostEqual(m.probe(made)[0], 45, delta=0.3)
            self.assertEqual((out / "youtube.txt").read_text(encoding="utf-8").splitlines(),
                             ["Trial: part 1", "", "0:00:00 First", "0:00:15 Second", "0:00:27 Third"])
            self.assertEqual([p.name for p in (out / "joins").iterdir()], ["join-01-0-00-20.jpg"])
            rgb = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f"file:{made}", "-vf", "scale=1:1", "-f",
                                  "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
            self.assertLess(max(rgb[0::3]), 60)
            vol = subprocess.run(["ffmpeg", "-i", f"file:{made}", "-af", "volumedetect", "-f", "null", "-"],
                                 capture_output=True, text=True).stderr
            self.assertLess(float(vol.split("max_volume: ")[1].split(" ")[0]), -40)

    def test_only_its_own_folder_is_written_to(self):
        with tempfile.TemporaryDirectory() as d:
            here, plans, other = Path(d, "here"), Path(d, "plans"), Path(d, "other")
            for folder in (here, plans, other):
                folder.mkdir()
            src, plan = here / "a.mkv", plans / "youtube.txt"
            plan.write_text("cut 0:00-0:01\n", encoding="utf-8")
            clip(src, 3)
            (here / "a.mp4").write_text("another original")
            (other / "a.mp4").write_text("someone's file")
            (d_file := Path(d, "file")).write_text("x")
            before = {p: p.read_bytes() for p in Path(d).rglob("*") if p.is_file()}
            for out in (here, plans, other, d_file):
                r = cut(src, plan, "--out", out)
                self.assertEqual(r.returncode, 1, out)
                self.assertIn("choose another --out", r.stderr)
            self.assertEqual({p: p.read_bytes() for p in Path(d).rglob("*") if p.is_file()}, before)
            for _ in range(2):
                r = cut(src, plan)
                self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((here / "a-cut" / "a.mp4").is_file())
            clip(plans / "a.mkv", 4)
            made = (here / "a-cut" / "a.mp4").read_bytes()
            self.assertIn("another video", cut(plans / "a.mkv", plan, "--out", here / "a-cut").stderr)
            self.assertEqual((here / "a-cut" / "a.mp4").read_bytes(), made)
            inside = here / "a-cut" / "youtube.txt"
            inside.write_text("cut 0:00-0:02\n")
            self.assertIn("choose another --out", cut(src, inside).stderr)
            self.assertEqual(inside.read_text(), "cut 0:00-0:02\n")

    def test_check_makes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            src, plan = Path(d, "a.mp4"), Path(d, "plan.txt")
            plan.write_text("title T\ncut 0:00-0:01\n", encoding="utf-8")
            clip(src, 3)
            r = cut(src, plan, "--check")
            self.assertEqual((r.returncode, sorted(p.name for p in Path(d).iterdir())), (0, ["a.mp4", "plan.txt"]))

    def test_a_file_that_names_other_files_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            secret, plan = Path(d, "private", "secret.ts"), Path(d, "plan.txt")
            secret.parent.mkdir()
            clip(secret, 3)
            plan.write_text("cut 0:00-0:01\n", encoding="utf-8")
            for kind, text in traps(d, secret).items():
                for ending in ("mp4", "ts"):
                    src = Path(d, f"{kind}.{ending}")
                    src.write_text(text)
                    r = cut(src, plan)
                    self.assertEqual(r.returncode, 1, (kind, ending))
                    self.assertFalse(Path(d, f"{kind}-cut").exists())
                    if kind.startswith("hls") or kind == "concat":
                        self.assertIn("not accepted", r.stderr, (kind, ending))

    def test_a_relative_name_with_a_colon(self):
        with tempfile.TemporaryDirectory() as d:
            clip(Path(d, "10:30.mp4"), 3)
            Path(d, "plan.txt").write_text("cut 0:00-0:01\n", encoding="utf-8")
            r = subprocess.run([sys.executable, str(SCRIPT), "10:30.mp4", "plan.txt", "--out", "x:y"], cwd=d,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_ffmpeg_opens_local_files_of_listed_kinds(self):
        args = m.source(Path("a.mp4"))
        self.assertEqual(args[:3] + args[4:], ["-protocol_whitelist", "file", "-format_whitelist", "-i", "file:a.mp4"])
        self.assertFalse({"hls", "dash", "concat", "sdp", "image2", "lavfi", "imf"} & set(args[3].split(",")))

    def test_a_recording_of_a_window(self):
        with tempfile.TemporaryDirectory() as d:
            src, plan = Path(d, "a.mkv"), Path(d, "plan.txt")
            plan.write_text("cut 0:01-0:02\n", encoding="utf-8")
            clip(src, 3, "-pix_fmt", "yuv444p", "-map", "0", "-map", "1", "-map", "1", video="testsrc=s=321x181:r=25")
            r = cut(src, plan)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("the first of each is kept", r.stderr)
            size = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "csv=p=0",
                                   f"{d}/a-cut/a.mp4"], capture_output=True, text=True).stdout.split()
            self.assertEqual(size, ["video,320,180", "audio"])

    def test_a_cover_is_not_a_video(self):
        with tempfile.TemporaryDirectory() as d:
            plan, sound, film = Path(d, "plan.txt"), Path(d, "a.m4a"), Path(d, "b.mp4")
            plan.write_text("cut 0:01-0:02\n", encoding="utf-8")
            cover = ["-f", "lavfi", "-i", "color=red:s=64x64:d=0.04:r=25"]
            subprocess.run(["ffmpeg", "-v", "error", *cover, "-f", "lavfi", "-i", "sine=d=3", "-map", "0", "-map", "1", "-c:v",
                            "mjpeg", "-disposition:v", "attached_pic", "-f", "mp4", str(sound)], check=True)
            self.assertIn("no video", cut(sound, plan).stderr)
            clip(Path(d, "c.mp4"), 3)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(sound), "-i", f"{d}/c.mp4", "-map", "0:v", "-map", "1", "-c", "copy",
                            "-disposition:v:0", "attached_pic", str(film)], check=True)
            self.assertEqual(cut(film, plan).returncode, 0)
            self.assertEqual(m.probe(Path(d, "b-cut", "b.mp4"))[1:], (1, 1))
            size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width", "-of",
                                   "csv=p=0", f"{d}/b-cut/b.mp4"], capture_output=True, text=True).stdout.strip()
            self.assertEqual(size, "320")

    def test_a_failure_keeps_the_old_result(self):
        with tempfile.TemporaryDirectory() as d:
            src, plan, out = Path(d, "a.mp4"), Path(d, "plan.txt"), Path(d, "out")
            plan.write_text("cut 0:01-0:02\n", encoding="utf-8")
            clip(src, 4)
            self.assertEqual(cut(src, plan, "--out", out).returncode, 0)
            before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
            self.assertEqual(sorted(p.name for p in before),
                             [m.MARK, "a.mp4", "join-01-0-00-01.jpg", "youtube.txt"])
            plan.write_text("cut 0:01-0:03\n", encoding="utf-8")

            def broken(source, parts, target):
                target.write_bytes(b"half")
                raise m.Failure("no space left")

            def wrong(*args):
                raise m.Failure("no picture")

            for name, act in (("assemble", broken), ("picture_joins", wrong)):
                with mock.patch.object(m, name, side_effect=act), redirect_stdout(io.StringIO()), \
                        self.assertRaises(m.Failure):
                    m.run(argparse.Namespace(video=src, plan=plan, out=out, check=False))
                self.assertEqual({p: p.read_bytes() for p in out.rglob("*") if p.is_file()}, before, name)

    def test_a_name_that_is_not_text(self):
        with tempfile.TemporaryDirectory() as d:
            src, plan = os.fsencode(d) + b"/r\xff.mp4", Path(d, "plan.txt")
            plan.write_text("cut 0:00-0:01\n", encoding="utf-8")
            clip(Path(d, "r.mp4"), 3)
            os.rename(Path(d, "r.mp4"), src)
            r = subprocess.run([sys.executable, str(SCRIPT), src, str(plan)], capture_output=True,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8:strict"})
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_errors_are_one_line(self):
        with tempfile.TemporaryDirectory() as d:
            r = cut(Path(d, "none.mp4"), Path(d, "none.txt"))
            self.assertEqual(r.returncode, 1)
            self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
