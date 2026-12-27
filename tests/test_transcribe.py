"""transcribe.py without network and, but for one test, without models."""
import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "transcribe.py"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("transcribe", SCRIPT)
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def tone(path, seconds=2, src="sine=f=440:r=16000"):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, "-t", str(seconds), f"file:{path}"], check=True)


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


class Quiet(unittest.TestCase):
    def setUp(self):
        quiet = redirect_stderr(io.StringIO())
        self.err = quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)


class FillGaps(Quiet):
    def fill(self, regions, segs, failed=()):
        calls = []

        def giga(wav, regs=None):
            calls.append(regs)
            return [{"start": a, "end": b, "text": "filled"} for a, b in regs]

        with mock.patch.object(tr, "speech_regions", return_value=regions), \
                mock.patch.object(tr, "transcribe_giga", side_effect=giga):
            return tr.fill_gaps(Path("x.wav"), segs, list(failed)), calls

    def test_skipped_speech_is_filled_in_order(self):
        out, calls = self.fill([(0, 2), (5, 9)], [{"start": 5, "end": 9, "text": "here"}])
        self.assertEqual(calls, [[(0, 2)]])
        self.assertEqual([(s["start"], s.get("filled", False)) for s in out], [(0, True), (5, False)])

    def test_short_speech_is_ignored(self):
        self.assertEqual(self.fill([(20, 20.5)], []), ([], []))

    def test_threshold(self):
        self.assertEqual(self.fill([(10, 12)], [{"start": 10, "end": 10.5, "text": "a"}])[1], [[(10, 12)]])
        self.assertEqual(self.fill([(0, 10)], [{"start": 0, "end": 3, "text": "a"}])[1], [])
        self.assertEqual(self.fill([(0, 10)], [{"start": 0, "end": 2.9, "text": "a"}])[1], [[(0, 10)]])

    def test_all_speech_of_a_failed_piece_is_filled(self):
        cloud = [{"start": 20, "end": 28, "text": "cloud"}]
        speech = [(2, 2.8), (5, 5.9), (12, 28), (40, 40.8)]
        self.assertEqual(self.fill(speech, cloud, [(0, 20)])[1], [[(2, 2.8), (5, 5.9), (12, 20)]])
        self.assertEqual(self.fill(speech, [], [(0, 20), (20, 50)])[1], [speech])
        self.assertEqual(self.fill([(0, 30)], [{"start": 0, "end": 9, "text": "a"}, {"start": 21, "end": 30, "text": "b"}],
                                   [(10, 20)])[1], [[(10, 20)]])
        self.assertEqual(self.fill([(0, 30)], [], [(10, 20)])[1], [[(0, 10), (10, 20), (20, 30)]])
        self.assertEqual(self.fill([(0, 10.05), (20, 25)], [{"start": 0, "end": 10, "text": "a"}], [(10, 20)]),
                         self.fill([(0, 10), (20, 25)], [{"start": 0, "end": 10, "text": "a"}]))


class Cloud(Quiet):
    def cloud(self, answer, fill=True):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            with mock.patch.object(tr, "duration", return_value=20.0), \
                    mock.patch.object(tr, "cut_points", return_value=[0.0, 10.0, 20.0]), \
                    mock.patch.object(tr, "chunk_file", side_effect=lambda w, wk, i, a, b: work / f"chunk{i:03d}.ogg"), \
                    mock.patch.object(tr, "run_groq", side_effect=answer) as run, \
                    mock.patch.object(tr, "RETRY_S", 0):
                segs, self.failed = tr.transcribe_cloud("groq", Path("x.wav"), work, "ru", "", fill)
                return segs, run.call_count

    def test_offsets_and_a_failed_piece(self):
        def run(path, lang, prompt):
            if path.name == "chunk000.ogg":
                raise RuntimeError("Groq HTTP 429")
            return [{"start": 1.0, "end": 2.0, "text": "one"}, {"start": 9.0, "end": 12.0, "text": "two"}]

        out, calls = self.cloud(run)
        self.assertEqual([(s["start"], s["end"]) for s in out], [(11.0, 12.0), (19.0, 20.0)])
        self.assertEqual((calls, self.failed), (5, [(0.0, 10.0)]))

    def test_engines_do_not_take_pieces_of_each_other(self):
        sent = {}

        def run(engine):
            def answer(path, lang, prompt):
                sent.setdefault(engine, []).append(round(tr.duration(path)))
                return [{"start": 0.0, "end": 1.0, "text": engine}]
            return answer

        with tempfile.TemporaryDirectory() as d:
            wav = Path(d, "clean.wav")
            tone(wav, 800, "anullsrc=r=16000:cl=mono")
            with mock.patch.object(tr, "run_cf", side_effect=run("cf")), \
                    mock.patch.object(tr, "run_groq", side_effect=run("groq")):
                for engine in ("cf", "groq", "cf"):
                    segs, _ = tr.transcribe_cloud(engine, wav, Path(d), "ru", "", True)
                    self.assertEqual({s["text"] for s in segs}, {engine})
        self.assertEqual({e: (len(n), sum(n)) for e, n in sent.items()}, {"cf": (3, 800), "groq": (2, 800)})

    def test_keys_are_cut_out_of_errors(self):
        for engine, name in (("groq", "GROQ_API_KEY"), ("cf", "CLOUDFLARE_WORKERS_TOKEN")):
            for value in ("sk-SECRET", "sk-SECRET\r", " sk-SECRET\n"):
                with mock.patch.dict(os.environ, {name: value}):
                    for error in (ValueError(f"Invalid header value {('Bearer ' + value).encode()!r}"),
                                  RuntimeError(f"the server says: {value}")):
                        self.assertNotIn("SECRET", tr.hidden(error))
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "sk-SECRET\r"}):
            self.cloud(ValueError(r"Invalid header value b'Bearer sk-SECRET\r'"))
        self.assertIn("Invalid header", self.err.getvalue())
        self.assertNotIn("SECRET", self.err.getvalue())

    def test_without_filling_a_lost_piece_is_an_error(self):
        def second_fails(path, lang, prompt):
            if path.name == "chunk001.ogg":
                raise RuntimeError("Groq HTTP 500")
            return [{"start": 0.0, "end": 1.0, "text": "one"}]

        for answer in (tr.Refused("Groq HTTP 401"), second_fails):
            with self.assertRaisesRegex(tr.Failure, "Nothing is written"):
                self.cloud(answer, fill=False)

    def test_a_stop_sends_nothing_more(self):
        def answer(path, lang, prompt):
            if path.name == "chunk001.ogg":
                time.sleep(0.2)
                os.kill(os.getpid(), signal.SIGINT)
            else:
                time.sleep(0.1)
            raise RuntimeError("Groq HTTP -")

        with mock.patch.object(tr, "RETRY_S", 1), mock.patch.object(tr, "run_groq", side_effect=answer) as run, \
                mock.patch.object(tr, "duration", return_value=20.0), \
                mock.patch.object(tr, "cut_points", return_value=[0.0, 10.0, 20.0]), \
                mock.patch.object(tr, "chunk_file", side_effect=lambda w, wk, i, a, b: Path(f"/none/chunk{i:03d}.ogg")), \
                self.assertRaises(KeyboardInterrupt):
            tr.transcribe_cloud("groq", Path("x.wav"), Path("/none"), "ru", "", True)
        self.assertEqual((run.call_count, self.err.getvalue()), (2, ""))

    def test_a_refusal_is_not_repeated(self):
        self.assertEqual(self.cloud(tr.Refused("Groq HTTP 401")), ([], 2))


class Groq(unittest.TestCase):
    def call(self, stdout, prompt="p", key="gsk_TEST"):
        done = subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": key}), \
                mock.patch.object(tr.subprocess, "run", return_value=done) as run:
            return tr.run_groq(Path("/w;type=x/c.ogg"), "ru", prompt), run.call_args

    def test_answer(self):
        body = json.dumps({"segments": [{"start": 0.5, "end": 1.5, "text": "hi", "id": 0}]})
        self.assertEqual(self.call(body + "\n200")[0], [{"start": 0.5, "end": 1.5, "text": "hi"}])

    def test_a_text_without_times_is_not_silence(self):
        for answer in ({"text": "hi", "segments": []}, {"text": "hi"}, {}, [],
                       {"text": "hi", "segments": [{"start": 0, "end": 1, "text": " "}]}):
            with self.assertRaisesRegex(RuntimeError, "without", msg=answer):
                self.call(json.dumps(answer) + "\n200")
        self.assertEqual(self.call('{"text": "", "segments": []}\n200')[0], [])

    def test_errors(self):
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.call('{"error":"rate"}\n429')
        with self.assertRaisesRegex(tr.Refused, "401"):
            self.call('{"error":"key"}\n401')

    def test_the_key_is_not_among_arguments(self):
        _, (argv, kw) = self.call('{"segments": []}\n200')
        self.assertNotIn("gsk_TEST", " ".join(argv[0]))
        self.assertIn("gsk_TEST", kw["input"])

    def test_a_key_cannot_add_curl_options(self):
        for bad in ('x"\nurl = "http://example.com', "x y", "ключ", "x\\", ""):
            with self.assertRaises(tr.Failure) as why:
                self.call('{"segments": []}\n200', key=bad)
            self.assertNotIn(bad or "''", str(why.exception))
        self.assertIn("Bearer gsk_TEST\"", self.call('{"segments": []}\n200', key="gsk_TEST\r\n")[1][1]["input"])

    def test_a_prompt_is_text_and_never_a_file(self):
        _, (argv, _) = self.call('{"segments": []}\n200', prompt="@/etc/passwd")
        args = argv[0]
        self.assertEqual(args[args.index("prompt=@/etc/passwd") - 1], "--form-string")
        self.assertEqual([args[i + 1] for i, a in enumerate(args) if a == "-F"], ["file=@c.ogg"])


class Cloudflare(unittest.TestCase):
    ENV = {"CLOUDFLARE_ACCOUNT_ID": "acc/../x", "CLOUDFLARE_WORKERS_TOKEN": "cf_TEST"}

    def call(self, **urlopen):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, self.ENV), \
                mock.patch.object(tr.urllib.request, "urlopen", **urlopen) as opened:
            path = Path(d, "c.ogg")
            path.write_bytes(b"sound")
            return tr.run_cf(path, "ru", "p"), opened.call_args[0][0]

    def test_answer_and_address(self):
        body = io.BytesIO(json.dumps({"result": {"segments": [{"start": 0, "end": 1, "text": "hi"}]}}).encode())
        out, req = self.call(return_value=body)
        self.assertEqual(out, [{"start": 0, "end": 1, "text": "hi"}])
        self.assertIn("/accounts/acc%2F..%2Fx/ai/run/", req.full_url)

    def test_a_text_without_times_is_not_silence(self):
        for result, silence in (({"text": "hi"}, False), ({"text": "hi", "segments": []}, False),
                                ({"text": " "}, True), ({"text": "", "segments": []}, True),
                                ({}, False), ({"text": None}, False), ({"segments": None}, False), ({"word_count": 7}, False),
                                ({"text": "hi", "segments": [{"start": 0, "end": 1, "text": ""}]}, False)):
            answer = io.BytesIO(json.dumps({"result": result}).encode())
            if silence:
                self.assertEqual(self.call(return_value=answer)[0], [])
            else:
                with self.assertRaisesRegex(RuntimeError, "without times", msg=result):
                    self.call(return_value=answer)

    def test_a_refusal(self):
        error = urllib.error.HTTPError("https://x", 403, "no", {}, None)
        with self.assertRaisesRegex(tr.Refused, "^Cloudflare HTTP 403$"):
            self.call(side_effect=error)


class Giga(Quiet):
    def giga(self, regions):
        import numpy as np

        class Stream:
            def __init__(self):
                self.n, self.result = 0, mock.Mock(text="")

            def accept_waveform(self, sr, samples):
                self.n = len(samples)

        class Recognizer:
            create_stream = staticmethod(Stream)

            def decode_streams(self, streams):
                for st in streams:
                    st.result.text = f"{st.n / 16000:.0f} s"

        fake, sf = mock.Mock(), mock.Mock()
        fake.OfflineRecognizer.from_transducer.return_value = Recognizer()
        sf.read.return_value = (np.zeros(16000 * 100, dtype="float32"), 16000)
        with mock.patch.dict(sys.modules, {"sherpa_onnx": fake, "soundfile": sf}), mock.patch.object(tr, "need"):
            return tr.transcribe_giga(Path("x.wav"), regions), fake.OfflineRecognizer.from_transducer.call_count

    def test_every_region_in_batches(self):
        regions = [(float(i), i + 2.0) for i in range(0, 90, 2)]
        out, loads = self.giga(regions)
        self.assertEqual([(s["start"], s["end"], s["text"]) for s in out], [(a, b, "2 s") for a, b in regions])
        self.assertEqual(loads, 1)

    def test_no_speech_loads_no_model(self):
        self.assertEqual(self.giga([]), ([], 0))


class Speakers(unittest.TestCase):
    def split(self, voices, speakers=0):
        import numpy as np
        rng = np.random.default_rng(1)
        segs = [{"start": i * 3.0, "end": i * 3.0 + 2.0, "text": "x"} for i in range(len(voices))]
        rows = []
        for i, voice in enumerate(voices):
            v = np.eye(3, 16)[voice] + rng.normal(0, 0.05, 16)
            rows.append([i, 2.0, *(v / np.linalg.norm(v))])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tr, "voice_windows", return_value=np.array(rows)):
            tr.diarize(Path("x.wav"), segs, Path(d), speakers)
        return [s["speaker"] for s in segs]

    def test_three_voices_in_order_of_appearance(self):
        self.assertEqual(self.split([2, 0, 1] * 10), [0, 1, 2] * 10)

    def test_one_voice_is_not_split(self):
        self.assertEqual(set(self.split([0] * 20)), {0})

    def test_a_given_number(self):
        self.assertEqual(len(set(self.split([0, 1, 2] * 10, speakers=2))), 2)

    def test_silhouette_prefers_the_true_split(self):
        import numpy as np
        rng = np.random.default_rng(2)
        X = np.vstack([np.eye(2, 8)[k] + rng.normal(0, 0.05, 8) for k in (0, 0, 0, 1, 1, 1)])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        dist = 1 - X @ X.T
        self.assertGreater(tr.silhouette(dist, np.array([0, 0, 0, 1, 1, 1])), 0.8)
        self.assertLess(tr.silhouette(dist, np.array([0, 1, 0, 1, 0, 1])), 0)


class Files(unittest.TestCase):
    def test_a_piece_is_made_once_and_whole(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            tone(work / "a:b.wav")
            out = tr.chunk_file(work / "a:b.wav", work, 0, 0.0, 1.0)
            self.assertGreater(out.stat().st_size, 0)
            with mock.patch.object(tr, "run_tool") as tool:
                tr.chunk_file(work / "a:b.wav", work, 0, 0.0, 1.0)
            tool.assert_not_called()

    def test_a_file_that_names_other_files_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d, "private", "secret.ts")
            secret.parent.mkdir()
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", "-c:a", "aac", str(secret)], check=True)
            for kind, text in traps(d, secret).items():
                for ending in ("m4a", "ts", "wav"):
                    src = Path(d, f"{kind}.{ending}")
                    src.write_text(text)
                    for call in (lambda: tr.prepare(src, Path(d), False), lambda: tr.duration(src)):
                        with self.assertRaises(tr.Failure, msg=(kind, ending)):
                            call()
                    self.assertFalse(Path(d, "clean.wav").exists())

    def test_usual_recordings_are_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.mp3", "a.m4a", "a.ogg", "a.opus", "a.wav", "a.flac", "a.webm", "a.aac", "a.mp4", "a.mkv"):
                src, work = Path(d, name), Path(d, f"{name}-work")
                work.mkdir()
                rate = [] if name.endswith(("webm", "opus")) else ["-ar", "44100"]
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1:r=48000", *rate, str(src)], check=True)
                self.assertAlmostEqual(tr.duration(tr.prepare(src, work, False)), 1, delta=0.2, msg=name)

    def test_all_sound_tracks_are_heard(self):
        def loud(wav, start):
            r = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(start), "-t", "0.8", "-i", str(wav), "-af", "volumedetect",
                                "-f", "null", "-"], capture_output=True, text=True).stderr
            return float(re.search(r"max_volume: (\S+)", r)[1]) > -40

        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "a.mkv")
            only = "aevalsrc='if(between(t,{0},{0}+1),sin(2500*t),0)|0':d=4:s={1}"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=4", "-f", "lavfi", "-i",
                            only.format(0, 48000), "-itsoffset", "2", "-f", "lavfi", "-i",
                            "aevalsrc='if(between(t,1,2),sin(2500*t),0)':d=2:s=22050",
                            "-map", "0", "-map", "1", "-map", "2", "-c:a", "aac", str(src)], check=True)
            for track, heard in ((0, [True, False, True]), (1, [True, False, False]), (2, [False, False, True])):
                work = Path(d, str(track))
                work.mkdir()
                with redirect_stderr(io.StringIO()) as err:
                    wav = tr.prepare(src, work, False, track)
                self.assertEqual([loud(wav, t) for t in (0.1, 1.5, 3.1)], heard, track)
                self.assertIn("the file has 2 sound tracks", err.getvalue())
            with self.assertRaisesRegex(tr.Failure, "has 2 sound tracks"):
                tr.prepare(src, Path(d), False, 3)

    def test_joined_recordings_are_heard_to_the_end(self):
        with tempfile.TemporaryDirectory() as d:
            for ending, tracks in (("webm", 1), ("mkv", 1), ("flac", 1), ("mkv", 2), ("ogg", 1), ("ts", 1)):
                one, both, work = Path(d, f"one.{ending}"), Path(d, f"both.{ending}"), Path(d, f"{ending}{tracks}")
                work.mkdir()
                subprocess.run(["ffmpeg", "-v", "error", "-y", *["-f", "lavfi", "-i", "sine=d=3:r=48000"] * tracks,
                                *(x for i in range(tracks) for x in ("-map", str(i))),
                                *(["-c:a", "aac"] if ending == "ts" else []), str(one)], check=True)
                both.write_bytes(one.read_bytes() * 2)
                with redirect_stderr(io.StringIO()):
                    self.assertAlmostEqual(tr.duration(tr.prepare(both, work, False)), 6, delta=0.3, msg=(ending, tracks))

    def test_a_poor_first_track_does_not_spoil_the_second(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            src = Path(d, "a.mkv")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-f", "lavfi", "-i",
                            "sine=f=6000:r=48000", "-map", "0", "-map", "1", "-t", "2", "-c:a", "pcm_s16le", str(src)], check=True)
            wav = tr.prepare(src, Path(d), False)
            r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(wav), "-af", "highpass=f=5000,volumedetect", "-f", "null",
                                "-"], capture_output=True, text=True).stderr
            self.assertGreater(float(re.search(r"max_volume: (\S+)", r)[1]), -20)

    def test_a_track_without_a_decoder_is_left_out(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()) as err:
            src = Path(d, "a.mov")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=2", "-f", "lavfi", "-i", "sine=d=2", "-map", "0",
                            "-map", "1", "-c:a:0", "aac", "-c:a:1", "pcm_s16le", str(src)], check=True)
            whole = src.read_bytes()
            self.assertEqual(whole.count(b"sowt"), 1)
            src.write_bytes(whole.replace(b"sowt", b"apac"))
            self.assertAlmostEqual(tr.duration(tr.prepare(src, Path(d), False)), 2, delta=0.2)
            self.assertIn("cannot decode", err.getvalue())
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", "-c:a", "pcm_s16le", str(src)],
                           check=True)
            src.write_bytes(src.read_bytes().replace(b"sowt", b"apac"))
            with self.assertRaisesRegex(tr.Failure, "cannot decode"):
                tr.prepare(src, Path(d), False)

    def test_ffmpeg_opens_local_files_of_listed_kinds(self):
        args = tr.source(Path("a:b.m4a"))
        self.assertEqual(args[:3] + args[4:], ["-protocol_whitelist", "file", "-format_whitelist", "-i", "file:a:b.m4a"])
        self.assertFalse({"hls", "dash", "concat", "sdp", "image2", "lavfi", "imf"} & set(args[3].split(",")))

    def test_a_broken_run_leaves_no_half_file(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d, "bad.m4a")
            src.write_bytes(b"not a sound")
            with self.assertRaises(tr.Failure):
                tr.prepare(src, Path(d), False)
            self.assertFalse(Path(d, "clean.wav").exists())

    def test_cuts_fall_into_pauses(self):
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d, "a.wav")
            tone(wav, 30, "aevalsrc='if(between(t,11,12)+between(t,20,21),0,sin(2500*t))':s=16000")
            cuts = tr.cut_points(wav, 30.0, 10)
        self.assertEqual([round(c, 1) for c in cuts], [0.0, 11.5, 20.5, 30.0])

    def test_recordings_of_one_name_do_not_share_results(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("a", "1"), ("b", "2")):
                Path(d, name).mkdir()
                Path(d, name, "rec.m4a").write_text(text)
            one = tr.work_folder(Path(d, "a", "rec.m4a"), Path(d), "rec", "ru")
            self.assertEqual(one, tr.work_folder(Path(d, "a", "rec.m4a"), Path(d), "rec", "ru"))
            self.assertNotEqual(one, tr.work_folder(Path(d, "b", "rec.m4a"), Path(d), "rec", "ru"))
            self.assertNotEqual(one, tr.work_folder(Path(d, "a", "rec.m4a"), Path(d), "rec", "en"))
            self.assertEqual(one.stat().st_mode & 0o777, 0o700)
            rec = Path(d, "a", "rec.m4a")
            stamp = rec.stat().st_mtime_ns
            rec.write_text("changed")
            os.utime(rec, ns=(stamp, stamp))
            longer = tr.work_folder(rec, Path(d), "rec", "ru")
            os.utime(rec, ns=(stamp, stamp + 1000))
            self.assertEqual(len({one, longer, tr.work_folder(rec, Path(d), "rec", "ru")}), 3)

    def test_two_runs_on_one_recording_do_not_share_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "clean.wav")

            def second(*cmd):
                Path(cmd[-1].removeprefix("file:")).write_bytes(b"half")
                raise tr.Failure("stopped")

            def first(*cmd):
                Path(cmd[-1].removeprefix("file:")).write_bytes(b"whole")
                with mock.patch.object(tr, "run_tool", second), mock.patch.object(tr.os, "getpid", return_value=2), \
                        self.assertRaises(tr.Failure):
                    tr.ffmpeg(out=out)

            with mock.patch.object(tr, "run_tool", first), mock.patch.object(tr.os, "getpid", return_value=1):
                tr.ffmpeg(out=out)
            self.assertEqual({f.name: f.read_bytes() for f in Path(d).iterdir()}, {"clean.wav": b"whole"})

    def test_neighbours_of_a_result_survive(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("part-1.json", ".new-1.json", "1.json.tmp", "1"):
                Path(d, name).write_text("mine")
            tr.write(Path(d, "1.json"), "made")
            self.assertEqual({p.name: p.read_text() for p in Path(d).iterdir()},
                             {"1.json": "made", "part-1.json": "mine", ".new-1.json": "mine", "1.json.tmp": "mine",
                              "1": "mine"})
            with self.assertRaises(UnicodeEncodeError):
                tr.write(Path(d, "1.json"), "\udcff")
            self.assertEqual((Path(d, "1.json").read_text(), len(list(Path(d).iterdir()))), ("made", 5))

    def test_a_name_that_is_not_text(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(os.fsdecode(os.fsencode(d) + b"/r\xff.wav"))
            tone(src, 1, "anullsrc=r=16000:cl=mono")
            with mock.patch.object(sys, "argv", ["transcribe.py", str(src), "--out", f"{d}/out"]), \
                    mock.patch.object(tr.os, "nice"), redirect_stderr(io.StringIO()), \
                    mock.patch.object(tr, "transcribe_giga", return_value=[]):
                self.assertEqual(tr.main(), 0)
            self.assertEqual(sorted(p.suffix for p in Path(d, "out").iterdir() if p.is_file()), [".json", ".md"])

    def test_files_of_others_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d, "rec.m4a"), Path(d, "out")
            src.write_text("sound")
            mark = tr.mark_of(src)
            tr.check_results(mark, "rec", out)
            out.mkdir()
            made = {**mark, "md": tr.hashlib.sha256(b"ours").hexdigest(), "sum": tr.digest([]), "segments": []}
            (out / "rec.json").write_text(json.dumps(made))
            (out / "rec.raw.md").write_text("ours")
            tr.check_results(mark, "rec", out)
            for other in ('{"mine": 1}', "[1]", "not json", json.dumps({**mark, "id": "other"})):
                (out / "rec.json").write_text(other)
                with self.assertRaisesRegex(tr.Failure, "choose another --out", msg=other):
                    tr.check_results(mark, "rec", out)
            (out / "rec.json").unlink()
            with self.assertRaisesRegex(tr.Failure, "choose another --out"):
                tr.check_results(mark, "rec", out)

    def test_filled_phrases_are_marked(self):
        segs = [{"start": 0, "end": 1, "text": "cloud", "speaker": 0},
                {"start": 2, "end": 3, "text": "local", "speaker": 0, "filled": True},
                {"start": 3661, "end": 3662, "text": "other", "speaker": 1}]
        with tempfile.TemporaryDirectory() as d:
            tr.write(Path(d, "a.md"), tr.as_md(segs, "t", "m"))
            body = Path(d, "a.md").read_text(encoding="utf-8")
        self.assertIn("**[00:00:00] Speaker 1:** cloud local _[giga]_\n\n**[01:01:01] Speaker 2:** other\n", body)


class MadeUp(unittest.TestCase):
    def sift(self, *texts):
        with redirect_stderr(io.StringIO()) as err:
            out = tr.sift([{"start": 61.0, "end": 62.0, "text": t} for t in texts])
        self.printed = err.getvalue()
        return [(s["text"], s.get("doubtful", False)) for s in out]

    def test_only_a_whole_credit_is_removed_and_it_is_printed(self):
        for text in (
            "Субтитры сделал DimaTorzok", " Субтитры создавал DimaTorzok.", "DimaTorzok", "♪ субтитры и перевод: dimatorzok ♪",
            "Редактор субтитров А.Иванова Корректор Б.Петрова", "Корректор Б. Петрова", "Субтитры добавил DimaTorzok",
            "Субтитры подготовлены DimaTorzok", "Субтитры сделаны сообществом Amara.org", "Legendas pela comunidade Amara.org",
            "Субтитры создавались сообществом Amara.org", "Sous-titres réalisés par la communauté d'Amara.org",
            "Subtitles by the Amara.org community"):
            self.assertEqual(self.sift(text), [], text)
            self.assertIn(f"00:01:01: {text.strip()}", self.printed)

    def test_live_speech_stays(self):
        for text in (
            "Мария Егорова пришла к нам в марте", "Синецкая улица перекрыта", "Добавь субтитры к ролику",
            "Субтитры сделал мой брат", "Редактор субтитров у нас сломался", "Subtitles by hand take a day", "Редактор субтитров CapCut",
            "Субтитры сделал Иван", "Редактор субтитров Мария", "Subtitles by Friday", "Корректор Иванова", "Корректор? Я. Привет!",
            "Редактор субтитров? Я. Да.", "Редактор субтитров А. Потом", "Субтитры лежат на Amara.org",
            "Субтитры сделал Иван, а потом мы поехали на море"):
            self.assertEqual([t for t, _ in self.sift(text)], [text])
        for text in ("Мария Егорова пришла к нам в марте", "Добавь субтитры к ролику"):
            self.assertEqual(self.sift(text), [(text, False)])

    def test_what_a_person_could_say_stays_with_a_mark(self):
        for text in (
            "Спасибо за просмотр!", "Продолжение следует...", "Thank you for watching!", "Субтитры сделал Иван", "Редактор субтитров CapCut",
            "Ставьте лайк и пишите, что думаете", "Субтитры сделал DimaTorzok. Ну что, поехали дальше"):
            self.assertEqual(self.sift(text), [(text, True)])
        body = tr.as_md([{"start": 0, "end": 1, "text": "Спасибо за просмотр!", "speaker": 0, "doubtful": True}], "t", "m")
        self.assertIn("Спасибо за просмотр! _[?]_", body)

    def test_a_doubtful_phrase_does_not_hide_the_speech_under_it(self):
        for doubtful, asked in ((True, [(0.0, 10.0)]), (False, None)):
            seg = {"start": 0.0, "end": 10.0, "text": "Субтитры сделал Иван", "doubtful": doubtful}
            with mock.patch.object(tr, "speech_regions", return_value=[(0.0, 10.0)]), redirect_stderr(io.StringIO()), \
                    mock.patch.object(tr, "transcribe_giga", return_value=[{"start": 0.0, "end": 10.0, "text": "речь"}]) as giga:
                out = tr.fill_gaps(Path("x.wav"), [seg], [])
            self.assertEqual(giga.call_args and giga.call_args[0][1], asked)
            self.assertIn(seg, out)


class Main(Quiet):
    def main(self, *args, env=None, text="text", meanwhile=None):
        seg = [{"start": 0.0, "end": 1.0, "text": text}]

        def giga_works(wav):
            if meanwhile:
                meanwhile(self.folder)
            return seg

        keys = {k: "" for names in tr.KEYS.values() for k in names} | (env or {})
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(sys, "argv", ["transcribe.py", f"{d}/rec.m4a", "--out", d, "--no-diarize", *args]), \
                mock.patch.dict(os.environ, keys), \
                mock.patch.object(tr.os, "nice"), \
                mock.patch.object(tr, "prepare", return_value=Path(d, "clean.wav")), \
                mock.patch.object(tr, "duration", return_value=1.0), \
                mock.patch.object(tr, "transcribe_giga", side_effect=giga_works) as giga, \
                mock.patch.object(tr, "transcribe_local", return_value=seg) as local, \
                mock.patch.object(tr, "transcribe_cloud", return_value=(seg, [(0.0, 1.0)])) as cloud, \
                mock.patch.object(tr, "fill_gaps", side_effect=lambda w, s, failed: s) as fill:
            self.folder = Path(d)
            Path(d, "rec.m4a").write_bytes(b"x")
            code = tr.main()
            self.failed = fill.call_args and fill.call_args[0][2]
            self.filled = cloud.call_args and cloud.call_args[0][5]
            used = [n for n, f in (("giga", giga), ("local", local), ("cloud", cloud), ("fill", fill)) if f.called]
            made = Path(d, "rec.json")
            return code, used, len(json.loads(made.read_text())["segments"]) if made.exists() else None

    def test_a_result_edited_by_hand_survives(self):
        for name in ("rec.raw.md", "rec.json"):
            with tempfile.TemporaryDirectory() as d:
                src = Path(d, "rec.m4a")
                src.write_bytes(b"x")
                seg = [{"start": 0.0, "end": 1.0, "text": "heard"}]
                with mock.patch.object(sys, "argv", ["transcribe.py", str(src), "--out", d, "--no-diarize"]), \
                        mock.patch.object(tr.os, "nice"), mock.patch.object(tr, "duration", return_value=1.0), \
                        mock.patch.object(tr, "prepare", return_value=Path(d, "clean.wav")), \
                        mock.patch.object(tr, "transcribe_giga", return_value=seg):
                    self.assertEqual((tr.main(), tr.main()), (0, 0))
                    made = Path(d, name)
                    made.write_text(made.read_text().replace("heard", "edited"))
                    self.assertEqual(tr.main(), 1)
                self.assertIn("edited", made.read_text())
        self.assertIn("choose another --out", self.err.getvalue())

    def test_whisper_is_sifted_and_gigaam_is_not(self):
        credit = "Субтитры сделал DimaTorzok"
        self.assertEqual(self.main(text=credit), (0, ["giga"], 1))
        self.assertEqual(self.main("--engine", "local", text=credit), (0, ["local"], 0))
        self.assertEqual(self.main("--engine", "groq", text=credit, env={"GROQ_API_KEY": "k"}), (0, ["cloud", "fill"], 0))

    def test_engines(self):
        self.assertEqual(self.main(), (0, ["giga"], 1))
        self.assertEqual(self.main("--engine", "local"), (0, ["local"], 1))
        key = {"GROQ_API_KEY": "k"}
        self.assertEqual(self.main("--engine", "groq", env=key), (0, ["cloud", "fill"], 1))
        self.assertEqual(self.main("--engine", "groq", "--no-fill", env=key), (0, ["cloud"], 1))

    def test_gigaam_fills_only_the_languages_it_knows(self):
        env = {"GROQ_API_KEY": "k"}
        for args, used, filled in (((), ["cloud", "fill"], True), (("--lang", "en"), ["cloud", "fill"], True),
                                   (("--lang", "pt"), ["cloud"], False), (("--no-fill",), ["cloud"], False)):
            self.assertEqual(self.main("--engine", "groq", *args, env=env), (0, used, 1), args)
            self.assertEqual((self.filled, self.failed), (filled, [(0.0, 1.0)] if filled else None), args)
        self.assertIn("speech that the cloud skips will be missing", self.err.getvalue())

    def test_a_file_that_appears_during_the_work_survives(self):
        kept = []

        def meanwhile(folder):
            (folder / "rec.raw.md").write_text("mine")
            kept.append(folder / "rec.raw.md")

        code, _, made = self.main(meanwhile=meanwhile)
        self.assertEqual((code, made, len(kept)), (1, None, 1))
        self.assertIn("choose another --out", self.err.getvalue())

    def test_settings_of_the_sound_have_their_own_folders(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tr, "prepare", side_effect=tr.Failure("enough")) as prepare, \
                mock.patch.object(tr.os, "nice"):
            Path(d, "rec.m4a").write_bytes(b"x")
            for args in ([], ["--track", "1"], ["--track", "2"], ["--denoise"], ["--lang", "en"], ["--prompt", "p"]):
                with mock.patch.object(sys, "argv", ["transcribe.py", f"{d}/rec.m4a", "--out", d, *args]):
                    self.assertEqual(tr.main(), 1)
        self.assertEqual(len({call[0][1] for call in prepare.call_args_list}), 6)

    def test_a_cloud_without_a_key_stops_at_once(self):
        self.assertEqual(self.main("--engine", "cf", env={"CLOUDFLARE_ACCOUNT_ID": "a"}), (1, [], None))
        self.assertIn("CLOUDFLARE_WORKERS_TOKEN is not set", self.err.getvalue())

    def test_errors_are_one_line(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "rec.json").write_text("{}")
            Path(d, "file").write_text("x")
            for args, code in (([f"{d}/none.m4a"], 1), ([f"{d}/rec.json", "--out", d], 1),
                               ([f"{d}/rec.json", "--out", f"{d}/file"], 1), ([f"{d}/file", "--speakers", "-1"], 2),
                               ([f"{d}/file", "--speakers=x"], 2), ([f"{d}/file", "--lang", "russian"], 2)):
                r = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
                self.assertEqual(r.returncode, code, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
            self.assertEqual(Path(d, "rec.json").read_text(), "{}")

    def test_an_unexpected_error_shows_no_key_and_no_traceback(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "sk-SECRET"}), \
                mock.patch.object(tr, "run", side_effect=ZeroDivisionError("sk-SECRET")), \
                mock.patch.object(sys, "argv", ["transcribe.py", "x"]):
            self.assertEqual(tr.main(), 1)
        self.assertEqual(self.err.getvalue(), "ERROR: ZeroDivisionError: ***\n")

    def test_a_language_gigaam_does_not_know(self):
        self.assertEqual(self.main("--lang", "pt"), (1, [], None))

    def test_whisper_noise_is_dropped_and_gigaam_is_trusted(self):
        noise = "Редактор субтитров А. Иванова"
        self.assertEqual(self.main("--engine", "local", text=noise), (0, ["local"], 0))
        self.assertEqual(self.main(text=noise), (0, ["giga"], 1))
        self.assertEqual(self.main("--engine", "local", text="Добавим субтитры к ролику"), (0, ["local"], 1))


@unittest.skipUnless(tr.VAD.exists() and tr.GIGA.exists(), "no models: run setup.sh")
class Models(unittest.TestCase):
    def test_silence_runs_to_the_end(self):
        with tempfile.TemporaryDirectory() as d:
            tone(Path(d, "silence.wav"), 3, "anullsrc=r=16000:cl=mono")
            r = subprocess.run([sys.executable, str(SCRIPT), f"{d}/silence.wav", "--out", d],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            self.assertEqual(json.loads(Path(d, "silence.json").read_text())["segments"], [])


if __name__ == "__main__":
    unittest.main()
