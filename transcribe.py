#!/usr/bin/env python3
"""Audio or video to a transcript with timecodes and speakers.

ffmpeg (low cut, levelling, 16 kHz mono), then recognition, then speakers (sherpa-onnx voice embeddings and k-means),
then <name>.raw.md and <name>.json.

Engines: giga (default) is GigaAM v4 on this computer, no network and no keys; groq and cf are Whisper in the cloud, cut
at pauses; local is faster-whisper on this computer. Speech that a cloud engine skipped, as the voice detector sees it,
goes to GigaAM, and so does a piece the cloud failed on.

  transcribe.py FILE [--engine giga|groq|cf|local] [--speakers N] [--lang ru]
"""
import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = Path(os.environ.get("AUDIO_TOOLS_MODELS") or Path(__file__).resolve().parent / "models")
GIGA = MODELS / "giga-am-v4"
VAD = MODELS / "silero_vad.onnx"
VOICES = MODELS / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
KEYS = {"groq": ("GROQ_API_KEY",), "cf": ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_WORKERS_TOKEN")}
GIGA_LANGS = ("ru", "en")
PROMPTS = {"ru": "Разговор по-русски, с пунктуацией.", "en": "A conversation in English, with punctuation."}
# Containers that hold the sound themselves. HLS, DASH, concat and the like only name other files
FORMATS = "aac,ac3,aiff,amr,asf,au,avi,caf,eac3,flac,flv,matroska,mov,mp3,mpeg,mpegts,ogg,w64,wav,wv"
RETRY_S = 10
GAP_MIN = 1.0
GAP_COVERED = 0.3
SOUND_MIN = 0.1
# Whisper makes these up in silence. A phrase is removed only when it is nothing but a credit with a signature that speech
# does not have: a name known for it, or initials with a surname
_WHO = (r"[А-ЭЮ]\.(?:[А-ЯЁ][\w-]+|"
        r"\s[А-ЯЁ]\w*(?:[оеё]в|[оеё]ва|[иы]н|[иы]на|[сц]кий|[сц]кая|ко|[ую]к|ян|ич))\b")
_SUBTITLES = r"(?:субтитры|subtitles|captions|sous-titres|sous-titrage|legendas|subt[ií]tulos|untertitel|sottotitoli)"
_COMMUNITY = r"(?:сообществ\w*|community|communauté|comunidade|comunidad|comunità)"
CREDIT = re.compile(
    rf"(?:\W*(?:(?i:(?:{_SUBTITLES}\W+(?:\w+\W+){{0,4}}?)?dimatorzok)|(?i:редактор субтитров|корректор)[\s:—–-]+{_WHO}|"
    rf"(?i:{_SUBTITLES}\W+(?:\w+\W+){{0,4}}?(?:{_COMMUNITY}\W+(?:(?:de|di|d)\W+)?amara\.org|amara\.org\W+{_COMMUNITY}))))+\W*")
# People say these too: such a phrase stays and is marked
_MADE = r"(?:сделала?|создавала?|создала?|подогнала?|делала?|подготовила?|предоставила?|добавила?)"
STOCK = re.compile(
    rf"субтитры (?:\w+ ){{0,2}}{_MADE}|редактор субтитров|корректор {_WHO}|dimatorzok|amara\.org|продолжение следует|"
    r"спасибо за просмотр|подписывайтесь на канал|ставьте лайк|thanks for watching|thank you for watching|subtitles by", re.I)


class Failure(Exception):
    """An error for the user: printed in one line, without a traceback."""


class Refused(Exception):
    """The cloud rejected the request itself: repeating it will not help."""


def key(name: str) -> str:
    """The key without spaces around it. An error never shows the value."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise Failure(f"{name} is not set in the environment")
    if not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", value):
        raise Failure(f"{name} does not look like a key: it holds spaces, quotes or other extra characters")
    return value


def hidden(text: object) -> str:
    """The text without the keys: an error of a library or an answer of a server may repeat them."""
    text = str(text)
    for name in {n for names in KEYS.values() for n in names}:
        for value in {os.environ.get(name, ""), os.environ.get(name, "").strip()}:
            if value:
                text = text.replace(value, "***").replace(repr(value)[1:-1], "***")
    return text


def run_tool(*cmd) -> subprocess.CompletedProcess:
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        raise Failure(f"{cmd[0]} is not installed") from None
    if r.returncode:
        why = "not a recording: this kind of file is not accepted" if "not on whitelist" in r.stderr else r.stderr
        raise Failure(f"{cmd[0]}: {why.strip()[-500:] or f'failed with the code {r.returncode}'}")
    return r


def source(path: Path) -> list[str]:
    # A name like "a:b.mp4" is an address for ffmpeg. A playlist named like a recording would make it read other files
    return ["-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", f"file:{path}"]


def ffmpeg(*args: str, out: Path) -> None:
    # The number of the process: two runs on one recording share the folder
    part = out.with_name(f"part-{os.getpid()}-{out.name}")
    try:
        run_tool("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args, f"file:{part}")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)


def write(path: Path, text: str) -> None:
    # A name nobody has: next to the result there may be any files of the user
    fd, part = tempfile.mkstemp(dir=path.parent, prefix=".new-")
    try:
        with open(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(part, path)
    except BaseException:
        os.unlink(part)
        raise


def readable(name: str) -> str:
    """A file name may hold bytes that are not text."""
    return os.fsencode(name).decode("utf-8", "replace")


def choose_tracks(src: Path, track: int) -> list[tuple[int, int]]:
    """Sound tracks to take: the number from 0 and how many milliseconds later than the file it starts.

    A microphone and a call are often recorded apart, so by default all of them are needed.
    """
    r = run_tool("ffprobe", "-v", "error", "-show_entries",
                 "format=start_time:stream=codec_type,start_time,sample_fmt", "-of", "json", *source(src))
    d = json.loads(r.stdout)
    sounds = [s for s in d.get("streams", []) if s.get("codec_type") == "audio"]
    if not sounds:
        raise Failure(f"{readable(str(src))}: no sound")
    if track > len(sounds):
        raise Failure(f"--track {track}: the file has {len(sounds)} sound tracks")

    def late(s: dict) -> int:
        try:
            ms = round(1000 * (float(s["start_time"]) - float(d["format"]["start_time"])))
        except (KeyError, ValueError):
            return 0
        return ms if ms >= 50 else 0

    # Without a decoder ffmpeg does not know the format of samples: such is the second track of new iPhones
    known = [i for i, s in enumerate(sounds) if s.get("sample_fmt", "unknown") != "unknown"]
    if track:
        taken = [track - 1]
    elif known:
        taken = known
    else:
        raise Failure(f"{readable(str(src))}: ffmpeg cannot decode the sound")
    if len(sounds) > 1:
        names = ", ".join(str(i + 1) for i in taken)
        print(f"the file has {len(sounds)} sound tracks, taken: {names}"
              + (" (mixed together, --track takes one)" if len(taken) > 1 else ""), file=sys.stderr)
        if not track and len(known) < len(sounds):
            print("the other tracks are left out: ffmpeg cannot decode them", file=sys.stderr)
    return [(i, late(sounds[i])) for i in taken]


def prepare(src: Path, work: Path, denoise: bool, track: int = 0) -> Path:
    wav = work / "clean.wav"
    tracks = choose_tracks(src, track)
    if not wav.exists():
        # Times inside a file may go back, as in two recordings joined into one: they are counted from samples instead.
        # amix works at the rate of the first track, and a telephone rate would spoil the others
        graph = [f"[0:a:{i}]asetpts=N/SR/TB" + (f",adelay={ms}:all=1" if ms else "")
                 + (",aresample=16000,aformat=channel_layouts=mono" if len(tracks) > 1 else "") + f"[t{i}]"
                 for i, ms in tracks]
        mix = "".join(f"[t{i}]" for i, _ in tracks)
        if len(tracks) > 1:
            mix += f"amix=inputs={len(tracks)}:duration=longest:normalize=0,"
        graph.append(mix + "highpass=f=80," + ("afftdn=nf=-25," if denoise else "") + "dynaudnorm=f=250:g=15:p=0.9[out]")
        ffmpeg(*source(src), "-filter_complex", ";".join(graph), "-map", "[out]", "-ac", "1", "-ar", "16000", out=wav)
    return wav


def duration(path: Path) -> float:
    r = run_tool("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", *source(path))
    try:
        return float(r.stdout)
    except ValueError:
        raise Failure(f"{path}: the length is unknown") from None


def cut_points(wav: Path, total: float, target: float) -> list[float]:
    """Cuts in the middle of pauses, about every `target` seconds."""
    log = run_tool("ffmpeg", "-hide_banner", "-nostats", *source(wav), "-af", "silencedetect=n=-35dB:d=0.4",
                   "-f", "null", "-").stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    middles = [(s + e) / 2 for s, e in zip(starts, ends)]
    cuts, pos = [0.0], 0.0
    while total - pos > target * 1.3:
        window = [m for m in middles if pos + target * 0.75 < m < pos + target * 1.25]
        pos = min(window, key=lambda m: abs(m - pos - target)) if window else pos + target
        cuts.append(pos)
    return cuts + [total]


def chunk_file(wav: Path, work: Path, i: int, a: float, b: float) -> Path:
    out = work / f"chunk{i:03d}-{a * 1000:.0f}-{b * 1000:.0f}.ogg"
    if not out.exists():
        ffmpeg("-ss", f"{a:.3f}", "-to", f"{b:.3f}", *source(wav), "-c:a", "libopus", "-b:a", "32k", out=out)
    return out


def timed(engine: str, answer: object) -> list[dict]:
    """Phrases of an answer. Only an empty list without a text is silence: anything else would lose speech."""
    segs = answer.get("segments") if isinstance(answer, dict) else None
    if not isinstance(segs, list):
        raise RuntimeError(f"{engine} answered without a list of phrases, or with a text without times")
    if (answer.get("text") or "").strip() and not any((s["text"] or "").strip() for s in segs):
        raise RuntimeError(f"{engine} answered with a text without times")
    return [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segs]


def run_cf(path: Path, lang: str, prompt: str) -> list[dict]:
    body = {"audio": base64.b64encode(path.read_bytes()).decode(), "language": lang, "initial_prompt": prompt,
            "vad_filter": True}
    account = urllib.parse.quote(key("CLOUDFLARE_ACCOUNT_ID"), safe="")
    req = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/openai/whisper-large-v3-turbo",
        data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {key('CLOUDFLARE_WORKERS_TOKEN')}",
                                                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            res = json.load(r)["result"]
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403, 404, 413):
            raise Refused(f"Cloudflare HTTP {e.code}") from None
        raise RuntimeError(f"Cloudflare HTTP {e.code}") from None
    if isinstance(res, dict) and res.get("segments") is None and isinstance(res.get("text"), str) and not res["text"].strip():
        return []
    return timed("Cloudflare", res)


def run_groq(path: Path, lang: str, prompt: str) -> list[dict]:
    # The key goes through stdin: arguments of a process are visible to everyone on the computer.
    # --form-string: with -F, a prompt that starts with @ would upload the file it names.
    r = subprocess.run(
        ["curl", "-q", "-sS", "--proto", "=https", "--max-time", "600", "-K", "-", "-w", "\n%{http_code}",
         "https://api.groq.com/openai/v1/audio/transcriptions", "-F", f"file=@{path.name}",
         "--form-string", "model=whisper-large-v3", "--form-string", f"language={lang}",
         "--form-string", f"prompt={prompt}", "--form-string", "response_format=verbose_json",
         "--form-string", "temperature=0"],
        input=f'header = "Authorization: Bearer {key("GROQ_API_KEY")}"\n', cwd=path.parent, capture_output=True, text=True)
    body, _, code = r.stdout.rpartition("\n")
    if r.returncode or code != "200":
        kind = Refused if code in ("400", "401", "403", "404", "413") else RuntimeError
        raise kind(f"Groq HTTP {code or '-'}: {hidden(body or r.stderr)[:300]}")
    return timed("Groq", json.loads(body))


def transcribe_cloud(engine: str, wav: Path, work: Path, lang: str, prompt: str,
                     fill: bool) -> tuple[list[dict], list[tuple[float, float]]]:
    """Phrases, and the times of the pieces that the cloud did not answer for."""
    total = duration(wav)
    cuts = cut_points(wav, total, 300 if engine == "cf" else 600)
    jobs = [(i, a, b, chunk_file(wav, work, i, a, b)) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    run = run_cf if engine == "cf" else run_groq
    failed, stop = [], threading.Event()

    def one(job):
        i, a, b, path = job
        cache = work / f"{path.stem}.{engine}.json"
        for attempt in range(4):
            if cache.exists() or stop.is_set():
                break
            try:
                write(cache, json.dumps(run(path, lang, prompt), ensure_ascii=False))
            except (Refused, Failure, KeyError) as e:
                print(f"  piece {i + 1}: {hidden(e)}", file=sys.stderr)
                break
            except Exception as e:
                # Ctrl+C reaches curl a moment before it reaches this program
                if stop.wait(0.3):
                    break
                print(f"  piece {i + 1}: {hidden(e)}", file=sys.stderr)
                if attempt < 3:
                    stop.wait(RETRY_S * (attempt + 1))
        if stop.is_set():
            return []
        if not cache.exists():
            failed.append((a, b))
            return []
        print(f"  piece {i + 1}/{len(jobs)} done", file=sys.stderr)
        return [{**s, "start": s["start"] + a, "end": min(s["end"] + a, b)}
                for s in json.loads(cache.read_text(encoding="utf-8"))]

    pool = ThreadPoolExecutor(2 if engine == "groq" else 4)
    try:
        segs = [s for part in pool.map(one, jobs) for s in part]
    except BaseException:
        stop.set()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    if failed:
        lost = f"no answer from the cloud for {len(failed)} of {len(jobs)} pieces"
        if not fill:
            raise Failure(f"{lost}, and GigaAM does not fill them. Nothing is written; run again to go on")
        print(f"  {lost}: GigaAM takes them", file=sys.stderr)
    return segs, sorted(failed)


def need(*files: Path) -> None:
    lost = [str(f) for f in files if not f.exists()]
    if lost:
        raise Failure(f"no model {', '.join(lost)}: run setup.sh")


def speech_regions(wav: Path) -> list[tuple[float, float]]:
    """Where speech is, by the Silero detector; a region is 20 s at most: GigaAM is trained on short phrases."""
    need(VAD)
    import numpy as np
    import sherpa_onnx
    import soundfile as sf

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD)
    cfg.silero_vad.min_silence_duration = 0.5
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 20
    cfg.sample_rate = 16000
    cfg.num_threads = 1
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    audio, sr = sf.read(str(wav), dtype="float32")
    out, w = [], cfg.silero_vad.window_size

    def drain():
        while not vad.empty():
            start = vad.front.start / sr
            out.append((start, start + len(vad.front.samples) / sr))
            vad.pop()

    for i in range(0, len(audio), w):
        vad.accept_waveform(np.ascontiguousarray(audio[i:i + w]))
        drain()
    vad.flush()
    drain()
    return out


def transcribe_giga(wav: Path, regions: list[tuple[float, float]] | None = None) -> list[dict]:
    """GigaAM v4 (Russian and English, with punctuation) on `regions`, by default on all speech."""
    if regions is None:
        regions = speech_regions(wav)
    if not regions:
        return []
    files = {k: GIGA / f for k, f in (("encoder", "encoder.int8.onnx"), ("decoder", "decoder.onnx"),
                                      ("joiner", "joiner.onnx"), ("tokens", "tokens.txt"))}
    need(*files.values())
    import sherpa_onnx
    import soundfile as sf

    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        **{k: str(f) for k, f in files.items()}, model_type="nemo_transducer", num_threads=os.cpu_count(),
        decoding_method="greedy_search")
    audio, sr = sf.read(str(wav), dtype="float32")
    segs, batch = [], 32
    for k in range(0, len(regions), batch):
        part = regions[k:k + batch]
        streams = []
        for a, b in part:
            st = rec.create_stream()
            st.accept_waveform(sr, audio[int(a * sr):int(b * sr)])
            streams.append(st)
        rec.decode_streams(streams)
        segs += [{"start": a, "end": b, "text": st.result.text} for (a, b), st in zip(part, streams)]
        print(f"  GigaAM: {min(k + batch, len(regions))}/{len(regions)} phrases", file=sys.stderr)
    return segs


def sift(segs: list[dict]) -> list[dict]:
    """Without the credits that Whisper made up. What a person might have said stays, marked."""
    kept = []
    for s in segs:
        if CREDIT.fullmatch(s["text"]):
            print(f"  removed as a made-up credit, {hms(s['start'])}: {s['text'].strip()}", file=sys.stderr)
        else:
            kept.append({**s, "doubtful": True} if STOCK.search(s["text"]) else s)
    return kept


def fill_gaps(wav: Path, segs: list[dict], failed: list[tuple[float, float]]) -> list[dict]:
    """Speech the cloud skipped goes to GigaAM and takes its place in time.

    In a piece without an answer that is all speech. Elsewhere only a phrase long enough and hardly covered:
    times of the cloud are rough, and a short phrase without a text is more often a noise.
    """
    dark = []
    for a, b in failed:
        if dark and a <= dark[-1][1]:
            dark[-1] = (dark[-1][0], b)
        else:
            dark.append((a, b))
    missed = []
    for start, end in speech_regions(wav):
        pos = start
        for x, y in [*((max(start, a), min(end, b)) for a, b in dark if a < end and b > start), (end, end)]:
            cover = sum(max(0.0, min(x, s["end"]) - max(pos, s["start"])) for s in segs
                        if not s.get("doubtful"))
            if x - pos >= GAP_MIN and cover / (x - pos) < GAP_COVERED:
                missed.append((pos, x))
            if y - x >= SOUND_MIN:
                missed.append((x, y))
            pos = y
    if not missed:
        return segs
    print(f"  the cloud skipped speech in {len(missed)} places, {sum(b - a for a, b in missed):.0f} s: "
          "GigaAM fills them", file=sys.stderr)
    extra = [{**s, "filled": True} for s in transcribe_giga(wav, missed)]
    return sorted(segs + extra, key=lambda s: s["start"])


def transcribe_local(wav: Path, lang: str, prompt: str) -> list[dict]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
    except Exception as e:
        raise Failure(f"--engine local needs faster-whisper and its model, see README: {hidden(e)[:200]}") from None
    segs, _ = model.transcribe(str(wav), language=lang, initial_prompt=prompt, vad_filter=True)
    return [{"start": s.start, "end": s.end, "text": s.text} for s in segs]


def silhouette(dist, lab) -> float:
    """Mean silhouette of a split: the closer to 1, the better the voices are separated. `dist` is 1 - cosine."""
    import numpy as np
    out = []
    for i, c in enumerate(lab):
        same = lab == c
        if same.sum() < 2:
            out.append(0.0)
            continue
        a = dist[i, same].sum() / (same.sum() - 1)
        b = min(dist[i, lab == o].mean() for o in set(lab) if o != c)
        out.append((b - a) / max(a, b))
    return float(np.mean(out))


def voice_windows(wav: Path, segs: list[dict]):
    """Rows of segment number, window length, voice embedding; windows are about 6 s."""
    need(VOICES)
    import numpy as np
    import sherpa_onnx
    import soundfile as sf

    audio, sr = sf.read(str(wav), dtype="float32")
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(VOICES), num_threads=os.cpu_count()))
    rows = []
    for i, s in enumerate(segs):
        dur = s["end"] - s["start"]
        if dur < 0.5:
            continue
        n = max(1, round(dur / 6))
        for k in range(n):
            a = s["start"] + dur * k / n
            st = ext.create_stream()
            st.accept_waveform(sr, audio[int(a * sr):int((a + dur / n) * sr)])
            st.input_finished()
            v = np.array(ext.compute(st))
            rows.append([i, dur / n, *(v / np.linalg.norm(v))])
    return np.array(rows)


def diarize(wav: Path, segs: list[dict], work: Path, speakers: int) -> None:
    """Sets "speaker" of every segment: voice embeddings of its windows, k-means, the nearest centre."""
    import numpy as np
    from scipy.cluster.vq import kmeans2

    spans = [[round(s["start"], 2), round(s["end"], 2)] for s in segs]
    cache = work / f"voices-{hashlib.sha256(json.dumps(spans).encode()).hexdigest()[:12]}.npy"
    if cache.exists():
        wins = np.load(cache)
    else:
        wins = voice_windows(wav, segs)
        part = work / f"part-{os.getpid()}-voices.npy"
        np.save(part, wins)
        part.replace(cache)

    if len(wins) == 0:
        for s in segs:
            s["speaker"] = 0
        return
    seg_idx, dur, X = wins[:, 0].astype(int), wins[:, 1], wins[:, 2:]
    core = X[dur >= 1.5]
    if len(core) < 2:
        core = X
    dist = 1 - core @ core.T
    rng = np.random.default_rng(0)

    def cluster(k):
        best = min((kmeans2(core, k, minit="++", seed=int(rng.integers(1 << 31))) for _ in range(10)),
                   key=lambda r: ((core - r[0][r[1]]) ** 2).sum())
        return best[0] / np.linalg.norm(best[0], axis=1, keepdims=True), best[1]

    if len(core) < 3:
        centers = core.mean(0, keepdims=True)
        centers /= np.linalg.norm(centers)
    elif speakers:
        centers, _ = cluster(min(speakers, len(core)))
    else:
        fits = {k: cluster(k) for k in range(2, min(7, len(core)))}
        centers = fits[max(fits, key=lambda k: silhouette(dist, fits[k][1]))][0]
        # Measured on real talks: centres of two people are about 0.2 alike, two halves of one voice about 0.9
        while len(centers) > 1:
            sim = centers @ centers.T
            np.fill_diagonal(sim, -1)
            i, j = np.unravel_index(sim.argmax(), sim.shape)
            if sim[i, j] < 0.7:
                break
            merged = centers[i] + centers[j]
            centers = np.vstack([np.delete(centers, [i, j], 0), merged / np.linalg.norm(merged)])

    votes: dict[int, dict[int, float]] = {}
    for i, d, c in zip(seg_idx, dur, (X @ centers.T).argmax(1)):
        votes.setdefault(i, {}).setdefault(int(c), 0.0)
        votes[i][int(c)] += d
    for i, s in enumerate(segs):
        s["speaker"] = max(votes[i], key=votes[i].get) if i in votes else None
    for i, s in enumerate(segs):
        if s["speaker"] is None:
            s["speaker"] = segs[i - 1]["speaker"] if i else next(
                (t["speaker"] for t in segs if t["speaker"] is not None), 0)
    order = list(dict.fromkeys(s["speaker"] for s in segs))
    for s in segs:
        s["speaker"] = order.index(s["speaker"])


def hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def as_md(segs: list[dict], title: str, meta: str) -> str:
    paras, cur = [], None
    for s in segs:
        if s["speaker"] != cur:
            cur = s["speaker"]
            paras.append([f"**[{hms(s['start'])}] Speaker {cur + 1}:**"])
        paras[-1].append(s["text"].strip() + (" _[giga]_" if s.get("filled") else "")
                         + (" _[?]_" if s.get("doubtful") else ""))
    body = "\n\n".join(" ".join(p) for p in paras)
    return f"# {title}\n\n_{meta}_\n\n{body}\n"


def work_folder(src: Path, out: Path, stem: str, *settings) -> Path:
    """Partial results of this very file with these settings: another recording of the same name gets its own folder."""
    st = src.stat()
    key = json.dumps([str(src.resolve()), st.st_size, st.st_mtime_ns, *settings])
    work = out / f".work-{stem}-{hashlib.sha256(key.encode()).hexdigest()[:8]}"
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    return work


def mark_of(src: Path) -> dict:
    """What tells that a result was made from this recording."""
    st = src.stat()
    name = readable(src.name)
    return {"tool": "audio-tools", "recording": name,
            "id": hashlib.sha256(json.dumps([name, st.st_size, st.st_mtime_ns]).encode()).hexdigest()[:16]}


def digest(segs: object) -> str:
    return hashlib.sha256(json.dumps(segs, sort_keys=True).encode()).hexdigest()


def check_results(mark: dict, stem: str, out: Path) -> None:
    """Files of anything else under the names of the result, and results edited by hand, are left alone."""
    made, text = out / f"{stem}.json", out / f"{stem}.raw.md"
    if made.exists() or text.exists():
        try:
            old = json.loads(made.read_text(encoding="utf-8"))
            ours = all(old.get(k) == v for k, v in mark.items())
        except (OSError, ValueError, AttributeError):
            ours = False
        if not ours:
            raise Failure(f"{made} or {text.name} is already there and was not made from this recording: "
                          "choose another --out")
        if (text.exists() and hashlib.sha256(text.read_bytes()).hexdigest() != old.get("md")
                or digest(old.get("segments")) != old.get("sum")):
            raise Failure(f"{text} or {made.name} was edited, or was made by an older version, and would be lost: "
                          "choose another --out")


def run(a: argparse.Namespace) -> None:
    if not a.file.is_file():
        raise Failure(f"no such file: {a.file}")
    for name in KEYS.get(a.engine, ()):
        key(name)
    if a.engine == "giga" and a.lang not in GIGA_LANGS:
        raise Failure("GigaAM knows Russian and English only: use --engine local, groq or cf")
    prompt = PROMPTS.get(a.lang, "") if a.prompt is None else a.prompt
    stem = re.sub(r"[^\w.-]+", "_", a.file.stem).strip("_.")[:60] or "audio"
    mark = mark_of(a.file)
    check_results(mark, stem, a.out)
    fill = a.engine in KEYS and a.fill and a.lang in GIGA_LANGS
    if a.engine in KEYS and a.fill and not fill:
        print("GigaAM does not know this language: speech that the cloud skips will be missing", file=sys.stderr)
    work = work_folder(a.file, a.out, stem, a.denoise, a.track, a.lang, prompt)
    t0 = time.time()

    print("1/3 preparing the sound", file=sys.stderr)
    os.nice(19)
    wav = prepare(a.file, work, a.denoise, a.track)

    print(f"2/3 recognition: {a.engine}", file=sys.stderr)
    failed = []
    if a.engine in KEYS:
        segs, failed = transcribe_cloud(a.engine, wav, work, a.lang, prompt, fill)
    else:
        cache = work / f"{a.engine}.json"
        if not cache.exists():
            segs = transcribe_giga(wav) if a.engine == "giga" else transcribe_local(wav, a.lang, prompt)
            write(cache, json.dumps(segs, ensure_ascii=False))
        segs = json.loads(cache.read_text(encoding="utf-8"))
    segs = [s for s in segs if s["text"].strip()]
    if a.engine != "giga":
        segs = sift(segs)
    if fill:
        segs = [s for s in fill_gaps(wav, segs, failed) if s["text"].strip()]
    filled = [s for s in segs if s.get("filled")]

    print("3/3 speakers", file=sys.stderr)
    if a.diarize:
        diarize(wav, segs, work, a.speakers)
    else:
        for s in segs:
            s["speaker"] = 0

    meta = f"{hms(duration(wav))}, engine {a.engine}, speakers {len({s['speaker'] for s in segs})}, raw text"
    if filled:
        meta += (f"; {len(filled)} phrases ({sum(s['end'] - s['start'] for s in filled):.0f} s) skipped by the cloud "
                 "were recognised by GigaAM and are marked [giga]")
    doubtful = sum(1 for s in segs if s.get("doubtful"))
    if doubtful:
        meta += f"; {doubtful} phrases that Whisper often makes up are marked [?]: check them by ear"
    check_results(mark, stem, a.out)
    md = as_md(segs, readable(a.file.name), meta)
    made = {**mark, "md": hashlib.sha256(md.encode()).hexdigest(), "sum": digest(segs), "segments": segs}
    write(a.out / f"{stem}.json", json.dumps(made, ensure_ascii=False, indent=1))
    write(a.out / f"{stem}.raw.md", md)
    print(f"done in {time.time() - t0:.0f} s: {a.out / (stem + '.raw.md')} ({meta})", file=sys.stderr)


def count(text: str) -> int:
    if not text.isascii() or not text.isdigit():
        raise argparse.ArgumentTypeError("a number, 0 or more")
    return int(text)


def language(text: str) -> str:
    if not re.fullmatch(r"[a-z]{2,3}", text):
        raise argparse.ArgumentTypeError("a code of two or three letters, such as ru or en")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="Audio or video to a transcript with timecodes and speakers.")
    ap.add_argument("file", type=Path)
    ap.add_argument("--engine", choices=["giga", "groq", "cf", "local"], default="giga",
                    help="giga: on this computer, free, Russian and English (default); local: Whisper on this "
                         "computer; groq, cf: Whisper in the cloud, the sound is sent there")
    ap.add_argument("--lang", type=language, default="ru", help="language code for Whisper, default ru")
    ap.add_argument("--prompt", default=None, help="Whisper only: one short sentence in the style of the talk")
    ap.add_argument("--speakers", type=count, default=0, help="how many people speak; 0: find out")
    ap.add_argument("--track", type=count, default=0, help="which sound track to take, from 1; 0: mix all of them")
    ap.add_argument("--no-diarize", dest="diarize", action="store_false", help="do not tell the speakers apart")
    ap.add_argument("--no-fill", dest="fill", action="store_false", help="leave what the cloud skipped")
    ap.add_argument("--denoise", action="store_true", help="for noisy recordings only")
    ap.add_argument("--out", type=Path, default=Path("transcripts"), help="folder for the result, default ./transcripts")
    try:
        run(ap.parse_args())
    except (Failure, OSError) as e:
        print(f"ERROR: {hidden(e)}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {hidden(e)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped: the same command goes on from here", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
