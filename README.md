# audio-tools

Two command line tools for long recordings, made for Russian and English speech:

- **`transcribe.py`** turns audio or video into text with timecodes and speakers. It works on your computer, without a
  graphics card, keys or fees, and the sound does not leave the machine.
- **`cut.py`** cuts pieces out of a video by a text plan, moves the YouTube chapters to their new places and takes a
  picture of every join, so that you can see what is left around a cut.

```
**[00:00:00] Speaker 1:** Good evening. Shall we start with the budget?

**[00:00:04] Speaker 2:** Yes, I have the numbers here.
```

## Install

Linux, Python 3.11 or newer with `venv`, `ffmpeg`, `curl`, `tar` and `bzip2`. macOS should work but is not tested;
Windows is not supported.

```bash
git clone https://github.com/swwway/audio-tools && cd audio-tools
./setup.sh
```

It puts Python packages in `.venv` and about 280 MB of models in `models/`, checks the models against SHA-256 sums written
in the script, and changes nothing outside this folder. `AUDIO_TOOLS_MODELS` names another folder for the models, for
`setup.sh` and `transcribe.py` alike.

## Transcribe

```bash
.venv/bin/python transcribe.py talk.m4a
```

The result is in `./transcripts`: `talk.raw.md` to read and `talk.json` with the start, the end, the text and the speaker
of every phrase. Say how many people speak if you know it: `--speakers 2`. `--help` lists the rest.

Running again on the same recording replaces its result. A result that you edited, and files made from another recording
or by you, are not replaced: the tool stops and asks for another folder, `--out`.

| `--engine` | What it is | Where the sound goes | Price |
|---|---|---|---|
| `giga` (default) | GigaAM v4, Russian and English, with punctuation | nowhere | free |
| `local` | Whisper large-v3-turbo through faster-whisper, many languages | nowhere | free, several times slower |
| `groq` | Whisper large-v3 | to Groq | free within their limits; `GROQ_API_KEY` |
| `cf` | Whisper large-v3-turbo on Workers AI | to Cloudflare | free within their limits; `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_WORKERS_TOKEN` |

Keys are read from the environment only. The three Whisper engines take `--lang` (`ru` by default).

`local` needs one more package and its model, about 1.6 GB, downloaded once:

```bash
.venv/bin/pip install faster-whisper==1.2.1
.venv/bin/python -c 'from faster_whisper import download_model; download_model("large-v3-turbo")'
```

**Whisper in the cloud silently skips speech.** On one talk of 1 h 47 min it lost 54 places, 270 seconds in all. So after
`groq` and `cf` a voice detector looks for speech with no text, and GigaAM fills it in, marked `_[giga]_`. A piece that
the cloud did not answer for is filled the same way. `--no-fill` turns it off. GigaAM knows Russian and English only: in
other languages nothing is filled, and what the cloud skipped is missing from the text.

That talk took GigaAM 27 minutes with speakers, on 16 busy CPU cores; three minutes of sound took 35 seconds.

Good to know:

- Partial results are kept in `transcripts/.work-<name>-…`, so an interrupted run goes on from where it stopped. They hold
  a copy of the sound: delete them when you are done.
- Whisper makes up phrases in silence, such as "thanks for watching" and credits for subtitles. A phrase that
  is nothing but a credit with a known signature is removed, and the tool prints it. Anything a person could have said stays, marked
  `_[?]_`: check it by ear. After a cloud, what GigaAM heard in that place stands next to it. `giga` does not need this.
- When a file has several sound tracks, such as a microphone and a call recorded apart, they are mixed together.
  `--track 2` takes the second one only. A track that ffmpeg cannot decode is left out with a message.
- Two rare cases to check by ear: in `mkv` and `webm`, sound that starts more than about 5 seconds after the picture gets
  times that are too early; a file glued from parts with different settings may lose a few seconds at the joint.
- When two people talk at once, the phrase goes to one of them.
- With Whisper, keep `--prompt` to one sentence in the style of the talk. A list of terms gets pasted into the pauses.

## Cut

Write a plan. Times are those of the original recording:

```
title Team meeting, part 1
cut 0:00-0:45 setting up
cut 21:10-21:40 a phone call
chapter 0:45 The plan
chapter 9:30 The budget
chapter 1:02:00 Questions
```

The words `название`, `вырезать` and `глава` work too. Then:

```bash
.venv/bin/python cut.py talk.mp4 plan.txt --check   # the new length and chapters, no video is made
.venv/bin/python cut.py talk.mp4 plan.txt
```

The folder `talk-cut` gets the video, `youtube.txt` with the title and the chapters, and `joins/`: half a second before
each join on the left, half a second after it on the right. The original is never changed. `--out` takes a new folder
only, or one that `cut.py` made from the same video: then the new result replaces the old one. The new file does not
carry the title, the date or the place written in the original. It has one picture and one sound track, the first ones,
and no subtitles.

Look at the pictures before you publish: the tool cuts by the times you gave and does not know what is private.

## How speakers are told apart

Each phrase is cut into windows of about six seconds, each window gives one voice embedding (3D-Speaker ERes2Net through
sherpa-onnx), k-means groups them, and the silhouette chooses how many voices there are. Groups that sound alike are
joined. It takes about 3.5 minutes per hour of speech and needs neither PyTorch nor a Hugging Face token.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

They need `ffmpeg` and no network. The one test that runs the real models is skipped until `setup.sh` has downloaded them.

## License

[MIT](LICENSE). The models are not part of this repository; `setup.sh` downloads them from the releases of
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0):
[GigaAM](https://github.com/salute-developers/GigaAM) (MIT), [Silero VAD](https://github.com/snakers4/silero-vad) (MIT),
[3D-Speaker](https://github.com/modelscope/3D-Speaker) (Apache-2.0). NumPy, SciPy and python-soundfile are BSD, FFmpeg is
LGPL or GPL, depending on the build; you install them yourself or through `setup.sh`.

Made by [Aspthea](https://aspthea.com), a web design studio.
