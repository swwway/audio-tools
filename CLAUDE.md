# audio-tools

Transcription with speakers and cutting of recordings, Python and ffmpeg. Public repository, MIT.

## Layout

- `transcribe.py`: sound, engines, filling of gaps, speakers, output
- `cut.py`: the plan, the chapters, the cut, pictures of joins; needs ffmpeg only
- `setup.sh`: `.venv` and `models/`, with SHA-256 sums; must run under bash 3.2 (macOS)
- `tests/`: no network; models and clouds are replaced

## Check

`.venv/bin/python -m unittest discover -s tests`

## Rules

- No recordings, transcripts, names of people or keys in the repository, tests included.
- Every input file goes to ffmpeg and ffprobe through `source()`: `file:` in front, local files and listed containers only.
  A container that names other files (HLS, DASH, concat) must not get into `FORMATS`.
- `transcribe.py` prints the text of an exception through `hidden()` only. `cut.py` never sees keys.
- Nothing is written over a file of the user, temporary names included, and an incomplete result is never written.
- Every partial result is written whole, under a temporary name first: the next run trusts what it finds.
- `giga` and `local` never touch the network.
- A new model needs a licence that allows commercial use and its sum in `setup.sh`.
