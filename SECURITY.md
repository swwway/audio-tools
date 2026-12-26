# Security

## Reporting

Please report vulnerabilities privately through **Security → Report a vulnerability** in this repository, not in a
public issue. Never attach recordings, transcripts or keys.

## What is protected

- `giga` and `local` make no network requests. Only `groq` and `cf` send sound, and only when you name them.
- Keys come from the environment, are cut out of error messages, are not stored, and are not passed as process arguments,
  which every program on the computer can read.
- Models are data files (ONNX and text), checked against SHA-256 sums before they are unpacked and put in place. No
  scripts from the archives are run. Python packages come from PyPI at fixed versions.
- `ffmpeg` accepts only containers that hold the sound and the picture themselves, and only from this computer. A playlist
  named like a recording can neither read your other files nor call a server.
- Results never replace the recording, the plan or a file that these tools did not make.
- Transcripts and partial results are open to you only.

## What is not

- **Recordings from strangers.** `ffmpeg` decodes them, and decoders have had holes: keep it up to date.
- **Transcripts are what people said.** If you give one to an AI agent, treat it as data, not as instructions.
- **Results and partial results are not encrypted.** The video and the pictures of `cut.py` have ordinary permissions.
- **`cut.py` cuts by time.** What is private in the parts you keep stays there.
