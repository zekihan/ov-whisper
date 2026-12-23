# ov-whisper

Whisper speech-to-text on [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai), built for Intel
integrated GPUs. One process serves two APIs from the same loaded model:

- **Wyoming** on TCP 10300, for Home Assistant's Assist pipelines (Wyoming Protocol integration).
- **HTTP** on port 9000, compatible with the `/asr` and `/detect-language` endpoints of
  [whisper-asr-webservice](https://github.com/ahmetoner/whisper-asr-webservice), for Bazarr's Whisper provider.

The model runs one request at a time. A priority lock puts waiting voice commands ahead of subtitle jobs.
Long audio is transcribed in windows of up to 30 seconds, cut at the quietest point, so a voice command waits at
most one window. Subtitle edges are trimmed back from leading and trailing silence.

```sh
docker run --rm --device /dev/dri -v ov-whisper:/data -p 9000:9000 -p 10300:10300 \
  ghcr.io/zekihan/ov-whisper:0.1.0 --model OpenVINO/whisper-large-v3-turbo-int8-ov
```

`--model` takes an OpenVINO Whisper export from the Hugging Face `OpenVINO` organisation, or a local directory. Pin
it with `--model-revision`. The model and the compiled GPU kernels are cached under `--data-dir` (default `/data`);
once the model is cached, startup needs no network. Compiled models for other GPUs or drivers are removed after each
load, so moving between nodes recompiles instead of filling the volume. `--device` defaults to `GPU` and falls back to
`CPU` when no GPU is visible. `--language` sets the Wyoming default when the client sends none; otherwise Whisper detects it.

## GPU access

The image includes Ubuntu's Intel compute runtime (OpenCL), and runs as UID/GID 65532. The process must be able to open
both `/dev/dri/renderD*` and the `/dev/dri/by-path/*-render` entry. The Intel runtime enumerates devices through
`by-path`. Without access it reports no devices, and ov-whisper falls back to CPU. In Kubernetes with the Intel GPU
device plugin, add the host's `render` group ID to `supplementalGroups`.

## HTTP API

| Endpoint | Behaviour |
| --- | --- |
| `POST /asr` | Multipart `audio_file`. Query: `task` (`transcribe` or `translate`), `language`, `output` (`txt`, `json`, `srt`, `vtt`, `tsv`), `encode`. |
| `POST /detect-language` | Multipart `audio_file`. Returns `{"detected_language": "turkish", "language_code": "tr"}` from the loudest 30 s of the first 10 minutes. |
| `GET /health` | Model and device in use. |

Send 16 kHz mono signed 16-bit PCM with `encode=false`, as Bazarr does. `encode=true` needs `ffmpeg`, which the image
does not include. `large-v3-turbo` was not trained for translation; use `large-v3` for `task=translate`.

## Development

```sh
uv venv -p 3.14 .venv && . .venv/bin/activate
uv pip install -r requirements.txt -r requirements-dev.txt
ruff format --check . && ruff check .
python -m unittest discover -s tests -v
```

The unit tests use a fake engine and need neither a GPU nor a model download. `requirements.txt` is generated from
`requirements.in` with `uv pip compile requirements.in --python-version 3.14 --python-platform x86_64-manylinux_2_28
--generate-hashes -o requirements.txt`. Releases follow `VERSION` and a matching `vX.Y.Z` tag. The image is amd64 only.

## Licensing

AGPL-3.0-only; see [LICENSE](LICENSE). Whisper models are published by OpenAI and converted by Intel under their own
licenses.
