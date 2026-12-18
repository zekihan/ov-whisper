FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd AS build
RUN apt-get update \
    && apt-get install --yes --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/requirements.txt
COPY ov_whisper /opt/app/ov_whisper
COPY VERSION /opt/app/ov_whisper/VERSION
RUN /opt/venv/bin/python -m compileall -q /opt/app

FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd
LABEL org.opencontainers.image.source="https://github.com/zekihan/ov-whisper" \
      org.opencontainers.image.title="ov-whisper" \
      org.opencontainers.image.description="Whisper speech-to-text on OpenVINO with Wyoming and whisper-asr-webservice APIs" \
      org.opencontainers.image.licenses="AGPL-3.0-only"
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates python3 intel-opencl-icd ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 65532 -g 65532 /data \
    && install -d /opt/home/intel \
    && echo 0 > /opt/home/intel/openvino_telemetry
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/app /opt/app
COPY LICENSE /LICENSE
ENV HOME=/opt/home \
    PYTHONPATH=/opt/app \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1
USER 65532:65532
VOLUME /data
EXPOSE 9000 10300
ENTRYPOINT ["/opt/venv/bin/python", "-m", "ov_whisper"]
