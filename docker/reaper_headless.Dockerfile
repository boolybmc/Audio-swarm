# Standalone, non-intrusive Linux headless REAPER + Xvfb + VST3/CLAP runtime spec
# for BOOLY AUDIO v3 Layer 3 (future Modal/cloud deployment without altering existing v2 layers).
#
# Usage (example):
#   docker build -f docker/reaper_headless.Dockerfile -t booly-reaper-headless:v3 .
#   docker run --rm \
#     -v /path/to/plugins/vst3:/opt/plugins/vst3:ro \
#     -v /path/to/plugins/clap:/opt/plugins/clap:ro \
#     -v /path/to/work:/work \
#     booly-reaper-headless:v3 \
#     xvfb-run -a reaper -renderproject /work/project.RPP

FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG REAPER_VERSION=722
ARG REAPER_URL=https://www.reaper.fm/files/7.x/reaper${REAPER_VERSION}_linux_x86_64.tar.xz

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libasound2t64 \
    libcairo2 \
    libfreetype6 \
    libgdk-pixbuf-2.0-0 \
    libgl1 \
    libgtk-3-0 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    python3 \
    xauth \
    xvfb \
    xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Install Linux x86_64 REAPER into /opt/reaper (portable headless mode)
RUN mkdir -p /opt/reaper /opt/plugins/vst3 /opt/plugins/clap /root/.config/REAPER /work \
    && curl -fsSL "${REAPER_URL}" -o /tmp/reaper.tar.xz \
    && tar -xf /tmp/reaper.tar.xz -C /tmp \
    && cp -r /tmp/reaper_linux_x86_64/REAPER/* /opt/reaper/ \
    && ln -sf /opt/reaper/reaper /usr/local/bin/reaper \
    && rm -rf /tmp/reaper.tar.xz /tmp/reaper_linux_x86_64

# Configure dummy audio device and Linux VST3/CLAP plugin mount scan paths (Surge XT, Vital, etc.)
RUN printf '[REAPER]\n\
linux_audio_mode=3\n\
vstpath=/opt/plugins/vst3;/usr/lib/vst3\n\
clappath=/opt/plugins/clap;/usr/lib/clap\n\
lv2path=/usr/lib/lv2\n\
' > /root/.config/REAPER/reaper.ini

ENV REAPER_BIN=/usr/local/bin/reaper \
    VST3_PATH=/opt/plugins/vst3 \
    CLAP_PATH=/opt/plugins/clap \
    DISPLAY=:99

VOLUME ["/opt/plugins/vst3", "/opt/plugins/clap", "/work"]
WORKDIR /work

ENTRYPOINT ["xvfb-run", "-a", "reaper"]
CMD ["-renderproject", "/work/project.RPP"]
