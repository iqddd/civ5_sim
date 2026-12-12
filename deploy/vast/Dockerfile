# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.15 AS uv
FROM vastai/base-image:cuda-13.0.3-auto@sha256:1ab653f760fa9ed4e54f4867e37634084d28a48968dd3f262285fdd562c098ce

COPY --from=uv /uv /usr/local/bin/uv

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends 7zip ca-certificates curl unzip; \
    rm -rf /var/lib/apt/lists/*; \
    7zz i | grep -Eq 'ED[[:space:]]+[[:xdigit:]]+[[:space:]]+PPMD$'; \
    archive="$(mktemp)"; \
    curl --fail --silent --show-error --location --retry 3 \
        https://downloads.rclone.org/v1.76.1/rclone-v1.76.1-linux-amd64.zip -o "$archive"; \
    echo "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31  $archive" | sha256sum --check; \
    unzip -p "$archive" rclone-v1.76.1-linux-amd64/rclone > /usr/local/bin/rclone; \
    chmod 0755 /usr/local/bin/rclone; \
    rm "$archive"; \
    rclone version | grep -Fx 'rclone v1.76.1'

RUN UV_PYTHON_INSTALL_DIR=/opt/civ5-python uv python install 3.13 \
    && UV_PYTHON_INSTALL_DIR=/opt/civ5-python uv venv --managed-python --python 3.13 /opt/civ5-rl

RUN --mount=type=bind,source=requirements.txt,target=/tmp/requirements.txt \
    --mount=type=bind,source=requirements-rl.txt,target=/tmp/requirements-rl.txt \
    set -eux; \
    cd /tmp; \
    uv --no-cache pip install --python /opt/civ5-rl/bin/python -r requirements-rl.txt; \
    uv pip check --python /opt/civ5-rl/bin/python; \
    /opt/civ5-rl/bin/python -c 'import torch; assert torch.__version__ == "2.15.0+cu132"; assert torch.version.cuda == "13.2"'; \
    sha256sum requirements.txt requirements-rl.txt > /opt/civ5-rl/requirements.sha256
