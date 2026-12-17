FROM ghcr.io/astral-sh/uv:0.13 AS uv

FROM mcr.microsoft.com/devcontainers/base:3.0.14-ubuntu26.04

COPY --from=uv --chown=vscode: /uv /uvx /bin/

# just, for the justfile. With them, in the same apt-get, the system packages of the project:
# every list of .github/packages/apt*.txt (all the test groups), none when the lists are empty.
# Docker runs this layer again when a list or the script changes
COPY .github/packages/ /tmp/system-packages/packages/
COPY .github/scripts/system-packages.sh /tmp/system-packages/scripts/
RUN packages=$(bash /tmp/system-packages/scripts/system-packages.sh --all --print) \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       just \
       $packages \
    && rm -rf /var/lib/apt/lists/* /tmp/system-packages
