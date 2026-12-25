# Clean-room build environment for the zkDarkroom artifact.
#
# Build from the repository root:
#   docker build -t zkdarkroom -f docker/Dockerfile .
# Run the kick-the-tires check:
#   docker run --rm -it zkdarkroom repro/quick.sh
#
# Build arguments:
#   WITH_TEX=1      also install TeX Live for the results PDF (repro/latex); not needed by quick.sh
#   UID, GID        numeric IDs of the non-root user (match the host user when bind-mounting
#                   an output directory)
#
# The image installs the Rust toolchain pinned in rust-toolchain.toml (with its
# wasm32-unknown-unknown target), compiles the workspace with --locked, and prebuilds the
# WebAssembly verifier with the flags quick.sh uses. The workspace has no third-party crates,
# so cargo runs offline afterwards.

# ubuntu:24.04, pinned by digest
FROM ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ARG DEBIAN_FRONTEND=noninteractive
ARG WITH_TEX=0
ARG UID=1000
ARG GID=1000
ARG TARGETARCH

# Toolchain pins
ARG RUSTUP_VERSION=1.29.3
ARG RUSTUP_SHA256_AMD64=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
ARG RUSTUP_SHA256_ARM64=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
ARG NODE_VERSION=26.14.0
ARG NODE_SHA256_AMD64=9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1
ARG NODE_SHA256_ARM64=99064162db575e6a4cf77a6c34ea278b41d535808078766ec6ebd833915e872b

# build-essential: cc for the vendored ML-DSA C sources; time: GNU /usr/bin/time -v;
# clang and llvm (llvm-ar): compile the vendored C for wasm32 in the WebAssembly step.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl xz-utils time python3 clang llvm \
 && if [ "$WITH_TEX" = 1 ]; then \
      apt-get install -y --no-install-recommends latexmk texlive-latex-recommended \
        texlive-latex-extra texlive-fonts-recommended texlive-pictures; \
    fi \
 && rm -rf /var/lib/apt/lists/*

# Node.js (LTS line), verified by SHA-256
RUN case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
      amd64) arch=x64; sum="$NODE_SHA256_AMD64" ;; \
      arm64) arch=arm64; sum="$NODE_SHA256_ARM64" ;; \
      *) echo "unsupported architecture" >&2; exit 1 ;; \
    esac \
 && curl -fsSL -o /tmp/node.tar.xz \
      "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${arch}.tar.xz" \
 && echo "${sum}  /tmp/node.tar.xz" | sha256sum -c - \
 && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --no-same-owner \
      --exclude='*/CHANGELOG.md' --exclude='*/README.md' --exclude='*/LICENSE' \
 && rm /tmp/node.tar.xz \
 && node --version

# Non-root user (the base image's default user would hold UID 1000)
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && groupadd -g "$GID" artifact \
 && useradd -m -u "$UID" -g "$GID" -s /bin/bash artifact \
 && mkdir -p /opt/rust /artifact \
 && chown artifact:artifact /opt/rust /artifact

ENV RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo \
    PATH=/opt/rust/cargo/bin:$PATH \
    CC_wasm32_unknown_unknown=clang \
    AR_wasm32_unknown_unknown=llvm-ar

USER artifact
WORKDIR /artifact

# rustup, verified by SHA-256; the toolchain itself comes from rust-toolchain.toml
RUN case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
      amd64) triple=x86_64-unknown-linux-gnu; sum="$RUSTUP_SHA256_AMD64" ;; \
      arm64) triple=aarch64-unknown-linux-gnu; sum="$RUSTUP_SHA256_ARM64" ;; \
      *) echo "unsupported architecture" >&2; exit 1 ;; \
    esac \
 && curl -fsSL -o /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${triple}/rustup-init" \
 && echo "${sum}  /tmp/rustup-init" | sha256sum -c - \
 && chmod +x /tmp/rustup-init \
 && /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain none \
 && rm /tmp/rustup-init

COPY --chown=artifact:artifact rust-toolchain.toml ./
RUN rustup toolchain install && rustc --version && cargo --version

COPY --chown=artifact:artifact . .

# Compile the workspace and the WebAssembly verifier, then forbid network access for cargo.
RUN cargo build --release --locked --workspace \
 && RUSTFLAGS="-C target-feature=+simd128" \
      cargo build --release --locked --target wasm32-unknown-unknown -p verifier-wasm
ENV CARGO_NET_OFFLINE=true

CMD ["bash"]
