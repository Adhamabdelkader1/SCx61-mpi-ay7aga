#!/usr/bin/env bash
# Fetch MNIST into data/mnist/raw/ and verify it.
#
# The dataset is NEVER committed (see .gitignore). This script is the only way
# it gets onto a machine, which is exactly what the brief asks for.
#
#   bash data/download.sh          # download (idempotent, checksums verified)
#   bash data/download.sh --check  # verify what is already there
#
# Source: the MNIST files as published by Yann LeCun's group and mirrored by
# the Google Cloud public dataset (storage.googleapis.com/cvdf-datasets/mnist).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW="$HERE/mnist/raw"
BASE_URL="${MNIST_BASE_URL:-https://storage.googleapis.com/cvdf-datasets/mnist}"

# sha256 of each file, so a truncated or swapped download is caught here and
# not three hours later inside a training run.
FILES=(
  "train-images-idx3-ubyte.gz 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"
  "train-labels-idx1-ubyte.gz 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
  "t10k-images-idx3-ubyte.gz  8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
  "t10k-labels-idx1-ubyte.gz  f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"
)

CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

mkdir -p "$RAW"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  else shasum -a 256 "$1" | awk '{print $1}'; fi
}

fail=0
for entry in "${FILES[@]}"; do
  name="${entry%% *}"
  want="${entry##* }"
  dest="$RAW/$name"

  if [ -f "$dest" ]; then
    got="$(sha256_of "$dest")"
    if [ "$got" = "$want" ]; then
      echo "ok      $name"
      continue
    fi
    echo "BAD     $name (checksum mismatch) - re-downloading"
    rm -f "$dest"
  fi

  if [ "$CHECK_ONLY" = "1" ]; then
    echo "MISSING $name"
    fail=1
    continue
  fi

  echo "get     $name"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "$dest.part" "$BASE_URL/$name"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$dest.part" "$BASE_URL/$name"
  else
    echo "ERROR: need curl or wget" >&2
    exit 1
  fi

  got="$(sha256_of "$dest.part")"
  if [ "$got" != "$want" ]; then
    echo "ERROR: $name checksum mismatch (got $got, want $want)" >&2
    rm -f "$dest.part"
    exit 1
  fi
  mv "$dest.part" "$dest"
  echo "ok      $name"
done

if [ "$fail" = "1" ]; then
  echo "" >&2
  echo "MNIST is incomplete. Run: bash data/download.sh" >&2
  exit 1
fi

echo ""
du -sh "$RAW" 2>/dev/null || true
echo "MNIST ready in $RAW"
echo "Run the baseline:  make run"
