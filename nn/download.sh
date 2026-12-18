#!/bin/sh
# Run from the repository root via make mnist.
set -eu
mkdir -p data/mnist
cd data/mnist
tmp=$(mktemp -d .download.XXXXXX)
trap 'rm -f "$tmp/archive.gz" "$tmp/idx"; rmdir "$tmp"' EXIT

fetch() {
    name=$1
    hash=$2
    echo "Fetching $name"
    curl -fsSL --retry 2 "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" -o "$tmp/archive.gz"
    if command -v sha256sum >/dev/null; then
        actual=$(sha256sum "$tmp/archive.gz")
    else
        actual=$(shasum -a 256 "$tmp/archive.gz")
    fi
    if [ "${actual%% *}" != "$hash" ]; then
        echo "Checksum mismatch for $name" >&2
        exit 1
    fi
    gzip -dc "$tmp/archive.gz" > "$tmp/idx"
    mv "$tmp/idx" "$name"
}

fetch train-images-idx3-ubyte 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
fetch train-labels-idx1-ubyte 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
fetch t10k-images-idx3-ubyte 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
fetch t10k-labels-idx1-ubyte f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
echo "MNIST ready. Try make view after Lab 9."
