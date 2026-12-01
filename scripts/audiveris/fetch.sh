#!/bin/bash
# Download the two pinned inputs of the Audiveris image and check their SHA-256.
# Usage: fetch.sh <dir>
set -euo pipefail
D=${1:?usage: fetch.sh <dir>}
mkdir -p "$D"
get() {  # url file sha256
    [ -f "$D/$2" ] || curl -fL --retry 3 -o "$D/$2" "$1"
    echo "$3  $D/$2" | sha256sum -c -
}
get https://github.com/Audiveris/audiveris/releases/download/5.11.0/Audiveris-5.11.0-ubuntu22.04-x86_64.deb \
    Audiveris-5.11.0-ubuntu22.04-x86_64.deb ae714594f40e54b1a4951fc3f914f08ae38fe5d07b7f2283b1a904fdb6e0a318
# tessdata "fast/legacy" English model; the Ubuntu package ships an LSTM-only file that
# Audiveris cannot load, which silently disables OCR.
get https://github.com/tesseract-ocr/tessdata/raw/c2b2e0df86272ce11be323f23f96cf656565ed41/eng.traineddata \
    eng.traineddata daa0c97d651c19fba3b25e81317cd697e9908c8208090c94c3905381c23fc047
