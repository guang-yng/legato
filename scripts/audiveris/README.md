# Audiveris baseline

Audiveris 5.11.0 in an Ubuntu 22.04 Apptainer image (it needs GLIBC 2.34, newer than the
cluster's RHEL 8), run page by page with text recognition (OCR) on.

## What is pinned

| Input | Pin |
|---|---|
| Base image | `ubuntu@sha256:8a2321a92b438238f93b4346fff61bc4259c99fdd4d9b52ee86f153fee0c344f` (22.04, amd64) |
| Audiveris | `Audiveris-5.11.0-ubuntu22.04-x86_64.deb` from the GitHub release, SHA-256 `ae714594f40e54b1a4951fc3f914f08ae38fe5d07b7f2283b1a904fdb6e0a318` |
| OCR language data | `eng.traineddata` from tesseract-ocr/tessdata @ `c2b2e0df86272ce11be323f23f96cf656565ed41`, SHA-256 `daa0c97d651c19fba3b25e81317cd697e9908c8208090c94c3905381c23fc047` |
| Ubuntu packages | not pinnable (the Ubuntu snapshot service was unavailable); the versions in the image used for the paper are in `packages.txt` |

Audiveris ships its own Java runtime and Tesseract 5.5.2, so the Ubuntu packages supply only
X/GTK libraries and do not affect the output. The language data does: Ubuntu's
`tesseract-ocr-eng` holds an LSTM-only model that Audiveris cannot load in its legacy mode,
which silently turns OCR off ("Could not initialize TessBaseAPI ... in legacy mode", then
"No OCR'd lines"). The image therefore replaces it with the tessdata model above.

## Reproducing

```bash
cd scripts/audiveris
sbatch -A <account> -p <partition> build.sh $WORK   # fetches the pinned files, writes $WORK/audiveris.sif
export PDMX_PNG_DIR=/path/to/PDMX_v1/png_files   # page images for the pdmx tag
for t in imslp liedercam liederren sqcam sqren pdmx; do
    python prepare_inputs.py $t --work $WORK   # $WORK/in_<tag>/*.png
done
sbatch -A <account> -p <partition> run_audiveris.sh $WORK imslp liedercam liederren sqcam sqren pdmx
for t in imslp liedercam liederren sqcam sqren pdmx; do
    python collect.py $t --work $WORK --output $WORK/audiveris_${t}_xml.json
done
```

Inputs are rescaled from an assumed 72 DPI toward 300 DPI with PIL bicubic resampling,
capped at 20,000,000 pixels. Audiveris crashes on a few pages (for example String Quartets
rows 24 and 248); those count as empty predictions. Pages it splits into movements are
merged part-wise.
