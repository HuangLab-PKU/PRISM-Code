**English** · [简体中文](walkthrough.zh-CN.md)   |   [Documentation](README.md)

# PRISM30 from stitched images to manual calls

Start in the checkout root after [installation](installation.md). Use a new `practice` folder. These synthetic channels test software behaviour, not biological specificity. No download or model weights are needed.

## 1. Create the inputs

```bash
python -m examples.prism30_stitched practice
```

The [generator](../examples/prism30_stitched.py) prepares two runs. IMAGE has four uncompressed spot channels, DAPI and 3,000 known coordinates in `expected.csv`. DEMO has 6,000 raw spot records. The image configuration records an absolute base path. Regenerate the fixture if you move it.

## 2. Detect, call and review

```bash
python -m prism.pipeline --config practice/image.yaml --run-id IMAGE --stage readout
python -m prism.pipeline --config practice/image.yaml --run-id IMAGE --stage calling --audit
python -m prism.pipeline --config practice/image.yaml --run-id IMAGE --resume
```

Expect 3,000 detections in `practice/IMAGE_processed/readout/position.csv` and 3,000 draft rows in `mapping_suggested.csv`. Resume should skip the four accepted stages. Check the [15 QC images](qc.md), starting with the raw colour space and the two layer densities.

## 3. Draw and save a gate

```bash
python -m prism.gating --config practice/image.yaml serve --port 8765
```

Open http://127.0.0.1:8765/ and click **Start blank** to practise manual drawing. Choose **Layer 1**, **Density**, **PR1 PRISM_01**, and **Polygon**. Enclose the isolated top cluster without touching the next row. Click **Close polygon**. The reference fixture selected 98 points. Use **Download gates** and **Apply and download results**. Save the downloads as `practice/manual.json` and `practice/hosted.zip`. Reopen the JSON with **Reopen gates**. Stop the server with Ctrl+C.

## 4. Replay and export offline

```bash
python -m prism.gating --config practice/image.yaml apply --gates practice/manual.json --output practice/json_calls.csv
python -m prism.gating --config practice/image.yaml export --directory practice/review
python -m http.server 8766 --bind 127.0.0.1 --directory practice/review
```

Visit http://127.0.0.1:8766/ and reopen the JSON. The static editor saves gates only. Stop the server. For [PNG import](manual_gating.md), draw on a copy of `practice/review/2-layer1.png`. On an 800 × 700 black grayscale canvas fill a white rectangle from (350, 25) to (450, 116) in pixels, origin at top left. Save as `practice/mask_1.png`.

```bash
python -m prism.gating --config practice/image.yaml apply-masks --bundle practice/review --mask 2-layer1.png 1 practice/mask_1.png --output practice/png_calls.csv
```

Filter each file to `probe > 0`. Compare the `index` sets in both CSVs and `mapping_manual.csv` inside the ZIP. These should match the 98 PR1 points if the polygon enclosed the full cluster. Manual posteriors are blank. Choose new output names for another attempt.

## 5. Segment nuclei and test table import

```bash
python scripts/segment_dapi.py IMAGE --base-dir practice --method watershed --dimension 2d
python -m prism.pipeline --config practice/run.yaml --run-id DEMO
```

Inspect `IMAGE_processed/segmented/` for the 80 synthetic nuclei and `DEMO_processed/readout/` for the independent [table example](quick-start.md).
