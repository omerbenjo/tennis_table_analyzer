# Table Tennis Match Analyzer

A computer-vision pipeline that turns broadcast table tennis footage into match data. It tracks both players' skeletons and the ball, reads the on-screen scoreboard, drops replays and close-ups, and outputs an annotated video, a per-frame CSV, position heatmaps and a score chart.

![Annotated frame: player skeletons, bounding boxes and ball tracking](docs/demo_frame.jpg)

## What it does

| Step | How |
|---|---|
| **Player tracking** | YOLOv11-pose detects both players and their 17 keypoints. The skeleton and box of each player are drawn on every frame. |
| **Ball detection** | A custom Roboflow model, with a local YOLOv11 model as the fallback. If the API key is missing or the API fails repeatedly, the pipeline switches to the local model and keeps running. |
| **Live-play filter** | A frame counts as gameplay only if exactly two players are detected, neither one fills more than 15% of the frame, and they stand at least 25% of the frame width apart. This removes close-ups, replays and crowd shots. In the sample run, 9,317 of 20,000 broadcast frames were kept as live play. |
| **Scoreboard OCR** | See below. |
| **Analytics** | Player and ball heatmaps over the court, and a score-progression chart, generated from the cleaned CSV. |

## Scoreboard OCR

Broadcast scoreboards are small, low-contrast and full of graphics (flags, names, a server indicator), so plain OCR returns a lot of noise. The pipeline:

1. Crops a tight region around the score digits only.
2. Converts to grayscale, applies a Gaussian blur and **Otsu thresholding** (adapts to the broadcast's lighting instead of a fixed threshold), removes specks with a median blur and upscales 2x.
3. Splits the region into **two rows, one per player**, and runs Tesseract on each with a digits-only whitelist in single-line mode.
4. Validates every new reading against **table tennis rules** before accepting it: scores never go down, a game ends at 11 with a 2-point lead, and implausible jumps are rejected. Readings that fail are logged and dropped, so the last valid score is kept.

## Tech stack

Python · Ultralytics YOLOv11 (pose + detection) · Roboflow · OpenCV · Tesseract (pytesseract) · pandas · matplotlib · PyTorch (Apple MPS acceleration when available)

## Running it

1. Install Tesseract: `brew install tesseract` (macOS) or `apt install tesseract-ocr` (Linux).
2. Install the Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Optional: to use the Roboflow ball model, create a `.env` file:
   ```
   ROBOFLOW_API_KEY=your_key_here
   ```
   Without it, the local YOLOv11 model detects the ball.
4. Put the match video in the project folder as `input.mp4` and run:
   ```bash
   python table_tennis_analyzer.py
   ```

### Output

- `Table_Tennis_5Min_Analysis.mp4`: the annotated video
- `analysis_data_5min.csv`: per-frame player positions, ball position and score
- `player_heatmap.png`, `ball_heatmap.png`, `score_chart.png`

## Project structure

```
table_tennis_analyzer.py       main pipeline: detection, tracking, OCR, rendering, charts
clean_csv.py                   filters non-gameplay frames out of an existing CSV
table_tennis_analyzer_test.py  earlier version of the pipeline, using EasyOCR
docs/                          README images
```

## Known limitations

- The scoreboard crop is tuned for one broadcast layout (WTT, 1920x1080). Another broadcaster needs a new crop region.
- OCR is the weakest link: on some frames the reading is rejected by validation, and the score shown stays at the last valid value until a clean reading arrives.
