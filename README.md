# F1 Computer Vision

Identify Formula 1 cars, the teams and their drivers in race images and video.

Given a race photo or broadcast clip, this vision AI project discerns cars within the frame, classifies the team and identifies thedriver. The result is an annotated image or video with a box and a driver/team card on each car. The end goal is to make race footage easier to discern with the added bonus of CSV and JSON file outputs to work on further data analysis.

![Annotated race clip: George Russell's Mercedes and Max Verstappen's Red Bull battling side by side, each boxed and labelled with a driver/team card in its team colour](docs/short-battle-2_annotated.gif)

> **Status:** early release. It works well on the race clip it was developed with, but accuracy depends heavily on the footage. See [Limitations](#limitations).

## How it works

1. **Detect cars.** The image, or one sampled video frame every `SAMPLE_EVERY_SECONDS`, is sent to an RF-DETR object detector hosted via Roboflow.
2. **Track cars (video only).** [ByteTrack](https://github.com/roboflow/trackers) links detections across frames so each car keeps one track ID. Boxes are interpolated between sampled frames so the overlay stays smooth.
3. **Classify the team.** A crop of each car is sent to an RF-DETR classifier, also hosted via Roboflow. On video this runs once per track, on that track's most confident detection, to save API calls (money!).
4. **Read the T-cam colour.** In F1 each team's cars carry differently coloured T-cams: black for one driver and fluorescent yellow for the other. These are units housing broadcasting equipment atop of the car. This is cropped from the top of the bounding box and checked with tradional CV thresholding.
5. **Look up the driver.** Team classification plus T-cam colour gives a unique driver in `data/drivers-db.json`.
6. **Annotate and save.** OpenCV draws the boxes and broadcast-style driver cards, then writes the outputs to the provided media.

## Pipeline

![Flow chart of the F1 pipeline, from an input image or video clip through detection, tracking, cropping, identification and lookup to annotated output](docs/pipeline.png)

## Requirements

> **ROBOFLOW ACCOUNT REQUIRED -> FREE & INEXPENSIVE!:** Workaround for a lack of compute on my behalf to bring this idea to life. It would be very easy to refactor this to accomodate for local models with enough firepower :). You will have to train and run inference on hosted models.

- [uv](https://docs.astral.sh/uv/) for Python and dependency management
- Python 3.13 (uv can install it for you)
- A [Roboflow](https://roboflow.com) account and API key
- Your own two Roboflow models: a car **detector** and a team **classifier**. They are not included (see [Models](#models))

## Setup

```bash
git clone <repo-url>
cd f1

uv python pin 3.13
uv sync
```

`uv sync` creates a `.venv` folder in the project and installs the dependencies from `pyproject.toml` and `uv.lock`:

- Runtime: `opencv-python`, `numpy`, `pillow`, `requests`, `python-dotenv`, `pandas`, `supervision`, `trackers`
- Dev group: `matplotlib`, `ipykernel` (for the notebooks)

Then either activate the environment:

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

or skip activation and prefix commands with `uv run`.

Copy the example environment file and fill in your own values:

```bash
cp .env-example .env        # Windows: copy .env-example .env
```

```ini
ROBOFLOW_API_KEY=<your Roboflow API key>
WORKSPACE_ID=<your Roboflow workspace id>
CAR_DETECTOR_ID=<your detector model id>
TEAM_CLASSIFIER_ID=<your team classifier model id>
```

All four values come from your own Roboflow account. See [Models](#models) for how to get the two model IDs. `.env` is listed in `.gitignore`. Never commit it.

Run everything from the project root, because paths are resolved relative to the current working directory.

## Usage

The project is run through two Jupyter notebooks. Open either one in VS Code or Jupyter, select the project's `.venv` as the kernel, and use **Run All**.

| Notebook                 | Input        | Use it to                                                                                        |
| ------------------------ | ------------ | ------------------------------------------------------------------------------------------------ |
| `image-annotation.ipynb` | One image    | Walk through the identification steps one at a time, with each result shown before the next step |
| `video-annotation.ipynb` | A video clip | Run the full pipeline, including tracking, and render an annotated video                         |

### Images (step by step)

1. Put your image in `inputs/` and set `TEST_IMAGE` in `config.py` (default `inputs/three-cars-1.jpg`).
2. Run `image-annotation.ipynb`:

```bash
uv run --with jupyter jupyter notebook image-annotation.ipynb
```

The notebook goes through seven steps, showing the result of each one: load the image, detect the cars, crop each car, classify each car's team, read each T-cam, look up the drivers, then annotate and save. It makes one Roboflow call for detection plus one per car for team classification. This is the clearest way to see how the identification works.

### Video

1. Put your clip in `inputs/` and set `FILENAME` in `config.py` (default `race-clip.mp4`).
2. Run `video-annotation.ipynb`:

```bash
uv run --with jupyter jupyter notebook video-annotation.ipynb
```

The notebook runs the whole pipeline in one go and saves the results of each stage to its own folder (see [Outputs](#outputs)).

By default it processes the first 10 seconds of the clip (`CLIP_SECONDS`, set in the notebook's Settings cell) and queries the detector four times per second of video (`SAMPLE_EVERY_SECONDS = 0.25` in `config.py`). Each sampled frame costs one Roboflow API call, and each tracked car costs one more for team classification, so check both values before processing a longer clip. To re-run later stages without spending credits again, skip the detection cell and the notebook will reuse the existing `detections.csv`.

### Configuration

The main settings live in `config.py`:

| Setting                         | Default                   | What it does                                             |
| ------------------------------- | ------------------------- | -------------------------------------------------------- |
| `FILENAME`                      | `race-clip.mp4`           | Video in `inputs/` to process                            |
| `TEST_IMAGE`                    | `inputs/three-cars-1.jpg` | Image used by `image-annotation.ipynb`                   |
| `SAMPLE_EVERY_SECONDS`          | `0.25`                    | Seconds between detector calls on video                  |
| `CAR_CROP_PADDING`              | `15`                      | Pixels of padding around each car crop                   |
| `TRACK_ACTIVATION_THRESHOLD`    | `0.25`                    | Minimum confidence to start a new track                  |
| `LOST_TRACK_BUFFER`             | `30`                      | Frames a lost track is kept before it is dropped         |
| `MINIMUM_IOU_THRESHOLD`         | `0.1`                     | Minimum box overlap to match a detection to a track      |
| `MAX_INTERPOLATION_GAP_SECONDS` | `0.5`                     | Largest gap between detections that will be interpolated |

## Outputs

### Video

Each stage writes to its own folder under `outputs/<clip-name>/`:

```
outputs/<clip-name>/
  1_detection/
    detections.csv
  2_tracking/
    tracks_sampled.csv
    tracks_per_frame.csv
  3_classification/
    frames/
      frame_<frame>_raw.jpg
    teams/<Team>/<Driver>/frame_<frame>_track_<id>/
      car_crop.jpg
      tcam_crop.jpg
      data.json
  4_annotation/
    <clip-name>_annotated.mp4
```

| Stage          | File                        | Contents                                                                                                                                                        |
| -------------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detection      | `detections.csv`            | One row per detected car per sampled frame: frame, timestamp, confidence, centre/size and corner box coordinates, inference time                                |
| Tracking       | `tracks_sampled.csv`        | The sampled detections with a `track_id` added (`-1` means the detection was not assigned to a track)                                                           |
| Tracking       | `tracks_per_frame.csv`      | One box per track per video frame, including boxes interpolated between sampled frames. Used to render the video                                                |
| Classification | `teams/<Team>/<Driver>/…/`  | For each track, the frame it was identified from, the car and T-cam crops, and a `data.json` with the box, team and confidence, T-cam colour, driver and number |
| Annotation     | `<clip-name>_annotated.mp4` | The clip with boxes and driver/team cards drawn on each car                                                                                                     |

The notebook also prints each track's identity, for example:

```
Track 0: Isack Hadjar / Red Bull Racing (T-cam yellow, team confidence 97.1%)
Track 1: Lewis Hamilton / Ferrari (T-cam yellow, team confidence 94.9%)
```

### Images

`image-annotation.ipynb` writes to `outputs/<image-name>/`:

```
outputs/<image-name>/
  frames/
    frame_000000_raw.jpg
    frame_000000_annotated.jpg
  teams/<Team>/<Driver>/frame_000000_car_<n>/
    car_crop.jpg
    tcam_crop.jpg
    data.json
```

## Models

This project is **bring your own models**. The detector and classifier it was built with are RF-DETR models trained and hosted in a private Roboflow workspace. They are not bundled with this repository and are not publicly callable.

To run the project:

1. Create a Roboflow account and workspace.
2. Train two models: an object detection model that finds F1 cars, and a classification model whose class names contain the team name (for example `Ferrari SF-26`). Team names are matched to the driver table through `data/team-aliases.json`, so add aliases there if your class names differ.
3. Deploy both, then put your API key, workspace ID, `CAR_DETECTOR_ID` and `TEAM_CLASSIFIER_ID` in `.env`.

The code calls them through Roboflow's serverless inference API (`roboflow_client.py`).

Things to know:

- **The original models are private.** Your results will depend on how well your own models are trained.
- **Inference costs are yours.** Every detection and classification call uses credits on your Roboflow plan. See [Video](#video) for how to keep calls down on video.
- **Training data.** The datasets used to train the original models may be shared separately and will be linked here when available. They are not included in this repository because images taken from F1 broadcasts may not be redistributable. Check the rights to any footage you use for training.

## Data files

| File                     | Purpose                                                          |
| ------------------------ | ---------------------------------------------------------------- |
| `data/drivers-db.json`   | Maps each team and T-cam colour to a driver name and number      |
| `data/team-aliases.json` | Alternative names for each team, used to match classifier labels |
| `data/team-colours.json` | Team colours used for annotations                                |

The driver list is for the 2026 season. Update `drivers-db.json` when line-ups change, or when a team swaps which driver runs the yellow T-cam.

## Limitations

- **Accuracy depends on the footage.** Small, distant, blurred, overlapping or partly hidden cars may be missed or misclassified. Results are best on clear, well-lit broadcast shots where cars fill a good part of the frame.
- **T-cam reading is camera-angle specific.** The T-cam is found by cropping a fixed region of the car's box. The region was tuned for side-on and rear broadcast angles (`TCAM_X_RANGE` / `TCAM_Y_RANGE` in `config.py`), so onboard, head-on and overhead shots may read the wrong colour, which gives the wrong driver.
- **One guess per track.** On video, team and driver are decided once per track from a single frame. If that frame is poor, the whole track is labelled wrongly. If a car leaves the frame and comes back, it may get a new track ID.
- **Season-specific.** The classifier and driver table cover the 2026 grid. Older footage or mid-season driver changes will not be identified correctly without retraining and updating the data files.
- **Bring your own models.** Nothing runs until you have trained and deployed your own detector and classifier on Roboflow.
- **Needs the internet and API credits.** Detection and team classification run on Roboflow's servers, so processing is limited by network speed and your plan's quota.
- **Notebooks only.** There is no command-line entry point yet. The notebooks are the supported way to run the project.
- **Not real-time.** Video is processed offline from a file, and only a sampled subset of frames is sent for detection.

## Future considerations & additions

### T-cam reading

The T-cam is the weakest link in identifying the driver. A wrong colour gives the team's other driver.

- **It only works from the side.** The T-cam colour is read from a fixed window of the car's box, tuned for side-on and rear broadcast shots. Head-on, overhead and onboard shots put the T-cam somewhere else in the box, so it's missed or misread.
- **Possible fixes:**
  - Choose the crop window based on the camera angle, using a simple angle classifier or the box's aspect ratio.
  - Train a small T-cam detector to find the pod directly, instead of guessing where it is.
- **It's a simple colour check.** The HSV threshold for yellow can be fooled by yellow livery details, glare, motion blur or a very small car. A confidence score, or reading the colour over several frames of a track, would make it sturdier.

### Tracking

- **Track IDs swap after camera cuts.** ByteTrack assumes continuous footage, so a cut to another camera can carry an ID over to a different car. Detecting scene changes and resetting the tracker at each cut would stop this.

### Team classification

- **Reject low-confidence guesses.** Label a car as unknown when the team confidence is low (for example below about 70%), rather than showing a likely wrong name.
- **More training data for pack racing.** Cars that are close together, overlapping or partly hidden are the hardest to classify. More examples of them would help.

### Data and evaluation

- **Season-aware driver list.** `drivers-db.json` is the 2026 grid. Keying it by season, and choosing the season per clip, would let older footage and mid-season driver changes be identified correctly.
- **Accuracy scoring.** A small labelled set of frames and a scoring script would measure detection, team and driver accuracy, so changes can be compared rather than judged by eye.

### Usability

- **Command-line entry point.** Wrap the notebook pipeline in a script so clips can be processed without opening Jupyter.
- **Pipeline flow chart.** See [Pipeline flow chart](#pipeline-flow-chart).

## Project layout

```
config.py              Settings and paths, loads .env
roboflow_client.py     Sends an image to a Roboflow model and returns its JSON
detection.py           Parses detections, crops cars and the T-cam region
classify.py            Picks the team prediction, classifies T-cam colour
driver_lookup.py       Maps team + T-cam colour to a driver
identify.py            Identifies one car (team + driver) from a frame
annotate.py            Draws boxes, labels and driver cards
image-annotation.ipynb Step-by-step walkthrough on a single image
video-annotation.ipynb Video pipeline: detect, track, identify, render
data_out.py            Saves per-track frames, crops and data.json
data/                  Driver, alias and colour tables
inputs/                Your images and video clips
outputs/               Generated results
```

## License

The code in this repository is released under the [MIT License](LICENSE).

The license covers the source code only. It does not cover:

- F1 race footage or images, including any sample media in `inputs/` or derived media in `outputs/`
- Formula 1, FIA, team or driver names, logos, liveries and other marks
- The Roboflow-hosted detection and classification models, which are not part of this repository and are governed by Roboflow's terms and their owners

## Disclaimer

This is an independent, non-commercial fan project. It is not affiliated with, endorsed by, or associated with Formula 1, the FIA, any team or any driver. F1, FORMULA 1 and related names and marks belong to their respective owners. Race footage and images are not included under this project's license and remain the property of their rights holders.
