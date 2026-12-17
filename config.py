
''' All configuration variables for the project are stored here. '''

from pathlib import Path
import os
from dotenv import load_dotenv

# Project root: the folder this file lives in, wherever Python is started from.
PROJECT_ROOT = Path(__file__).resolve().parent

# Force reload and overwrite existing environment variables
# (so .env edits are picked up when a notebook re-imports config).
load_dotenv(PROJECT_ROOT / ".env", override=True)

class Settings(object):

    # API STUFF.
    ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
    WORKSPACE_ID = os.getenv("WORKSPACE_ID")
    CAR_DETECTOR_ID = os.getenv("CAR_DETECTOR_ID")
    TEAM_CLASSIFIER_ID = os.getenv("TEAM_CLASSIFIER_ID")
    SAMPLE_EVERY_SECONDS = 0.25 # How many times the API will be queried per second. 

    # PROJECT ROOT (not the current working directory).
    WORKING_DIR = PROJECT_ROOT

    # DATA DIRECTORIES
    DATA_DIR = WORKING_DIR / "data"
    INPUTS_DIR = WORKING_DIR / "inputs"

    # video file to process.
    FILENAME = "race-clip.mp4"
    VIDEO_PATH = INPUTS_DIR / FILENAME

    # Outputs.
    OUTPUTS_DIR = WORKING_DIR / "outputs"
 
    # Hardcoded for MVP.
    TEST_IMAGE = INPUTS_DIR / "three-cars-1.jpg"

    # MOCK DBs or whatever.
    DRIVER_JSON = DATA_DIR / "drivers-db.json"
    TEAM_ALIASES_JSON = DATA_DIR / "team-aliases.json"
    TEAM_COLOURS_JSON_PATH = DATA_DIR / "team-colours.json"

    # ANNOTATION.
    CAR_CROP_PADDING = 15
    BBOX_PADDING_MIN = 50
    BBOX_PADDING_MAX = 125
    BBOX_PADDING_RATIO = 0.035

    # T-CAM CROPPING CONFIGURATION VARIABLES. Widen these if T-cams are missed on other footage; narrow them if livery is mistaken for yellow.
    TCAM_X_RANGE = (0.63, 0.67)  # Left / right edge, across the box.
    TCAM_Y_RANGE = (0.04, 0.06)  # Top / bottom edge, down from the box top.
    TCAM_YELLOW_RATIO_THRESHOLD = 0.05  # Share of yellow pixels needed to call it yellow.

    # BYTETRACK TRACKER CONFIGURATION VARIABLES.
    TRACK_ACTIVATION_THRESHOLD = 0.25
    LOST_TRACK_BUFFER = 30
    MINIMUM_IOU_THRESHOLD = 0.1
    MAX_INTERPOLATION_GAP_SECONDS = SAMPLE_EVERY_SECONDS * 2


settings = Settings()