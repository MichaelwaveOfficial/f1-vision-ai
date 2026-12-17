
''' Identify one car (team + driver) from a frame and its detection bbox. '''

import cv2

from classify import classify_team, classify_tcam_colour
from config import settings
from detection import crop_car, crop_tcam
from driver_lookup import canonical_team_name, lookup_driver
from roboflow_client import run_rf_detr

credentials = (
    settings.ROBOFLOW_API_KEY,
    settings.WORKSPACE_ID,
    settings.TEAM_CLASSIFIER_ID,
)

def identify_car(frame, bbox):

    '''
        Identify one car from a frame and its detection bbox.

        The team classifier is called once per track. T-cam colour is read locally,
        then combined with the team to look up the driver.
    '''

    tcam_crop = crop_tcam(frame, bbox)

    tcam_colour = classify_tcam_colour(
        tcam_crop,
        yellow_ratio_threshold=settings.TCAM_YELLOW_RATIO_THRESHOLD,
    )

    car_crop = crop_car(frame, bbox)

    if car_crop is None or car_crop.size == 0:

        return {
            "team": "Unknown Team",
            "team_confidence": "0.0%",
            "tcam_colour": tcam_colour,
            "driver": "Unknown Driver",
            "number": None,
            "car_crop": None,
            "tcam_crop": tcam_crop,
        }


    if not all(credentials):

        team_name = "Unknown Team"
        team_confidence = "0.0%"

    else:

        rgb_crop = cv2.cvtColor(car_crop, cv2.COLOR_BGR2RGB)

        response = run_rf_detr(
            frame=rgb_crop,
            workspace_id=str(credentials[1]),
            model_id=str(credentials[2]),
            api_key=str(credentials[0]),
        )

        team_result = classify_team(response)
        team_name = canonical_team_name(team_result["name"]) or "Unknown Team"
        team_confidence = team_result["confidence"]

    driver_result = lookup_driver(team_name, tcam_colour)

    return {
        "team": team_name,
        "team_confidence": team_confidence,
        "tcam_colour": tcam_colour,
        "driver": driver_result["driver"],
        "number": driver_result["number"],
        # Image arrays for data_out; they are saved as files, not JSON.
        "car_crop": car_crop,
        "tcam_crop": tcam_crop,
    }
