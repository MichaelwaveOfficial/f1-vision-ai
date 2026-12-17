
''' Detection helpers: unpack Roboflow detector responses and crop regions (car, T-cam) from detected boxes. '''

from config import settings

CAR_CROP_PADDING = int(settings.CAR_CROP_PADDING)

''' Generic helper methods to unpack response JSON from ROBOFLOW API. '''


def get_inference_time(response_json : dict) -> float:

    ''' Get the inference time from the response JSON. '''

    return response_json.get("time", 0.0)


def get_detections(response_json : dict) -> list:

    ''' Get the bounding boxes from the response JSON. '''

    return response_json.get("predictions", [])


def get_detection_info(car_id : int, response_json : dict) -> dict:

    ''' Get the bounding box coordinates and class label from a single detection. '''

    detections = get_detections(response_json)
    index = car_id - 1

    if index < 0 or index >= len(detections):
        raise IndexError(f"Detection {car_id} is not in this response")

    detection = detections[index]
    x = float(detection.get("x", 0))
    y = float(detection.get("y", 0))
    width = float(detection.get("width", 0))
    height = float(detection.get("height", 0))

    return {
        "id": car_id,
        "bbox": {
            "x1": round(x - width / 2),
            "y1": round(y - height / 2),
            "x2": round(x + width / 2),
            "y2": round(y + height / 2),
        },
        "class_label": detection.get("class", ""),
        "class_id": detection.get("class_id", -1),
        "confidence": detection.get("confidence", 0.0),
    }


def fetch_no_of_detections(response_json : dict) -> int:

    ''' Get the number of detections from the response JSON. '''

    return int(len(get_detections(response_json)))


''' Cropping helpers: cut regions out of a frame using a detection bbox. '''


def _clip_box(frame, bbox, padding=0):

    ''' Clip a bounding box to the frame edges, with optional padding. '''

    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)

    x1 = max(0, min(frame_width, x1 - padding))
    y1 = max(0, min(frame_height, y1 - padding))
    x2 = max(0, min(frame_width, x2 + padding))
    y2 = max(0, min(frame_height, y2 + padding))

    return x1, y1, x2, y2


def crop_car(frame, bbox, padding=CAR_CROP_PADDING):


    ''' Crop a car from the frame, padded and clipped to the frame edges. '''

    x1, y1, x2, y2 = _clip_box(frame, bbox, padding)

    if x2 <= x1 or y2 <= y1:
        return None
    
    return frame[y1:y2, x1:x2]


def crop_tcam(frame, bbox, x_range=None, y_range=None):

    ''' 
        Crop the T-cam window, given as fractions of the car bbox.

        Defaults to config's TCAM_X_RANGE / TCAM_Y_RANGE (tuned on race-clip.mp4).
        Pass other ranges for different camera angles, e.g. head-on stills.
    '''

    x1, y1, x2, y2 = _clip_box(frame, bbox)
    box_width = x2 - x1
    box_height = y2 - y1

    if box_width < 3 or box_height < 3:
        return None

    # Window position comes from config (TCAM_X_RANGE / TCAM_Y_RANGE), tuned
    # on race-clip.mp4 to avoid the surrounding livery/grass.
    x_start, x_end = x_range or settings.TCAM_X_RANGE
    y_start, y_end = y_range or settings.TCAM_Y_RANGE

    crop_x1 = x1 + round(box_width * x_start)
    crop_x2 = x1 + round(box_width * x_end)

    crop_y1 = y1 + round(box_height * y_start)
    crop_y2 = min(y2, y1 + max(1, round(box_height * y_end)))

    crop_x1 = max(0, min(frame.shape[1], crop_x1))
    crop_x2 = max(crop_x1 + 1, min(frame.shape[1], crop_x2))

    crop_y2 = max(crop_y1 + 1, crop_y2)

    return frame[crop_y1:crop_y2, crop_x1:crop_x2]
