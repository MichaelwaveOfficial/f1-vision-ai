
''' 
    Module containing helpers for per-frame images and per-car records.

    A "car" record is a dict. Both shapes used in this repo are accepted:
      - notebook / identify:  {"team": "Ferrari", "driver": "Lewis Hamilton", "number": 44, ...}
      - nested:                     {"team": {"name": ...}, "driver": {"driver": ..., "number": ...}, ...}
    Image arrays go under "car_crop" and "tcam_crop" (either may be missing or None).
'''

import json
import re
from pathlib import Path

import cv2
import numpy as np

IMAGE_KEYS = ('car_crop', 'tcam_crop')


def _safe_name(value, fallback):

    ''' Make a string safe to use as a folder name on Windows and Linux. '''

    text = str(value).strip() if value else ''
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', text).replace(' ', '_')

    return text or fallback


def _field(car, key, inner_keys):

    ''' Read a flat value, or the first matching key from a nested dict. '''

    value = car.get(key)

    if isinstance(value, dict):

        for inner in inner_keys:

            if value.get(inner) not in (None, ''):
                return value[inner]
            
        return None
    
    return value


def _json_default(value):

    ''' Let json.dump handle numpy types instead of crashing. '''

    if isinstance(value, np.ndarray):
        return None  # Images are saved as files, never inlined.
    
    if isinstance(value, np.generic):
        return value.item()
    
    if isinstance(value, Path):
        return value.as_posix()
    
    raise TypeError(f'Not JSON serialisable: {type(value).__name__}')


def _write_image(path, image):

    ''' Write an image to disk, returning the path if successful. '''

    if image is None or getattr(image, 'size', 0) == 0:
        return None
    
    if not cv2.imwrite(str(path), image):
        raise IOError(f'Could not write image: {path}')
    
    return path


def save_frame(raw_frame, annotated_frame, output_dir, frame_name):

    ''' Saves original & annotated frame using the given frame name. '''

    frames_dir_path = output_dir / 'frames'
    frames_dir_path.mkdir(parents=True, exist_ok=True)

    assets = {}

    for key, image in (('raw_frame', raw_frame), ('annotated_frame', annotated_frame)):

        path = _write_image(frames_dir_path / f'{frame_name}_{key.split("_")[0]}.jpg', image)
        assets[key] = path.relative_to(output_dir).as_posix() if path else None

    return assets


def create_output_dirs(output_dir, frame_name, car, car_number):

    ''' Build the team / driver / car record folder path. '''

    team_name = _field(car, 'team', ('name',))
    driver_name = _field(car, 'driver', ('driver', 'name'))
    number = car.get('number')

    if number is None and isinstance(car.get('driver'), dict):
        number = car['driver'].get('number')

    # Prefer track id, then car number, so two unknown cars never share a folder.
    car_label = car.get('track_id')
    car_label = f'track_{car_label}' if car_label is not None else f'car_{number if number is not None else car_number}'

    return (
        output_dir
        / 'teams'
        / _safe_name(team_name, 'Unknown_Team')
        / _safe_name(driver_name, 'Unknown_Driver')
        / f'{frame_name}_{car_label}'
    )


def save_crops(car, car_dir):

    ''' Save the car crop and T-Cam crop, when present. '''

    saved = {}

    for key in IMAGE_KEYS:

        path = _write_image(car_dir / f'{key}.jpg', car.get(key))
        saved[key] = path.name if path else None
        
    return saved


def create_data_outputs(
    car,
    car_dir,
    frame_assets,
    crop_assets,
    frame_id,
    timestamp_s,
    car_number,
):

    ''' Save the car's processed data as JSON (image arrays are left out). '''

    data = {
        key: value
        for key, value in car.items()
        if key not in IMAGE_KEYS and not isinstance(value, np.ndarray)
    }

    data.update({
        'frame_id': frame_id,
        'timestamp_s': timestamp_s,
        'detection_index': car_number,
        'track_id': car.get('track_id'),
        'images': {
            # Frame paths are relative to output_dir; crops sit beside data.json.
            **frame_assets,
            **crop_assets,
        },
    })

    json_path = car_dir / 'data.json'

    with open(json_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=_json_default)

    return json_path


def save_outputs(raw_frame, annotated_frame, cars, output_dir, frame_id=0, timestamp_s=None):

    ''' Save images and processed data for one frame. Returns the data.json paths. '''

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_name = f'frame_{int(frame_id):06d}'
    frame_assets = save_frame(
        raw_frame,
        annotated_frame,
        output_dir,
        frame_name,
    )

    saved_records = []

    for car_number, car in enumerate(cars, start=1):

        car_dir = create_output_dirs(
            output_dir,
            frame_name,
            car,
            car_number,
        )
        car_dir.mkdir(parents=True, exist_ok=True)

        crop_assets = save_crops(car, car_dir)

        json_path = create_data_outputs(
            car,
            car_dir,
            frame_assets,
            crop_assets,
            frame_id,
            timestamp_s,
            car_number,
        )
        saved_records.append(json_path)

    return saved_records
