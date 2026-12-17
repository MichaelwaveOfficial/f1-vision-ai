import pandas as pd
from pathlib import Path
import json

def load_json(json_path):

    ''' Load a JSON file and return its contents as a Python object. '''

    json_path = Path(json_path)

    with json_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(csv_path):

    ''' Read a CSV file and return its contents as a Pandas DataFrame. '''

    return (
        pd.read_csv(csv_path)
        .sort_values(["frame_index", "detection_index"])
        .reset_index(drop=True)
    )
