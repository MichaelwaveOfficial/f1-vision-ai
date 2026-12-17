
''' Module encapsulating the ROBOFLOW API client for accessing models within our workspace from the provided API keys and workspace/model IDs. '''

import requests
import base64
from io import BytesIO
import numpy as np
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# Retry transient failures (rate limits, Roboflow 5xx, dropped connections,
# timeouts) with exponential backoff.
RETRY_POLICY = Retry(
    total=4,
    backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"POST"}),  # POST isn't retried by default.
    respect_retry_after_header=True,
    raise_on_status=False,  # Hand the last response back so raise_for_status() reports it.
)

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=RETRY_POLICY))


def run_rf_detr(
    frame : np.ndarray,
    workspace_id : str,
    model_id : str,
    api_key : str
):

    '''
        Generic function to run the RF-Detr model on a single image and return the results as a JSON object from ROBOFLOW API.
        The classification task depends on the model_id provided. 
        In this particular example, you will see it is used to classify a formula 1 car and the team it belongs to. 
    '''

    # Load and regenerate a clean JPEG
    image = Image.fromarray(frame)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    jpeg_bytes = buffer.getvalue()
    image_b64 = base64.b64encode(jpeg_bytes).decode("utf-8")

    url = f"https://serverless.roboflow.com/{workspace_id}/{model_id}"

    response = session.post(
        url,
        params={
            "api_key": api_key,
            "image_type": "base64",
        },
        data=image_b64,
        headers={"Content-Type": "application/json"},
        timeout=60,
    )

    response.raise_for_status()
    return response.json()
