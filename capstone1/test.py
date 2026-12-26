"""Send an image to the running API.

Usage:
    python test.py                       # uses the default sample image
    python test.py path/to/image.jpg
    python test.py path/to/image.jpg http://localhost:8080
"""

import json
import sys

import requests

image_path = sys.argv[1] if len(sys.argv) > 1 else "images/sample_glass.jpg"
url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000"

with open(image_path, "rb") as f:
    response = requests.post(f"{url}/predict", files={"file": (image_path, f, "image/jpeg")})

response.raise_for_status()
print(json.dumps(response.json(), indent=2))
