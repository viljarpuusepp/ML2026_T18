import hashlib
import json

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_arrays(path, keys):
    with np.load(path) as arrays:
        return {key: arrays[key] for key in keys}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
