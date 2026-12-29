"""Publish complete JSON files for diagnosis and replay, also under python -I."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write(path, state, *, create=False, compact=False):
    path = Path(path)
    style = dict(separators=(',', ':')) if compact else dict(indent=2)
    data = json.dumps(state, ensure_ascii=False, allow_nan=False, **style) + '\n'
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data.encode('utf-8'))
        if create:
            path.hardlink_to(tmp)  # publish complete bytes only if still absent
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
