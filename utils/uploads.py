"""
Save uploaded files safely and deal with duplicates.

Rules:
  - Only the base name is used, so a name like "../../x.txt" cannot escape the temp folder.
  - Same name uploaded twice: the LATER one wins (treated as the newer version) and
    the earlier one is reported as REPLACED, never dropped silently.
  - Different names with identical content: the first is kept, the copy is reported
    as DUPLICATE and skipped, so the same text is not indexed twice.
"""

import hashlib
import os
import re
import tempfile


def safe_name(name):
    """Base name only, no control characters, never empty."""
    base = os.path.basename(str(name).replace("\\", "/"))
    base = re.sub(r"[\x00-\x1f]", "", base).strip().strip(".")
    return base[:200] or "file"


def _bytes(f):
    """Accept (name, bytes) tuples or Streamlit-style objects with .name and .getbuffer()."""
    if isinstance(f, tuple):
        return f[0], bytes(f[1])
    return f.name, bytes(f.getbuffer())


def store_uploads(files, directory=None):
    """
    Write uploads to a temp folder.

    Returns:
        (paths, notes)
          paths: file paths to read, in upload order
          notes: [{"source", "status": "REPLACED"|"DUPLICATE", "reason"}]
    """
    directory = directory or tempfile.mkdtemp(prefix="rag_uploads_")
    items = [(safe_name(n), data) for n, data in map(_bytes, files)]
    notes = []

    # Same name: the last one wins.
    last_index = {name: i for i, (name, _) in enumerate(items)}
    kept = []
    for i, (name, data) in enumerate(items):
        if last_index[name] == i:
            kept.append((name, data))
        else:
            notes.append({"source": name, "status": "REPLACED",
                          "reason": "An earlier upload with the same name was replaced by the later one."})

    # Same content under another name: keep the first.
    seen, paths = {}, []
    for name, data in kept:
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            notes.append({"source": name, "status": "DUPLICATE",
                          "reason": f"Same content as {seen[digest]}. Skipped."})
            continue
        seen[digest] = name
        path = os.path.join(directory, name)
        with open(path, "wb") as out:
            out.write(data)
        paths.append(path)
    return paths, notes
