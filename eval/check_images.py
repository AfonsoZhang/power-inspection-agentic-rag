"""Offline validation of images, question IDs, source references and provider payloads."""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.retrieval_eval import chunk_matches, load_samples
from src.generation.llm_types import user_message
from src.generation.providers import to_anthropic_messages, to_openai_messages
from src.ingestion.text_loader import load_regulation_chunks


def inspect_inputs(samples: list[dict], root: Path = ROOT) -> dict:
    chunks = [c.chunk_id for c in load_regulation_chunks()]
    entries = []
    seen = set()
    for row in samples:
        if "image_path" not in row:
            continue
        qid = row["qid"]
        if not qid or qid in seen:
            raise ValueError(f"Missing or repeated image question ID: {qid}")
        seen.add(qid)
        path = (root / row["image_path"]).resolve(strict=True)
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"{qid} image outside project")
        refs = row["reference_chunks"]
        if not refs or any(not any(chunk_matches(chunk, ref) for chunk in chunks) for ref in refs):
            raise ValueError(f"{qid} has an unresolved reference")
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            mime = image.get_format_mimetype()
        original = path.read_bytes()
        message = user_message(row["question"], image_path=path)
        url = to_openai_messages([message])[0]["content"][0]["image_url"]["url"]
        part = to_anthropic_messages([message])[0]["content"][0]["source"]
        prefix, encoded = url.split(",", 1)
        if (prefix != f"data:{mime};base64" or part["media_type"] != mime
                or part["data"] != encoded or base64.b64decode(encoded, validate=True) != original):
            raise ValueError(f"{qid} provider payload changed the image or type")
        entries.append({"qid": qid, "image": row["image_path"], "width": width, "height": height,
                        "references": len(refs), "sha256": hashlib.sha256(original).hexdigest()})
    if not entries:
        raise ValueError("No image questions")
    return {"scope": "offline-inputs-only", "images": entries}


if __name__ == "__main__":
    print(json.dumps(inspect_inputs(load_samples()), indent=2, ensure_ascii=False))
