"""缺陷检测模块（v1 stub 版本）

v1 不引入 ultralytics 重依赖，转由 VLM 直接给出"视觉描述 + 候选缺陷类型"。
v1.5 计划接入真实 YOLOv8 模型（复用候选人已有 YOLO 项目权重）。

接口约定：
    detect(image_path) -> {
        "device_type": str,
        "defects": [dict | str, ...],
        "keywords": [str, ...],
        "image_quality": str,
        "_raw": str,
    }
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..generation.llm_client import chat_with_image
from ..generation.prompts import VLM_DEFECT_DESCRIBE_SYSTEM, VLM_DEFECT_DESCRIBE_USER

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def detect(image_path: str | Path) -> dict:
    raw = chat_with_image(
        image_path,
        VLM_DEFECT_DESCRIBE_USER,
        system=VLM_DEFECT_DESCRIBE_SYSTEM,
        temperature=0.1,
    )
    return _parse_json(raw)


def _extract_first_json_object(text: str) -> dict | None:
    m = JSON_BLOCK_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = escaped = False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def _as_list(val: object) -> list:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    return [val]


def _parse_json(raw: str) -> dict:
    fallback: dict = {
        "device_type": "未识别",
        "defects": [],
        "keywords": [],
        "image_quality": "未评估",
        "_raw": raw,
    }
    data = _extract_first_json_object(raw.strip())
    if not data:
        return fallback
    if isinstance(data.get("device_type"), str) and data["device_type"].strip():
        fallback["device_type"] = data["device_type"].strip()
    if isinstance(data.get("image_quality"), str) and data["image_quality"].strip():
        fallback["image_quality"] = data["image_quality"].strip()
    raw_defects = data.get("defects") if "defects" in data else data.get("candidate_defects")
    fallback["defects"] = _as_list(raw_defects)
    fallback["keywords"] = [str(k).strip() for k in _as_list(data.get("keywords")) if str(k).strip()]
    return fallback


def detect_to_query(detection: dict) -> str:
    """把检测结果拼成可用于检索的 query 字符串"""
    parts: list[str] = []
    if detection.get("device_type"):
        parts.append(f"设备: {detection['device_type']}")
    defects = detection.get("defects") or []
    if defects:
        descs = []
        for d in defects:
            if isinstance(d, dict):
                descs.append(d.get("description") or d.get("type") or str(d))
            else:
                descs.append(str(d))
        parts.append("疑似缺陷: " + "; ".join(descs))
    kws = detection.get("keywords") or []
    if kws:
        parts.append("关键词: " + ", ".join(str(k) for k in kws))
    return "\n".join(parts)
