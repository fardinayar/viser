"""
Scene JSON schema and I/O helpers.

Schema (units: meters for translation, degrees for yaw/pitch/roll):
{
  "frames": [
    {"name": "f0", "translation": [x,y,z], "ypr_deg": [yaw,pitch,roll]},
    ...
  ],
  "sensors": [
    {"name": "cam_front", "kind": "camera", "translation": [x,y,z], "ypr_deg": [yaw,pitch,roll]},
    ...
  ]
}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Tuple
from pathlib import Path

@dataclass
class FrameSpec:
    name: str
    translation: Tuple[float, float, float]
    ypr_deg: Tuple[float, float, float]


@dataclass
class SensorSpec:
    name: str
    kind: str
    translation: Tuple[float, float, float]
    ypr_deg: Tuple[float, float, float]


@dataclass
class SceneSpec:
    frames: List[FrameSpec]
    sensors: List[SensorSpec]


def load_scene_spec_from_json_str(text: str) -> SceneSpec:
    """Parse a `SceneSpec` from a JSON string."""
    data = json.loads(text)
    frames = [
        FrameSpec(
            name=f["name"],
            translation=tuple(map(float, f["translation"])),
            ypr_deg=tuple(map(float, f["ypr_deg"]))
        )
        for f in data.get("frames", [])
    ]
    sensors = [
        SensorSpec(
            name=s["name"],
            kind=str(s["kind"]).lower(),
            translation=tuple(map(float, s["translation"])),
            ypr_deg=tuple(map(float, s["ypr_deg"]))
        )
        for s in data.get("sensors", [])
    ]
    return SceneSpec(frames=frames, sensors=sensors)



def save_sample_scene_json(path: Path) -> None:
    """Write a small sample config to path."""
    sample = {
        "frames": [
            {"name": "f0", "translation": [0.0, 0.0, 0.0], "ypr_deg": [0.0, 0.0, 0.0]},
            {"name": "f1", "translation": [5.0, 0.0, 0.0], "ypr_deg": [0.0, 0.0, 0.0]},
        ],
        "sensors": [
            {"name": "cam_front", "kind": "camera", "translation": [1.2, 0.0, 1.2], "ypr_deg": [0.0, -90.0, 0.0]},
            {"name": "lidar_roof", "kind": "lidar", "translation": [0.0, 0.0, 1.8], "ypr_deg": [0.0, 0.0, 0.0]},
        ],
    }
    path.write_text(json.dumps(sample, indent=2))


