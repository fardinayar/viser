Car Sensor Extrinsics Explorer (Viser)
=====================================

This app provides an interactive, web-based viewer (powered by Viser) for exploring:

- World frames (up to 5) with adjustable world→base pose per frame
- Vehicle-mounted sensors (cameras, LiDARs) with shared base→sensor extrinsics
- Visual primitives for sensors (camera frusta, LiDAR cylinders)
- Live global pose readouts for bases and sensors
- Local sensor-space adjustments (translate/rotate in the sensor's own axes)
- JSON scene import for frames and sensors

Quick start
-----------

1. Install dependencies (Python 3.10+ recommended):

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the app:

```
python extrinsics_explorer.py
```

Open the printed URL (default `http://localhost:8080`).

Using the viewer
----------------

- Setup panel:
  - Choose Init source:
    - Predefined: pick number of frames/cameras/lidars
    - JSON: enter a JSON file path and click "Load JSON from path" to populate the JSON box, then Build Scene
  - Click "Build Scene" to construct the scene. The setup panel disappears after building.

- Frames (World → Base):
  - Adjust world→base pose for each frame (translation and yaw/pitch/roll in degrees)

- Sensors (T_bs):
  - Adjust shared base→sensor extrinsics for each sensor (applies to all frames)

- Global Poses:
  - Displays the computed world poses (position and yaw/pitch/roll) for bases and sensors

- Local adjustments:
  - Select a sensor, set `dx_local/dy_local/dz_local` in meters and `dyaw/dpitch/droll` in degrees
  - Click "Apply local move" to translate/rotate in the sensor's local frame; extrinsics update accordingly

JSON schema
-----------

```
{
  "frames": [
    { "name": "f0", "translation": [x, y, z], "ypr_deg": [yaw, pitch, roll] }
  ],
  "sensors": [
    { "name": "cam_front", "kind": "camera", "translation": [x, y, z], "ypr_deg": [yaw, pitch, roll] }
  ]
}
```

- Units: meters for `translation`, degrees for `ypr_deg`.
- Frames define world→base per frame; sensors define base→sensor (shared for all frames).

A sample is provided in `sample_scene.json`.

Conventions
-----------

- Euler order is ZYX (yaw, pitch, roll), degrees
- Quaternions are (w, x, y, z)
- OpenCV camera axes are used for predefined cameras: +Z forward, +X right, +Y down

Screenshots
----------

![setup](docs/sc1.png)

![demo](docs/sc2.png)

Replace the placeholder image with a screenshot from your session.

Tech
----

- Viser
- Numpy

License
-------

Apache-2.0


