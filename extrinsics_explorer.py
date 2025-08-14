import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import viser
from utils.io_schema import load_scene_spec_from_json_str
from utils.math_utils import (
    wxyz_from_euler_zyx,
    quaternion_multiply_wxyz,
    rotate_vector_by_quaternion_wxyz,
    euler_zyx_from_rotation_matrix,
    rotation_from_opencv_axes,
    generate_cylinder_mesh,
    rotation_matrix_from_euler_zyx,
)



# ---------------------------- Data models ----------------------------


@dataclass
class TransformEuler:
    translation_m: Tuple[float, float, float]
    yaw_pitch_roll_deg: Tuple[float, float, float]  # yaw(Z), pitch(Y), roll(X)


@dataclass
class Sensor:
    name: str
    kind: str  # "camera" or "lidar" or other label
    initial_transform: TransformEuler


# ---------------------------- App ----------------------------


class ExtrinsicsExplorerApp:
    """
    An interactive visualization and adjustment tool for vehicle sensor extrinsics.

    This class creates a 3D scene using `viser` where:
      • Multiple base frames (representing vehicle poses at different time indices) are placed in a shared world frame.
      • A configurable set of sensors (cameras, lidars, etc.) are mounted relative to each base frame.
      • Users can interactively adjust both base and sensor transforms via GUI sliders/inputs.
      • Visual representations (wireframe footprints, camera frustums, LiDAR meshes) update in real time.
      • A "Global Poses" panel shows current world poses (position + yaw/pitch/roll) for all bases and sensors.

    Key conventions:
      • Euler angles are ZYX (yaw-pitch-roll) in degrees unless noted.
      • Quaternions are stored as (w, x, y, z).
      • `T_bs` = base→sensor transform, shared across all frames.
      • `T_wb[i]` = world→base transform for frame i.

    Attributes:
        server (viser.ViserServer): Visualization server providing the scene and GUI.
        frame_count (int): Number of base frames in the scene (set during build).
        sensors (List[Sensor]): Configured sensors with initial transforms.
        base_frames (List[viser.FrameHandle]): Scene frame handles for each base.
        car_footprints (List[viser.LineSegmentsHandle]): Wireframe vehicle footprints, one per base.
        sensor_frames (Dict[Tuple[int, str], viser.FrameHandle]): Sensor frame handles keyed by (frame index, sensor name).
        sensor_labels (Dict[Tuple[int, str], viser.LabelHandle]): Label handles for sensors keyed by (frame index, sensor name).
        sensor_visuals (Dict[Tuple[int, str], object]): Visuals (camera frustum or LiDAR mesh) keyed by (frame index, sensor name).
        _wb_controls (Dict[int, Dict[str, viser.GuiInputHandle]]): GUI controls for world→base transform per frame.
        _sensor_controls (Dict[str, Dict[str, viser.GuiInputHandle]]): GUI controls for base→sensor extrinsics shared across frames.
        _pose_text_handles (Dict[str, viser.GuiTextHandle]): GUI text fields showing computed world poses.
        world_frame (viser.FrameHandle): Root/world frame for reference axes.
        _setup_folder (viser.GuiFolderHandle): Handle to the setup folder (removed after scene is built).
        _local_sel/_loc_dx/_loc_dy/_loc_dz/_loc_dyaw/_loc_dpitch/_loc_droll: Local-adjustment GUI controls.
    """

    def __init__(self) -> None:
        # Start the visualization server and initialize all state.
        self.server = viser.ViserServer()

        # State before scene is built (counts, handles, control maps).
        self.frame_count: int = 0
        self.sensors: List[Sensor] = []
        self.base_frames: List[viser.FrameHandle] = []
        self.car_footprints: List[viser.LineSegmentsHandle] = []
        self.sensor_frames: Dict[Tuple[int, str], viser.FrameHandle] = {}
        self.sensor_labels: Dict[Tuple[int, str], viser.LabelHandle] = {}
        self.sensor_visuals: Dict[Tuple[int, str], object] = {}
        self._wb_controls: Dict[int, Dict[str, viser.GuiInputHandle]] = {}
        self._pose_text_handles: Dict[str, viser.GuiTextHandle] = {}

        # World (root) frame to anchor everything in the scene.
        self.world_frame = self.server.scene.add_frame(
            name="world", axes_length=1.0, axes_radius=0.01
        )

        # Show setup UI first; the main GUI is built after counts/sensors are known.
        self._build_setup_gui()

    # ---------------------------- Scene helpers ----------------------------
    def _add_car_footprint(self, frame_index: int) -> None:
        """Add a simple wireframe rectangle representing the vehicle footprint for a base frame.

        The footprint is an XY-plane rectangle centered at the origin of the base frame.
        It is later positioned/rotated to match the base frame's pose.
        """
        length, width = 4.5, 1.9  # approximate passenger car footprint (meters)
        x, y = length / 2.0, width / 2.0

        # Rectangle outline in XY plane at z = 0
        segments = np.array(
            [
                [[-x, -y, 0.0], [x, -y, 0.0]],
                [[x, -y, 0.0], [x, y, 0.0]],
                [[x, y, 0.0], [-x, y, 0.0]],
                [[-x, y, 0.0], [-x, -y, 0.0]],
            ],
            dtype=float,
        )

        colors = (200, 200, 200)  # light gray edges
        handle = self.server.scene.add_line_segments(
            name=f"car_footprint_f{frame_index}",
            points=segments,
            colors=colors,
            line_width=2.0,
        )
        self.car_footprints.append(handle)

    # ---------------------------- GUI ----------------------------
    def _build_gui(self) -> None:
        """Build the main runtime GUI (after setup) for adjusting transforms and viewing poses.

        Includes:
          • Per-frame world→base controls (position and yaw/pitch/roll).
          • Per-sensor base→sensor extrinsics (shared across frames).
          • View instructions.
          • Local sensor-space adjustment utilities (applies deltas in sensor's local frame).
        """
        # World → Base transform controls for each frame.
        self._wb_controls: Dict[int, Dict[str, viser.GuiInputHandle]] = {}
        with self.server.gui.add_folder("Frames (World → Base)"):
            for i in range(self.frame_count):
                with self.server.gui.add_folder(f"Frame f{i}"):
                    ctrls: Dict[str, viser.GuiInputHandle] = {}

                    # Provide spaced initial positions so new frames don't overlap in the scene.
                    ctrls["tx"] = self.server.gui.add_number(
                        "tx (m)", initial_value=float(i) * 5.0, min=-100.0, max=100.0, step=0.01
                    )
                    ctrls["ty"] = self.server.gui.add_number(
                        "ty (m)", initial_value=0.0, min=-100.0, max=100.0, step=0.01
                    )
                    ctrls["tz"] = self.server.gui.add_number(
                        "tz (m)", initial_value=0.0, min=-100.0, max=100.0, step=0.01
                    )

                    self.server.gui.add_markdown("Rotation (degrees)")
                    # ZYX (yaw→pitch→roll) convention.
                    ctrls["yaw"] = self.server.gui.add_number(
                        "yaw Z (deg)", initial_value=0.0, min=-180.0, max=180.0, step=0.1
                    )
                    ctrls["pitch"] = self.server.gui.add_number(
                        "pitch Y (deg)", initial_value=0.0, min=-180.0, max=180.0, step=0.1
                    )
                    ctrls["roll"] = self.server.gui.add_number(
                        "roll X (deg)", initial_value=0.0, min=-180.0, max=180.0, step=0.1
                    )

                    # Update callbacks: move base frame + its footprint, recompute sensor poses for that frame, refresh panel.
                    for key in ("tx", "ty", "tz", "yaw", "pitch", "roll"):
                        ctrls[key].on_update(self._make_base_update_cb(i))

                    self._wb_controls[i] = ctrls

        # Per-sensor extrinsics relative to base (shared across frames).
        self._sensor_controls: Dict[str, Dict[str, viser.GuiInputHandle]] = {}
        with self.server.gui.add_folder("Sensors (T_bs)"):
            for sensor in self.sensors:
                with self.server.gui.add_folder(f"{sensor.kind}: {sensor.name}"):
                    controls: Dict[str, viser.GuiInputHandle] = {}

                    # Initialize from the sensor's declared initial transform.
                    controls["tx"] = self.server.gui.add_number(
                        "tx (m)", initial_value=sensor.initial_transform.translation_m[0], min=-10.0, max=10.0, step=0.005
                    )
                    controls["ty"] = self.server.gui.add_number(
                        "ty (m)", initial_value=sensor.initial_transform.translation_m[1], min=-10.0, max=10.0, step=0.005
                    )
                    controls["tz"] = self.server.gui.add_number(
                        "tz (m)", initial_value=sensor.initial_transform.translation_m[2], min=-10.0, max=10.0, step=0.005
                    )

                    self.server.gui.add_markdown("Rotation (degrees)")
                    controls["yaw"] = self.server.gui.add_number(
                        "yaw Z (deg)", initial_value=sensor.initial_transform.yaw_pitch_roll_deg[0], min=-180.0, max=180.0, step=0.1
                    )
                    controls["pitch"] = self.server.gui.add_number(
                        "pitch Y (deg)", initial_value=sensor.initial_transform.yaw_pitch_roll_deg[1], min=-180.0, max=180.0, step=0.1
                    )
                    controls["roll"] = self.server.gui.add_number(
                        "roll X (deg)", initial_value=sensor.initial_transform.yaw_pitch_roll_deg[2], min=-180.0, max=180.0, step=0.1
                    )

                    # If any of these change, recompute this sensor's pose across all frames and refresh the pose panel.
                    for key in ("tx", "ty", "tz", "yaw", "pitch", "roll"):
                        controls[key].on_update(self._make_sensor_update_cb(sensor.name))

                    self._sensor_controls[sensor.name] = controls

        # Quick view instructions (camera control notes).
        with self.server.gui.add_folder("View"):
            self.server.gui.add_markdown("""
            - Use right-click drag to orient the camera.
            - Scroll to zoom. Middle-drag to pan.
            - Axes colors: X=red, Y=green, Z=blue.
            """)

        # Utilities to apply deltas in the sensor's local frame (useful for fine-tuning).
        with self.server.gui.add_folder("Local adjustments"):
            sensor_names = [s.name for s in self.sensors]
            initial_sel = sensor_names[0] if sensor_names else ""
            self._local_sel = self.server.gui.add_dropdown("Sensor", sensor_names, initial_value=initial_sel)

            # Local translation deltas (m), applied via current R_bs.
            self._loc_dx = self.server.gui.add_number("dx_local (m)", initial_value=0.0, min=-10.0, max=10.0, step=0.01)
            self._loc_dy = self.server.gui.add_number("dy_local (m)", initial_value=0.0, min=-10.0, max=10.0, step=0.01)
            self._loc_dz = self.server.gui.add_number("dz_local (m)", initial_value=0.0, min=-10.0, max=10.0, step=0.01)

            self.server.gui.add_markdown("Rotation (degrees, sensor local frame)")
            # Local rotation deltas (deg), right-multiplied: R' = R * R_delta.
            self._loc_dyaw = self.server.gui.add_number("dyaw_local Z (deg)", initial_value=0.0, min=-180.0, max=180.0, step=0.1)
            self._loc_dpitch = self.server.gui.add_number("dpitch_local Y (deg)", initial_value=0.0, min=-180.0, max=180.0, step=0.1)
            self._loc_droll = self.server.gui.add_number("droll_local X (deg)", initial_value=0.0, min=-180.0, max=180.0, step=0.1)

            # Apply local deltas to the selected sensor.
            apply_btn = self.server.gui.add_button("Apply local move")
            apply_btn.on_click(self._on_apply_local_move)

    # ---------------------------- Setup GUI ----------------------------
    def _build_setup_gui(self) -> None:
        """Build the initial setup GUI for selecting initialization source and counts.

        Lets the user choose:
          • "Predefined": number of frames/cameras/lidars with sensible default layouts.
          • "JSON": paste or load a scene spec from disk (server-side path) to define frames/sensors.

        After the user clicks "Build Scene", the main GUI is created and the setup panel is removed.
        """
        # Keep folder handle so we can remove it after a successful build.
        self._setup_folder = self.server.gui.add_folder("Setup")

        with self._setup_folder:
            # Choose initialization method.
            self._setup_source = self.server.gui.add_dropdown(
                "Init source", ["Predefined", "JSON"], initial_value="Predefined"
            )

            # Predefined knobs (only used if source == "Predefined").
            self._setup_num_frames = self.server.gui.add_slider(
                "Number of frames", min=1, max=5, step=1, initial_value=3
            )
            self._setup_num_cams = self.server.gui.add_slider(
                "Number of cameras", min=0, max=5, step=1, initial_value=2
            )
            self._setup_num_lidars = self.server.gui.add_slider(
                "Number of lidars", min=0, max=3, step=1, initial_value=2
            )

            # JSON text or server-side path load (only used if source == "JSON").
            self._setup_json_text = self.server.gui.add_text("Scene JSON", "", multiline=True)
            self._setup_json_path = self.server.gui.add_text("JSON file path", "sample_scene.json")
            load_path_btn = self.server.gui.add_button("Load JSON from path")
            load_path_btn.on_click(self._on_load_json_from_path)

            self.server.gui.add_markdown("Paste JSON or upload file. Sample: sample_scene.json in this repo.")

            # Build button — constructs the scene and replaces this setup panel with the runtime GUI.
            build_btn = self.server.gui.add_button("Build Scene")
            build_btn.on_click(self._on_build_scene)

    # Upload removed per request

    def _on_load_json_from_path(self, _evt) -> None:
        """Server-side fallback: read a JSON file from disk and populate the JSON textarea.

        Non-fatal on errors (e.g., missing path); users can still paste the JSON manually.
        """
        try:
            path = str(self._setup_json_path.value).strip()
            if not path:
                return
            with open(path, "r", encoding="utf-8") as f:
                self._setup_json_text.value = f.read()
        except Exception:
            # Ignore errors; user can paste instead.
            pass

    def _on_build_scene(self, _evt) -> None:
        """Build the scene either from JSON spec or from predefined counts/layouts.

        Behavior:
          • Prevents rebuilding if `frame_count` is already set (>0).
          • If source == "JSON": loads frames and sensors from provided JSON text.
          • Else: uses predefined camera/lidar layouts and user-selected counts.

        Side effects:
          • Allocates base frames and per-frame footprints.
          • Allocates per-frame sensor frames, labels, and visuals.
          • Builds the runtime GUI and initializes the "Global Poses" panel.
          • Applies initial values to controls and refreshes pose panel.
          • Removes the setup panel after success.
        """
        # Prevent rebuilding once frames exist.
        if self.frame_count > 0:
            return

        source = str(self._setup_source.value) if hasattr(self, "_setup_source") else "Predefined"

        if source == "JSON":
            # Parse the JSON scene spec and clamp frames to [1, 5] with minimum of 1.
            spec = load_scene_spec_from_json_str(self._setup_json_text.value or "{}")
            self.frame_count = max(1, min(5, len(spec.frames) if len(spec.frames) > 0 else 1))

            # Create base frames and their footprints.
            self.base_frames = [
                self.server.scene.add_frame(name=f"base_f{i}", axes_length=0.8, axes_radius=0.008)
                for i in range(self.frame_count)
            ]
            for i in range(self.frame_count):
                self._add_car_footprint(i)

            # Create sensors from spec (translation in meters, yaw/pitch/roll in degrees).
            self.sensors = [
                Sensor(name=s.name, kind=s.kind, initial_transform=TransformEuler(s.translation, s.ypr_deg))
                for s in spec.sensors
            ]
        else:
            # Read user selections for counts.
            num_frames = int(self._setup_num_frames.value)
            num_cams = int(self._setup_num_cams.value)
            num_lidars = int(self._setup_num_lidars.value)
            self.frame_count = num_frames

            # Predefined camera orientations based on OpenCV axis conventions (forward direction).
            ypr_front = rotation_from_opencv_axes((1.0, 0.0, 0.0))
            ypr_rear = rotation_from_opencv_axes((-1.0, 0.0, 0.0))
            ypr_left = rotation_from_opencv_axes((0.0, 1.0, 0.0))
            ypr_right = rotation_from_opencv_axes((0.0, -1.0, 0.0))
            ypr_roof = rotation_from_opencv_axes((1.0, 0.0, 0.0))

            # Five possible camera placements; we slice according to requested count.
            predefined_cams = [
                Sensor("cam_front", "camera", TransformEuler((1.2, 0.0, 1.2), ypr_front)),
                Sensor("cam_rear", "camera", TransformEuler((-1.2, 0.0, 1.0), ypr_rear)),
                Sensor("cam_left", "camera", TransformEuler((0.1, 0.5, 1.2), ypr_left)),
                Sensor("cam_right", "camera", TransformEuler((0.1, -0.5, 1.2), ypr_right)),
                Sensor("cam_roof", "camera", TransformEuler((0.5, 0.0, 1.8), ypr_roof)),
            ]

            # Three common LiDAR placements; likewise sliced.
            predefined_lidars = [
                Sensor("lidar_roof", "lidar", TransformEuler((0.0, 0.0, 1.8), (0.0, 0.0, 0.0))),
                Sensor("lidar_bumper", "lidar", TransformEuler((2.0, 0.0, 0.6), (0.0, 0.0, 0.0))),
                Sensor("lidar_rear", "lidar", TransformEuler((-2.0, 0.0, 0.8), (180.0, 0.0, 0.0))),
            ]

            # Selected sensor list for this scene.
            self.sensors = predefined_cams[:num_cams] + predefined_lidars[:num_lidars]

            # Allocate base frames and footprints for the requested number of frames.
            self.base_frames = [
                self.server.scene.add_frame(name=f"base_f{i}", axes_length=0.8, axes_radius=0.008)
                for i in range(self.frame_count)
            ]
            for i in range(self.frame_count):
                self._add_car_footprint(i)

        # Allocate per-frame sensor frames, labels, and visuals for all sensors.
        for i in range(self.frame_count):
            for sensor in self.sensors:
                # Coordinate frame placed at the sensor.
                f = self.server.scene.add_frame(name=f"{sensor.name}_f{i}", axes_length=0.4, axes_radius=0.006)
                self.sensor_frames[(i, sensor.name)] = f

                # Label to help identify each sensor instance per frame.
                lab = self.server.scene.add_label(
                    name=f"label_{sensor.name}_f{i}", text=f"{sensor.kind}: {sensor.name} [f{i}]"
                )
                self.sensor_labels[(i, sensor.name)] = lab

                # Visual representation at the sensor center.
                if sensor.kind == "camera":
                    vis = self.server.scene.add_camera_frustum(
                        name=f"vis_{sensor.name}_f{i}", fov=70.0, aspect=1.6, scale=0.2, line_width=1.5
                    )
                else:
                    # LiDAR: small cylinder aligned with +Z at the sensor.
                    vtx, fcs = generate_cylinder_mesh(radius=0.08, height=0.12, segments=24)
                    vis = self.server.scene.add_mesh_simple(
                        name=f"vis_{sensor.name}_f{i}", vertices=vtx, faces=fcs,
                        color=(220, 220, 220), flat_shading=True
                    )
                self.sensor_visuals[(i, sensor.name)] = vis

        # Now that counts and sensors are known, construct the runtime GUI.
        self._build_gui()

        # Create the "Global Poses" panel before callbacks start firing.
        self._init_global_pose_panel()

        # Apply initial poses to controls depending on the source.
        if source == "JSON":
            # Apply values from JSON frames when available; default to zeros otherwise.
            spec = load_scene_spec_from_json_str(self._setup_json_text.value or "{}")
            n = len(spec.frames)
            for i in range(self.frame_count):
                if i < n:
                    tx, ty, tz = spec.frames[i].translation
                    yaw, pitch, roll = spec.frames[i].ypr_deg
                else:
                    tx = ty = tz = yaw = pitch = roll = 0.0
                self._wb_controls[i]["tx"].value = tx
                self._wb_controls[i]["ty"].value = ty
                self._wb_controls[i]["tz"].value = tz
                self._wb_controls[i]["yaw"].value = yaw
                self._wb_controls[i]["pitch"].value = pitch
                self._wb_controls[i]["roll"].value = roll
        else:
            # Predefined: spread frames along +X and reset orientations.
            for i in range(self.frame_count):
                self._wb_controls[i]["tx"].value = float(i) * 5.0
                self._wb_controls[i]["ty"].value = 0.0
                self._wb_controls[i]["tz"].value = 0.0
                self._wb_controls[i]["yaw"].value = 0.0
                self._wb_controls[i]["pitch"].value = 0.0
                self._wb_controls[i]["roll"].value = 0.0

        # Initial refresh so the "Global Poses" panel reflects the starting scene.
        self._refresh_global_pose_panel()

        # Remove the setup panel after a successful build (ignore if removal is not supported).
        try:
            self._setup_folder.remove()
        except Exception:
            pass

    # ---------------------------- Callbacks ----------------------------
    def _make_base_update_cb(self, frame_index: int):
        """Return an on-update callback that applies base pose changes for a given frame.

        The callback:
          • Applies the new world→base pose to the base frame and footprint.
          • Recomputes derived world→sensor poses for all sensors at that frame.
          • Refreshes the global pose panel.
        """
        def _cb(_evt) -> None:
            self._apply_base_pose(frame_index)
            # After moving a base, recompute that frame's sensors.
            for sensor in self.sensors:
                self._apply_sensor_transform_for_frame(sensor.name, frame_index)
            self._refresh_global_pose_panel()
        return _cb

    def _make_sensor_update_cb(self, sensor_name: str):
        """Return an on-update callback that re-applies a sensor's extrinsics across all frames.

        Triggered when any base→sensor control (tx,ty,tz,yaw,pitch,roll) changes.
        """
        def _cb(_evt: viser.GuiEvent) -> None:  # type: ignore[name-defined]
            # Update this sensor across every frame, then refresh pose readout.
            for i in range(self.frame_count):
                self._apply_sensor_transform_for_frame(sensor_name, i)
            self._refresh_global_pose_panel()
        return _cb

    # ---------------------------- Apply transforms ----------------------------
    def _apply_base_pose(self, frame_index: int) -> None:
        """Apply the current GUI values for world→base to the base frame and its footprint."""
        ctrls = self._wb_controls[frame_index]
        tx = float(ctrls["tx"].value)
        ty = float(ctrls["ty"].value)
        tz = float(ctrls["tz"].value)
        yaw = float(ctrls["yaw"].value)
        pitch = float(ctrls["pitch"].value)
        roll = float(ctrls["roll"].value)

        # Convert Euler (deg) to quaternion (w, x, y, z).
        wxyz = wxyz_from_euler_zyx(yaw, pitch, roll)

        # Apply pose to the base frame in the scene.
        base = self.base_frames[frame_index]
        base.position = np.array([tx, ty, tz], dtype=float)
        base.wxyz = np.array(list(wxyz), dtype=float)

        # Keep the wireframe footprint in sync with the base pose.
        footprint = self.car_footprints[frame_index]
        footprint.position = np.array([tx, ty, tz], dtype=float)
        footprint.wxyz = np.array(list(wxyz), dtype=float)

    def _apply_sensor_transform_for_frame(self, sensor_name: str, frame_index: int) -> None:
        """Compose and apply world→sensor pose for a specific sensor at a specific frame.

        Composition:
          q_ws = q_wb ⊗ q_bs
          p_ws = p_wb + R(q_wb) * p_bs

        Where:
          • q_wb, p_wb are world→base orientation and position for the frame.
          • q_bs, p_bs are base→sensor extrinsics (shared across frames).
        """
        # Read sensor extrinsics (T_bs) from the shared controls.
        controls = self._sensor_controls[sensor_name]
        tx = float(controls["tx"].value)
        ty = float(controls["ty"].value)
        tz = float(controls["tz"].value)
        yaw = float(controls["yaw"].value)
        pitch = float(controls["pitch"].value)
        roll = float(controls["roll"].value)

        q_bs = wxyz_from_euler_zyx(yaw, pitch, roll)  # base→sensor rotation
        p_bs = (tx, ty, tz)                            # base→sensor translation

        # Read base pose (T_wb) for this frame.
        b_ctrls = self._wb_controls[frame_index]
        b_tx = float(b_ctrls["tx"].value)
        b_ty = float(b_ctrls["ty"].value)
        b_tz = float(b_ctrls["tz"].value)
        b_yaw = float(b_ctrls["yaw"].value)
        b_pitch = float(b_ctrls["pitch"].value)
        b_roll = float(b_ctrls["roll"].value)

        q_wb = wxyz_from_euler_zyx(b_yaw, b_pitch, b_roll)
        p_wb = (b_tx, b_ty, b_tz)

        # Rotate the base→sensor translation into world frame and add the base position.
        p_ws_delta = rotate_vector_by_quaternion_wxyz(q_wb, p_bs)
        p_ws = (p_wb[0] + p_ws_delta[0], p_wb[1] + p_ws_delta[1], p_wb[2] + p_ws_delta[2])

        # Compose rotations via quaternion multiplication.
        q_ws = quaternion_multiply_wxyz(q_wb, q_bs)

        # Update the sensor frame pose.
        frame = self.sensor_frames[(frame_index, sensor_name)]
        frame.position = np.array(p_ws, dtype=float)
        frame.wxyz = np.array(list(q_ws), dtype=float)

        # Keep label colocated and oriented with the sensor.
        label = self.sensor_labels[(frame_index, sensor_name)]
        label.position = np.array(p_ws, dtype=float)
        label.wxyz = np.array(list(q_ws), dtype=float)

        # Keep the visual (frustum/mesh) in sync as well.
        vis = self.sensor_visuals.get((frame_index, sensor_name))
        if vis is not None:
            vis.position = np.array(p_ws, dtype=float)
            vis.wxyz = np.array(list(q_ws), dtype=float)

    # ---------------------------- Global pose panel ----------------------------
    def _init_global_pose_panel(self) -> None:
        """Create the 'Global Poses' panel with a text field for each base and sensor instance."""
        self._pose_text_handles: Dict[str, viser.GuiTextHandle] = {}
        with self.server.gui.add_folder("Global Poses"):
            # Base frames: one line per base.
            for i in range(self.frame_count):
                key = f"base_f{i}"
                self._pose_text_handles[key] = self.server.gui.add_text(key, "")
            # Sensor instances: one line per (sensor × frame).
            for i in range(self.frame_count):
                for sensor in self.sensors:
                    key = f"{sensor.name}_f{i}"
                    self._pose_text_handles[key] = self.server.gui.add_text(key, "")

    def _refresh_global_pose_panel(self) -> None:
        """Recompute yaw/pitch/roll from quaternions and update all pose text fields.

        Uses a rotation matrix derived from (w, x, y, z) to compute ZYX Euler angles:
            yaw   = atan2(R[1,0], R[0,0])
            pitch = asin(-R[2,0])
            roll  = atan2(R[2,1], R[2,2])
        """
        # Base frames
        for i in range(self.frame_count):
            base = self.base_frames[i]
            p = base.position
            q = base.wxyz
            w, x, y, z = map(float, q)
            # Rotation matrix from quaternion (right-handed).
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
                [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
            ], dtype=float)
            yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            pitch = math.degrees(math.asin(-R[2, 0]))
            roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
            self._pose_text_handles[f"base_f{i}"].value = (
                f"pos(m) = [{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}]  "
                f"ypr(deg) = [{yaw:+.2f}, {pitch:+.2f}, {roll:+.2f}]"
            )

        # Sensors
        for i in range(self.frame_count):
            for sensor in self.sensors:
                frame = self.sensor_frames[(i, sensor.name)]
                p = frame.position
                q = frame.wxyz
                w, x, y, z = map(float, q)
                R = np.array([
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
                    [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
                ], dtype=float)
                yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
                pitch = math.degrees(math.asin(-R[2, 0]))
                roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
                self._pose_text_handles[f"{sensor.name}_f{i}"].value = (
                    f"pos(m) = [{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}]  "
                    f"ypr(deg) = [{yaw:+.2f}, {pitch:+.2f}, {roll:+.2f}]"
                )

    # NOTE: There are two definitions of _make_sensor_update_cb in your original snippet.
    # The below is the second; it will override the earlier one at runtime. Kept for parity.
    def _make_sensor_update_cb(self, sensor_name: str):
        """(Duplicate definition retained to match original behavior.)

        Returns an on-update callback that re-applies a sensor's extrinsics across all frames.
        This version does NOT refresh the global pose panel (the earlier one does).
        """
        def _cb(_evt) -> None:
            # Update this sensor across all frames.
            for i in range(self.frame_count):
                self._apply_sensor_transform_for_frame(sensor_name, i)
        return _cb

    def _on_apply_local_move(self, _evt) -> None:
        """Apply local-frame translation/rotation deltas to the selected sensor's extrinsics.

        Implementation details:
          • Converts local translation (dx,dy,dz) into base frame using current R_bs.
          • Updates the sensor extrinsic translation controls (tx,ty,tz).
          • Applies local rotation deltas via right-multiplication: R' = R_bs @ R_delta.
          • Converts back to ZYX Euler (deg) and updates yaw/pitch/roll controls.
          • Re-applies across all frames and refreshes the global pose panel.
        """
        # Guard: ensure local controls exist and a valid sensor is selected.
        if not hasattr(self, "_local_sel"):
            return
        sel = str(self._local_sel.value)
        if not sel or sel not in self._sensor_controls:
            return

        # Read local deltas from the UI.
        dx = float(self._loc_dx.value)
        dy = float(self._loc_dy.value)
        dz = float(self._loc_dz.value)
        dyaw = float(self._loc_dyaw.value)
        dpitch = float(self._loc_dpitch.value)
        droll = float(self._loc_droll.value)

        # Pull current base→sensor extrinsics.
        ctrls = self._sensor_controls[sel]
        tx = float(ctrls["tx"].value)
        ty = float(ctrls["ty"].value)
        tz = float(ctrls["tz"].value)
        yaw = float(ctrls["yaw"].value)
        pitch = float(ctrls["pitch"].value)
        roll = float(ctrls["roll"].value)

        # Convert local translation to base frame: delta_base = R_bs * delta_local.
        R_bs = rotation_matrix_from_euler_zyx(yaw, pitch, roll)
        delta_base = R_bs @ np.array([dx, dy, dz], dtype=float)

        # Update translation controls (triggers on_update handlers if attached).
        ctrls["tx"].value = tx + float(delta_base[0])
        ctrls["ty"].value = ty + float(delta_base[1])
        ctrls["tz"].value = tz + float(delta_base[2])

        # Apply local rotation delta: R' = R_bs @ R_delta (right-multiply => local).
        R_delta = rotation_matrix_from_euler_zyx(dyaw, dpitch, droll)
        R_new = R_bs @ R_delta
        new_yaw, new_pitch, new_roll = euler_zyx_from_rotation_matrix(R_new)

        # Update rotation controls; downstream callbacks will do the recompute.
        ctrls["yaw"].value = new_yaw
        ctrls["pitch"].value = new_pitch
        ctrls["roll"].value = new_roll

        # Ensure sensor poses are re-applied for all frames and the panel is refreshed.
        for i in range(self.frame_count):
            self._apply_sensor_transform_for_frame(sel, i)
        self._refresh_global_pose_panel()


def main() -> None:
    app = ExtrinsicsExplorerApp()
    print("Viser server running. The server will print a URL (http://host:port). Open it in your browser.")
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()


