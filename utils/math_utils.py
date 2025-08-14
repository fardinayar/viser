"""
Utility math functions for 3D transforms and geometry used by the Viser extrinsics explorer.

Conventions
- Euler order is ZYX: yaw (about Z), then pitch (about Y), then roll (about X).
- Quaternions are represented as (w, x, y, z).
- All angles provided to public functions are in degrees unless stated otherwise.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def degrees_to_radians(degrees: float) -> float:
    """Convert degrees to radians."""
    return degrees * math.pi / 180.0


def rotation_matrix_from_euler_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return a 3x3 rotation matrix from ZYX Euler angles (degrees)."""
    z = degrees_to_radians(yaw_deg)
    y = degrees_to_radians(pitch_deg)
    x = degrees_to_radians(roll_deg)

    cz, sz = math.cos(z), math.sin(z)
    cy, sy = math.cos(y), math.sin(y)
    cx, sx = math.cos(x), math.sin(x)

    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    return Rz @ Ry @ Rx


def quaternion_wxyz_from_rotation_matrix(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a unit quaternion (w, x, y, z)."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=float)
    q = q / np.linalg.norm(q)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def wxyz_from_euler_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Tuple[float, float, float, float]:
    """Return quaternion (w, x, y, z) from ZYX Euler angles (degrees)."""
    R = rotation_matrix_from_euler_zyx(yaw_deg, pitch_deg, roll_deg)
    return quaternion_wxyz_from_rotation_matrix(R)


def quaternion_multiply_wxyz(q1: Tuple[float, float, float, float], q2: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """Hamilton product q = q1 ⊗ q2 with (w, x, y, z) ordering."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    q = np.array([w, x, y, z], dtype=float)
    q = q / np.linalg.norm(q)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def rotate_vector_by_quaternion_wxyz(q: Tuple[float, float, float, float], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Rotate 3D vector v by unit quaternion q (w, x, y, z)."""
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )
    vec = np.array(v, dtype=float)
    out = R @ vec
    return float(out[0]), float(out[1]), float(out[2])


def euler_zyx_from_rotation_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract ZYX Euler angles (degrees) from a rotation matrix."""
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pitch = math.degrees(math.asin(-R[2, 0]))
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    return yaw, pitch, roll


def rotation_from_opencv_axes(forward_world: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """
    Build ZYX Euler (deg) for a camera whose local axes follow OpenCV: +Z forward, +X right, +Y down.
    Given desired forward vector in world/vehicle coordinates, compute an orthonormal basis:
      r = normalize(cross(d, f)), d = cross(f, r) with d seeded as world down (0,0,-1), f = forward.
    Returns (yaw, pitch, roll) in degrees so that columns of R are [r, d, f].
    """
    fx, fy, fz = forward_world
    f = np.array([fx, fy, fz], dtype=float)
    f = f / (np.linalg.norm(f) + 1e-12)
    d_seed = np.array([0.0, 0.0, -1.0], dtype=float)
    if abs(float(np.dot(f, d_seed))) > 0.999:
        d_seed = np.array([0.0, -1.0, 0.0], dtype=float)
    r = np.cross(d_seed, f)
    r = r / (np.linalg.norm(r) + 1e-12)
    d = np.cross(f, r)
    R = np.stack([r, d, f], axis=1)
    return euler_zyx_from_rotation_matrix(R)


def generate_cylinder_mesh(radius: float, height: float, segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple closed cylinder mesh aligned with +Z at the origin.

    Returns
    -------
    vertices : (N, 3) float32
        Vertex positions.
    faces : (M, 3) int32
        Triangle indices (CCW winding).
    """
    theta = np.linspace(0.0, 2.0 * math.pi, num=segments, endpoint=False)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    z_top = +0.5 * height
    z_bot = -0.5 * height

    top_ring = np.stack([radius * cos_t, radius * sin_t, np.full_like(cos_t, z_top)], axis=1)
    bot_ring = np.stack([radius * cos_t, radius * sin_t, np.full_like(cos_t, z_bot)], axis=1)

    top_center = np.array([[0.0, 0.0, z_top]])
    bot_center = np.array([[0.0, 0.0, z_bot]])

    vertices = np.concatenate([top_ring, bot_ring, top_center, bot_center], axis=0)
    idx_top_start = 0
    idx_bot_start = segments
    idx_top_center = 2 * segments
    idx_bot_center = 2 * segments + 1

    faces: list[tuple[int, int, int]] = []

    for i in range(segments):
        i_next = (i + 1) % segments
        a = idx_top_start + i
        b = idx_bot_start + i
        c = idx_bot_start + i_next
        d = idx_top_start + i_next
        faces.append((a, b, c))
        faces.append((a, c, d))

    for i in range(segments):
        i_next = (i + 1) % segments
        a = idx_top_center
        b = idx_top_start + i
        c = idx_top_start + i_next
        faces.append((a, b, c))

    for i in range(segments):
        i_next = (i + 1) % segments
        a = idx_bot_center
        b = idx_bot_start + i_next
        c = idx_bot_start + i
        faces.append((a, b, c))

    faces_np = np.array(faces, dtype=np.int32)
    return vertices.astype(np.float32), faces_np
