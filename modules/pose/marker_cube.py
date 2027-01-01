"""Stage 3 - the marker cube on the tool.

The cube at the back of the tool carries one fiducial per face. This stage

1. measures the printed marker size from depth (so no size has to be typed in),
2. calibrates how the faces sit relative to each other from frames that show
   two or more of them, and
3. turns the visible faces of any frame into a cube pose (position and orientation).

Cube frame: origin at the cube centre, axes of the reference face's marker
(x to the marker's right, y to its top, z out of that face).

The cube pose is used to build the tool model, to start FoundationPose, and as an
independent estimate to compare FoundationPose against.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

from . import geometry as geo
from .markers import MarkerObservation

_NO_DISTORTION = np.zeros(5)     # the frames are already free of lens distortion (rgbd.py)

# Settings of `calibrate_cube`: round numbers chosen by hand; no test behind them was recorded.
MIN_FACE_FRAMES = 10             # a face is calibrated only if seen together with the reference face this often
SIZE_SEARCH_FRAMES = 150         # multi-face frames used to find the cube size (more only costs time)
SIZE_SEARCH_STEP_M = 0.0002      # cube sizes are tried 0.2 mm apart, within 20% of the first guess from depth


def _square(side: float) -> np.ndarray:
    """Marker corners in the marker's own frame, in detection order."""
    h = side / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def _cube_rotations() -> list[np.ndarray]:
    """The 24 rotations that map a cube onto itself."""
    rotations = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in product((1, -1), repeat=3):
            rotation = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                rotation[row, col] = sign
            if np.linalg.det(rotation) > 0:
                rotations.append(rotation)
    return rotations


def _mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """The rotation closest to all of (N, 3, 3) rotations: their sum, made a rotation again."""
    u, _, vt = np.linalg.svd(np.sum(rotations, 0))
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


def _face_poses(observation: MarkerObservation, side: float, K: np.ndarray) -> list[np.ndarray]:
    """The poses (marker frame -> camera) that put a square of this side on the marker's four
    image corners. A small square seen from afar has two plausible ones, tilted opposite ways."""
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        _square(side), observation.corners_px.astype(np.float64), K, _NO_DISTORTION,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [geo.make_pose(cv2.Rodrigues(r)[0], t.ravel()) for r, t in zip(rvecs, tvecs)] if ok else []


def face_pose(observation: MarkerObservation, side: float, K: np.ndarray) -> np.ndarray | None:
    """Pose of one marker (marker frame -> camera): of the plausible poses, the one whose
    normal agrees with the depth plane."""
    return max(_face_poses(observation, side, K), key=lambda pose: pose[:3, 2] @ observation.normal, default=None)


@dataclass
class MarkerCube:
    """The calibrated cube: marker size, cube size and where each marked face sits."""
    marker_side_m: float                 # printed side of the markers
    cube_side_m: float
    T_cube_face: dict[int, np.ndarray]   # marker frame -> cube frame, per calibrated face
    reprojection_px: float               # calibration quality: corner fit of multi-face frames with this cube

    def corners(self, marker_id: int) -> np.ndarray:
        """The marker's four corners in the cube frame."""
        return geo.transform(self.T_cube_face[marker_id], _square(self.marker_side_m))

    def pose(self, observations: list[MarkerObservation], K: np.ndarray,
             previous: np.ndarray | None) -> tuple[np.ndarray, int] | None:
        """Cube pose (cube frame -> camera) from the markers of one frame, and how many faces were
        used; None if no face is visible. `previous` (the last frame's pose, or None) settles the
        ambiguity of a single face."""
        faces = [o for o in observations if o.marker_id in self.T_cube_face]
        if not faces:
            return None
        pose = self._single_face_pose(faces[0], K, previous) if len(faces) == 1 else self._multi_face_pose(faces, K)
        return None if pose is None else (self._snap_to_depth(pose, faces), len(faces))

    def poses(self, observations_per_frame: list[list[MarkerObservation]],
              K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cube pose in every frame: (N, 4, 4) cube frame -> camera, NaN where no face is
        visible, and (N,) how many faces each pose used."""
        n = len(observations_per_frame)
        poses, faces, previous = np.full((n, 4, 4), np.nan), np.zeros(n, int), None
        for i, observations in enumerate(observations_per_frame):
            result = self.pose(observations, K, previous)
            if result is not None:
                poses[i], faces[i] = result
                previous = poses[i]
        return poses, faces

    def _single_face_pose(self, face, K, previous):
        """Cube pose from one face: of the face's plausible poses, the one that agrees best
        with the depth plane and with the previous frame's pose."""
        T_face_cube = geo.invert_pose(self.T_cube_face[face.marker_id])
        candidates = [pose @ T_face_cube for pose in _face_poses(face, self.marker_side_m, K)]

        def disagreement(pose):
            """How badly a candidate pose fits what else is known (smaller is better)."""
            normal = (pose @ self.T_cube_face[face.marker_id])[:3, 2]
            cost = 1 - normal @ face.normal                      # vs the depth plane: 0 (same) to 2 (opposite)
            if previous is not None:                             # vs the last frame: 1 per quarter turn
                cost += geo.rotation_angle_deg(pose[:3, :3].T @ previous[:3, :3]) / 90
            return cost

        return min(candidates, key=disagreement, default=None)

    def _multi_face_pose(self, faces, K):
        """Cube pose from several faces: the pose that puts all their corners on the detected
        ones (least squares, started from the first face's pose)."""
        object_points = np.concatenate([self.corners(f.marker_id) for f in faces])
        image_points = np.concatenate([f.corners_px for f in faces]).astype(np.float64)
        start = face_pose(faces[0], self.marker_side_m, K) @ geo.invert_pose(self.T_cube_face[faces[0].marker_id])
        ok, rvec, tvec = cv2.solvePnP(
            object_points, image_points, K, _NO_DISTORTION,
            rvec=cv2.Rodrigues(start[:3, :3])[0], tvec=start[:3, 3].reshape(3, 1).copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        return geo.make_pose(cv2.Rodrigues(rvec)[0], tvec.ravel()) if ok else None

    def _snap_to_depth(self, pose, faces):
        """Slide the cube along the viewing ray so its faces sit at the depth the
        sensor measured. Corners fix the direction well; depth fixes the range."""
        ratios = [face.centre_m[2] / geo.transform(pose, self.T_cube_face[face.marker_id][:3, 3])[2]
                  for face in faces]
        snapped = pose.copy()
        snapped[:3, 3] *= np.median(ratios)
        return snapped


def calibrate_cube(observations_per_frame: list[list[MarkerObservation]], K: np.ndarray,
                   marker_ids: tuple[int, ...]) -> MarkerCube:
    """Marker size, face layout and cube size from all frames of a recording (steps 1 and 2
    of the module docstring). `marker_ids`: the markers that are on the cube."""
    tool_obs = [[o for o in frame if o.marker_id in marker_ids] for frame in observations_per_frame]

    # 1. Marker size: a unit marker's PnP distance scales with its side, and the
    #    depth sensor gives the true distance.
    per_marker: dict[int, list[float]] = {}
    for frame in tool_obs:
        for obs in frame:
            unit = face_pose(obs, 1.0, K)
            if unit is not None:
                per_marker.setdefault(obs.marker_id, []).append(obs.centre_m[2] / unit[2, 3])
    if not per_marker:
        raise RuntimeError("no tool markers found; check ToolConfig.marker_ids")
    side = float(np.median(np.concatenate(list(per_marker.values()))))

    # 2. Relative face poses from frames showing several faces.
    reference = max(per_marker, key=lambda i: len(per_marker[i]))
    relative: dict[int, list[np.ndarray]] = {}
    for frame in tool_obs:
        poses = {o.marker_id: face_pose(o, side, K) for o in frame}
        if reference not in poses or poses[reference] is None:
            continue
        T_ref_cam = geo.invert_pose(poses[reference])
        for marker_id, pose in poses.items():
            if marker_id != reference and pose is not None:
                relative.setdefault(marker_id, []).append(T_ref_cam @ pose)

    # 3. Snap each face to the ideal cube: a 90-degree rotation, centred on its face.
    measured = {i: _mean_rotation(np.array([p[:3, :3] for p in poses]))
                for i, poses in relative.items() if len(poses) >= MIN_FACE_FRAMES}
    snapped = {i: min(_cube_rotations(), key=lambda r: geo.rotation_angle_deg(r.T @ rot))
               for i, rot in measured.items()}

    def cube_with_side(cube_side: float) -> MarkerCube:
        """The cube of a given size: every face half a side out from the centre."""
        half, z = cube_side / 2, np.array([0, 0, 1.0])
        T_cube_face = {reference: geo.make_pose(np.eye(3), half * z)}
        for i, rotation in snapped.items():
            T_cube_face[i] = geo.make_pose(rotation, half * rotation @ z)
        return MarkerCube(side, cube_side, T_cube_face, 0.0)

    # 4. Cube size. First guess from depth: adjacent face centres are side/sqrt(2)
    #    apart. Then refine: the right size is the one for which all visible faces
    #    of a frame reproject onto their detected corners.
    centre_gaps = [np.linalg.norm(a.centre_m - b.centre_m)
                   for frame in tool_obs for a in frame for b in frame
                   if a.marker_id < b.marker_id and {a.marker_id, b.marker_id} <= set(snapped) | {reference}]
    if not centre_gaps:
        return cube_with_side(side * 1.4)   # one face only: the size cannot be measured (1.4: a guess)
    first_guess = float(np.median(centre_gaps) * np.sqrt(2))

    multi = [f for f in tool_obs if sum(o.marker_id in snapped or o.marker_id == reference for o in f) >= 2]
    multi = multi[:: max(1, len(multi) // SIZE_SEARCH_FRAMES)]

    def reprojection_px(cube_side: float) -> float:
        """Typical distance (pixels) between the detected corners and those of a cube this size."""
        cube = cube_with_side(cube_side)
        errors = []
        for frame in multi:
            faces = [o for o in frame if o.marker_id in cube.T_cube_face]
            pose = cube._multi_face_pose(faces, K)
            if pose is None:
                continue
            model = np.concatenate([cube.corners(f.marker_id) for f in faces])
            detected = np.concatenate([f.corners_px for f in faces])
            errors.append(np.sqrt(np.mean(np.sum((geo.project(model, K, pose) - detected) ** 2, 1))))
        return float(np.median(errors))

    candidates = np.arange(0.8 * first_guess, 1.2 * first_guess, SIZE_SEARCH_STEP_M)
    errors = [reprojection_px(c) for c in candidates]
    cube = cube_with_side(float(candidates[int(np.argmin(errors))]))
    cube.reprojection_px = min(errors)
    return cube
