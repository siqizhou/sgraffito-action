"""MuJoCo scene of one recording: the board with its markers, the clay surface, the tool, and the real camera.

MuJoCo only holds the scene and renders it (on the graphics card); nothing is simulated here. The scene
knows nothing about clay models: it is given height maps.
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from pose import geometry as geo

TILE = 128                 # cells per tile side. MuJoCo rebuilds a whole height field when any cell of it changes
                           # (1 s for the board), so the clay is drawn as tiles and only the changed ones are rebuilt
TEXELS = 2                 # texture pixels per cell, so the board keeps the camera's sharpness (0.9 mm per pixel)
SLAB_M = 0.01              # heights from -SLAB_M to +SLAB_M can be drawn: far more than any cut or ridge
PLATE_M = 0.02             # length of the plate drawn at the end of the tool
LIGHT = np.array([0.45, 0.45, -0.77])            # direction the light travels in the canvas frame: from the upper left, as lit grooves read best
AMBIENT, DIFFUSE = 0.45, 0.55 / 0.77             # so that flat clay renders with exactly the colour the camera saw
AWAY = np.array([0.0, 0.0, 100.0])               # where the tool is put when there is no estimate: out of sight


def _row(values) -> str:
    """Numbers as MuJoCo's XML wants them: separated by spaces."""
    return " ".join(str(v) for v in np.ravel(values))


class Scene:
    """The scene in the canvas frame, seen through the recording's camera."""

    def __init__(self, first_rgb, K, canvas, height_map, plate, tool_length_m: float, groove_tint, cut_depth_m: float):
        """`first_rgb` (the camera's first frame) becomes the texture of the board; `K` is the camera matrix and
        `canvas` the canvas found by the pose pipeline (it knows where the camera is); `height_map` is the
        untouched clay as a clay model returns it; the tool is drawn as `plate` (clay.Plate) on a handle,
        `tool_length_m` long in all; clay carved `cut_depth_m` deep is coloured `groove_tint` (RGB factors)."""
        height, self.cell, self.origin = height_map
        self.image_shape, self.tint, self.cut_depth = first_rgb.shape[:2], np.asarray(groove_tint, np.float32), cut_depth_m
        edges = [np.r_[np.arange(0, n - 1, TILE), n - 1] for n in height.shape]          # tiles share their edge cells: no cracks
        self.tiles = [(slice(r0, r1 + 1), slice(c0, c1 + 1)) for r0, r1 in zip(edges[0], edges[0][1:]) for c0, c1 in zip(edges[1], edges[1][1:])]
        self.tile_of_cell = (np.minimum(np.arange(height.shape[0]) // TILE, len(edges[0]) - 2)[:, None] * (len(edges[1]) - 1)
                             + np.minimum(np.arange(height.shape[1]) // TILE, len(edges[1]) - 2)).ravel()
        self.clean = [self._texture(first_rgb, K, canvas.T_cam_canvas, tile) for tile in self.tiles]
        self.model = mujoco.MjModel.from_xml_string(self._xml(K, canvas.T_canvas_cam, plate, tool_length_m))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, *self.image_shape)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False      # the real light is diffuse: no hard shadows
        self.show(height)

    def _texture(self, first_rgb, K, T_cam_canvas, tile) -> np.ndarray:
        """What the camera's first frame shows on one tile of the surface (image row 0 = the tile's top edge)."""
        x, y = (self.origin[axis] + (part.start + (np.arange(TEXELS * (part.stop - part.start - 1)) + 0.5) / TEXELS) * self.cell
                for axis, part in ((0, tile[1]), (1, tile[0])))
        points = np.dstack([*np.meshgrid(x, y[::-1]), np.zeros((len(y), len(x)))])
        pixels = geo.project(points, K, T_cam_canvas).astype(np.float32)
        return cv2.remap(first_rgb, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR)

    def _xml(self, K, T_canvas_cam, plate, tool_length_m: float) -> str:
        """The scene as MuJoCo XML: one height field and texture per tile, the tool, a light and the camera."""
        h, w = self.image_shape
        assets, geoms = "", ""
        for k, (rows, cols) in enumerate(self.tiles):
            half = np.array([cols.stop - cols.start - 1, rows.stop - rows.start - 1]) * self.cell / 2
            centre = self.origin + np.array([cols.start, rows.start]) * self.cell + half
            assets += f"""
    <hfield name="clay{k}" nrow="{rows.stop - rows.start}" ncol="{cols.stop - cols.start}" size="{_row(half)} {2 * SLAB_M} 0.001"/>
    <texture name="clay{k}" type="2d" width="{self.clean[k].shape[1]}" height="{self.clean[k].shape[0]}" builtin="flat"/>
    <material name="clay{k}" texture="clay{k}" specular="0"/>"""
            geoms += f"""
    <geom type="hfield" hfield="clay{k}" material="clay{k}" pos="{_row(centre)} {-SLAB_M}"/>"""
        quat = Rotation.from_rotvec([0, 0, plate.angle_rad]).as_quat()[[3, 0, 1, 2]]
        return f"""
<mujoco>
  <visual>
    <global offwidth="{w}" offheight="{h}"/> <map znear="0.02" zfar="5"/>
    <headlight ambient="{AMBIENT} {AMBIENT} {AMBIENT}" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <statistic extent="1" center="{_row(self.origin)} 0"/>
  <default> <geom contype="0" conaffinity="0"/> </default>
  <asset>{assets}
    <material name="tool" specular="0.2"/>
  </asset>
  <worldbody>
    <light directional="true" dir="{_row(LIGHT)}" ambient="0 0 0" diffuse="{DIFFUSE} {DIFFUSE} {DIFFUSE}" specular="0 0 0"/>
    <!-- The real camera. MuJoCo cameras look along -z with y up (OpenCV: +z, y down), and put pixel centres at
         half numbers (OpenCV: whole numbers), hence the signs and the 0.5. -->
    <camera name="camera" pos="{_row(T_canvas_cam[:3, 3])}" xyaxes="{_row([T_canvas_cam[:3, 0], -T_canvas_cam[:3, 1]])}"
            resolution="{w} {h}" sensorsize="{w} {h}" focal="{K[0, 0]} {K[1, 1]}"
            principal="{w / 2 - K[0, 2] - 0.5} {h / 2 - K[1, 2] - 0.5}"/>{geoms}
    <body name="tool" mocap="true">      <!-- tip frame: origin at the tip, z along the tool towards the tip -->
      <geom name="plate" type="box" material="tool" size="{plate.width_m / 2} {plate.thickness_m / 2} {PLATE_M / 2}" pos="0 0 {-PLATE_M / 2}" quat="{_row(quat)}"/>
      <geom name="handle" type="capsule" material="tool" size="{plate.width_m / 2}" fromto="0 0 {-PLATE_M} 0 0 {-tool_length_m}"/>
    </body>
  </worldbody>
</mujoco>"""

    def show(self, height: np.ndarray, changed_cells: np.ndarray | None = None):
        """Take a new height map [m]: geometry, and the texture tinted where clay is carved away.
        With `changed_cells` (numbered along the flattened map) only the tiles holding them are redone."""
        self.renderer._gl_context.make_current()
        for k in range(len(self.tiles)) if changed_cells is None else np.unique(self.tile_of_cell[changed_cells]):
            tile = height[self.tiles[k]]
            self.model.hfield(f"clay{k}").data[:] = (np.clip(tile, -SLAB_M, SLAB_M) + SLAB_M) / (2 * SLAB_M)
            depth = cv2.resize(-tile[::-1], self.clean[k].shape[1::-1], interpolation=cv2.INTER_LINEAR)
            carved = np.clip(depth / self.cut_depth, 0, 1)[..., None]          # fully tinted at the cut depth
            self.model.tex(f"clay{k}").data[:] = (self.clean[k] * (1 - carved * (1 - self.tint))).astype(np.uint8)
            mujoco.mjr_uploadHField(self.model, self.renderer._mjr_context, self.model.hfield(f"clay{k}").id)
            mujoco.mjr_uploadTexture(self.model, self.renderer._mjr_context, self.model.tex(f"clay{k}").id)

    def render(self, T_canvas_tip: np.ndarray, color, tip_color) -> np.ndarray:
        """The camera's view (RGB image) with the tool at a tip pose in the canvas frame (NaN: no tool).
        `color` is the handle's and `tip_color` the plate's, RGB 0-255."""
        seen = not np.isnan(T_canvas_tip[0, 0])
        self.data.mocap_pos[0] = T_canvas_tip[:3, 3] if seen else AWAY
        self.data.mocap_quat[0] = Rotation.from_matrix(T_canvas_tip[:3, :3]).as_quat()[[3, 0, 1, 2]] if seen else [1, 0, 0, 0]
        self.model.geom("plate").rgba = [*np.array(tip_color) / 255, 1]
        self.model.geom("handle").rgba = [*np.array(color) / 255, 1]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, "camera")
        image = self.renderer.render()
        image[(image == 0).all(-1)] = 90                   # nothing there: grey
        return image
