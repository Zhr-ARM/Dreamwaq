# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin
import math

import numpy as np
from numpy.random import choice
from scipy import interpolate

from isaacgym import terrain_utils
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg


class Terrain:
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots) -> None:

        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", "plane"]:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.proportions = [
            np.sum(cfg.terrain_proportions[: i + 1])
            for i in range(len(cfg.terrain_proportions))
        ]

        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))

        self.width_per_env_pixels = int(
            self.env_width / cfg.horizontal_scale
        )  # 8/0.1 = 80
        self.length_per_env_pixels = int(
            self.env_length / cfg.horizontal_scale
        )  # 8/0.1 = 80

        self.border = int(cfg.border_size / self.cfg.horizontal_scale)  # 25/0.1 = 250
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)

        self.stair_params = None
        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:
            self.randomized_terrain()

        self.heightsamples = self.height_field_raw

        if self.type == "trimesh":
            self.vertices, self.triangles = (
                terrain_utils.convert_heightfield_to_trimesh(
                    self.height_field_raw,
                    self.cfg.horizontal_scale,
                    self.cfg.vertical_scale,
                    self.cfg.slope_treshold,
                )
            )

            if self.stair_params is not None:
                self._insert_stair_meshes()

    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            terrain = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j)

    def _stair_layout(self):
        """One exact profile per upper-level tile, stratified separately for both directions."""
        cfg = self.cfg
        if not getattr(cfg, "randomize_stairs", False) or self.type != "trimesh":
            return
        if self.env_length != self.env_width:
            raise ValueError("Pyramid stairs require square tiles")
        rng = np.random.default_rng(cfg.stair_seed)
        choices = np.arange(cfg.num_cols) / cfg.num_cols + 0.001
        # Going, signed rise towards the centre, overhang, thickness and step count.
        params = np.zeros((cfg.num_rows, cfg.num_cols, 5), dtype=np.float32)
        params[..., 0] = 1.0  # safe divisor outside the analytic stair tiles
        short, cap = cfg.stair_short_limit_mm
        run_mm = round((self.env_length - cfg.stair_min_platform) * 500)

        def sample(bounds, n):
            lo, hi = bounds
            bins = (rng.permutation(n) + rng.random(n)) / n
            return lo + (bins * (hi - lo + 1)).astype(int)

        for k, (hr, dr, offsets, fraction) in enumerate(cfg.stair_levels_mm):
            row = cfg.stair_random_start_level + k
            if row >= cfg.num_rows:
                break
            for j, sign in ((1, -1), (2, 1)):
                cols = rng.permutation(np.flatnonzero(
                    (choices >= self.proportions[j]) & (choices < self.proportions[j + 1])
                ))
                n = len(cols)
                if not n:
                    continue
                depth, height = sample(dr, n), sample(hr, n)
                height[depth <= short] = np.minimum(height[depth <= short], cap)
                lip = np.zeros(n, dtype=int)
                count = round(n * fraction)
                if count:
                    lip[:count] = sample(offsets, count)
                thick = sample(cfg.stair_thickness_mm, n)
                if k == len(cfg.stair_levels_mm) - 1 and 0 < count < n:
                    # One matched pair in each direction, using exactly the real going.
                    h, d, o, t = cfg.stair_target_mm
                    depth[[0, -1]], height[[0, -1]] = d, h
                    lip[0], thick[[0, -1]] = o, t
                if np.any((depth <= lip) | (height <= thick) | (depth > run_mm)):
                    raise ValueError("Invalid stair cross-section or insufficient spawn platform")
                params[row, cols, :4] = np.stack((depth, sign * height, lip, thick), axis=1) / 1000
                params[row, cols, 4] = run_mm // depth
        return params

    def _insert_stair_meshes(self):
        """Replace only the interior grid cells. Stitch concentric square rings to the seam."""
        side = self.length_per_env_pixels
        half = self.env_length / 2
        # Leave two rows of flat grid cells so neighbouring slope corrections cannot move the seam.
        m = side // 2 - 2
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        unit = np.linspace(corners, np.roll(corners, -1, axis=0), 2 * m, endpoint=False, axis=1)
        unit = unit.reshape(-1, 2)
        keep = np.ones((self.tot_rows - 1, self.tot_cols - 1), dtype=bool)
        vertices, triangles = [self.vertices], []
        offset = len(self.vertices)
        for i, j in np.argwhere(self.stair_params[..., 1] != 0):
            depth, rise, lip, thick, steps = self.stair_params[i, j]
            origin = self.env_origins[i, j]
            cx, cy = self.border + np.array([i, j]) * side + side // 2
            keep[cx-m:cx+m, cy-m:cy+m] = False
            x, y = np.rint([cx, cy] + unit * m).astype(int).T
            seam = x * self.tot_cols + y
            profile = []
            for k in range(int(steps)):
                # The nose stays fixed. Recess the riser towards the higher side.
                r = half - (k + 1) * depth
                z, next_z = k * rise, (k + 1) * rise
                if lip == 0:
                    profile.extend([(r, z), (r, next_z)])
                elif rise > 0:
                    profile.extend([(r - lip, z), (r - lip, next_z - thick), (r, next_z - thick), (r, next_z)])
                else:
                    profile.extend([(r, z), (r, z - thick), (r + lip, z - thick), (r + lip, next_z)])

            rings = np.empty((len(profile), len(unit), 3), dtype=np.float32)
            radius, height = np.array(profile).T
            rings[:, :, :2] = origin[:2] + self.cfg.border_size + radius[:, None, None] * unit
            rings[:, :, 2] = height[:, None]
            vertices.append(rings.reshape(-1, 3))
            ids = np.arange(offset, offset + rings.size // 3).reshape(rings.shape[:2])
            offset += ids.size
            # CCW outside to inside gives upward treads and downward-facing undersides.
            outer = np.vstack((seam, ids[:-1]))
            a, b = outer.ravel(), np.roll(outer, -1, axis=1).ravel()
            c, d = np.roll(ids, -1, axis=1).ravel(), ids.ravel()
            center = cx * self.tot_cols + cy
            self.vertices[center, 2] = origin[2]
            triangles.extend([
                np.stack((a, b, c), 1),
                np.stack((a, c, d), 1),
                np.stack((ids[-1], np.roll(ids[-1], -1), np.full(len(unit), center)), 1),
            ])

        # Isaac Gym emits two consecutive triangles for each cell in row-major order.
        self.vertices = np.concatenate(vertices)
        grid = self.triangles.reshape(-1, 2, 3)[keep.ravel()].reshape(-1, 3)
        self.triangles = np.concatenate([grid] + [t.astype(np.uint32) for t in triangles])

    def curiculum(self):
        self.stair_params = self._stair_layout()
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                if self.stair_params is not None:
                    _, rise, _, _, steps = self.stair_params[i, j]
                    if rise:
                        # Keep the base grid flat here. The triangle patch supplies all contacts.
                        self.env_origins[i, j] = [
                            (i + 0.5) * self.env_length, (j + 0.5) * self.env_width, rise * steps
                        ]
                        continue
                difficulty = i / self.cfg.num_rows
                choice = j / self.cfg.num_cols + 0.001
                self.add_terrain_to_map(self.make_terrain(choice, difficulty), i, j)

    def selected_terrain(self):
        terrain_type = self.cfg.terrain_kwargs.pop("type")
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            terrain = terrain_utils.SubTerrain(
                "terrain",
                width=self.width_per_env_pixels,
                length=self.width_per_env_pixels,
                vertical_scale=self.vertical_scale,
                horizontal_scale=self.horizontal_scale,
            )

            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)

    def make_terrain(self, choice, difficulty):
        terrain = terrain_utils.SubTerrain(
            "terrain",
            width=self.width_per_env_pixels,
            length=self.width_per_env_pixels,
            vertical_scale=self.cfg.vertical_scale,
            horizontal_scale=self.cfg.horizontal_scale,
        )
        slope = difficulty * 0.24  # 0.4
        step_height = 0.0 + 0.138 * difficulty  # 0.05 + 0.18 * difficulty
        discrete_obstacles_height = 0.0 + 0.138 * difficulty  # 0.05 + difficulty * 0.2
        stepping_stones_size = 1.5 * (1.05 - difficulty)
        stone_distance = 0.05 if difficulty == 0 else 0.1
        gap_size = 1.0 * difficulty
        pit_depth = 1.0 * difficulty
        if choice < self.proportions[0]:
            # smooth slope
            if choice < self.proportions[0] / 2:
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(
                terrain, slope=slope, platform_size=3.0
            )
            # print(">> {} slope".format(difficulty), slope)

        elif choice < self.proportions[1]:
            # rough slope
            terrain_utils.pyramid_sloped_terrain(
                terrain, slope=slope, platform_size=3.0
            )
            # for roughness
            terrain_utils.random_uniform_terrain(
                terrain,
                min_height=-0.05,
                max_height=0.05,
                step=0.005,
                downsampled_scale=0.2,
            )

        elif choice < self.proportions[3]:
            step_width, platform = 0.31, 3.0
            if choice < self.proportions[2]:
                step_height *= -1  # ascend outward from the central platform
            terrain_utils.pyramid_stairs_terrain(
                terrain, step_width=step_width, step_height=step_height, platform_size=platform
            )

        elif choice < self.proportions[4]:
            # discrete
            num_rectangles = 20
            rectangle_min_size = 1.0
            rectangle_max_size = 2.0
            terrain_utils.discrete_obstacles_terrain(
                terrain,
                discrete_obstacles_height,
                rectangle_min_size,
                rectangle_max_size,
                num_rectangles,
                platform_size=3.0,
            )
            # print(">> {} discrete obstacle".format(discrete_obstacles_height))

        elif choice < self.proportions[5]:
            terrain_utils.stepping_stones_terrain(
                terrain,
                stone_size=stepping_stones_size,
                stone_distance=stone_distance,
                max_height=0.0,
                platform_size=4.0,
            )

        elif choice < self.proportions[6]:
            gap_terrain(terrain, gap_size=gap_size, platform_size=3.0)

        else:
            pit_terrain(terrain, depth=pit_depth, platform_size=4.0)

        return terrain

    def add_terrain_to_map(self, terrain, row, col):
        i = row
        j = col
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw

        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length / 2.0 - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length / 2.0 + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width / 2.0 - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width / 2.0 + 1) / terrain.horizontal_scale)
        env_origin_z = (
            np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
        )
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]


def gap_terrain(terrain, gap_size, platform_size=1.0):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size

    terrain.height_field_raw[
        center_x - x2 : center_x + x2, center_y - y2 : center_y + y2
    ] = -1000
    terrain.height_field_raw[
        center_x - x1 : center_x + x1, center_y - y1 : center_y + y1
    ] = 0


def pit_terrain(terrain, depth, platform_size=1.0):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth
