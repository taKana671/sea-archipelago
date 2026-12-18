import math
import random

import cv2
import numpy as np
from panda3d.core import NodePath
from panda3d.core import Vec3, Point3
from panda3d.core import TransformState
from panda3d.core import Shader, ShaderBuffer, GeomEnums
from panda3d.core import OmniBoundingVolume, Quat

from texture_generator.utils.output_image import output as output_debug_img


class Plant:

    def __init__(self, parent, file_path, scale=0.1, color_scale=None):
        self.parent = parent
        self.file_path = file_path
        self.scale = scale
        self.color_scale = color_scale

    def generate(self, matrices):
        arr_matrices = np.array(matrices, dtype=np.float32)
        raw_buffer_data = arr_matrices.tobytes()
        model = base.loader.load_model(self.file_path)

        if self.color_scale is not None:
            model.set_color(1, 1, 1, 1)
            model.set_color_scale(*self.color_scale, 1)

        model.flatten_light()
        model.reparent_to(self.parent)
        model.set_pos_hpr(Point3(0), Vec3(0))

        # Prevent curling.
        for geom_np in model.find_all_matches("**/+GeomNode"):
            geom_nd = geom_np.node()
            geom_nd.set_bounds(OmniBoundingVolume())
            geom_nd.set_final(True)

        # Set the number of instances.
        instance_cnt = len(matrices)
        model.set_instance_count(instance_cnt)
        # Set shader.
        model.set_shader(Shader.load(Shader.SL_GLSL, vertex='shaders/instancing_v.glsl', fragment='shaders/instancing_f.glsl'))
        model.set_shader_input("instanced_object", ShaderBuffer('DataBuffer', raw_buffer_data, GeomEnums.UH_static))


class Vegetation:

    def __init__(self, parent, plant, area_ratio=0.85, lower_limit=0.2, upper_limit=0.95,
                 density_thres=0.7, lower_dens=0.1, highter_dens=0.3, power=2):
        self.parent = parent
        self.plant = plant
        self.area_ratio = area_ratio
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.density_thres = density_thres
        self.lower_dens = lower_dens
        self.highter_dens = highter_dens
        self.power = power

    def create_vegetation_map(self, heightmap_img, contours_li):
        """Create a vegetation map from hegitmap image.
            Args:
                heightmap_img (numpy.ndarray): A grayscale heightmap image.
                contours_li (list): A list of (center, contour vertices).
                    center is a numpy.ndarray whose shape is (2,).
                    contour vertices is a numpy.ndarray that stores xy coordinates.
        """
        contours = [((verts - center) * self.area_ratio + center).astype(np.int32)
                    for center, verts in contours_li]

        contours_img = np.zeros_like(heightmap_img, dtype=np.uint8)
        cv2.drawContours(contours_img, contours, -1, color=255, thickness=cv2.FILLED)
        contours_img = cv2.flip(contours_img, 0)

        vegetation_map = np.zeros_like(heightmap_img, dtype=np.uint8)
        mask = contours_img == 255
        vegetation_map[mask] = heightmap_img[mask]

        v_min = vegetation_map.min()
        v_max = vegetation_map.max()
        vegetation_map = (vegetation_map - v_min) / (v_max - v_min)

        return vegetation_map

    def generate(self, heightmap_arr, contours_li, debug=False):
        vegetation_map = self.create_vegetation_map(heightmap_arr, contours_li)

        if debug:
            tmp_img = np.clip(vegetation_map * 255, a_min=0, a_max=255).astype(np.uint8)
            output_debug_img(tmp_img, 'vegetation_map.png')

        # if not (indices := np.argwhere(
        #         (self.lower_limit < vegetation_map) & (vegetation_map < self.upper_limit))).size:
        #     return

        if not (indices := np.argwhere(self.lower_limit < vegetation_map)).size:
            return

        values = vegetation_map[indices[:, 0], indices[:, 1]]
        norm_values = (values - values.min()) / (values.max() - values.min())
        probabilities = np.where(
            norm_values > self.density_thres,
            (norm_values ** self.power) * self.highter_dens,
            (norm_values ** self.power) * self.lower_dens)

        mask = np.random.random(size=len(values)) < probabilities
        indices = indices[mask]

        h, w = heightmap_arr.shape[:2]
        offset_x = w / 2
        offset_y = h / 2
        mat_plants = []

        for y, x in indices:
            normal = self.parent.terrain.calc_normal_from_heightmap(x, y)
            z = self.parent.terrain.get_terrain_z(x, y)
            pos = Point3(x - offset_x, y - offset_y, z - 0.5)

            mat_data = self.transform_plant_fast(pos, normal)
            mat_plants.append(mat_data)

        self.plant.generate(mat_plants)

    def calc_hpr(self, normal):
        up = Vec3.up()
        # Calculate the angle in radians from the dot product of two vectors,
        # and prevent the result from exceeding the range of -1.0 to 1.0 due to floating-point error.
        dot = max(-1.0, min(1.0, up.dot(normal)))
        angle_rad = math.acos(dot)
        # Find the rotation axis (cross product).
        axis = up.cross(normal)

        if axis.length_squared() <= 0.001:
            return None

        axis.normalize()
        quat = Quat()
        quat.set_from_axis_angle_rad(angle_rad, axis)
        return quat.get_hpr()

    def transform_plant(self, pos, normal):
        """Using a dummy NodePath, calculate the plant's translation, rotation, and scaling.
        """
        dummy_np = NodePath('dummy_transform')
        dummy_np.set_pos(pos)
        dummy_np.set_scale(self.plant.scale)

        if (hpr := self.calc_hpr(normal)) is None:
            dummy_np.set_h(random.uniform(0, 360))
        else:
            dummy_np.set_hpr(hpr)
            dummy_np.set_h(dummy_np, random.uniform(0, 360))

        mat = dummy_np.get_mat()
        mat_data = [mat.get_cell(r, c) for r in range(4) for c in range(4)]
        return mat_data

    def transform_plant_fast(self, pos, normal):
        """Runs quickly because it does not use the dummy NodePath.
        """
        quat = Quat()
        if (hpr := self.calc_hpr(normal)) is None:
            quat.set_hpr(Vec3(random.uniform(0, 360), 0, 0))
        else:
            quat.set_hpr(hpr)
            # 法線軸（ローカルZ軸）周りのランダム回転を合成
            spin = Quat()
            spin.set_from_axis_angle(random.uniform(0, 360), Vec3(0, 0, 1))
            quat = spin * quat

        ts = TransformState.make_pos_quat_scale(pos, quat, Vec3(self.plant.scale))
        mat = ts.get_mat()
        return [mat.get_cell(r, c) for r in range(4) for c in range(4)]
