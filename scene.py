import math
import random
from enum import StrEnum

import cv2
import numpy as np
from panda3d.bullet import BulletRigidBodyNode
from panda3d.bullet import BulletConvexHullShape, BulletHeightfieldShape, BulletCylinderShape, ZUp
from panda3d.core import NodePath, PandaNode
from panda3d.core import BitMask32, Vec3, Point3, LColor, Vec2
from panda3d.core import PNMImage, Texture, TextureStage
from panda3d.core import SamplerState, TransformState
from panda3d.core import GeoMipTerrain
from panda3d.core import Shader, ShaderBuffer, GeomEnums
from panda3d.core import OmniBoundingVolume, Quat
from panda3d.core import AmbientLight, DirectionalLight
from panda3d.core import TransparencyAttrib

from shapes import RandomPolygonalPrism, Sphere, Plane
from texture_generator.heightmap_generator import RoundedVoronoiRockPillarsHeightmap
from texture_generator.noise_compositing import SimplexNoiseBlending
from texture_generator.heightmap_generator import ProcessHeightmapMixin
from voronoi_generator.voronoi_2d import Polygon2DMixin
from voronoi_generator.voronoi_2d import VoronoiSitesGenerator, RoundedVoronoiGenerator


class BaseImage(StrEnum):

    def load(self):
        return base.loader.load_texture(f'textures/{self}')


class RockPillarTextures(BaseImage):
    """Since the field names must match those in the shader,
       they must begin with “TEX_”.
    """

    TEX_GROUND = 'grass_01.jpg'
    TEX_ROCK1 = 'tex_stone.png'
    TEX_ROCK2 = "tex_cracked.png"
    TEX_ROCK3 = "tex_rock.png"

    @classmethod
    def iter_load_all(cls):
        for mem in cls:
            tex = mem.load()
            tex_name = mem.name.lower()
            yield (tex_name, tex)


class WaterTextures(BaseImage):

    SURFACE = 'water_02.png'


class BrownBuildingTextures(BaseImage):

    FOUNDATION = 'brick_04.jpg'
    ROOF = 'concrete_09.jpg'
    WALL1 = 'wall_window1.png'
    WALL2 = 'wall_window3.png'

    @classmethod
    def iter_load_walls(cls):
        for mem in cls:
            if mem.name.lower().startswith('wall'):
                yield mem.load()


class Sky(NodePath):

    def __init__(self, sun_dir, radius=100):
        super().__init__(PandaNode('sky'))
        self.create_sphere(radius)
        self.setup_shader(sun_dir)

    def create_sphere(self, radius):
        self.sphere = Sphere(radius=radius).create()
        self.sphere.reparent_to(self)
        self.sphere.set_bin('background', 0)
        self.sphere.set_depth_write(False)
        self.sphere.set_light_off()
        # self.sphere.set_fog_off()

    def setup_shader(self, sun_dir):
        shader = Shader.load(Shader.SL_GLSL, 'shaders/sky_v.glsl', 'shaders/sky_f.glsl')
        self.sphere.set_shader(shader)
        self.sphere.set_shader_input('sun_direction', sun_dir)

    def update(self, pos):
        self.set_pos(pos)


class Water(NodePath):

    def __init__(self, water_tex, w=1024, d=1024, segs_w=256, segs_d=256):
        super().__init__(PandaNode('water'))
        self.create_plane(w, d, segs_w, segs_d)
        self.setup_shader(water_tex, w, d)

    def create_plane(self, w, d, segs_w, segs_d):
        self.plane = Plane(w, d, segs_w, segs_d).create()
        self.plane.reparent_to(self)
        self.plane.set_transparency(TransparencyAttrib.M_alpha)

    def setup_shader(self, water_tex, w, d):
        shader = Shader.load(Shader.SL_GLSL, 'shaders/water_v.glsl', 'shaders/water_f.glsl')
        self.plane.set_shader(shader)
        tex = water_tex.SURFACE.load()
        self.plane.set_shader_input('water_tex', tex)
        self.plane.set_shader_input('u_plane_size', Vec2(float(w), float(d)))


class Terrain:

    def __init__(self, parent, size=257, grid=3, height=100):
        self.parent = parent
        self.height = height
        self.size = size
        self.grid = grid
        self.terrain_np = NodePath(PandaNode('terrain'))

    def generate_texture_from_img(self, img):
        """Dynamically create a panda3d.core.Texture from a Numpy.ndarray.
            Args:
                img (Numpy.ndarray): Texture image; grayscale image; ndim=2.
        """
        tex = Texture('image')
        size = img.shape[0]

        tex.setup_2d_texture(
            x_size=size,
            y_size=size,
            component_type=Texture.T_unsigned_byte,
            format=Texture.F_luminance
        )

        tex.set_ram_image(img)
        mem_view = memoryview(tex.modify_ram_image())
        tex.set_ram_image(mem_view)

        return tex

    def read_image_file(self, heightmap_path, texmap_path):
        if (heightmap_img := cv2.imread(heightmap_path, cv2.IMREAD_GRAYSCALE)) is None:
            print(f'Heightmap not found or could not be read: {heightmap_path}')
            return None, None

        if (texmap_img := cv2.imread(texmap_path, cv2.IMREAD_GRAYSCALE)) is None:
            print(f'Texmap not found or could not be read: {texmap_path}')
            return None, None

        hh, hw = heightmap_img.shape
        th, tw = texmap_img.shape

        if not (hh == hw and th == tw and hh == th and hh == th and hw == tw):
            print('All images must be the same size in both height and width.')
            return None, None

        self.size = hh
        return heightmap_img, texmap_img

    def create_heightmap_and_texmap(self, debug):
        t = random.uniform(0, 1000)

        maker = RoundedVoronoiRockPillarsHeightmap(
            grid=self.grid,
            size=self.size,
            blur=None,
            tp=10,
            t=t,
            random_height=True
        )

        # Create heightmap.
        arr = maker.create_heightmap(bit=8)
        blender = SimplexNoiseBlending(debug=False, noise_scale=100, noise_intensity=100)
        heightmap_img = blender.blend(arr)

        # Create texmap
        maker.random_height = False
        texmap_img = maker.create_heightmap(bit=8)

        if debug:
            cv2.imwrite('heightmap.png', heightmap_img)
            cv2.imwrite('texmap.png', texmap_img)

        return heightmap_img, texmap_img

    def generate(self, terrain_tex, heightmap_path=None, texmap_path=None, debug=False):
        heightmap_img = texmap_img = None

        if heightmap_path and texmap_path:
            heightmap_img, texmap_img = self.read_image_file(heightmap_path, texmap_path)

        if heightmap_img is None:
            heightmap_img, texmap_img = self.create_heightmap_and_texmap(debug)

        self.create_terrain(heightmap_img)
        self.setup_shader(texmap_img, terrain_tex)
        return heightmap_img, texmap_img

    def create_terrain(self, img):
        img = cv2.GaussianBlur(img, (11, 11), 0)
        tex_heightfield = self.generate_texture_from_img(img)
        # Convert the texture to PNMImage.
        pnm_img = PNMImage()
        tex_heightfield.store(pnm_img)

        self.terrain = GeoMipTerrain('geomip_terrain')
        self.terrain.set_heightfield(pnm_img)
        self.terrain.set_border_stitching(True)

        self.terrain.set_block_size(8)
        self.terrain.set_min_level(2)
        self.terrain.set_focal_point(base.camera)

        size_x, size_y = pnm_img.get_size()
        x = (size_x - 1) / 2
        y = (size_y - 1) / 2

        pos = Point3(-x, -y, -(self.height / 2))
        self.terrain_scale = Vec3(1, 1, self.height)
        self.root = self.terrain.get_root()
        self.root.set_scale(self.terrain_scale)
        self.root.set_pos(pos)
        self.terrain.generate()
        self.root.reparent_to(self.terrain_np)

        pos = Point3(0)
        hpr = Vec3(00)
        shape = BulletHeightfieldShape(pnm_img, self.height, ZUp)
        shape.set_use_diamond_subdivision(True)
        self.parent.node().add_shape(shape, TransformState.make_pos_hpr(pos, hpr))
        self.terrain_np.set_pos_hpr(pos, hpr)
        self.terrain_np.reparent_to(self.parent)

    def setup_shader(self, img, terrain_tex):
        img = cv2.GaussianBlur(img, (11, 11), 0)
        texmap = self.generate_texture_from_img(img)

        texmap.set_minfilter(SamplerState.FT_linear)
        texmap.set_magfilter(SamplerState.FT_linear)
        texmap.wrap_u = SamplerState.WM_clamp
        texmap.wrap_v = SamplerState.WM_clamp

        shader = Shader.load(Shader.SL_GLSL, 'shaders/terrain_v.glsl', 'shaders/terrain_f.glsl')
        self.root.set_shader(shader)

        self.root.set_shader_input("height_scale", self.height)
        self.root.set_shader_input("terrain_size", self.size)
        self.root.set_shader_input('tex_mask', texmap)

        for tex_name, tex in terrain_tex.iter_load_all():
            tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
            tex.set_anisotropic_degree(16)
            tex.wrap_u = SamplerState.WM_repeat
            tex.wrap_v = SamplerState.WM_repeat
            self.root.set_shader_input(tex_name, tex)

    def calc_normal_from_heightmap(self, px, py):
        """Calculate the exact normals from the pixel coordinates
           (indices of a numpy.ndarray) in a heightmap image.

            Args:
                px, py(int): Indices of a numpy.ndarray(heightmap image)
            Returns:
                LVector3f: Normalized normal
        """
        sx, sy, sz = self.terrain_scale

        # Limit the top, bottom, left, and right indexes
        # so they do not extend beyond the boundaries.
        px0 = max(0, px - 1)
        px1 = min(self.size - 1, px + 1)
        py0 = max(0, py - 1)
        py1 = min(self.size - 1, py + 1)

        # Apply the scale sz and retrieve the height (Z) in actual world coordinates.
        z_left = self.terrain.get_elevation(px0, py) * sz
        z_right = self.terrain.get_elevation(px1, py) * sz
        z_down = self.terrain.get_elevation(px, py0) * sz
        z_up = self.terrain.get_elevation(px, py1) * sz

        # Distance in the X-direction and distance in the Y-direction.
        dx = (px1 - px0) * sx
        dy = (py1 - py0) * sy

        # Calculate the cross product of the tangent vectors in the X-axis
        # and the Y-axis directions to find the exact normal vector.
        tangent_x = Vec3(dx, 0, z_right - z_left)
        tangent_y = Vec3(0, dy, z_up - z_down)
        normal = tangent_x.cross(tangent_y)
        normal.normalize()
        return normal

    def get_terrain_z(self, px, py):
        """Retrieve terrain elevation from the pixel coordinates.
           of a height map image.

            Args:
                px, py(float): Coordinates in pixels.
        """
        raw_z = self.terrain.get_elevation(px, py)
        z = raw_z * self.terrain_scale.z - self.terrain_scale.z / 2
        return z

    def shift_coordinates(self, x, y):
        dist = (self.size - 1) / 2
        return x + dist, y + dist


class Tree:

    def __init__(self, parent, file_path, trunk_radius=1.5, scale=Vec3(2)):
        self.parent = parent
        self.trunk_radius = trunk_radius
        self.scale = scale
        self.model = base.loader.load_model(f'models/{file_path}')

    def generate(self, x, y):
        px, py = self.parent.terrain.shift_coordinates(x, y)
        z = self.parent.terrain.get_terrain_z(px, py)
        pos = Point3(x, y, z - 1)

        hpr = Vec3(random.uniform(0, 360), 0, 0)
        tree = self.model.copy_to(self.parent)
        tree.set_pos_hpr_scale(pos, hpr, self.scale)

        end, tip = tree.get_tight_bounds()
        size = tip - end
        shape_offset = Vec3(0, 0, size.z / 2.0 - 1)

        shape = BulletCylinderShape(self.trunk_radius, size.z, ZUp)
        self.parent.node().add_shape(shape, TransformState.make_pos(pos + shape_offset))


class Building:

    def __init__(self, parent, foundation_h, wall_h, number, floors):
        self.parent = parent
        self.foundation_h = foundation_h
        self.wall_h = wall_h
        self.number = number
        self.floors = floors

    def get_terrain_z(self, world_cx, world_cy, from_z=150, to_z=0, b=1):
        from_pos = Point3(world_cx, world_cy, from_z)
        to_pos = Point3(world_cx, world_cy, to_z)

        if (result := base.world.ray_test_closest(
                from_pos, to_pos, BitMask32.bit(b))).has_hit():

            # It appears that if a ray hits a ConvexHullShape, -1 is returned, and if it hits
            # a BulletHeightfieldShape, an integer greater than or equal to 0 is returned.
            shape_part = result.get_shape_part()
            pos = result.get_hit_pos()
            return shape_part, pos

    def calc_tex_scale(self, total_length, distance):
        """Calculate texture scale.
            Args:
                total_length (float): Total distance
                distance (float):
                    Specify the distance in 3D space at which the texture repeats once (one cycle).
        """
        repeats = total_length / distance

        if (s := round(repeats)) < 1:
            s = 1

        return s

    def assemble(self, model, pos, name):
        shape = BulletConvexHullShape()
        shape.add_geom(model.node().get_geom(0))
        self.parent.node().add_shape(shape, TransformState.make_pos(pos))

        model.set_pos(pos)
        model.set_name(f'{name}_{self.number}')
        model.reparent_to(self.parent)

    def build(self, vertices, offset_pos, tex_foundation, tex_wall, tex_roof):
        Building_pos = self.create_foundation(vertices, offset_pos, tex_foundation)
        Building_pos.z += self.foundation_h
        self.create_wall(vertices, Building_pos, tex_wall)
        self.create_roof(vertices, Building_pos, tex_roof)

    def create_foundation(self, vertices, offset_pos, tex):
        """Create building foundation.
        """
        # Create model.
        prism = RandomPolygonalPrism(
            list(vertices),
            height=self.foundation_h,
            segs_top_cap=10,
            segs_bottom_cap=10
        )
        model = prism.create()

        # Building position
        pos = Point3(*prism.center) + offset_pos
        px, py = self.parent.terrain.shift_coordinates(pos.x, pos.y)
        z = self.parent.terrain.get_terrain_z(px, py)
        pos.z = z - 10

        # Set texture.
        su = self.calc_tex_scale(prism.edge_length, 25)
        sv = self.calc_tex_scale(self.foundation_h, 25)
        model.set_tex_scale(TextureStage.get_default(), (su, sv))
        model.set_texture(tex)

        self.assemble(model, pos, 'foundation')
        return pos

    def create_wall(self, vertices, pos, tex):
        """Create building wall.
        """
        prism = RandomPolygonalPrism(
            list(vertices * 0.98),
            height=self.wall_h,
            segs_a=int(self.wall_h / 2),
            segs_top_cap=0,
            segs_bottom_cap=0
        )

        for i in range(self.floors):
            wall = prism.create()
            su = self.calc_tex_scale(prism.edge_length, 20)
            wall.set_tex_scale(TextureStage.get_default(), (su, 1))
            wall.set_texture(tex)
            self.assemble(wall, pos, f'wall{i}')
            pos.z += prism.height

    def create_roof(self, vertices, pos, tex):
        ratio = 1.1
        n = 10 if self.floors == 1 else 15

        for i in range(n):
            prism = RandomPolygonalPrism(
                list(vertices * ratio),
                height=0.5,
                segs_top_cap=5,
                segs_bottom_cap=5
            )
            wall = prism.create()
            su = self.calc_tex_scale(prism.edge_length, 20)
            wall.set_tex_scale(TextureStage.get_default(), (su, 1))
            wall.set_texture(tex)
            self.assemble(wall, pos, f'roof{i}')
            pos.z += prism.height
            ratio -= 0.04


class TownScape(ProcessHeightmapMixin, Polygon2DMixin):

    def __init__(self, parent, building_tex, tree, area_ratio=0.7, foundation_h=15, wall_h=10):
        self.parent = parent
        self.tree = tree
        self.area_ratio = area_ratio
        self.foundation_h = foundation_h
        self.wall_h = wall_h
        self.building_floors = [1, 2]
        self.first_building_floors = None
        self.create_textures(building_tex)

    def create_textures(self, building_tex):
        self.tex_foundation = building_tex.FOUNDATION.load()
        self.tex_roof = building_tex.ROOF.load()
        self.tex_walls = [tex_wall for tex_wall in building_tex.iter_load_walls()]

    def create_building(self, num, img_size, sorted_pts, offset_pos):
        # Make sure that only the second building is a different height from the first one,
        # so that a single cliff does not consist entirely of buildings of the same height.
        floors = random.choice(self.building_floors)
        if num == 0:
            self.first_building_floors = floors
        elif num == 1:
            floors = len(self.building_floors) + 1 - self.first_building_floors

        # Select a wall texture based on the height of the building.
        tex_wall = self.tex_walls[0] if floors == 1 \
            else self.tex_walls[1]

        scaled_pts = sorted_pts * img_size * self.area_ratio
        building = Building(self.parent, self.foundation_h, self.wall_h, num, floors)
        building.build(scaled_pts, offset_pos, self.tex_foundation, tex_wall, self.tex_roof)

    def plant_trees(self, tree_hmap, hmap_offset):
        centroids = self.find_connected_region_centroids(tree_hmap, debug=True)
        # tree = Tree(self.parent)

        for x, y in centroids:
            self.tree.generate(x - hmap_offset, y - hmap_offset)

    def generate(self, heightmap_img):
        if heightmap_img.ndim == 3:
            heightmap_img = heightmap_img[:, :, 0]

        heightmap_img = cv2.flip(heightmap_img, 0)

        hmap_size, _ = heightmap_img.shape[:2]
        hmap_offset = hmap_size / 2.0
        non_building_contours = []

        tree_hmap = np.zeros_like(heightmap_img, dtype=np.uint8)
        draw_pts_li = []

        # vertices: pixel coordinates
        for i, (center, vertices) in enumerate(self.generate_contour_vertices(heightmap_img)):

            if i % 2 == 1:
                non_building_contours.append((center, vertices))
                continue

            world_cx = center[0] - hmap_offset
            world_cy = hmap_offset - center[1]

            local_vertices = vertices - center
            local_vertices[:, 1] = -local_vertices[:, 1]

            region = (local_vertices / hmap_size) * self.area_ratio
            sites = np.array([pt for pt in VoronoiSitesGenerator(region)])
            offset_pos = Point3(world_cx, world_cy, 0)

            # To create a tree_map, first set the area above the rock pillars
            # (the area where buildings will be constructed) to white.
            offset_region = np.array([world_cx + hmap_offset, world_cy + hmap_offset])
            draw_pts = region * hmap_size + offset_region
            cv2.fillConvexPoly(tree_hmap, draw_pts.astype(np.int32), color=255)

            num = 0
            for pts in RoundedVoronoiGenerator(
                    pts=sites, bnd=region, segment_length=0.0029):

                if len(pts) == 0:
                    continue

                draw_pts = pts * hmap_size + offset_region
                draw_pts_li.append(draw_pts.astype(np.int32))

                polygon = np.insert(pts, pts.shape[1], 0, axis=1)
                sorted_pts = self.sort_counter_clockwise(polygon)
                self.create_building(num, hmap_size, sorted_pts, offset_pos)
                num += 1

        # Color the building areas black so that the areas outside the building remain white.
        cv2.fillPoly(tree_hmap, draw_pts_li, color=0)
        self.plant_trees(tree_hmap, hmap_offset)

        return non_building_contours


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

    def generate(self, heightmap_arr, contours_li):
        vegetation_map = self.create_vegetation_map(heightmap_arr, contours_li)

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


class RockPillars(NodePath):

    def __init__(self, size=257, grid=3, height=100, heightmap_path=None, texmap_path=None, debug=False):
        super().__init__(BulletRigidBodyNode('rock_pillars'))
        self.node().set_mass(0)
        self.set_collide_mask(BitMask32.bit(1))
        self.create_rock_pillars(size, grid, height, heightmap_path, texmap_path, debug)

    def create_rock_pillars(self, size, grid, height, heightmap_path, texmap_path, debug):
        self.terrain = Terrain(parent=self, size=size, grid=grid, height=height)
        heightmap_img, texmap_img = self.terrain.generate(RockPillarTextures, heightmap_path, texmap_path, debug)

        firtree = Tree(parent=self, file_path='firtree/tree1.bam')
        town = TownScape(parent=self, building_tex=BrownBuildingTextures, tree=firtree)
        non_building_contours = town.generate(texmap_img)

        plant1 = Plant(parent=self, file_path='models/plants1/plants1.egg')
        vegetation = Vegetation(parent=self, plant=plant1)
        vegetation.generate(heightmap_img, non_building_contours)


class Scene(NodePath):

    def __init__(self):
        super().__init__(PandaNode('scene'))
        self.create_rock_pillars()
        self.create_sea()
        self.generate_sky()
        self.setup_light()

    def create_rock_pillars(self):
        heightmap_path = 'terrain/8bit_SimplexNoiseBlending_20261123102857.png'
        texmap_path = 'terrain/8bit_rock_pillars_texmap_20261109094835.png'
        # rock_pillars = RockPillars(heightmap_path=heightmap_path, texmap_path=texmap_path, debug=True)
        # rock_pillars = SkyRockPillars(debug=True)
        # rock_pillars.generate(heightmap_path=heightmap_path, texmap_path=texmap_path, debug=False)
        # rock_pillars.generate(debug=True)
        # rock_pillars.reparent_to(base.render)
        # base.world.attach(rock_pillars.node())
        # rock_pillars.set_pos(0, 0, rock_pillars.terrain.height / 2)

        for x, y in ([-64, 128], [64, -128]):
            rock_pillars = RockPillars(debug=False)
            rock_pillars.set_pos(x, y, rock_pillars.terrain.height / 2)
            rock_pillars.reparent_to(base.render)
            base.world.attach(rock_pillars.node())

    def create_sea(self):
        self.sea = Water(WaterTextures)
        self.sea.set_pos(Point3(0, 0, 15))
        self.sea.reparent_to(self)

    def generate_sky(self):
        sun_dir = Vec3(1.0, 1.0, 0.5).normalized()
        self.sky = Sky(sun_dir)
        self.sky.reparent_to(self)

    def setup_light(self, debug=False):
        ambient_light = NodePath(AmbientLight('ambient_light'))
        ambient_light.reparent_to(base.render)
        ambient_light.node().set_color(LColor(0.4, 0.4, 0.4, 1.0))
        base.render.set_light(ambient_light)

        directional_light = NodePath(DirectionalLight('directional_light'))
        directional_light.node().get_lens().set_film_size(200, 200)
        directional_light.node().get_lens().set_near_far(10, 600)
        directional_light.node().set_color(LColor(1, 1, 1, 1))
        directional_light.set_pos_hpr(Point3(0, 0, 300), Vec3(45, -30, 0))

        base.render.set_light(directional_light)
        directional_light.node().set_shadow_caster(True)
        base.render.set_shader_auto()

        if debug:
            directional_light.node().show_frustum()