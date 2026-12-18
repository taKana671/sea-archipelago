import random

import cv2
import numpy as np
from panda3d.bullet import BulletConvexHullShape, BulletCylinderShape, ZUp
from panda3d.core import BitMask32, Vec3, Point3
from panda3d.core import TextureStage, TransformState

from shapes import RandomPolygonalPrism
from texture_generator.heightmap_generator import ProcessHeightmapMixin
from voronoi_generator.voronoi_2d import Polygon2DMixin
from voronoi_generator.voronoi_2d import VoronoiSitesGenerator, RoundedVoronoiGenerator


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

    def plant_trees(self, tree_hmap, hmap_offset, debug):
        centroids = self.find_connected_region_centroids(tree_hmap, debug=debug)

        for x, y in centroids:
            self.tree.generate(x - hmap_offset, y - hmap_offset)

    def generate(self, heightmap_img, debug=False):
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
        self.plant_trees(tree_hmap, hmap_offset, debug)

        return non_building_contours