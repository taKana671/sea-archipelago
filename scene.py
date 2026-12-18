from enum import StrEnum

from panda3d.bullet import BulletRigidBodyNode
from panda3d.core import NodePath, PandaNode
from panda3d.core import BitMask32, Vec3, Point3, LColor, Vec2
from panda3d.core import Shader
from panda3d.core import AmbientLight, DirectionalLight
from panda3d.core import TransparencyAttrib

from islands.rock_pillar_terrain import Terrain
from islands.town_builder import TownScape, Tree
from islands.vegetation import Plant, Vegetation
from shapes import Sphere, Plane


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
        non_building_contours = town.generate(texmap_img, debug)

        plant1 = Plant(parent=self, file_path='models/plants1/plants1.egg')
        vegetation = Vegetation(parent=self, plant=plant1)
        vegetation.generate(heightmap_img, non_building_contours, debug)


class Scene(NodePath):

    def __init__(self):
        super().__init__(PandaNode('scene'))
        self.developing = False
        self.create_rock_pillars()
        self.create_sea()
        self.generate_sky()
        self.setup_light()

    def create_rock_pillars(self):
        if self.developing:
            heightmap_path = 'terrain/heightmap_img.png'
            texmap_path = 'terrain/texmap_img.png'
            rock_pillars = RockPillars(heightmap_path=heightmap_path, texmap_path=texmap_path, debug=True)
            rock_pillars.reparent_to(base.render)
            base.world.attach(rock_pillars.node())
            rock_pillars.set_pos(0, 0, rock_pillars.terrain.height / 2)
            return

        for x, y in ([-64, 128], [64, -128]):
            rock_pillars = RockPillars(debug=True)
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