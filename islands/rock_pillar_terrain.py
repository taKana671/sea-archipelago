import random

import cv2
from panda3d.bullet import BulletHeightfieldShape, ZUp
from panda3d.core import NodePath, PandaNode
from panda3d.core import Vec3, Point3
from panda3d.core import PNMImage, Texture
from panda3d.core import SamplerState, TransformState
from panda3d.core import GeoMipTerrain
from panda3d.core import Shader

from texture_generator.heightmap_generator import RoundedVoronoiRockPillarsHeightmap
from texture_generator.noise_compositing import SimplexNoiseBlending
from texture_generator.utils.output_image import output as output_debug_img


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
            output_debug_img(heightmap_img, 'heightmap')
            output_debug_img(texmap_img, 'texmap')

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
