import sys
from enum import IntEnum

import yaml
from direct.showbase.ShowBase import ShowBase
from direct.showbase.ShowBaseGlobal import globalClock
from direct.showbase.InputStateGlobal import inputState
from panda3d.bullet import BulletWorld, BulletDebugNode
from panda3d.core import Point3, Vec3, Vec2, Quat, look_at
from panda3d.core import NodePath
from panda3d.core import AntialiasAttrib
from panda3d.core import load_prc_file_data

from scene import Scene
from viewer import Viewer, Motions


load_prc_file_data("", """
    textures-power-2 none
    gl-coordinate-system default
    window-title Panda3D SeaArchipelago
    filled-wireframe-apply-shader true
    stm-max-views 8
    stm-max-chunk-count 2048
    framebuffer-multisample 1
    multisamples 2""")


CONFIG_FILE = 'sea_archipelago_config.yaml'


def read_config():
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

    except FileNotFoundError:
        print(f'No such file: {CONFIG_FILE}')
    else:
        return config


class Mode(IntEnum):

    FIXED_CAMERA = 1
    FOLLOW_CAMERA = 2
    ROTATE_CAMERA = 3

    @classmethod
    def convert_to_str(cls):
        return ', '.join([f'{mem.name}: {mem.value}' for mem in cls])


class SeaArchipelago(ShowBase):

    def __init__(self):
        super().__init__()
        self.disable_mouse()
        self.render.set_antialias(AntialiasAttrib.MAuto)

        self.world = BulletWorld()
        self.world.set_gravity(Vec3(0, 0, -9.81))
        self.debug = self.render.attach_new_node(BulletDebugNode('debug'))
        self.world.set_debug_node(self.debug.node())

        self.scene = Scene()
        self.scene.reparent_to(self.render)

        config = read_config()
        self.mode = config['mode']
        self.initialize_for_mode()

        if self.mode != Mode.FOLLOW_CAMERA and config['do_positioning']:
            self.setup_camera_positioning()

        self.accept('escape', sys.exit)
        self.accept('t', self.toggle_debug)
        self.accept('w', self.toggle_wireframe)
        self.taskMgr.add(self.update, 'update')

    def setup_camera_positioning(self):
        self.target = self.camera
        self.accept('x', self.positioning, ['x', 1])
        self.accept('shift-x', self.positioning, ['x', -1])
        self.accept('y', self.positioning, ['y', 1])
        self.accept('shift-y', self.positioning, ['y', -1])
        self.accept('z', self.positioning, ['z', 1])
        self.accept('shift-z', self.positioning, ['z', -1])
        self.accept('h', self.positioning, ['h', 1])
        self.accept('shift-h', self.positioning, ['h', -1])
        self.accept('p', self.positioning, ['p', 1])
        self.accept('shift-p', self.positioning, ['p', -1])
        self.accept('r', self.positioning, ['r', 1])
        self.accept('shift-r', self.positioning, ['r', -1])

    def toggle_debug(self):
        if self.debug.is_hidden():
            self.debug.show()
        else:
            self.debug.hide()

    def positioning(self, key, direction):
        distance = 1
        angle = 5
        pos = Point3()
        hpr = Vec3()

        match key:
            case 'x':
                pos.x = distance * direction

            case 'y':
                pos.y = distance * direction

            case 'z':
                pos.z = distance * direction

            case 'h':
                hpr.x = angle * direction

            case 'p':
                hpr.y = angle * direction

            case 'r':
                hpr.x = angle * direction

        pos = self.target.get_pos() + pos
        hpr = self.target.get_hpr() + hpr
        self.target.set_pos_hpr(pos, hpr)
        print(f'camera pos: {pos}, hpr: {hpr}')

    def init_rotate_camera_mode(self):
        self.accept('mouse1', self.mouse_click)
        self.accept('mouse1-up', self.mouse_release)
        self.clicked = False
        self.dragging = False
        self.before_mouse_pos = None

    def init_follow_camera_mode(self):
        inputState.watch_with_modifiers(Motions.FORWARD, 'arrow_up')
        inputState.watch_with_modifiers(Motions.BACKWARD, 'arrow_down')
        inputState.watch_with_modifiers(Motions.LEFT, 'arrow_left')
        inputState.watch_with_modifiers(Motions.RIGHT, 'arrow_right')
        inputState.watch_with_modifiers(Motions.DOWN, 'd')
        inputState.watch_with_modifiers(Motions.UP, 'u')

    def get_hpr_from_lookat(self, current_pos, target_pos):
        direction = target_pos - current_pos
        quat = Quat()
        look_at(quat, direction, Vec3.up())
        hpr = quat.get_hpr()
        return hpr

    def initialize_for_mode(self):
        fov = 30

        match self.mode:
            case Mode.FIXED_CAMERA | Mode.FOLLOW_CAMERA:

                if self.mode == Mode.FIXED_CAMERA:
                    pos = Point3(-144.24, -351.73, 339.15)
                    hpr = Point3(-7.85, -31.93, 0)
                    self.setup_fixed_camera(pos, hpr, fov)
                else:
                    pos = Point3(-151.24, -314.73, 339.15)
                    hpr = Point3(-12.85, -31.93, 0)
                    self.setup_follow_camera(pos, hpr, fov)
                    self.init_follow_camera_mode()

            case Mode.ROTATE_CAMERA:
                pos = Point3(-165.24, -365.73, 357.15)
                hpr = Vec3(-12.85, -31.93, 0)
                self.setup_rotate_camera(pos, hpr, fov)
                self.target = self.camera
                self.init_rotate_camera_mode()

            case _:
                raise ValueError(
                    f'Invalid value: {self.mode}; '
                    f'Valid values: {Mode.convert_to_str()}.'
                )

    def setup_fixed_camera(self, camera_pos, hpr, fov):
        self.camera.set_pos_hpr(camera_pos, hpr)
        self.camLens.set_fov(fov)

    def setup_follow_camera(self, camera_pos, hpr, fov):
        self.viewer = Viewer()
        self.viewer.set_pos_hpr(camera_pos, hpr)
        self.viewer.reparent_to(self.render)
        self.camera.reparent_to(self.viewer)
        self.camLens.set_fov(fov)

    def setup_rotate_camera(self, camera_pos, hpr, fov, near=10):
        self.camera_root = NodePath('camera_root')
        self.camera_root.reparent_to(self.render)
        self.camera.reparent_to(self.camera_root)
        self.camera.set_pos_hpr(camera_pos, hpr)
        self.camLens.set_fov(fov)
        self.camLens.set_near_far(near, 100000)

    def mouse_click(self):
        self.dragging = True
        self.dragging_start_time = globalClock.get_frame_time()

    def mouse_release(self):
        if globalClock.get_frame_time() - self.dragging_start_time < 0.2:
            self.clicked = True

        self.dragging = False
        self.before_mouse_pos = None

    def rotate_camera(self, mouse_pos, dt):
        if self.before_mouse_pos:
            angle = Vec3()

            if (delta := mouse_pos.x - self.before_mouse_pos.x) < 0:
                angle.x += 180
            elif delta > 0:
                angle.x -= 180

            if (delta := mouse_pos.y - self.before_mouse_pos.y) < 0:
                angle.z -= 180
            elif delta > 0:
                angle.z += 180

            angle *= dt
            self.camera_root.set_hpr(self.camera_root.get_hpr() + angle)

        self.before_mouse_pos = Vec2(mouse_pos.xy)

    def watch_keyboard(self):
        direction = Vec3()

        if inputState.is_set(Motions.FORWARD):
            direction.y += 1

        if inputState.is_set(Motions.BACKWARD):
            direction.y -= 1

        if inputState.is_set(Motions.LEFT):
            direction.x += 1

        if inputState.is_set(Motions.RIGHT):
            direction.x -= 1

        if inputState.is_set(Motions.UP):
            direction.z += 1

        if inputState.is_set(Motions.DOWN):
            direction.z -= 1

        return direction

    def update(self, task):
        dt = globalClock.get_dt()

        match self.mode:
            case Mode.FOLLOW_CAMERA:
                direction = self.watch_keyboard()
                self.viewer.control(direction, dt)

            case Mode.ROTATE_CAMERA:
                if self.mouseWatcherNode.has_mouse():
                    mouse_pos = self.mouseWatcherNode.get_mouse()

                    if self.dragging:
                        if globalClock.get_frame_time() - self.dragging_start_time >= 0.2:
                            self.rotate_camera(mouse_pos, dt)

        self.scene.sky.update(self.camera.get_pos(self.render))
        self.world.do_physics(dt)
        return task.cont


if __name__ == '__main__':
    app = SeaArchipelago()
    app.run()