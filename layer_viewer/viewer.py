"""Qt/VTK viewport. Explosion moves rigid layers without stretching copper."""
from __future__ import annotations

import contextlib
import os
import sys

import numpy as np
from qtpy.QtCore import Signal, QTimer, QVariantAnimation, QEasingCurve
from qtpy.QtGui import QQuaternion, QVector3D
from qtpy.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkCommonDataModel import vtkPlane


def arcball_rotation(previous, current, size):
    """Virtual sphere/hyperbola trackball, matching KiCad's free-orbit behavior.

    Inputs are VTK screen coordinates (origin at bottom left). Return a camera
    rotation in screen space; rotating near the rim naturally rolls the board.
    """
    width, height = size
    if width <= 0 or height <= 0:
        return np.eye(3)
    radius = .8
    def project(point):
        x, y = 2 * point[0] / width - 1, 2 * point[1] / height - 1
        distance = np.hypot(x, y)
        z = np.sqrt(radius**2 - distance**2) if distance < radius / np.sqrt(2) else radius**2 / (2*distance)
        return np.array([x, y, z])
    before, after = project(previous), project(current)
    axis = np.cross(after, before)
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return np.eye(3)
    axis /= length
    angle = 2 * np.arcsin(min(1., np.linalg.norm(after-before)/(2*radius)))
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)


# KiCad's OpenGL viewer lights every material with three lights that each add
# 0.084 ambient (render_3d_opengl.cpp, init_lights).
KICAD_AMBIENT = 3 * .084
# Closed stackup solids, drawn single-sided like KiCad's layers.
SLAB_KINDS = ("copper", "dielectric", "mask", "silk", "paste", "via_patch")
ANTIALIASING_MODES = ("fxaa_hq", "fxaa", "ssaa", "none")
# Largest window (physical pixels) that is supersampled; beyond this, FXAA is
# used instead. vtkSSAAPass draws the scene once into a framebuffer with about
# five times the window's pixels, so its memory follows the window size, not
# the triangle count: a 4K window needs ~0.4 GB. One geometry pass means a
# multi-million-triangle board (vertex bound) supersamples at nearly the cost
# of FXAA, with truly smooth edges while the view moves.
SSAA_MAX_PIXELS = 3840 * 2400
# Render interval (ms) while the live ray-traced image covers the board.
COVERED_RENDER_MS = 100
# Depth peeling inside the supersampled pass (exact translucency at any zoom).
SSAA_PEELING = os.environ.get("LAYER_VIEW_SSAA_PEELING", "1").strip().lower() not in ("0", "off", "false", "no")


def _supersampled_peeling_pass():
    """vtkSSAAPass over the standard render steps with dual depth peeling.

    The steps pass draws lights, opaque, translucent, volumes and overlays; its
    translucent step is replaced by dual depth peeling that runs every peel
    (the same exact compositing the plain renderer used).
    """
    from vtkmodules.vtkRenderingOpenGL2 import (
        vtkDualDepthPeelingPass, vtkRenderStepsPass, vtkSSAAPass)
    steps = vtkRenderStepsPass()
    peeling = vtkDualDepthPeelingPass()
    peeling.SetTranslucentPass(steps.GetTranslucentPass())
    peeling.SetMaximumNumberOfPeels(0)
    peeling.SetOcclusionRatio(0.0)
    steps.SetTranslucentPass(peeling)
    ssaa = vtkSSAAPass()
    ssaa.SetDelegatePass(steps)
    return ssaa


BACKGROUNDS = {
    # KiCad 3D viewer default gradient (board_adapter.cpp g_DefaultBackground*).
    "kicad": ((.40, .40, .50), (.80, .80, .90)),
    "dark": ((.063, .106, .161), (.141, .224, .290)),
}


# One render per displayed frame (ViewportInteractor) is verified on Windows.
# Elsewhere (X11/Wayland/macOS GL paths) the stock pyvistaqt interactor stays,
# which renders each frame twice but is known to refresh correctly.
# LAYER_VIEW_SINGLE_RENDER=1/0 forces it on or off.
_single = os.environ.get("LAYER_VIEW_SINGLE_RENDER", "").strip().lower()
SINGLE_RENDER = (_single in ("1", "on", "true", "yes") if _single
                 else sys.platform == "win32")


class ViewportInteractor(QtInteractor):
    """A ``QtInteractor`` that draws the board once per displayed frame.

    pyvistaqt re-renders the whole scene in every paint, including the paint
    that only shows a frame VTK has just finished (as C++
    ``QVTKOpenGLNativeWidget`` avoids), so each requested frame was rendered
    twice. Here the first paint after a finished render only copies it to the
    screen; any other paint (expose, resize, a new GL context) still renders.

    Renders that VTK's interactor style and widgets would run synchronously on
    every mouse or wheel event are redirected to ``on_render_request`` (the
    viewport's coalesced redraw) instead. ``plotter.render()`` and direct
    render-window renders are unaffected: they draw at once, as before.
    """

    on_render_request = None
    # The render window holds a finished frame no paint has shown yet.
    _frame_current = False
    # Frames rendered only to be read back (idle refinement samples).
    _hold_present = False

    def setup_render_redirect(self, callback):
        self.on_render_request = callback
        interactor = self._Iren
        interactor.EnableRenderOff()
        tag = interactor.AddObserver("RenderEvent", self._interactor_render)
        # pyvistaqt removes these at teardown; VTK would otherwise pin us.
        self._vtk_observers.append((interactor, tag))

    def mark_frame_stale(self):
        """The render window no longer holds the view: the next paint renders."""
        self._frame_current = False

    @contextlib.contextmanager
    def hold_present(self):
        """Render frames for read-back only, without presenting them."""
        self._hold_present = True
        try:
            yield
        finally:
            self._hold_present = False

    def _interactor_render(self, *_):
        # vtkRenderWindowInteractor::Render fires RenderEvent even with
        # rendering disabled. The paint's own render (with _in_paint set) is
        # not a request; a render nested inside it was dropped by VTK's
        # InRender guard before this change as well.
        if self._in_paint or getattr(self, "_closed", False):
            return
        if self.on_render_request is not None:
            self.on_render_request()

    def _cb_frame(self, obj, evt):
        rw = self._RenderWindow
        if rw is None or self._in_paint:
            super()._cb_frame(obj, evt)
            return
        if rw.GetDoubleBuffer() and not rw.GetSwapBuffers():
            return  # back buffer only: not a displayable frame
        if self._hold_present:
            # Not the view: keep showing the last presented frame, and make
            # any paint before the next render draw the real view itself.
            self._frame_current = False
            return
        self._frame_current = True
        super()._cb_frame(obj, evt)  # schedules the paint

    def initializeGL(self):
        self._frame_current = False  # a new context has no frame to show
        super().initializeGL()

    def resizeGL(self, w, h):
        self._frame_current = False  # the frame has the old size
        super().resizeGL(w, h)

    def paintGL(self):
        if self._frame_current:
            # The finished frame is already in VTK's framebuffer: show it.
            self._frame_current = False
            self._in_paint = True  # pyvistaqt then only blits
            try:
                super().paintGL()
            finally:
                self._in_paint = False
            return
        rw = self._RenderWindow
        interactor = rw.GetInteractor() if rw is not None else None
        if interactor is None:
            super().paintGL()
            return
        # pyvistaqt renders through the interactor, which the redirect has
        # switched off: switch it on for the paint's own render.
        enabled = interactor.GetEnableRender()
        interactor.EnableRenderOn()
        try:
            super().paintGL()
        finally:
            interactor.SetEnableRender(enabled)



def _mapf(x, in_min, in_max, out_min, out_max):
    x = min(max(x, in_min), in_max)
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


def kicad_material(kind, rgb):
    """Phong terms KiCad's OpenGL viewer uses for this material and color.

    Returns (ambient_color, specular_color, shininess). Constants follow
    RENDER_3D_OPENGL::setupMaterials/setLayerMaterial so copper, mask, silk and
    board look the way they do in KiCad, for any stackup color. ``shininess``
    is KiCad's raw m_Shininess; OglSetMaterial clamps what OpenGL receives.
    """
    r, g, b = (float(v) for v in rgb[:3])
    if kind in ("copper", "barrel", "via_patch"):
        shininess = (.40 - _mapf(abs(r - g), .15, 1., 0., .30)) * 128.
        return (r*.1, g*.1, b*.1), (r*.75 + .25, g*.75 + .25, b*.75 + .25), shininess
    if kind == "mask":
        return (r*.3, g*.3, b*.3), (r*r, g*g, b*b), .8 * 128.
    if kind == "silk":
        return (r, g, b), (r*r + .1, g*g + .1, b*b + .1), .078125 * 128.
    if kind == "paste":
        return (r, g, b), (r*r, g*g, b*b), .1 * 128.
    if kind == "solder":
        # KiCad style reflowed joints: a plain light grey with a soft sheen.
        return (r*.5, g*.5, b*.5), (.35, .35, .35), .3 * 128.
    if kind == "dielectric":
        return (117/255, 97/255, 47/255), (18/255, 3/255, 20/255), .1 * 128.
    if kind in ("fill", "plug"):
        return (r*.3, g*.3, b*.3), (.2, .2, .2), .1 * 128.
    # Component models keep their own colors with a restrained plastic highlight.
    return (r, g, b), (.25, .25, .25), 32.


def metal_phong(rgb, roughness=.25):
    """Phong terms that read as polished metal: (ambient, diffuse, specular, power).

    ``ambient`` and ``diffuse`` are coefficients of the surface color: per-face
    colors (exposed vs resist-covered copper) replace VTK's ambient *color* as
    well as the diffuse color, so dimming must live in the coefficient.

    A metal has almost no diffuse; its color is a tinted reflection. Without an
    environment map that is approximated by a dim diffuse, a strong specular
    tinted by the metal color and a highlight sharpness taken from roughness.
    """
    color = tuple(float(v) for v in rgb[:3])
    roughness = min(.8, max(.05, float(roughness if roughness is not None else .25)))
    power = max(10., min(128., 2. / (roughness * roughness) - 2.))
    # (ambient color, diffuse weight, specular color, power). The diffuse
    # color itself stays the swatch: captures and per-face colors read it.
    # KiCad's rig (a headlight plus two camera lights) delivers about 0.9 on
    # an iso-viewed board face: these terms show the swatch at about its own
    # value, so ENIG reads as gold (neither pale lemon nor dull khaki).
    return .2, .9, tuple(.25 + .6 * v for v in color), power


# Realistic inner foil: diffuse weight and a broad warm copper sheen.
FOIL_DIFFUSE = .75
FOIL_SHEEN_COLOR = (1., .82, .70)
FOIL_SHEEN_POWER = 5.
FOIL_SHEEN = .6
# Realistic laminate resin gloss (white specular weight).
LAMINATE_GLOSS = .35


def resist_sheen(roughness, rgb=None):
    """Neutral specular weight of a realistic resist: glossier is stronger.

    A resist with a reduced ray-traced specular (matte black) gets a fainter
    sheen too, so the headlight does not wash it out to grey from above.
    """
    roughness = min(1., max(0., float(roughness)))
    sheen = .015 + .06 * (1. - roughness)
    if rgb is not None:
        from .finishes import resist_specular
        specular = resist_specular(rgb)
        if specular is not None:
            sheen *= (specular / .5) ** .5
    return sheen


def resist_sheen_power(roughness):
    """Highlight sharpness from roughness: 2/r^2 - 2, kept within [4, 64]."""
    roughness = max(.05, float(roughness))
    return max(4., min(64., 2. / (roughness * roughness) - 2.))


# Exploded laminate translucency ramps in between these gaps (mm); fully
# assembled boards are always exactly opaque.
TRANSLUCENT_GAP_START_MM = .1
TRANSLUCENT_GAP_RAMP_MM = .4


def exploded_opacity(opacity, exploded, gap_mm):
    """Opacity of a slab at ``gap_mm``: ``opacity`` assembled, ramping smoothly
    (smoothstep) to ``exploded`` once the layers are apart. ``exploded`` None
    keeps ``opacity`` at every gap."""
    if exploded is None:
        return opacity
    t = min(1., max(0., (float(gap_mm) - TRANSLUCENT_GAP_START_MM) / TRANSLUCENT_GAP_RAMP_MM))
    t = t * t * (3. - 2. * t)
    return opacity + (min(opacity, float(exploded)) - opacity) * t


def apply_material(prop, kind, rgb, base_rgb=None, metallic=None, roughness=None):
    """Set a VTK property to KiCad's material for ``kind`` in color ``rgb``.

    For conductors, ``base_rgb`` is the finish color that defines KiCad's
    ambient/specular/shininess terms: KiCad's "board editor copper colors" mode
    swaps only the diffuse color and keeps the finish-derived highlights.
    """
    terms_rgb = base_rgb if base_rgb is not None and kind in ("copper", "barrel", "via_patch") else rgb
    from .finishes import is_bare_foil, is_realistic_metal
    if prop.GetInterpolation() == 3:  # older sessions/actors used PBR metal
        prop.SetInterpolationToPhong()
        prop.SetMetallic(0.)
    color = tuple(float(v) for v in rgb[:3])
    if kind == "copper" and is_bare_foil(rgb):
        # Realistic inner foil: rolled copper with a broad satin sheen. Checked
        # before the plated-metal terms, whose tight highlight left large flat
        # exploded foils a dull orange from almost every angle.
        prop.SetAmbient(.2)
        prop.SetAmbientColor(*color)
        prop.SetDiffuse(FOIL_DIFFUSE)
        prop.SetDiffuseColor(*color)
        prop.SetSpecular(FOIL_SHEEN)
        prop.SetSpecularColor(*FOIL_SHEEN_COLOR)
        prop.SetSpecularPower(FOIL_SHEEN_POWER)
        return
    if kind == "dielectric" and roughness is not None:
        # Realistic laminate: the glossy resin surface of glass-epoxy.
        prop.SetAmbient(.25)
        prop.SetAmbientColor(*color)
        prop.SetDiffuse(.85)
        prop.SetDiffuseColor(*color)
        prop.SetSpecular(LAMINATE_GLOSS)
        prop.SetSpecularColor(1., 1., 1.)
        prop.SetSpecularPower(40.)
        return
    if kind == "mask" and roughness is not None:
        # Realistic resist (only it carries a roughness): a neutral dielectric
        # sheen whose spread follows the resist's roughness, so matte black
        # shows a soft, faint sheen and glossy resists a tighter highlight.
        # KiCad's own rgb^2 specular at power 128 left black resist without
        # any highlight at all.
        ambient, _, _ = kicad_material(kind, rgb)
        prop.SetAmbient(KICAD_AMBIENT)
        prop.SetAmbientColor(*ambient)
        prop.SetDiffuse(1.)
        prop.SetDiffuseColor(*color)
        prop.SetSpecular(1.)
        prop.SetSpecularColor(*(resist_sheen(roughness, rgb),) * 3)
        prop.SetSpecularPower(resist_sheen_power(roughness))
        return
    if (kind in ("copper", "barrel", "via_patch") and is_realistic_metal(rgb)) or (
            kind in ("component", "solder") and metallic is not None and metallic >= .5):
        # Realistic plated finishes and metal model parts: Phong metal lit by
        # KiCad's camera-attached lights. A world-fixed environment map made
        # copper seen from below reflect the dark lower half (dull), and its
        # sharp reflections shimmered on thin traces while orbiting. Like
        # KiCad's viewer, every side now looks the same. The path tracer keeps
        # the physically based metals.
        ambient, diffuse, specular, power = metal_phong(rgb, roughness)
        if kind == "via_patch":
            # Plating over the cured fill is a slightly duller satin disc.
            ambient, diffuse = .85 * ambient, .85 * diffuse
        prop.SetAmbient(ambient)
        prop.SetAmbientColor(*(float(v) for v in rgb[:3]))
        prop.SetDiffuse(diffuse)
        # The diffuse color stays the swatch: captures and per-face colors read it.
        prop.SetDiffuseColor(*(float(v) for v in rgb[:3]))
        prop.SetSpecular(1.)
        prop.SetSpecularColor(*specular)
        prop.SetSpecularPower(power)
        return
    ambient, specular, shininess = kicad_material(kind, terms_rgb)
    if kind == "component":
        prop.SetAmbient(.18)
        prop.SetDiffuse(.8)
        prop.SetSpecular(.25)
    else:
        prop.SetAmbient(KICAD_AMBIENT)
        prop.SetDiffuse(1.)
        prop.SetSpecular(1.)
    prop.SetAmbientColor(*ambient)
    prop.SetDiffuseColor(*(float(v) for v in rgb[:3]))
    prop.SetSpecularColor(*specular)
    # OglSetMaterial passes min(shininess, 1) * 128 for board materials
    # (3d_rendering/opengl/ogl_utils.cpp), i.e. 128 for all of them.
    prop.SetSpecularPower(max(1., shininess if kind == "component" else 128. * min(1., shininess)))


def layer_offset(stack_index: float, copper_count: int, gap_mm: float) -> float:
    return (copper_count - 1 - stack_index) * max(0.0, gap_mm)


def part_transform(part, copper_count, gap_mm, extend_connections):
    """Rigid foils; optional Z-only extension of barrels across adjacent air gaps.

    Odd stack slots lie between copper layers. Stretch each interval separately so
    blind and buried vias stop at their actual endpoints. No duplicate tube is drawn.
    """
    stack_index = part.stack_index
    if part.kind == "component":
        # Exploded, models ride with the outermost (silkscreen) layer of their
        # side, so the resist and legend never float over the parts.
        side = part.model_class[0] if getattr(part, "model_class", ()) else (
            "top" if stack_index <= 0 else "bottom")
        stack_index = -2 if side == "top" else 2 * (copper_count - 1) + 2
    offset = layer_offset(stack_index, copper_count, gap_mm)
    if (extend_connections and part.kind in ("barrel", "fill")
            and part.stack_index % 2 == 1 and gap_mm > 0):
        bottom, top = part.mesh.bounds[4:6]
        if top - bottom > 1e-9:
            scale = 1 + 2 * gap_mm / (top - bottom)
            return scale, bottom + offset - gap_mm - scale * bottom
    return 1.0, offset


def _rounded(rgb):
    return tuple(round(float(c), 6) for c in rgb)


def _remember_coat(actor, key, mesh):
    # The mesh object itself (not its id) guards against a reused id.
    try:
        actor._coat_key = key
        actor._coat_mesh = mesh
    except AttributeError:  # test doubles without attribute support
        pass


def _opacity_state(view):
    """(opacity per key before the exploded ramp, keys the user set explicitly)."""
    base = getattr(view, "_opacity_base", None)
    override = getattr(view, "_opacity_override", None)
    if base is None or override is None:
        base, override = {}, set()
        view._opacity_base, view._opacity_override = base, override
    return base, override


class BoardViewport(QWidget):
    picked = Signal(str)
    scene_changed = Signal()
    camera_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # Rendering continuously at 20 Hz made an idle dense PCB consume a GPU
        # core. VTK redraws on camera interactions; controls request one frame.
        # No hardware multisampling: with a multisampled framebuffer VTK's depth
        # peeling (and OIT) drop translucent layers drawn over opaque copper,
        # which made the solder resist vanish. FXAA covers motion; the idle
        # refiner accumulates jittered frames for still views.
        interactor_class = ViewportInteractor if SINGLE_RENDER else QtInteractor
        self.plotter = interactor_class(self, auto_update=False, multi_samples=0)
        layout.addWidget(self.plotter.interactor)
        self.background = "dark"  # matches the ray tracer and the dark UI
        self.set_background(self.background, render=False)
        self.plotter.enable_anti_aliasing("fxaa")
        self._configure_fxaa(True)
        # A finite peel count changes the composite as thin mask faces move
        # between depth buckets at different zooms. Finish every visible peel.
        self.plotter.enable_depth_peeling(number_of_peels=0, occlusion_ratio=0.0)
        self.plotter.enable_custom_trackball_style(
            left="rotate", shift_left="pan", control_left="spin",
            middle="pan", right="pan", shift_right="pan", control_right="pan")
        self.axis_widget = self.plotter.add_camera_orientation_widget(animate=True, n_frames=24)
        representation = self.axis_widget.GetRepresentation()
        representation.AnchorToUpperRight()
        representation.SetSize(110, 110)
        representation.SetPadding(12, 12)
        self.plotter.enable_parallel_projection()
        self._setup_lighting()
        self.plotter.enable_mesh_picking(
            callback=self._picked_actor, use_actor=True, show=False,
            show_message=False, left_clicking=False,
        )
        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        # Coalesce changes until the next event-loop pass without adding a full
        # 16 ms before every expensive frame. The timer remains one-shot/idle.
        self.render_timer.setInterval(0)
        self.render_timer.timeout.connect(self.plotter.render)
        # Style and widget renders (pan, dolly, wheel, spin, button release,
        # axis-widget hover) become one coalesced frame instead of a full
        # render per event. They do not restart the still-view refinement by
        # themselves: camera changes and the measurement widget already do.
        if hasattr(self.plotter, "setup_render_redirect"):
            self.plotter.setup_render_redirect(self._schedule_render)
        self.camera_animation = QVariantAnimation(self)
        self.camera_animation.setDuration(320)
        self.camera_animation.setStartValue(0.)
        self.camera_animation.setEndValue(1.)
        self.camera_animation.setEasingCurve(QEasingCurve.InOutCubic)
        self.camera_animation.valueChanged.connect(self._animate_camera)
        self.plotter.iren.style.add_observer("MouseMoveEvent", self._orbit_motion)
        self.actors = {}
        self.parts = {}
        self.planes = {}
        # Layer opacity as set by the material or the user (before the
        # exploded-laminate ramp), and the keys the user explicitly set.
        _opacity_state(self)
        self.gap_mm = 0.0
        self.auto_frame = True
        # Supersampling by default: no jagged or crawling edges while moving.
        self.antialiasing = "ssaa"
        self._applied_antialiasing = "fxaa_hq"
        self.led_enabled = False
        self.led_intensity = 20.
        self.led_color = None  # Model lens color, unless explicitly overridden.
        self.extend_connections = False
        self.copper_count = 2
        self.clip_axis = 2
        self.clip_fraction = 0.0
        self.clip_flip = False
        self.plotter.add_key_event("x", lambda: self.orient("right"))
        self.plotter.add_key_event("y", lambda: self.orient("front"))
        self.plotter.add_key_event("z", lambda: self.orient("top"))
        self.plotter.add_key_event("f", self.fit)
        self.plotter.add_key_event("Home", lambda: self.orient("iso"))
        self._measurement = None
        self.plotter.camera.AddObserver("ModifiedEvent", lambda *_: self.camera_changed.emit())
        self.plotter.iren.add_observer("StartInteractionEvent", lambda *_: self.camera_animation.stop())
        from .live_raytrace import LiveRayController
        self.live_ray = LiveRayController(self)
        # Refine edges with accumulated sub-pixel samples whenever the view rests.
        from .idle_aa import IdleAntialiaser
        self.idle_aa = IdleAntialiaser(self)
        self.camera_changed.connect(self.idle_aa.invalidate)
        self.scene_changed.connect(self.idle_aa.invalidate)

    def _orbit_motion(self, style, _event):
        # VTK style observers replace default dispatch. Keep its pan/dolly/spin,
        # but use a virtual trackball for free rotation rather than azimuth/elevation.
        if style.GetState() != 1:  # VTKIS_ROTATE
            style.OnMouseMove()
            return
        self.camera_animation.stop()
        interactor = style.GetInteractor()
        camera = self.plotter.camera
        rotation = arcball_rotation(interactor.GetLastEventPosition(),
                                     interactor.GetEventPosition(), self.plotter.window_size)
        view = camera.GetViewTransformMatrix()
        basis = np.array([[view.GetElement(j, i) for j in range(3)] for i in range(3)])
        world = basis @ rotation @ basis.T
        focal = np.asarray(camera.focal_point)
        camera.position = focal + world @ (np.asarray(camera.position)-focal)
        camera.up = world @ np.asarray(camera.up)
        camera.OrthogonalizeViewUp()
        self.plotter.renderer.ResetCameraClippingRange()
        self.request_render()

    def _setup_lighting(self):
        """KiCad's OpenGL light rig: a 0.3 headlight plus two 0.7 camera lights.

        init_lights in render_3d_opengl.cpp sets the two 0.7 directional lights
        once, in eye space: one from just off the view direction (tilted 0.03 pi)
        and one from directly behind. They follow the camera, so every face
        turned towards the viewer is lit the same way KiCad lights it.
        """
        import pyvista as pv
        self.plotter.remove_all_lights()
        self.plotter.add_light(pv.Light(light_type="headlight", intensity=.3))
        theta, phi = np.pi * .03, np.pi * .25
        tilt = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi))
        for z in (1., -1.):
            self.plotter.add_light(pv.Light(position=(*tilt, z * np.cos(theta)), focal_point=(0, 0, 0),
                                            light_type="camera light", intensity=.7))

    def set_background(self, name, render=True):
        bottom, top = BACKGROUNDS.get(name, BACKGROUNDS["kicad"])
        self.background = name if name in BACKGROUNDS else "kicad"
        self.plotter.set_background(bottom, top=top)
        if render:
            self.request_render()

    def _picked_actor(self, actor):
        for key, current in self.actors.items():
            if actor is current:
                part = self.parts[key]
                area = getattr(part, "area_mm2", 0.0)
                self.picked.emit(f"{part.name} · {part.kind} · {area:,.2f} mm²")
                break

    def set_scene(self, scene, snapshot, kind_visibility=None, preserve_view=False):
        # Keep actors (and their uploaded GPU buffers) for unchanged layers.
        # An automatic board update must not reset the user's camera or colors.
        incoming = {p.key: p for p in scene.parts if p.mesh is not None and p.mesh.n_points}
        for key in list(self.actors):
            if not preserve_view or key not in incoming:
                self.plotter.remove_actor(self.actors.pop(key), reset_camera=False, render=False)
                self.parts.pop(key, None)
                self.planes.pop(key, None)
                _opacity_state(self)[0].pop(key, None)
                _opacity_state(self)[1].discard(key)
        self.copper_count = len(snapshot.stackup.copper)
        for part in incoming.values():
            if part.key in self.actors:
                previous = self.parts[part.key]
                if previous.mesh is not part.mesh:
                    self.actors[part.key].mapper.dataset = part.mesh
                if (part.key not in _opacity_state(self)[1]
                        and getattr(previous, "opacity", None) != getattr(part, "opacity", None)):
                    # A live material edit: the new stackup alpha applies.
                    _opacity_state(self)[0].pop(part.key, None)
                self.parts[part.key] = part
                if part.kind in ("copper", "mask"):
                    BoardViewport._apply_coated_copper(self.actors[part.key], part)
                if part.kind in ("barrel", "fill", "plug"):
                    # These have no layer-color row to refresh their actor.
                    # Reuse its geometry while following live finish changes.
                    apply_material(self.actors[part.key].GetProperty(), part.kind, part.color,
                                   roughness=getattr(part, "roughness", None))
                continue
            # No smooth_shading: its normals were computed on the GUI thread and
            # then dropped when _apply_coated_copper set part.mesh back as input.
            actor = self.plotter.add_mesh(
                part.mesh, color=part.color,
                opacity=part.opacity, smooth_shading=False, show_edges=False,
                name=part.key, reset_camera=False, render=False,
            )
            prop = actor.GetProperty()
            apply_material(prop, part.kind, part.color, metallic=getattr(part, "metallic", None),
                           roughness=getattr(part, "roughness", None))
            self.parts[part.key] = part
            self._apply_coated_copper(actor, part)
            if part.kind == "component" or part.mesh.GetPointData().GetNormals() is not None:
                # Per-pixel lighting with the mesh's smoothed wall normals.
                prop.SetInterpolationToPhong()
            else:
                prop.SetInterpolationToFlat()
            self.actors[part.key] = actor
            # Hide disabled categories before the first render, avoiding a huge
            # initial frame containing every dielectric, mask and via interior.
            if kind_visibility is not None:
                actor.SetVisibility(kind_visibility.get("fill" if part.kind == "plug" else part.kind, True))
            self.parts[part.key] = part
            plane = vtkPlane()
            self.planes[part.key] = plane
        # Apply the antialiasing mode before the first frame of a new scene.
        if hasattr(self, "_applied_antialiasing"):
            self._apply_antialiasing()
        self.set_gap(self.gap_mm, reframe=not preserve_view)
        self._update_led_appearance()
        if not preserve_view:
            self.orient("iso", animate=False)
        self.scene_changed.emit()

    def set_gap(self, gap_mm, reframe=True):
        self.gap_mm = max(0.0, float(gap_mm))
        for key, actor in self.actors.items():
            scale, offset = part_transform(self.parts[key], self.copper_count,
                                           self.gap_mm, self.extend_connections)
            actor.SetScale(1, 1, scale)
            actor.SetPosition(0, 0, offset)
            if self.parts[key].kind == "dielectric":
                # Before update_clip, which culls by opacity.
                actor.GetProperty().SetOpacity(BoardViewport.effective_opacity(self, key))
        self.update_clip()
        if reframe and getattr(self, "auto_frame", False) and self.actors:
            # Fit the full moved stack, not just the old assembled camera range.
            # Clipping-range adjustment alone cannot fix the camera's field of view.
            self.plotter.reset_camera(render=False)
        self.plotter.renderer.ResetCameraClippingRange()
        self.request_render()
        self.scene_changed.emit()

    def effective_opacity(self, key):
        """Shown opacity of a layer: the material or user value, except that a
        realistic laminate slab without a user override turns translucent as
        the layers separate (exactly its own opacity when assembled)."""
        part = self.parts[key]
        base = _opacity_state(self)[0].get(key, getattr(part, "opacity", 1.))
        if key in _opacity_state(self)[1]:
            return base
        return exploded_opacity(base, getattr(part, "exploded_opacity", None), self.gap_mm)

    def set_extended_connections(self, enabled):
        self.extend_connections = bool(enabled)
        self.set_gap(self.gap_mm)

    def set_part(self, key, *, visible=None, editor=None, color=None, opacity=None, override=False,
                 render=True):
        """Update one layer's actor. ``override`` marks ``opacity`` as the
        user's explicit choice (the opacity cell or the X-ray preset), which
        always wins over the automatic exploded-laminate translucency."""
        actor = self.actors.get(key)
        if actor is None:
            return
        if visible is not None:
            actor.SetVisibility(visible)
        part = self.parts[key]
        if editor is not None:
            apply_material(actor.GetProperty(), part.kind, part.editor_color if editor else part.color,
                           base_rgb=part.color, metallic=getattr(part, "metallic", None),
                           roughness=getattr(part, "roughness", None))
        if color is not None:
            apply_material(actor.GetProperty(), part.kind, color, base_rgb=part.color,
                           metallic=getattr(part, "metallic", None), roughness=getattr(part, "roughness", None))
        if opacity is not None:
            _opacity_state(self)[0][key] = float(opacity)
            if override:
                _opacity_state(self)[1].add(key)
            else:
                _opacity_state(self)[1].discard(key)
            actor.GetProperty().SetOpacity(BoardViewport.effective_opacity(self, key))
        strong = getattr(self, "show_via_patches", False)
        if part.kind == "mask":
            self._apply_coated_copper(actor, part, strong_caps=strong)
        if part.kind == "copper":
            self._apply_coated_copper(actor, part)
            key = f"via-patch:{part.layer_id}"
            patch = self.actors.get(key)
            if patch is not None:
                # A plated-over cap is a faint, slightly duller disc in the pad
                # (real POFV); the contrast option makes it an inspection aid.
                from .via_surfaces import via_patch_color
                color = tuple(actor.GetProperty().GetDiffuseColor())
                base = part.color
                if strong:
                    color, base = via_patch_color(color), via_patch_color(part.color)
                apply_material(patch.GetProperty(), "via_patch", color, base_rgb=base,
                               roughness=getattr(self.parts.get(key), "roughness", None))
                patch.GetProperty().SetOpacity(actor.GetProperty().GetOpacity())
                patch_part = self.parts.get(key)
                if patch_part is not None:
                    # Under the resist the cap is bare copper like the foil.
                    from types import SimpleNamespace
                    self._apply_coated_copper(patch, SimpleNamespace(kind="copper", mesh=patch_part.mesh))
        if render:
            self.refresh()

    @staticmethod
    def _apply_coated_copper(actor, part, strong_caps=False):
        """Show bare copper where the resist covers a realistic-finish foil.

        Fabricated boards are plated only where copper is exposed, so pads
        show the finish and traces under the resist stay copper (which tints
        green resist yellow-green). KiCad-style, editor and custom colors keep
        one uniform color. The exact per-face coverage comes from meshing.
        """
        from .finishes import covered_copper_color, resist_cap_color, resist_light_color
        if not hasattr(actor, "GetMapper"):
            return
        mapper = actor.GetMapper()
        mesh = part.mesh
        color = tuple(actor.GetProperty().GetDiffuseColor())
        if part.kind == "mask":
            # pcb2blender's two-tone resist: lighter where copper lies beneath.
            names = ["coat:Cu"] if "coat:Cu" in mesh.cell_data else []
            under = resist_light_color(color) or color
        else:
            names = [name for name in ("coat:F.Mask", "coat:B.Mask") if name in mesh.cell_data]
            under = covered_copper_color(color)
        if part.kind not in ("copper", "mask") or not names or np.allclose(under, color, atol=1e-6):
            _remember_coat(actor, None, None)
            mapper.ScalarVisibilityOff()
            if mapper.GetInput() is not None and mapper.GetInput() is not mesh:
                mapper.SetInputData(mesh)
            return
        cap = (resist_cap_color(color, strong_caps)
               if part.kind == "mask" and "coat:Cap" in mesh.cell_data else None)
        # The colors depend only on these inputs. Skipping an unchanged
        # recolor also keeps AddArray from forcing a full GPU re-upload of
        # this actor on every visibility, preset or solo change.
        key = (part.kind, _rounded(color), _rounded(under),
               None if cap is None else _rounded(cap), tuple(names))
        display = mapper.GetInput()
        if (getattr(actor, "_coat_key", None) == key and getattr(actor, "_coat_mesh", None) is mesh
                and display is not None and display is not mesh and mapper.GetScalarVisibility()
                and display.GetCellData().GetArray("_layer_view_rgb") is not None):
            return
        covered = np.zeros(mesh.n_cells, dtype=bool)
        for name in names:
            covered |= np.asarray(mesh.cell_data[name]).reshape(mesh.n_cells, -1)[:, 0] > .5
        rgb = np.empty((mesh.n_cells, 3), dtype=np.uint8)
        rgb[:] = np.round(np.asarray(color) * 255)
        rgb[covered] = np.round(np.asarray(under) * 255)
        if cap is not None:
            capped = np.asarray(mesh.cell_data["coat:Cap"]).reshape(mesh.n_cells, -1)[:, 0] > .5
            rgb[capped] = np.round(np.asarray(cap) * 255)
        from vtkmodules.util.numpy_support import numpy_to_vtk
        array = numpy_to_vtk(rgb, deep=True)
        array.SetName("_layer_view_rgb")
        # Display-only colors live on a per-actor shallow copy: part.mesh is
        # shared with cache writers and live workers on other threads.
        if display is None or display is mesh or display.GetCellData() is mesh.GetCellData():
            display = mesh.copy(deep=False)
            mapper.SetInputData(display)
        display.GetCellData().AddArray(array)
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray("_layer_view_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        _remember_coat(actor, key, mesh)

    def refresh(self):
        self.update_clip()
        self.plotter.renderer.ResetCameraClippingRange()
        self.request_render()
        # A batch of layer controls is one scene update. Emitting per layer
        # repeatedly cancelled ray workers and queued work during scene loading.
        self.scene_changed.emit()

    def _update_led_appearance(self):
        for key, part in self.parts.items():
            if not getattr(part, "led", False):
                continue
            prop = self.actors[key].GetProperty()
            active = self.led_enabled and self.led_intensity > 0
            color = self.led_color if active and self.led_color is not None else part.color
            apply_material(prop, part.kind, color, metallic=getattr(part, "metallic", None),
                           roughness=getattr(part, "roughness", None))
            if active:
                prop.SetAmbient(1.)
                prop.SetAmbientColor(*color)
                prop.SetDiffuse(0.)

    def set_led_glow(self, *, enabled=None, intensity=None, color="unchanged"):
        if enabled is not None:
            self.led_enabled = bool(enabled)
        if intensity is not None:
            self.led_intensity = max(0., min(500., float(intensity)))
        if color != "unchanged":
            self.led_color = (None if color is None else
                              tuple(max(0., min(1., float(value))) for value in color))
        self._update_led_appearance()
        self.refresh()

    def request_render(self):
        refiner = getattr(self, "idle_aa", None)
        if refiner is not None:
            refiner.invalidate()
        self._schedule_render()

    def _schedule_render(self):
        if not self.render_timer.isActive():
            live_ray = getattr(self, "live_ray", None)
            # Under the ray-traced overlay only the axis widget's corner is
            # drawn: about 30 renders a second keep it following the camera
            # without competing with the path tracer for the GPU.
            self.render_timer.start(COVERED_RENDER_MS if getattr(live_ray, "covering", False) else 0)

    def orient(self, orientation, animate=True):
        directions = {
            "iso": ((1., 1., 1.), (0., 0., 1.)),
            "top": ((0., 0., 1.), (0., 1., 0.)),
            "bottom": ((0., 0., -1.), (0., 1., 0.)),
            "front": ((0., -1., 0.), (0., 0., 1.)),
            "edge": ((0., -1., 0.), (0., 0., 1.)),
            "back": ((0., 1., 0.), (0., 0., 1.)),
            "right": ((1., 0., 0.), (0., 0., 1.)),
            "left": ((-1., 0., 0.), (0., 0., 1.)),
        }
        if orientation not in directions:
            return
        self.camera_animation.stop()
        camera = self.plotter.camera
        back, up = directions[orientation]
        self._snap_focal = np.asarray(camera.focal_point)
        current_back = np.asarray(camera.position) - self._snap_focal
        self._snap_radius = max(float(np.linalg.norm(current_back)), 1e-6)
        self._snap_start = QQuaternion.fromDirection(QVector3D(*current_back), QVector3D(*camera.up))
        self._snap_end = QQuaternion.fromDirection(QVector3D(*back), QVector3D(*up))
        if animate:
            self.camera_animation.start()
        else:
            self._animate_camera(1.)

    def _animate_camera(self, fraction):
        rotation = QQuaternion.slerp(self._snap_start, self._snap_end, float(fraction))
        back = rotation.rotatedVector(QVector3D(0., 0., 1.))
        up = rotation.rotatedVector(QVector3D(0., 1., 0.))
        camera = self.plotter.camera
        camera.position = self._snap_focal + np.array([back.x(), back.y(), back.z()]) * self._snap_radius
        camera.up = (up.x(), up.y(), up.z())
        camera.OrthogonalizeViewUp()
        self.plotter.renderer.ResetCameraClippingRange()
        self.request_render()

    def fit(self):
        self.plotter.reset_camera()

    def set_projection(self, parallel):
        if parallel:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        self.request_render()

    def triangle_count(self):
        return sum(part.mesh.n_cells for part in self.parts.values())

    def effective_antialiasing(self):
        """The requested mode, except supersampling on windows too large for it.

        The supersampled framebuffer grows with the window's physical pixels;
        above SSAA_MAX_PIXELS high-quality FXAA is used instead.
        """
        if self.antialiasing == "ssaa":
            try:
                width, height = self.plotter.render_window.GetSize()
            except Exception:  # noqa: BLE001 - no window yet
                width = height = 0
            if width * height > SSAA_MAX_PIXELS:
                return "fxaa_hq"
        return self.antialiasing if self.antialiasing in ANTIALIASING_MODES else "fxaa_hq"

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # A larger window may no longer be safe to supersample (or a smaller
        # one may be again). Only a mode change touches the render passes.
        if hasattr(self, "_applied_antialiasing"):
            self._apply_antialiasing()

    def set_antialiasing(self, mode):
        self.antialiasing = mode
        self._apply_antialiasing()
        self.request_render()

    def _apply_antialiasing(self):
        mode = self.effective_antialiasing()
        if mode == self._applied_antialiasing:
            return
        self._applied_antialiasing = mode
        renderer = self.plotter.renderer
        if getattr(self, "_ssaa_pass", None) is not None:
            renderer.SetPass(None)
            self._ssaa_pass = None
        self.plotter.disable_anti_aliasing()
        if mode == "ssaa" and SSAA_PEELING:
            # pyvista's SSAA chain blends translucent layers in actor order
            # without depth peeling. Peel inside the supersampled pass instead,
            # so exploded resist and laminate stacks composite exactly.
            self._ssaa_pass = _supersampled_peeling_pass()
            renderer.SetPass(self._ssaa_pass)
            return
        if mode != "none":
            self.plotter.enable_anti_aliasing("fxaa" if mode == "fxaa_hq" else mode)
            if mode in ("fxaa", "fxaa_hq"):
                self._configure_fxaa(mode == "fxaa_hq")

    def _configure_fxaa(self, high_quality):
        from vtkmodules.vtkRenderingCore import vtkFXAAOptions
        options = vtkFXAAOptions()
        if high_quality:
            # FXAA 3.11's "extreme quality" thresholds: also smooth the faint
            # resist/copper and silk edges that the defaults leave stepped.
            options.SetUseHighQualityEndpoints(True)
            options.SetEndpointSearchIterations(32)
            options.SetHardContrastThreshold(.0312)
            options.SetRelativeContrastThreshold(.063)
            options.SetSubpixelBlendLimit(.75)
        self.plotter.renderer.SetFXAAOptions(options)

    def set_clip(self, axis, fraction, flip=False):
        self.clip_axis, self.clip_fraction, self.clip_flip = axis, fraction, flip
        self.update_clip()
        self.request_render()
        self.scene_changed.emit()

    def update_clip(self):
        if not self.actors:
            return
        # A section's position belongs to the entire stack. Hiding a layer must
        # not move the plane and unexpectedly slice another visible layer.
        bounds = np.asarray([actor.GetBounds() for actor in self.actors.values()])
        if not len(bounds):
            return
        lower, upper = bounds[:, ::2].min(axis=0), bounds[:, 1::2].max(axis=0)
        axis = self.clip_axis
        # The slider's "show all" endpoint must not shave off a coplanar outer
        # face or the highest layer after explosion. Keep the selected axis.
        if (not self.clip_flip and self.clip_fraction <= 0) or (self.clip_flip and self.clip_fraction >= 1):
            axis = None
        for key, actor in self.actors.items():
            # Closed, outward-wound stackup slabs show only their outer faces,
            # as KiCad draws them (glCullFace(GL_BACK)), at any opacity: drawing
            # both faces made a 0.83 mask cover like 0.97. Other translucent
            # solids stay two-sided. Cut sections retain inward faces so their
            # interiors remain visible.
            part = self.parts.get(key)
            slab = getattr(part, "kind", None) in SLAB_KINDS
            actor.GetProperty().SetBackfaceCulling(
                axis is None and (slab or actor.GetProperty().GetOpacity() >= .999))
            mapper = actor.GetMapper()
            if axis is None:
                if mapper.GetNumberOfClippingPlanes():
                    mapper.RemoveAllClippingPlanes()
                continue
            origin = (lower + upper) / 2
            origin[axis] = lower[axis] + self.clip_fraction * (upper[axis] - lower[axis])
            # VTK accepts world-space clipping planes and transforms them with the
            # actor matrix itself, including extended barrel scaling.
            normal = [0, 0, 0]
            normal[axis] = -1 if self.clip_flip else 1
            plane = self.planes[key]
            plane.SetOrigin(*origin)
            plane.SetNormal(*normal)
            if not mapper.GetNumberOfClippingPlanes():
                mapper.AddClippingPlane(plane)

    def set_measurement(self, enabled):
        if enabled and self._measurement is None:
            self._measurement = self.plotter.add_measurement_widget(
                callback=lambda a, b, distance: self.picked.emit(
                    f"3D distance: {distance:.4f} mm · includes exploded layer spacing"))
            # The rubber band moves without camera changes; never freeze it
            # under a refined still frame.
            for name in ("StartInteractionEvent", "InteractionEvent", "EndInteractionEvent"):
                self._measurement.AddObserver(name, lambda *_: self.idle_aa.invalidate())
        elif not enabled and self._measurement is not None:
            self._measurement.Off()
            self._measurement = None
        self.request_render()

    def screenshot(self, path, scale=1):
        if self.live_ray.enabled and self.live_ray.last_image is not None:
            if scale != 1:
                raise ValueError("Use the ray-traced export width and height for a larger live-render image. "
                                 "Set OpenGL PNG size to 1× to save this native-resolution frame.")
            if not self.live_ray.last_image.save(str(path)):
                raise OSError(f"Could not save {path}")
            return
        if scale == 1 and self.idle_aa.image is not None:
            # The refined, fully antialiased frame currently on screen.
            if not self.idle_aa.image.save(str(path)):
                raise OSError(f"Could not save {path}")
            return
        self.plotter.render()
        try:
            self.plotter.screenshot(str(path), scale=scale)
        finally:
            # A scaled capture leaves a magnified tile in the render window:
            # the next paint must draw the view again rather than show it.
            getattr(self.plotter, "mark_frame_stale", lambda: None)()
            self.plotter.update()

    def closeEvent(self, event):
        self.idle_aa.shutdown()
        self.render_timer.stop()
        self.camera_animation.stop()
        self.plotter.close()
        super().closeEvent(event)
