"""Persistent worker keeps geometry on camera moves and shuts down cleanly."""
import time
from types import SimpleNamespace

import numpy as np
from qtpy.QtWidgets import QApplication

from layer_viewer.live_raytrace import LiveRayWorker


def test_camera_only_updates_reuse_backend_and_queued_camera_keeps_new_scene():
    app = QApplication.instance() or QApplication([])
    built, frames = [], []

    class Backend:
        def __init__(self, capture, width, height, progress):
            self.capture, self.size, self.samples = capture, (width, height), 0
            self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True
            self.cameras, self.closed = [], False
            built.append(self)

        def update_camera(self, camera, width, height):
            self.cameras.append(camera)
            self.samples = 0

        def render_batch(self, samples, denoise, exposure_ev=0.0, denoise_strength=.35,
                         bloom_strength=.18, bloom_radius=1., display=True):
            assert display is False
            self.samples += samples

        def display_image(self, **settings):
            return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)

        def close(self):
            self.closed = True

    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append((revision, pixels.shape, info)))
    capture = SimpleNamespace(camera="initial")
    # Before start, the second camera must preserve the pending geometry.
    worker.submit(1, capture, "initial", (80, 60), 1, True)
    worker.submit(2, None, "new-camera", (80, 60), 1, True, exposure_ev=-1.0)
    worker.start()

    def wait_for(count):
        deadline = time.monotonic() + 3
        while len(frames) < count and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert len(frames) == count

    try:
        wait_for(1)
        assert frames[0][0:2] == (2, (60, 80, 3))
        assert frames[0][2]["exposure_ev"] == -1.0
        assert len(built) == 1 and built[0].capture is capture
        assert built[0].cameras == ["new-camera"]
        worker.pause()
        worker.submit(3, None, "orbit", (80, 60), 1, False)
        wait_for(2)
        assert frames[1][0] == 3
        assert len(built) == 1 and built[0].cameras == ["new-camera", "orbit"]
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()
    assert built[0].closed


def test_quality_updates_keep_samples_and_redisplay_completed_frame():
    app = QApplication.instance() or QApplication([])
    built, frames = [], []

    class Backend:
        def __init__(self, capture, width, height, progress):
            self.size, self.samples = (width, height), 0
            self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True
            self.cameras, self.display_calls, self.render_calls = [], [], []
            built.append(self)

        def update_camera(self, camera, width, height):
            self.cameras.append((camera, width, height))
            self.size, self.samples = (width, height), 0

        def render_batch(self, samples, denoise, exposure_ev, denoise_strength, bloom_strength, bloom_radius,
                         display=True):
            assert display is False
            self.samples += samples
            self.render_calls.append((self.samples, denoise, exposure_ev))
            self.bloom = (bloom_strength, bloom_radius)
            return np.full((self.size[1], self.size[0], 3), 100, dtype=np.uint8)

        def display_image(self, denoise, exposure_ev, denoise_strength, bloom_strength, bloom_radius):
            self.display_calls.append((self.samples, denoise, exposure_ev))
            self.denoise_strength = denoise_strength
            self.bloom = (bloom_strength, bloom_radius)
            return np.full((self.size[1], self.size[0], 3),
                           round(100 * 2 ** exposure_ev), dtype=np.uint8)

        def close(self):
            pass

    def wait_for(revision, samples):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            app.processEvents()
            if frames and frames[-1][0] == revision and frames[-1][2]["samples"] == samples:
                return frames[-1]
            time.sleep(.005)
        raise AssertionError(f"No frame for revision {revision} at {samples} samples: {frames}")

    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append((revision, pixels, info)))
    capture = SimpleNamespace(camera="top")
    worker.submit(1, capture, "top", (8, 6), 1, True)
    worker.start()
    try:
        wait_for(1, 1)
        worker.submit(2, None, "top", (8, 6), 1, True, exposure_ev=-1.0, denoise_strength=.75,
                      bloom_strength=.3, bloom_radius=2.)
        frame = wait_for(2, 1)
        assert np.all(frame[1] == 50)
        assert built[0].display_calls == [(1, True, 0.0), (1, True, -1.0)]
        assert len(built[0].render_calls) == 1
        assert built[0].denoise_strength == .75
        assert built[0].bloom == (.3, 2.)
        assert not built[0].cameras

        worker.submit(3, None, "top", (8, 6), 3, False, exposure_ev=-1.0)
        wait_for(3, 3)
        assert len(built) == 1
        assert (1, False, -1.0) in built[0].display_calls
        assert built[0].render_calls == [(1, True, 0.0), (2, False, -1.0), (3, False, -1.0)]
        assert not built[0].cameras

        # Reducing the target retains all accumulated samples, and changing
        # image dimensions really does reset the camera's film accumulation.
        worker.submit(4, None, "top", (8, 6), 1, False, exposure_ev=0.0)
        wait_for(4, 3)
        worker.submit(5, None, "top", (16, 12), 1, False)
        frame = wait_for(5, 1)
        assert frame[1].shape == (12, 16, 3)
        assert built[0].cameras == [("top", 16, 12)]
        assert len(built) == 1
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_motion_frames_are_shown_while_newer_cameras_queue():
    """While dragging, a newer camera always waits; the finished frame still shows."""
    app = QApplication.instance() or QApplication([])
    frames, gate = [], []

    class Backend:
        def __init__(self, capture, width, height, progress):
            self.size, self.samples = (width, height), 0
            self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True

        def update_camera(self, camera, width, height):
            self.size, self.samples = (width, height), 0

        def render_batch(self, samples, denoise, exposure_ev=0.0, denoise_strength=.35,
                         bloom_strength=.18, bloom_radius=1., display=True):
            self.samples += samples
            gate.append(True)
            # A newer camera arrives while this motion frame renders.
            worker.submit(len(gate) + 10, None, f"drag-{len(gate)}", (40, 30), 1, True, motion=True)

        def display_image(self, **settings):
            return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)

        def close(self):
            pass

    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append((revision, pixels.shape, info)))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 1, True, motion=True)
    worker.start()
    try:
        deadline = time.monotonic() + 3
        while len(frames) < 3 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert len(frames) >= 3
        assert all(info["motion"] for _, _, info in frames)
        assert frames[0][1] == (30, 40, 3)
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_moving_keeps_the_ray_traced_image_and_traces_at_reduced_resolution():
    app = QApplication.instance() or QApplication([])
    from qtpy.QtCore import Signal
    from qtpy.QtWidgets import QWidget
    from layer_viewer import live_raytrace
    from layer_viewer.live_raytrace import LiveRayController

    class Viewport(QWidget):
        scene_changed = Signal()
        camera_changed = Signal()

    viewport = Viewport()
    host = QWidget(viewport)
    host.resize(200, 100)
    viewport.plotter = SimpleNamespace(interactor=host, window_size=(200, 100), camera=None)
    viewport.actors = {"x": 1}
    controller = LiveRayController(viewport)
    submitted = []
    controller.worker = SimpleNamespace(isInterruptionRequested=lambda: False, pause=lambda: None,
                                        isRunning=lambda: False,
                                        submit=lambda *args, **kw: submitted.append((args, kw)))
    controller.enabled = True
    controller._scene_dirty = False
    import layer_viewer.raytrace as raytrace
    original = (raytrace.available, raytrace.capture_camera_from_viewport)
    raytrace.available = lambda: True
    raytrace.capture_camera_from_viewport = lambda _: "camera"
    try:
        controller.overlay.show()
        controller._moved()
        assert not controller.overlay.isHidden()  # never falls back to OpenGL while moving
        assert controller.motion_timer.isActive() and controller.timer.isActive()
        controller._dispatch(motion=True)
        args, kw = submitted[-1]
        assert kw["motion"] and args[3] == (100, 50) and args[4] == live_raytrace.MOTION_SAMPLES
        # A motion frame from an earlier drag position is still displayed...
        stale = controller._revision
        controller._moved()
        controller._frame(stale, np.zeros((50, 100, 3), np.uint8),
                          {"motion": True, "backend": "test", "seconds": .01, "denoised": True})
        assert controller.last_image is not None and controller.last_image.width() == 100
        # ...but not a refined frame for a view that has since moved on.
        controller.last_image = None
        controller._frame(stale, np.zeros((100, 200, 3), np.uint8),
                          {"motion": False, "samples": 4, "target": 64, "backend": "test",
                           "seconds": .01, "denoised": True})
        assert controller.last_image is None
        controller._dispatch()
        args, kw = submitted[-1]
        assert not kw["motion"] and args[3] == (200, 100)
    finally:
        raytrace.available, raytrace.capture_camera_from_viewport = original
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


class _Renderer:
    def __init__(self):
        self.peeling, self.fxaa = True, True

    def GetUseDepthPeeling(self):
        return self.peeling

    def SetUseDepthPeeling(self, value):
        self.peeling = bool(value)

    def GetUseFXAA(self):
        return self.fxaa

    def SetUseFXAA(self, value):
        self.fxaa = bool(value)


def _controller(renderer=None):
    from qtpy.QtCore import Signal
    from qtpy.QtWidgets import QWidget
    from layer_viewer.live_raytrace import LiveRayController

    class Viewport(QWidget):
        scene_changed = Signal()
        camera_changed = Signal()

        def request_render(self):
            self.renders += 1

    viewport = Viewport()
    viewport.renders = 0
    viewport._applied_antialiasing = "fxaa_hq"
    host = QWidget(viewport)
    host.resize(200, 100)
    viewport.plotter = SimpleNamespace(interactor=host, window_size=(200, 100), camera=None,
                                       renderer=renderer)
    viewport.actors = {"x": 1}
    controller = LiveRayController(viewport)
    controller.worker = SimpleNamespace(isInterruptionRequested=lambda: False, pause=lambda: None,
                                        isRunning=lambda: False, stop=lambda: None,
                                        submit=lambda *args, **kw: None)
    controller.enabled = True
    return controller, viewport


_REFINED = {"motion": False, "samples": 4, "target": 64, "backend": "test", "seconds": .01, "denoised": True}


def test_hidden_opengl_passes_are_skipped_only_while_the_overlay_covers_the_view():
    app = QApplication.instance() or QApplication([])
    renderer = _Renderer()
    controller, viewport = _controller(renderer)
    try:
        frame = np.zeros((100, 200, 3), np.uint8)
        controller._frame(controller._revision, frame, _REFINED)
        assert not controller.overlay.isHidden()
        assert (renderer.peeling, renderer.fxaa) == (False, False)
        # A camera move keeps the overlay (and the cheap OpenGL frames).
        controller._moved()
        assert (renderer.peeling, renderer.fxaa) == (False, False) and viewport.renders == 0
        # Every overlay-hide path restores the passes and redraws once.
        controller._invalidate()
        assert controller.overlay.isHidden()
        assert (renderer.peeling, renderer.fxaa) == (True, True) and viewport.renders == 1
        controller._invalidate()
        assert viewport.renders == 1  # nothing to restore twice

        controller._frame(controller._revision, frame, _REFINED)
        assert not renderer.peeling
        controller.set_enabled(False)
        assert (renderer.peeling, renderer.fxaa) == (True, True) and viewport.renders == 2

        # The previous settings are restored, not forced on.
        controller.enabled = True
        renderer.fxaa = False
        controller._frame(controller._revision, frame, _REFINED)
        controller.shutdown()
        assert (renderer.peeling, renderer.fxaa) == (True, False) and viewport.renders == 3

        # An antialiasing change while covered keeps the viewer's new choice.
        controller.enabled = True
        renderer.fxaa = True
        controller._frame(controller._revision, frame, _REFINED)
        viewport._applied_antialiasing = "none"
        controller._invalidate()
        assert renderer.peeling and not renderer.fxaa
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_packed_gpu_frames_display_as_native_rgb32():
    from qtpy.QtGui import QImage
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    try:
        pixels = np.full((100, 200), 0xFF102030, dtype=np.uint32)
        controller._frame(controller._revision, pixels, _REFINED)
        image = controller.last_image
        assert image.format() == QImage.Format_RGB32 and image.width() == 200
        color = image.pixelColor(5, 5)
        assert (color.red(), color.green(), color.blue()) == (0x10, 0x20, 0x30)
        rgb = np.zeros((100, 200, 3), np.uint8)
        rgb[...] = (0x10, 0x20, 0x30)
        controller._frame(controller._revision, rgb, _REFINED)
        color = controller.last_image.pixelColor(5, 5)
        assert (color.red(), color.green(), color.blue()) == (0x10, 0x20, 0x30)
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_worker_passes_motion_and_packed_only_to_backends_that_support_them():
    app = QApplication.instance() or QApplication([])
    frames, cameras, displays = [], [], []

    class Backend:
        supports_motion_camera = supports_packed_display = True

        def __init__(self, capture, width, height, progress):
            self.size, self.samples = (width, height), 0
            self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True

        def update_camera(self, camera, width, height, *, motion=False):
            cameras.append((camera, width, height, motion))
            self.size, self.samples = (width, height), 0

        def render_batch(self, samples, denoise, exposure_ev=0.0, denoise_strength=.35,
                         bloom_strength=.18, bloom_radius=1., display=True):
            self.samples += samples

        def display_image(self, packed=False, **settings):
            displays.append(packed)
            return np.zeros((self.size[1], self.size[0]), dtype=np.uint32)

        def close(self):
            pass

    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append((revision, pixels.shape, info)))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 1, True)
    worker.start()

    def wait_for(revision):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            app.processEvents()
            if frames and frames[-1][0] == revision:
                return
            time.sleep(.005)
        raise AssertionError(f"No frame for revision {revision}")

    try:
        wait_for(1)
        worker.submit(2, None, "drag", (20, 15), 1, True, motion=True)
        wait_for(2)
        worker.submit(3, None, "rest", (40, 30), 1, True)
        wait_for(3)
        assert cameras == [("drag", 20, 15, True), ("rest", 40, 30, False)]
        assert displays and all(displays)
        assert frames[-1][1] == (30, 40)
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def _motion_info(seconds):
    return {"motion": True, "backend": "test", "seconds": seconds, "denoised": True}


def test_motion_size_is_held_for_a_drag_and_adapts_between_drags_on_steady_frames():
    from layer_viewer import live_raytrace
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    try:
        assert controller.motion_scale == .5
        width, height = controller._motion_size()
        frame = np.zeros((height, width), np.uint32)
        # Fast frames never change the size during the drag...
        for _ in range(8):
            controller._frame(controller._revision, frame, _motion_info(.008))
        assert controller.motion_scale == .5
        # ...only between drags (wants .5 * sqrt(1/75 / .008) = .645: one step).
        controller._adapt_motion_scale()
        assert controller.motion_scale == .625
        assert controller._motion_times == []
        assert controller._motion_warmup == live_raytrace.MOTION_WARMUP_FRAMES
        # Frames right after the change (kernel recording) are not judged,
        # nor are stale frames at the previous size.
        width, height = controller._motion_size()
        slow = np.zeros((height, width), np.uint32)
        controller._frame(controller._revision, slow, _motion_info(2.))
        controller._frame(controller._revision, slow, _motion_info(2.))
        controller._frame(controller._revision, frame, _motion_info(2.))
        assert controller._motion_times == []
        # The median ignores a single slow outlier.
        for seconds in (.012, .2, .012, .012):
            controller._frame(controller._revision, slow, _motion_info(seconds))
        controller._adapt_motion_scale()
        assert controller.motion_scale == .625
        # Too few steady frames: unchanged.
        controller._motion_times = [.5, .5]
        controller._adapt_motion_scale()
        assert controller.motion_scale == .625
        controller._motion_times = [.028, .028, .028]  # wants .43: one step down
        controller._adapt_motion_scale()
        assert controller.motion_scale == .5
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_frames_reuse_the_worker_buffer_and_set_geometry_only_on_resize():
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    calls = []
    original = controller.overlay.setMask
    controller.overlay.setMask = lambda region: calls.append(region) or original(region)
    try:
        pixels = np.full((100, 200), 0xFF102030, dtype=np.uint32)
        controller._frame(controller._revision, pixels, _REFINED)
        assert controller._last_pixels is pixels  # no copy: the image reads this array
        controller._frame(controller._revision, pixels.copy(), _REFINED)
        assert len(calls) == 1
        image = controller.last_image
        assert controller.overlay.image is image and image.width() == 200
        viewport.plotter.interactor.resize(300, 150)
        controller._frame(controller._revision, pixels, _REFINED)
        assert len(calls) == 2 and controller.overlay.geometry().width() == 300
        # A reduced motion frame is painted up to the overlay.
        controller._frame(controller._revision, np.zeros((25, 50), np.uint32), _motion_info(.01))
        controller.overlay.repaint()
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_board_renderer_stops_drawing_under_the_overlay_and_the_axis_corner_clears_itself():
    import pyvista as pv
    app = QApplication.instance() or QApplication([])
    plotter = pv.Plotter(off_screen=True, window_size=(200, 100))
    plotter.set_background("black", top="white")
    plotter.add_mesh(pv.Sphere())
    axis_widget = plotter.add_camera_orientation_widget()
    renderer, corner = plotter.renderer, axis_widget.GetDefaultRenderer()
    layer = corner.GetLayer()
    controller, viewport = _controller(renderer)
    viewport.axis_widget = axis_widget
    try:
        frame = np.zeros((100, 200), np.uint32)
        controller._frame(controller._revision, frame, _REFINED)
        assert not renderer.GetDraw() and not renderer.GetUseDepthPeeling()
        # The axis widget still renders, and clears its own corner.
        assert corner.GetDraw() and corner.GetLayer() == renderer.GetLayer()
        assert corner.GetGradientBackground()
        bottom, top = corner.GetBackground(), corner.GetBackground2()
        assert 0 <= bottom[0] < top[0] <= 1
        plotter.camera.Azimuth(30)
        plotter.render()
        controller.set_enabled(False)
        # Turning ray tracing off draws OpenGL again at once.
        assert renderer.GetDraw() and corner.GetLayer() == layer and viewport.renders == 1
    finally:
        controller.shutdown()
        viewport.deleteLater()
        plotter.close()
        app.processEvents()


def test_refinement_redisplays_at_milestones_and_on_a_time_budget():
    from layer_viewer.live_raytrace import refine_display_due, REFINE_DISPLAY_S
    # Slow tracing shows the milestones, and the rest on a time budget...
    shown = [n for n in range(1, 65) if refine_display_due(n, 64, .15)]
    assert shown == [1, 4, 16, 64]
    assert refine_display_due(7, 64, None) and refine_display_due(7, 64, REFINE_DISPLAY_S)
    # ...while fast tracing skips milestones that follow a display closely.
    assert [n for n in range(2, 65) if refine_display_due(n, 64, .01)] == [64]


def test_worker_displays_only_the_refinement_frames_it_shows():
    app = QApplication.instance() or QApplication([])
    frames, displays = [], []

    class Backend:
        def __init__(self, capture, width, height, progress):
            self.size, self.samples = (width, height), 0
            self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True

        def update_camera(self, camera, width, height):
            self.samples = 0

        def render_batch(self, samples, denoise, exposure_ev=0.0, denoise_strength=.35,
                         bloom_strength=.18, bloom_radius=1., display=True):
            self.samples += samples

        def display_image(self, **settings):
            displays.append(self.samples)
            return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)

        def close(self):
            pass

    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append(info["samples"]))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 64, True)
    worker.start()
    try:
        deadline = time.monotonic() + 3
        while (not frames or frames[-1] < 64) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert frames[-1] == 64 and displays == frames
        assert frames[0] == 1 and len(frames) < 10
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_worker_prepares_the_motion_size_once_refinement_has_finished():
    from layer_viewer import live_raytrace
    app = QApplication.instance() or QApplication([])
    frames, warmed = [], []

    class Backend:
        def __init__(self, capture, width, height, progress):
            self.size, self.samples = (width, height), 0
            self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True

        def update_camera(self, camera, width, height):
            self.samples = 0

        def render_batch(self, samples, denoise, exposure_ev=0.0, denoise_strength=.35,
                         bloom_strength=.18, bloom_radius=1., display=True):
            self.samples += samples

        def display_image(self, **settings):
            return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)

        def prewarm_motion(self, width, height, **settings):
            # Only ever with a finished image.
            warmed.append((width, height, self.samples, settings["denoise_strength"]))

        def close(self):
            pass

    def wait(condition):
        deadline = time.monotonic() + 3
        while not condition() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        return condition()

    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append(info["samples"]))
    ready = []
    worker.motion_ready.connect(lambda revision, size: ready.append((revision, size)))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 8, True, warm_size=(20, 15))
    worker.start()
    try:
        # The first motion size is prepared early, once the still view shows
        # FIRST_PREWARM_SAMPLES samples; refinement then finishes.
        assert wait(lambda: warmed and frames and frames[-1] == 8)
        assert warmed == [(20, 15, live_raytrace.FIRST_PREWARM_SAMPLES, .85)]
        assert wait(lambda: ready == [(1, (20, 15))])
        # Moving the view refines again, but the size is prepared only once.
        worker.submit(2, None, "moved", (40, 30), 8, True, warm_size=(20, 15))
        assert wait(lambda: len(frames) > 1 and frames[-1] == 8 and frames.count(8) == 2)
        time.sleep(.3)
        assert len(warmed) == 1
        # A new motion size is prepared after the next refinement.
        # Later sizes (after a motion-scale change) once refinement has finished.
        worker.submit(3, None, "again", (40, 30), 8, True, warm_size=(28, 21))
        assert wait(lambda: len(warmed) == 2) and warmed[-1][:3] == (28, 21, 8)
        assert wait(lambda: ready[-1] == (1, (28, 21)))
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_refinement_leaves_part_of_the_gpu_free_and_wakes_for_a_new_camera():
    import threading
    from layer_viewer import live_raytrace
    worker = LiveRayWorker(backend_factory=lambda *a, **k: None)
    tracer = SimpleNamespace(variant="test")  # no CUDA: nothing to wait for
    worker._paused = False
    start = time.perf_counter()
    worker._share_gpu(tracer, .05)  # a 50 ms sample
    rested = time.perf_counter() - start
    expected = .05 * (1 - live_raytrace.REFINE_GPU_SHARE) / live_raytrace.REFINE_GPU_SHARE
    assert expected * .7 <= rested <= expected + .05
    # A new camera arrives during the rest: the worker wakes at once.
    timer = threading.Timer(.01, lambda: worker.submit(1, None, "cam", (8, 6), 1, False))
    start = time.perf_counter()
    timer.start()
    worker._share_gpu(tracer, 10.)  # would rest the 100 ms cap
    timer.join()
    assert time.perf_counter() - start < .08


def _wait(app, condition, seconds=3):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.005)
    return condition()


class _WarmBackend:
    """Refines one sample per batch; prewarm_motion takes two interruptible steps."""
    supports_motion_camera = True
    step_seconds = 0.
    log = None

    def __init__(self, capture, width, height, progress):
        self.size, self.samples, self.done = (width, height), 0, {}
        self.backend, self.last_batch_seconds, self.denoiser_available = "test", .01, True

    def update_camera(self, camera, width, height, *, motion=False):
        self.size, self.samples = (width, height), 0

    def render_batch(self, samples, denoise, exposure_ev=0.0, denoise_strength=.35,
                     bloom_strength=.18, bloom_radius=1., display=True):
        self.samples += samples

    def display_image(self, **settings):
        return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)

    def prewarm_motion(self, width, height, stop=None, **settings):
        self.log.append(("prewarm", (width, height), self.samples))
        for _ in range(self.done.get((width, height), 0), 2):
            if stop():
                return None
            self.log.append(("step", (width, height)))
            time.sleep(self.step_seconds)
            self.done[(width, height)] = self.done.get((width, height), 0) + 1
        return True

    def close(self):
        pass


def test_an_interrupted_prewarm_yields_to_the_new_view_and_resumes_at_the_next_rest():
    from layer_viewer import live_raytrace
    app = QApplication.instance() or QApplication([])
    log, ready, frames = [], [], []
    Backend = type("Backend", (_WarmBackend,), {"log": log, "step_seconds": .25})
    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append((revision, info["samples"])))
    worker.motion_ready.connect(lambda revision, size: ready.append((revision, size)))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 16, True, warm_size=(20, 15))
    worker.start()
    try:
        assert _wait(app, lambda: ("step", (20, 15)) in log)
        assert log[0] == ("prewarm", (20, 15), live_raytrace.FIRST_PREWARM_SAMPLES)
        # The view moves during the first step: the second step never starts,
        # and the moved view refines before the preparation resumes.
        worker.submit(2, None, "moved", (40, 30), 16, True, warm_size=(20, 15))
        assert _wait(app, lambda: (2, 16) in frames and ready)
        assert ready == [(1, (20, 15))]
        prewarms = [entry for entry in log if entry[0] == "prewarm"]
        # Resumed once the moved view had its first samples; each step ran once.
        assert len(prewarms) == 2 and prewarms[1][2] == live_raytrace.FIRST_PREWARM_SAMPLES
        assert log.count(("step", (20, 15))) == 2
        assert (2, 1) in frames
        time.sleep(.2)
        assert len(log) == 4 and len(ready) == 1  # never prepared again
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_stopping_the_worker_interrupts_a_prewarm_promptly():
    app = QApplication.instance() or QApplication([])
    log = []
    Backend = type("Backend", (_WarmBackend,), {"log": log, "step_seconds": .3})
    worker = LiveRayWorker(backend_factory=Backend)
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 8, True, warm_size=(20, 15))
    worker.start()
    try:
        assert _wait(app, lambda: ("step", (20, 15)) in log)
        started = time.monotonic()
        worker.stop()
        assert worker.wait(3000)
        # At most the one step that was running.
        assert time.monotonic() - started < .6 and log.count(("step", (20, 15))) == 1
    finally:
        worker.stop()
        worker.wait(3000)
        app.processEvents()


def test_no_prewarm_mid_drag_and_drag_traced_sizes_count_as_prepared_per_scene():
    app = QApplication.instance() or QApplication([])
    log, ready, frames = [], [], []
    Backend = type("Backend", (_WarmBackend,), {"log": log})
    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append(revision))
    worker.motion_ready.connect(lambda revision, size: ready.append((revision, size)))
    # A new scene arrives mid-drag: its motion frame is traced...
    worker.submit(1, SimpleNamespace(camera="drag-1"), "drag-1", (20, 15), 1, True,
                  motion=True, warm_size=(28, 21))
    worker.start()
    try:
        assert _wait(app, lambda: 1 in frames)
        # ...but nothing is prepared between drag frames.
        time.sleep(.3)
        assert log == [] and ready == []
        # A second drag frame at that size: it is recorded, so it is ready.
        worker.submit(2, None, "drag-2", (20, 15), 1, True, motion=True, warm_size=(28, 21))
        assert _wait(app, lambda: ready == [(1, (20, 15))])
        # At rest the adapted size is prepared (once the still view has samples).
        # The first still size starts a new preparation epoch.
        worker.submit(3, None, "rest", (40, 30), 4, True, warm_size=(28, 21))
        assert _wait(app, lambda: ready == [(1, (20, 15)), (3, (28, 21))])
        assert [entry[1] for entry in log if entry[0] == "prewarm"] == [(28, 21)]
        # A new scene builds a new tracer: its sizes are prepared again and
        # reported with the revision that carried the scene.
        worker.submit(4, SimpleNamespace(camera="rest"), "rest", (40, 30), 4, True, warm_size=(28, 21))
        assert _wait(app, lambda: ready[-1] == (4, (28, 21)))
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_a_backend_that_returns_none_without_being_stopped_is_not_prewarmed_again():
    app = QApplication.instance() or QApplication([])
    calls, ready = [], []

    class Backend(_WarmBackend):
        def prewarm_motion(self, width, height, stop=None, **settings):
            calls.append((width, height))
    worker = LiveRayWorker(backend_factory=Backend)
    worker.motion_ready.connect(lambda revision, size: ready.append(size))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 8, True, warm_size=(20, 15))
    worker.start()
    try:
        assert _wait(app, lambda: ready == [(20, 15)])
        time.sleep(.2)
        assert calls == [(20, 15)]
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_motion_scale_goes_straight_to_the_wanted_step():
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    try:
        controller._motion_times = [.0008] * 3  # wants 2.0: the largest step
        controller._adapt_motion_scale()
        assert controller.motion_scale == .75
        controller._motion_times = [.2] * 3  # wants .19: the smallest step
        controller._adapt_motion_scale()
        assert controller.motion_scale == .25
        controller._motion_times = [.0016] * 3  # wants .72: .625, never past it
        controller._adapt_motion_scale()
        assert controller.motion_scale == .625
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_drags_use_only_prepared_motion_sizes():
    import layer_viewer.raytrace as raytrace
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    submitted = []
    controller.worker.submit = lambda *args, **kw: submitted.append((args, kw))
    original = (raytrace.available, raytrace.capture_camera_from_viewport, raytrace.capture_from_viewport)
    raytrace.available = lambda: True
    raytrace.capture_camera_from_viewport = lambda _: "camera"
    raytrace.capture_from_viewport = lambda _: "scene"
    try:
        size = controller._motion_size
        controller._scene_dirty = True
        controller._dispatch()  # the scene: nothing prepared yet
        args, kw = submitted[-1]
        assert args[1] == "scene" and kw["warm_size"] == size() == (100, 50)
        scene_revision = args[0]
        # Before anything is prepared the first drag records the wanted size.
        controller._dispatch(motion=True)
        assert submitted[-1][0][3] == (100, 50)
        controller._motion_ready(scene_revision, (100, 50))
        # The scale adapts: drags keep the prepared size until the new one is ready...
        controller.motion_scale = .75
        controller._dispatch(motion=True)
        assert submitted[-1][0][3] == (100, 50) and submitted[-1][1]["warm_size"] == size(.75)
        controller._motion_ready(scene_revision, size(.25))
        controller._dispatch(motion=True)
        assert submitted[-1][0][3] == (100, 50)  # the nearest prepared step
        # ...and use it once it is.
        controller._motion_ready(scene_revision, size(.75))
        controller._dispatch(motion=True)
        assert submitted[-1][0][3] == size(.75)
        # A new scene forgets the prepared sizes; a late report from the old
        # tracer is ignored.
        controller._revision += 1
        controller._scene_dirty = True
        controller._dispatch()
        controller._motion_ready(scene_revision, size(.75))
        controller._dispatch(motion=True)
        assert controller._ready_motion_sizes == set() and submitted[-1][0][3] == size(.75)
        controller._motion_ready(controller._ready_from, size(.5))
        assert controller._ready_motion_sizes == {size(.5)}
    finally:
        raytrace.available, raytrace.capture_camera_from_viewport, raytrace.capture_from_viewport = original
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_a_resize_prepares_the_new_motion_size_early():
    from layer_viewer import live_raytrace
    app = QApplication.instance() or QApplication([])
    log, ready = [], []
    Backend = type("Backend", (_WarmBackend,), {"log": log})
    worker = LiveRayWorker(backend_factory=Backend)
    epochs = []
    worker.motion_ready.connect(lambda epoch, size: (ready.append(size), epochs.append(epoch)))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 64, True, warm_size=(20, 15))
    worker.start()
    try:
        assert _wait(app, lambda: ready == [(20, 15)])
        # The window grows: its motion size is prepared as soon as the still
        # view shows its first samples, not only once it has refined fully.
        worker.submit(2, None, "start", (80, 60), 64, True, warm_size=(40, 30))
        assert _wait(app, lambda: ready == [(20, 15), (40, 30)])
        assert epochs == [1, 2]
        prewarms = [entry[1:] for entry in log if entry[0] == "prewarm"]
        assert prewarms[-1] == ((40, 30), live_raytrace.FIRST_PREWARM_SAMPLES)
        # Back at the first size its slot is asked again (it may be evicted).
        worker.submit(3, None, "start", (40, 30), 64, True, warm_size=(20, 15))
        assert _wait(app, lambda: len(ready) == 3 and ready[-1] == (20, 15))
        prewarms = [entry[1:] for entry in log if entry[0] == "prewarm"]
        assert prewarms[-1] == ((20, 15), live_raytrace.FIRST_PREWARM_SAMPLES)
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_a_projection_change_prepares_the_motion_size_again():
    from layer_viewer import live_raytrace
    app = QApplication.instance() or QApplication([])
    log, ready = [], []
    Backend = type("Backend", (_WarmBackend,), {"log": log})
    worker = LiveRayWorker(backend_factory=Backend)
    epochs = []
    worker.motion_ready.connect(lambda epoch, size: (ready.append(size), epochs.append(epoch)))
    perspective = SimpleNamespace(parallel_projection=False)
    parallel = SimpleNamespace(parallel_projection=True)
    worker.submit(1, SimpleNamespace(camera=perspective), perspective, (40, 30), 64, True,
                  warm_size=(20, 15))
    worker.start()
    try:
        assert _wait(app, lambda: ready == [(20, 15)])
        worker.submit(2, None, parallel, (40, 30), 64, True, warm_size=(20, 15))
        assert _wait(app, lambda: ready == [(20, 15)] * 2)
        # Tagged with the epoch the projection change started, not the scene's.
        assert epochs == [1, 2]
        prewarms = [entry[1:] for entry in log if entry[0] == "prewarm"]
        assert prewarms == [((20, 15), live_raytrace.FIRST_PREWARM_SAMPLES)] * 2
        # The same projection again (the view only moved): nothing to prepare.
        worker.submit(3, None, SimpleNamespace(parallel_projection=True, moved=True), (40, 30), 4,
                      True, warm_size=(20, 15))
        time.sleep(.3)
        assert len(ready) == 2
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


class _PlainBackend(_WarmBackend):
    """A backend that cannot prepare motion sizes (no prewarm_motion)."""

    def __getattribute__(self, name):
        if name == "prewarm_motion":
            raise AttributeError(name)
        return super().__getattribute__(name)


def test_a_backend_without_prewarm_reports_its_sizes_ready_at_once():
    app = QApplication.instance() or QApplication([])
    ready = []
    assert not hasattr(_PlainBackend(None, 1, 1, None), "prewarm_motion")
    worker = LiveRayWorker(backend_factory=_PlainBackend)
    worker.motion_ready.connect(lambda revision, size: ready.append(size))
    worker.submit(1, SimpleNamespace(camera="start"), "start", (40, 30), 64, True, warm_size=(20, 15))
    worker.start()
    try:
        assert _wait(app, lambda: ready == [(20, 15)])
        # After a motion-scale change the new size is ready too, so the next
        # drag uses it (it records on that drag, as it always did).
        worker.submit(2, None, "moved", (40, 30), 64, True, warm_size=(28, 21))
        assert _wait(app, lambda: ready == [(20, 15), (28, 21)])
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_only_traced_drag_frames_make_a_size_ready():
    app = QApplication.instance() or QApplication([])
    ready, frames = [], []
    worker = LiveRayWorker(backend_factory=_PlainBackend)
    worker.frame.connect(lambda revision, pixels, info: frames.append(revision))
    worker.motion_ready.connect(lambda revision, size: ready.append(size))
    worker.submit(1, SimpleNamespace(camera="a"), "a", (20, 15), 1, True, motion=True)
    worker.start()
    try:
        assert _wait(app, lambda: 1 in frames)
        # The same camera and size again only redisplays: nothing recorded.
        worker.submit(2, None, "a", (20, 15), 1, True, motion=True)
        assert _wait(app, lambda: 2 in frames)
        time.sleep(.1)
        assert ready == []
        worker.submit(3, None, "b", (20, 15), 1, True, motion=True)
        assert _wait(app, lambda: ready == [(20, 15)])
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_a_tracer_slot_decides_when_a_drag_traced_size_is_ready():
    app = QApplication.instance() or QApplication([])
    ready, frames = [], []

    class Backend(_PlainBackend):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self._active_slot = {}

        def display_image(self, **settings):
            # Here the slot is prepared only on the third traced frame.
            if len(frames) >= 2:
                self._active_slot["prepared"] = True
            return super().display_image(**settings)
    worker = LiveRayWorker(backend_factory=Backend)
    worker.frame.connect(lambda revision, pixels, info: frames.append(revision))
    worker.motion_ready.connect(lambda revision, size: ready.append(size))
    worker.submit(1, SimpleNamespace(camera="a"), "a", (20, 15), 1, True, motion=True)
    worker.start()
    try:
        assert _wait(app, lambda: 1 in frames)
        worker.submit(2, None, "b", (20, 15), 1, True, motion=True)
        assert _wait(app, lambda: 2 in frames)
        time.sleep(.1)
        assert ready == []  # two traced frames, but the slot is not prepared yet
        worker.submit(3, None, "c", (20, 15), 1, True, motion=True)
        assert _wait(app, lambda: ready == [(20, 15)])
    finally:
        worker.stop()
        assert worker.wait(3000)
        app.processEvents()


def test_resize_and_projection_change_forget_the_prepared_motion_sizes():
    from qtpy.QtCore import QSize
    from qtpy.QtGui import QResizeEvent
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    try:
        controller._ready_motion_sizes = {(100, 50)}
        controller.eventFilter(viewport.plotter.interactor, QResizeEvent(QSize(300, 200), QSize(200, 100)))
        assert controller._ready_motion_sizes == set()

        def camera(parallel, x=0.):
            return SimpleNamespace(position=(x, 0, 1), focal_point=(0, 0, 0), up=(0, 1, 0),
                                   GetParallelProjection=lambda: parallel,
                                   GetParallelScale=lambda: 1., GetViewAngle=lambda: 30.)
        viewport.plotter.camera = camera(False)
        controller.camera_changed()
        controller._ready_motion_sizes = {(100, 50)}
        viewport.plotter.camera = camera(False, 1.)  # orbiting keeps them
        controller.camera_changed()
        assert controller._ready_motion_sizes == {(100, 50)}
        viewport.plotter.camera = camera(True, 1.)
        controller.camera_changed()
        assert controller._ready_motion_sizes == set()
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_readiness_queued_before_a_resize_or_projection_change_is_dropped():
    from qtpy.QtCore import QSize
    from qtpy.QtGui import QResizeEvent
    app = QApplication.instance() or QApplication([])
    controller, viewport = _controller()
    try:
        def camera(parallel):
            return SimpleNamespace(position=(0, 0, 1), focal_point=(0, 0, 0), up=(0, 1, 0),
                                   GetParallelProjection=lambda: parallel,
                                   GetParallelScale=lambda: 1., GetViewAngle=lambda: 30.)
        viewport.plotter.camera = camera(False)
        controller.camera_changed()
        old = controller._revision
        controller._ready_from = old
        controller._motion_ready(old, (100, 50))
        assert controller._ready_motion_sizes == {(100, 50)}

        # A prewarm for the old projection finishes after the toggle.
        viewport.plotter.camera = camera(True)
        controller.camera_changed()
        controller._motion_ready(old, (100, 50))
        assert controller._ready_motion_sizes == set()
        # The worker's new epoch is the next submit's revision.
        controller._motion_ready(controller._revision, (100, 50))
        assert controller._ready_motion_sizes == {(100, 50)}

        old = controller._revision
        controller.eventFilter(viewport.plotter.interactor, QResizeEvent(QSize(300, 200), QSize(200, 100)))
        controller._motion_ready(old, (100, 50))
        assert controller._ready_motion_sizes == set()
        controller._motion_ready(controller._revision, (100, 50))
        assert controller._ready_motion_sizes == {(100, 50)}
    finally:
        controller.shutdown()
        viewport.deleteLater()
        app.processEvents()


def test_turning_off_keeps_the_tracer_until_it_stays_off():
    """Re-enabling reuses the scene and kernels; the GPU is freed only later."""
    QApplication.instance() or QApplication([])
    controller, _viewport = _controller()
    calls = []
    controller.worker = SimpleNamespace(isInterruptionRequested=lambda: False,
                                        pause=lambda: calls.append("pause"),
                                        isRunning=lambda: True, stop=lambda: calls.append("stop"),
                                        submit=lambda *args, **kw: None)
    controller.set_enabled(False)
    assert calls == ["pause"] and controller._release_timer.isActive()
    controller._ready_motion_sizes = {(80, 40)}
    controller.set_enabled(True)
    # Same window and projection: the prepared motion sizes stay usable.
    assert not controller._release_timer.isActive() and controller._ready_motion_sizes == {(80, 40)}
    controller.set_enabled(False)
    assert "stop" not in calls  # paused (re-enable's invalidate pauses too), never destroyed
    controller._release_timer.timeout.emit()
    assert calls[-1] == "stop" and calls.count("stop") == 1
    controller._failed("boom")  # a failed tracer is stopped, never kept
    assert calls[-1] == "stop"
