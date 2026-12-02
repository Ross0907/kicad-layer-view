"""Read footprint STEP/VRML models, cache their meshes, and place them like KiCad.

Model files are read only. The optional OpenCascade reader is imported lazily;
the board can already be displayed while this module loads its components.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
from itertools import chain
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import tempfile
import time
import uuid
import zipfile

import numpy as np

from .model import Model3D


@dataclass(frozen=True)
class ModelMesh:
    points: np.ndarray
    triangles: np.ndarray
    color: tuple[float, float, float]
    opacity: float = 1.0
    metallic: float = 0.0
    roughness: float = .48
    # "pnp_cap": a thin pick-and-place cover plate on top of the part. Vendor
    # connector models often ship one; the assembled board never has it.
    role: str = ""


log = logging.getLogger(__name__)
_MEMORY = OrderedDict()
_LOCK = threading.RLock()
_CACHE_VERSION = "component-step-vrml-5-pnp-caps"
# Assembled parts carry display colors: bump when their classification changes
# (raw per-model caches stay valid).
_ASSEMBLY_VERSION = "pnp-caps-1"


def component_surface(color, opacity=1.0, *, name="", specular=None, specular_power=None):
    """Map CAD appearances to separate metal and insulating surface finishes.

    VRML material names and highlights carry useful intent. STEP commonly only
    stores RGB, so its bright neutral pin and warm gold colors need a conservative
    appearance heuristic, like pcb2blender. This is not manufacturing metadata:
    saturated bodies, dark epoxy, white ceramics and transparent parts stay
    dielectric, and the original color is never replaced.
    """
    tokens = set(re.findall(r"[A-Z]+", name.upper()))
    metal_names = {"PIN", "MET", "METAL", "GOLD", "SILVER", "TIN", "COPPER",
                   "LEAD", "CONTACT", "TERMINAL", "SHIELD", "PLATED"}
    insulator_names = {"PLASTIC", "EPOXY", "CERAMIC", "GLASS", "RUBBER", "BODY"}
    r, g, b = map(float, color)
    high, low = max(color), min(color)
    # A broad "near white" range incorrectly made warm ivory ceramic bodies
    # conductive. Keep the color-only inference close to neutral plated metal.
    neutral_tolerance = .06 if specular is None else .105
    # pcb2blender treats any near-neutral, not dark color as metal; plated
    # connector shells (BNC, USB, shields) are mid greys around 0.5.
    neutral = .42 <= high <= .94 and high - low <= neutral_tolerance
    # STEP exporters also use a slightly blue silver finish for lids and pins.
    # Limit this fallback to bright, weakly tinted surfaces without authored
    # specular metadata; saturated blue bodies and warm ceramics stay dielectric.
    cool_silver = (specular is None and .7 <= r <= g <= b <= .94
                   and b - r <= .16 and g - r <= .06)
    gold = r >= .64 and .64 <= g / max(r, 1e-6) <= .94 and b < g * .8 and r - b >= .22
    # A VRML author explicitly assigning no highlight is describing a matte
    # material, even when its diffuse RGB resembles a metal finish.
    reflective = specular is None or max(specular) >= .18
    metal = (opacity >= .95 and not tokens.intersection(insulator_names)
             and (bool(tokens.intersection(metal_names))
                  or ((neutral or cool_silver or gold) and reflective)))
    roughness = .26 if metal else .48
    if specular_power is not None and specular is not None and max(specular) > .01:
        roughness = max(.18, min(.65, math.sqrt(2.0 / (float(specular_power) + 2.0))))
    return (1.0 if metal else 0.0), roughness


# Connectors whose grey part is a stamped, plated steel shell (USB, HDMI,
# DisplayPort, RJ45 jacks, SD/SIM sockets, shields). KiCad draws the USB-C
# shell a dark 0.30 grey, below the colour-only metal threshold, so it looked
# like matte plastic. Only multi-part models qualify: their black insulator
# and gold contacts stay as they are.
# Names as KiCad's libraries write them (USB_C_Receptacle_*, USB_Micro-B_*,
# HDMI_A_*, RJ45_*, microSD_*); USB chips (USB3320C, TUSB320) never match.
_METAL_SHELL_MODEL = re.compile(
    r"^(usb[_-]|hdmi|displayport|dp[_-]|rj45|8p8c|micro_?sd|sd[_-]|sim[_-])|receptacle|shield|magjack",
    re.IGNORECASE)
# A brushed stainless/nickel shell: shinier than plastic, softer than polished
# pins. Its sRGB swatch decodes to a ~0.57 reflectance (stainless steel);
# KiCad's dark 0.30 grey taken as reflectance read as dull gunmetal.
SHELL_ROUGHNESS = .32
SHELL_COLOR = (.78, .79, .80)


_CONNECTOR_REFERENCE = re.compile(r"^(J|P|CN|CON|XS|XP)\d", re.IGNORECASE)


def _is_connector(footprint):
    """Connectors by reference designator (J1, P3, CN2); never crystals (Y, X)."""
    return bool(_CONNECTOR_REFERENCE.match(str(getattr(footprint, "reference", "") or "")))


def _metal_shell_model(path):
    return bool(_METAL_SHELL_MODEL.search(Path(str(path)).stem))


def _shell_grey(color, opacity=1.):
    """A neutral, not near-black grey: a shell's plated steel in such models."""
    high, low = max(color[:3]), min(color[:3])
    return opacity >= .95 and .25 <= high <= .94 and high - low <= .06


# Hue (degrees) dividing copper from gold/brass. Copper swatches sit at about
# 18-29 degrees (windings, #B87333), gold and brass at 38-50 (KiCad PIN-02 is
# 40, the Würth WR-SMA body 39.5). A green/red ratio alone misread saturated
# amber golds such as the Würth SMA (g/r 0.73) as copper.
COPPER_GOLD_HUE = 31.


def _warm_hue(color):
    """Hue in degrees of a warm (red >= green >= blue) color, else None."""
    r, g, b = map(float, color[:3])
    if not r >= g >= b or r - b <= 1e-6:
        return None
    return 60. * (g - b) / (r - b)


def _is_gold(color):
    """Gold or brass: a bright warm metal at a yellow hue (KiCad PIN-02 gold)."""
    r, g, b = map(float, color[:3])
    hue = _warm_hue(color)
    return (hue is not None and hue >= COPPER_GOLD_HUE and r >= .64 and g / max(r, 1e-6) <= .94
            and b < g * .8 and r - b >= .22)


def _is_copper(color):
    """Copper: a redder warm metal (wire, windings), below the gold hue."""
    r, g, b = map(float, color[:3])
    hue = _warm_hue(color)
    return (hue is not None and hue < COPPER_GOLD_HUE and r >= .45 and g / max(r, 1e-6) >= .4
            and b <= g * .9 and r - b >= .2)


def metal_display_color(color):
    """Display color of a metal model part, as pcb2blender renders it.

    KiCad library material colors (PIN-01 tin, PIN-02 gold, MET-*) were
    authored as linear reflectance; shown as sRGB they read as dull paint.
    Gold/brass parts (SMA bodies, gold pins) keep the plated gold of the board
    finish: the sRGB lift turned them pale cream, which reads as silver once
    lit as metal.
    """
    if _is_gold(color):
        from .finishes import GOLD_PART_COLOR
        return tuple(float(v) for v in GOLD_PART_COLOR)
    if _is_copper(color):
        from .finishes import COPPER_PART_COLOR
        return tuple(float(v) for v in COPPER_PART_COLOR)
    return tuple(float(1.055 * max(0., v) ** (1 / 2.4) - .055 if v > .0031308 else 12.92 * v)
                 for v in color[:3])


def _version_key(path):
    return tuple(int(n) for n in re.findall(r"\d+", str(path)))


def model_environment(project_dir="", environment=None):
    """KiCad configured path variables, overridden by process variables."""
    values = {}
    config = Path(os.environ.get("KICAD_CONFIG_HOME", "") or
                  Path(os.environ.get("APPDATA", Path.home() / ".config")) / "kicad")
    settings_files = sorted((path for path in config.glob("*/kicad_common.json")
                             if re.fullmatch(r"\d+(?:\.\d+)*", path.parent.name)),
                            key=_version_key, reverse=True)
    for settings in [config / "kicad_common.json", *settings_files]:
        try:
            values.update(json.loads(settings.read_text(encoding="utf-8"))
                          .get("environment", {}).get("vars", {}))
            break
        except (OSError, ValueError):
            continue
    values.update(os.environ if environment is None else environment)
    # KiCad initializes its stock variables internally, so a standalone launch
    # need not inherit them. Discover the installed libraries without editing
    # any preferences. Old-version references can use a compatible new library.
    roots = []
    base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "KiCad"
    if base.exists():
        roots.extend(sorted((path for path in base.glob("*/share/kicad/3dmodels")
                             if re.fullmatch(r"\d+(?:\.\d+)*", path.parents[2].name)),
                            key=_version_key, reverse=True))
    roots.extend(Path(p) for p in ("/usr/share/kicad/3dmodels",
                 "/Applications/KiCad/KiCad.app/Contents/SharedSupport/3dmodels") if Path(p).is_dir())
    if roots:
        for major in range(6, 21):
            values.setdefault(f"KICAD{major}_3DMODEL_DIR", str(roots[0]))
        values.setdefault("KISYS3DMOD", str(roots[0]))
    values["KIPRJMOD"] = str(project_dir)
    return values


def resolve_model_path(filename, project_dir="", environment=None):
    from . import embedded_models
    if embedded_models.is_embedded(filename):
        # KiCad 9+ stores these inside the board file itself.
        return embedded_models.extract(filename, project_dir)
    values = model_environment(project_dir) if environment is None else environment
    value = str(filename)
    # Resolve nested user aliases, bounded for cyclic definitions.
    for _ in range(8):
        expanded = re.sub(r"\$\{([^}]+)\}|\$\(([^)]+)\)|%([^%]+)%",
                          lambda match: str(values.get(next(g for g in match.groups() if g), match[0])), value)
        if expanded == value:
            break
        value = expanded
    path = Path(value.replace("\\", "/")).expanduser()
    candidates = [path]
    if not path.is_absolute():
        # FILENAME_RESOLVER::ResolvePath: a relative name is tried in the
        # project directory, then (legacy behavior) in the versioned
        # ${KICADn_3DMODEL_DIR}. Footprints often store a bare "part.stp".
        candidates = [Path(project_dir) / path]
        if not re.match(r"\s*(?:\$\{|\$\(|%)", str(filename)):
            versioned = sorted((key for key in values if re.fullmatch(r"KICAD\d+_3DMODEL_DIR", key)),
                               key=lambda key: int(re.sub(r"\D", "", key)), reverse=True)
            for key in [*versioned, "KISYS3DMOD"]:
                if values.get(key):
                    candidates.append(Path(str(values[key]).replace("\\", "/")) / path)
                    break
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    # KiCad's current libraries replaced WRL with STEP. Respect the requested
    # model when it exists; use its same-name counterpart only when missing.
    alternatives = {".wrl": (".step", ".stp"), ".step": (".wrl",), ".stp": (".wrl",)}
    for candidate in candidates:
        for suffix in alternatives.get(candidate.suffix.lower(), ()):
            alternate = candidate.with_suffix(suffix)
            if alternate.is_file():
                return alternate.resolve()
    return None


def _rotation(axis, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.eye(4)
    a, b = ((1, 2), (2, 0), (0, 1))[axis]
    matrix[a, a] = matrix[b, b] = c
    matrix[a, b], matrix[b, a] = -s, s
    return matrix


def model_transform(footprint, model: Model3D, board_thickness_mm):
    """Match BOARD_ADAPTER::GetFootprintMatrix and CalcModelMatrix.

    KiCad model rotations have the opposite sign to footprint rotation; WRL
    units are converted while loading, before user scale/offset are applied.
    """
    placement = np.eye(4)
    # BOARD_ADAPTER::GetFootprintZPos: top models sit on F.Paste's top face,
    # bottom models on the bare B.Cu face (KiCad's B.Paste "bottom").
    from .geometry import PASTE_THICKNESS_MM
    placement[:3, 3] = (footprint.position[0], -footprint.position[1],
                        board_thickness_mm + PASTE_THICKNESS_MM if footprint.side == "top" else 0.)
    placement = placement @ _rotation(2, footprint.angle_deg)
    if footprint.side == "bottom":
        placement = placement @ _rotation(1, 180) @ _rotation(2, 180)
    local = np.eye(4)
    local[:3, 3] = model.offset_mm
    for axis in (2, 1, 0):
        local = local @ _rotation(axis, -model.rotation_deg[axis])
    return placement @ local @ np.diag([*model.scale, 1.0])


def component_signature(snapshot):
    """A cheap key unaffected by track edits; includes changed model files."""
    environment = model_environment(snapshot.project_dir)
    files, footprints = {}, []
    for footprint in snapshot.footprints:
        if not footprint.models:
            continue
        footprints.append((footprint.id, footprint.reference, footprint.value, footprint.position, footprint.angle_deg,
                           footprint.side, getattr(footprint, "mounting", ""),
                           bool(getattr(footprint, "dnp", False)),
                           bool(getattr(footprint, "exclude_from_pos", False)),
                           [asdict(model) for model in footprint.models]))
        for model in footprint.models:
            if model.filename not in files:
                path = resolve_model_path(model.filename, snapshot.project_dir, environment)
                try:
                    stat = path.stat() if path is not None else None
                    files[model.filename] = ((str(path), stat.st_size, stat.st_mtime_ns)
                                             if stat is not None else None)
                except OSError:
                    files[model.filename] = None
    raw = json.dumps((_CACHE_VERSION, _ASSEMBLY_VERSION, snapshot.project_dir, snapshot.stackup.board_thickness_mm,
                      footprints, files),
                     separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_root():
    if os.environ.get("LAYER_VIEW_COMPONENT_CACHE_DIR"):
        return Path(os.environ["LAYER_VIEW_COMPONENT_CACHE_DIR"]).expanduser().resolve()
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "KiCadLayerViewer" / "model-cache"


def _cache_key(path, version=_CACHE_VERSION):
    stat = path.stat()
    raw = f"{version}:{path}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _read_cache(path, *, infer_surfaces=False):
    try:
        with np.load(path, allow_pickle=False) as archive:
            count = len(archive["colors"])
            result = []
            for i in range(count):
                points, triangles = archive[f"p{i}"], archive[f"t{i}"]
                if (points.ndim != 2 or points.shape[1] != 3 or triangles.ndim != 2
                        or triangles.shape[1] != 3 or not np.isfinite(points).all()
                        or triangles.min(initial=0) < 0 or triangles.max(initial=-1) >= len(points)):
                    return None
                color, opacity = tuple(archive["colors"][i]), float(archive["opacity"][i])
                if infer_surfaces:
                    metallic, roughness = component_surface(color, opacity)
                else:
                    metallic, roughness = float(archive["metallic"][i]), float(archive["roughness"][i])
                if not (0 <= metallic <= 1 and 0 <= roughness <= 1):
                    return None
                roles = archive["roles"] if "roles" in archive.files else None
                role = str(roles[i]) if roles is not None and i < len(roles) else ""
                result.append(ModelMesh(points, triangles, color, opacity, metallic, roughness, role))
            return result
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _write_cache(path, meshes):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"colors": np.array([m.color for m in meshes]),
                  "opacity": np.array([m.opacity for m in meshes]),
                  "metallic": np.array([m.metallic for m in meshes]),
                  "roughness": np.array([m.roughness for m in meshes]),
                  "roles": np.array([m.role for m in meshes], dtype="U16")}
        for i, mesh in enumerate(meshes):
            arrays[f"p{i}"], arrays[f"t{i}"] = mesh.points, mesh.triangles
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temp, path)
        now = time.time()
        for stale in path.parent.glob(".*.npz.*.tmp"):
            try:
                if now - stale.stat().st_mtime > 3600:
                    stale.unlink(missing_ok=True)
            except OSError:
                pass
        files = sorted(path.parent.glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)
        total = 0
        for i, cached in enumerate(files):
            total += cached.stat().st_size
            if i >= 256 or total > 512 * 1024 * 1024:
                cached.unlink(missing_ok=True)
    except OSError:
        pass
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def load_model(path, *, cache_dir=None):
    """Load each distinct model once; re-use material batches across footprints."""
    path = Path(path).resolve()
    key = _cache_key(path)
    with _LOCK:
        if key in _MEMORY:
            _MEMORY.move_to_end(key)
            return _MEMORY[key]
        cache_path = (Path(cache_dir) if cache_dir is not None else _cache_root()) / f"{key}.npz"
        meshes = _read_cache(cache_path)
        if meshes is None and path.suffix.lower() in (".wrl", ".vrml"):
            # VRML's colors were already correct.
            legacy = cache_path.with_name(
                f"{_cache_key(path, 'component-step-vrml-2-materials')}.npz")
            meshes = _read_cache(legacy)
            if meshes is not None:
                _write_cache(cache_path, meshes)
        if meshes is None and path.suffix.lower() in (".step", ".stp"):
            for version in ("component-step-vrml-2-materials", "component-step-vrml-1"):
                legacy = cache_path.with_name(f"{_cache_key(path, version)}.npz")
                previous = _read_cache(legacy, infer_surfaces=True)
                if previous is not None:
                    # Read only appearance metadata first. Models whose old
                    # per-face colors were correct retain their geometry; only
                    # affected material batches need tessellation again.
                    meshes = _read_step(path, previous=previous)
                    _write_cache(cache_path, meshes)
                    break
        if meshes is None:
            if path.suffix.lower() in (".step", ".stp"):
                meshes = _read_step(path)
            elif path.suffix.lower() in (".wrl", ".vrml"):
                meshes = _read_vrml(path)
            else:
                raise ValueError(f"Unsupported component model: {path.suffix}")
            if not meshes:
                raise ValueError("Model contains no displayable triangles")
            _write_cache(cache_path, meshes)
        for mesh in meshes:
            mesh.points.setflags(write=False)
            mesh.triangles.setflags(write=False)
        _MEMORY[key] = meshes
        while len(_MEMORY) > 128:
            _MEMORY.popitem(last=False)
        return meshes


def _remember(key, meshes):
    """Insert loaded meshes into the in-memory LRU (caller holds ``_LOCK``)."""
    for mesh in meshes:
        mesh.points.setflags(write=False)
        mesh.triangles.setflags(write=False)
    _MEMORY[key] = meshes
    _MEMORY.move_to_end(key)
    while len(_MEMORY) > _MEMORY_LIMIT:
        _MEMORY.popitem(last=False)


_MEMORY_LIMIT = 128
# Warm disk-cache reads (zlib inflate and NumPy validation release the GIL)
# overlap on a few threads; fewer distinct cached models are read serially.
PREFETCH_MIN_MODELS = 4
PREFETCH_WORKERS = 6


def _read_cache_quietly(cache_path):
    # Any failure (even one _read_cache does not expect) leaves the model to
    # load_model, which reports it exactly as the serial path always did.
    try:
        return _read_cache(cache_path)
    except Exception:  # noqa: BLE001
        return None


def _prefetch_cached_models(paths, progress=None):
    """Read already cached models into memory in parallel (best effort).

    Only existing disk-cache entries are read: STEP/VRML parsing, legacy-cache
    migration and cache writes stay on the serial ``load_model`` path, since
    OpenCascade readers are not thread-safe. A missing, pruned or invalid
    entry is simply left for ``load_model``, which then behaves as before.
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
    root = _cache_root()
    todo = []
    for path in dict.fromkeys(Path(p).resolve() for p in paths):
        try:
            key = _cache_key(path)
            with _LOCK:
                if key in _MEMORY:
                    _MEMORY.move_to_end(key)  # keep this board's models ahead of the batch
                    continue
            cache_path = root / f"{key}.npz"
            if cache_path.is_file():
                todo.append((key, cache_path))
        except OSError:
            continue
    todo = todo[:_MEMORY_LIMIT]  # never evict this batch's own reads
    if len(todo) < PREFETCH_MIN_MODELS:
        return 0
    check_cancel = getattr(progress, "check_cancel", None)
    pool = ThreadPoolExecutor(max_workers=min(PREFETCH_WORKERS, len(todo)), thread_name_prefix="model-read")
    results = []
    try:
        futures = [pool.submit(_read_cache_quietly, cache_path) for _, cache_path in todo]
        for future in futures:
            while True:
                try:
                    results.append(future.result(timeout=.1))
                    break
                except FuturesTimeout:
                    if check_cancel is not None:
                        check_cancel()
    finally:
        pool.shutdown(wait=len(results) == len(todo), cancel_futures=True)
    count = 0
    with _LOCK:
        # Original path order keeps the LRU recency deterministic.
        for (key, _), meshes in zip(todo, results):
            if meshes:
                _remember(key, meshes)
                count += 1
    return count


def _model_cached(path):
    key = _cache_key(path)
    with _LOCK:
        if key in _MEMORY:
            return True
    return (_cache_root() / f"{key}.npz").is_file()


def _initialize_model_worker():
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(5)
    except Exception:  # noqa: BLE001 - priority is a courtesy only
        pass


def _parse_model_worker(path):
    """Worker process: parse one model and store it in the shared disk cache."""
    load_model(path)
    return path


# Parsing a STEP file is single-threaded CPU work (OpenCascade holds the GIL);
# a board's first load of 30+ distinct models took 20 s one after another.
MIN_PARALLEL_MODELS = 3


def preload_models(paths, progress=None):
    """Parse uncached models in parallel worker processes (best effort).

    Workers write the normal disk cache, so the in-process loader afterwards
    only reads compressed arrays. Any failure leaves those models to be
    parsed in-process as before. ``LAYER_VIEW_MESH_PROCESSES=0`` disables it.
    """
    from . import mesh_pool
    missing = []
    for path in dict.fromkeys(Path(p).resolve() for p in paths):
        try:
            if path.suffix.lower() in (".step", ".stp", ".wrl", ".vrml") and not _model_cached(path):
                missing.append(path)
        except OSError:
            continue
    if len(missing) < MIN_PARALLEL_MODELS or not mesh_pool.available():
        return 0
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    missing.sort(key=lambda path: path.stat().st_size, reverse=True)  # longest first
    workers = max(2, min(len(missing), mesh_pool.process_count()))
    try:
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_initialize_model_worker)
    except Exception:  # noqa: BLE001 - parse in-process instead
        log.warning("Model worker processes unavailable", exc_info=True)
        return 0
    done_count = 0
    try:
        pending = {executor.submit(_parse_model_worker, str(path)) for path in missing}
        while pending:
            if progress is not None and hasattr(progress, "check_cancel"):
                progress.check_cancel()
            finished, pending = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
            for future in finished:
                if future.exception() is None:
                    done_count += 1
            if finished and progress is not None and hasattr(progress, "info"):
                progress.info(f"Loading 3D models · {done_count}/{len(missing)} parsed in parallel")
    finally:
        processes = list((getattr(executor, "_processes", None) or {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        if pending:
            for process in processes:  # cancelled: do not leave OpenCascade busy
                try:
                    process.terminate()
                except Exception:  # noqa: BLE001
                    pass
    return done_count


def _vrml_material_appearances(source):
    """Expose VRML named materials through VTK's supported DEF Appearance.

    vtkVRMLImporter stores Appearance DEFs, but ignores Material DEFs. Expand
    material USE nodes and wrap each material in a named Appearance in memory,
    so its actual color and surface name survive without touching the model.
    https://github.com/Kitware/VTK/blob/master/IO/Import/vtkVRMLImporter.cxx
    """
    source = re.sub(r'"(?:\\.|[^"\\])*"|#[^\n]*',
                    lambda match: match[0] if match[0].startswith('"') else "", source)
    definitions = dict(re.findall(r"\bDEF\s+([^\s{}]+)\s+Material\s*\{([^{}]*)\}", source))
    names = {}

    def appearance(name, body):
        alias = f"LayerViewMaterial{len(names)}"
        names[alias] = (name, bool(re.search(r"\bspecularColor\b", body)))
        return f"appearance DEF {alias} Appearance {{ material Material {{{body}}}"

    source = re.sub(r"\bappearance\s+Appearance\s*\{\s*material\s+"
                    r"(?:DEF\s+([^\s{}]+)\s+)?Material\s*\{([^{}]*)\}",
                    lambda match: appearance(match[1] or "", match[2]), source)
    source = re.sub(r"\bappearance\s+Appearance\s*\{\s*material\s+USE\s+([^\s{}]+)",
                    lambda match: appearance(match[1], definitions[match[1]])
                    if match[1] in definitions else match[0], source)
    return ("#VRML V2.0 utf8\n" + source).encode("utf-8"), names


def _read_vrml(path):
    import pyvista as pv
    from vtkmodules.vtkIOImport import vtkVRMLImporter
    from vtkmodules.vtkRenderingCore import vtkRenderWindow
    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    importer = vtkVRMLImporter()
    importer.SetRenderWindow(window)
    source, names = _vrml_material_appearances(path.read_text(encoding="utf-8", errors="replace"))
    # vtkVRMLImporter still requires a filename despite inheriting SetStream.
    # The normalized copy is private and disposable; the source stays read-only.
    with tempfile.TemporaryDirectory(prefix="layer-view-vrml-") as temporary:
        normalized = Path(temporary) / path.name
        normalized.write_bytes(source)
        importer.SetFileName(str(normalized))
        importer.Update()
    material_names = {}
    for alias, material in names.items():
        prop = importer.GetVRMLDEFObject(alias)
        if prop is not None:
            material_names[prop.GetAddressAsString("")] = material
    actors = importer.GetRenderer().GetActors()
    actors.InitTraversal()
    result = []
    for _ in range(actors.GetNumberOfItems()):
        actor = actors.GetNextActor()
        mapper = actor.GetMapper()
        mapper.Update()
        mesh = pv.wrap(mapper.GetInput())
        if not isinstance(mesh, pv.PolyData):
            mesh = mesh.extract_surface(algorithm="dataset_surface")
        mesh = mesh.triangulate()
        matrix = np.array([[actor.GetMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
        points = (mesh.points @ matrix[:3, :3].T + matrix[:3, 3]) * 2.54
        prop = actor.GetProperty()
        color, opacity = tuple(prop.GetDiffuseColor()), prop.GetOpacity()
        # VTK copies VRML specularColor and shininess directly but leaves its
        # separate Phong specular coefficient at zero. Do not multiply by it.
        name, has_specular = material_names.get(prop.GetAddressAsString(""), ("", True))
        specular = tuple(prop.GetSpecularColor()) if has_specular else (0., 0., 0.)
        metallic, roughness = component_surface(color, opacity,
            name=name, specular=specular,
            specular_power=128 * prop.GetSpecularPower())
        result.append(ModelMesh(np.asarray(points, dtype=np.float32),
                                mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int32),
                                color, opacity, metallic, roughness))
    window.Finalize()
    return result


def _read_step(path, *, previous=None):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Quantity import Quantity_ColorRGBA, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Iterator
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorSurf, XCAFDoc_ColorGen

    document = TDocStd_Document(TCollection_ExtendedString("Layer View components"))
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(document):
        raise ValueError("OpenCascade could not read STEP model")
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(document.Main())
    groups = {}
    entries = []

    def color_for(item, default):
        color = Quantity_ColorRGBA()
        getter = colors.GetColor_s if isinstance(item, TDF_Label) else colors.GetColor
        for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if getter(item, kind, color):
                return (*color.GetRGB().Values(Quantity_TOC_sRGB), color.Alpha())
        return default

    def location_matrix(location):
        transform = location.Transformation()
        matrix = np.eye(4)
        for i in range(3):
            for j in range(4):
                matrix[i, j] = transform.Value(i + 1, j + 1)
        return matrix

    def collect_faces(shape, transform, inherited, depth=0, role=""):
        if depth > 128:
            raise ValueError("STEP subshape nesting exceeds 128")
        if not role and shape.ShapeType() == TopAbs_SOLID and any(shape.IsSame(cap) for cap in caps):
            role = PNP_CAP
        # CAD exporters commonly attach the body, lid and terminal colors to
        # solids or shells, rather than each face. Walking directly to faces
        # discarded these appearances and painted entire parts in a root color.
        color = color_for(shape, inherited)
        if shape.ShapeType() != TopAbs_FACE:
            children = TopoDS_Iterator(shape)
            while children.More():
                collect_faces(children.Value(), transform, color, depth + 1, role)
                children.Next()
            return
        face = TopoDS.Face_s(shape)
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None:
            return
        # OCP has no bulk node/triangle access; fromiter avoids a list of tuples.
        node, triangle = triangulation.Node, triangulation.Triangle
        count, faces = triangulation.NbNodes(), triangulation.NbTriangles()
        points = np.fromiter(chain.from_iterable(node(i).Coord() for i in range(1, count + 1)),
                             dtype=float, count=3 * count).reshape(count, 3)
        triangles = np.fromiter(chain.from_iterable(triangle(i).Get() for i in range(1, faces + 1)),
                                dtype=np.int32, count=3 * faces).reshape(faces, 3) - 1
        if face.Orientation() == TopAbs_REVERSED:
            triangles = triangles[:, [0, 2, 1]]
        material = tuple(round(value, 6) for value in color) + (role,)
        if location.IsIdentity():
            # Most faces carry no own location: transform them per entry, at once.
            pending.setdefault(material, []).append((points, triangles))
            return
        matrix = transform @ location_matrix(location)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        groups.setdefault(material, []).append((points, triangles))

    def changed_face_colors(shape, inherited, root_color, depth=0):
        if depth > 128:
            raise ValueError("STEP subshape nesting exceeds 128")
        color = color_for(shape, inherited)
        if shape.ShapeType() == TopAbs_FACE:
            previous_color = color_for(shape, root_color)
            return any(round(a, 6) != round(b, 6) for a, b in zip(color, previous_color))
        children = TopoDS_Iterator(shape)
        while children.More():
            if changed_face_colors(children.Value(), color, root_color, depth + 1):
                return True
            children.Next()
        return False

    def walk(label, transform, inherited=(.45, .45, .48, 1.0), depth=0):
        if depth > 64:
            raise ValueError("STEP assembly nesting exceeds 64")
        color = color_for(label, inherited)
        if shapes.IsReference_s(label):
            referred = TDF_Label()
            shapes.GetReferredShape_s(label, referred)
            walk(referred, transform @ location_matrix(shapes.GetLocation_s(label)), color, depth + 1)
            return
        if shapes.IsAssembly_s(label):
            children = TDF_LabelSequence()
            shapes.GetComponents_s(label, children)
            for i in range(1, children.Length() + 1):
                walk(children.Value(i), transform, color, depth + 1)
            return
        shape = shapes.GetShape_s(label)
        if shape.IsNull():
            return
        entries.append((shape, transform, color))

    roots = TDF_LabelSequence()
    shapes.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), np.eye(4))
    if previous is not None and entries and not any(
            changed_face_colors(shape, color, color) for shape, _, color in entries):
        return previous
    # Absolute 10 um surface tolerance, 0.2 rad angular tolerance. This is
    # independent of viewport resolution and never decimates model faces.
    # One compound lets OpenCascade tessellate all faces in parallel; meshing
    # each of thousands of small shapes separately ran on one core.
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    for shape, _, _ in entries:
        builder.Add(compound, shape)
    BRepMesh_IncrementalMesh(compound, .01, False, .2, True)
    caps = _pnp_cap_solids(entries)
    for shape, transform, color in entries:
        pending = {}
        collect_faces(shape, transform, color)
        for material, chunks in pending.items():
            points, triangles = _merge_arrays(chunks, dtype=float)
            groups.setdefault(material, []).append(
                (points @ transform[:3, :3].T + transform[:3, 3], triangles))
    result = []
    for material, chunks in groups.items():
        points, triangles = _merge_arrays(chunks)
        metallic, roughness = component_surface(material[:3], material[3])
        result.append(ModelMesh(points, triangles, material[:3], material[3], metallic, roughness,
                                material[4]))
    return result


PNP_CAP = "pnp_cap"
# A pick-and-place cap: a plate at most this thick (mm), at least this wide in
# both other directions, lying on the outside of the rest of the model.
PNP_CAP_MAX_THICKNESS = .25
PNP_CAP_MIN_WIDTH = 1.
PNP_CAP_CONTACT = .05
PNP_CAP_MIN_OVERLAP = .7


def _is_pnp_cap(cap, rest):
    """``cap`` and ``rest`` are (lo, hi) world boxes; True for a cover plate on ``rest``."""
    lo, hi = cap
    size = hi - lo
    axis = int(np.argmin(size))
    others = [i for i in range(3) if i != axis]
    if size[axis] > PNP_CAP_MAX_THICKNESS or min(size[others]) < PNP_CAP_MIN_WIDTH:
        return False
    rest_lo, rest_hi = rest
    # Mostly over the body's outline (caps may overhang a little), and resting
    # on one of its faces.
    overlap = 1.
    for i in others:
        overlap *= max(0., min(hi[i], rest_hi[i]) - max(lo[i], rest_lo[i])) / size[i]
    inside = overlap >= PNP_CAP_MIN_OVERLAP
    on_face = (abs(lo[axis] - rest_hi[axis]) <= PNP_CAP_CONTACT
               or abs(hi[axis] - rest_lo[axis]) <= PNP_CAP_CONTACT)
    return inside and on_face


def _pnp_cap_solids(entries):
    """Solids of a STEP model that are pick-and-place cover plates (see _is_pnp_cap)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    solids = []
    for shape, transform, _ in entries:
        explorer = TopExp_Explorer(shape, TopAbs_SOLID)
        while explorer.More():
            solid = explorer.Current()
            box = Bnd_Box()
            BRepBndLib.Add_s(solid, box, True)
            if not box.IsVoid():
                x0, y0, z0, x1, y1, z1 = box.Get()
                corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
                world = corners @ transform[:3, :3].T + transform[:3, 3]
                solids.append((solid, world.min(axis=0), world.max(axis=0)))
            explorer.Next()
    if len(solids) < 2:
        return []
    caps = []
    for index, (solid, lo, hi) in enumerate(solids):
        others = [(o_lo, o_hi) for j, (_, o_lo, o_hi) in enumerate(solids) if j != index]
        rest = (np.min([o[0] for o in others], axis=0), np.max([o[1] for o in others], axis=0))
        if _is_pnp_cap((lo, hi), rest):
            caps.append(solid)
    return caps


def _merge_arrays(chunks, dtype=np.float32):
    count = 0
    vertices, indices = [], []
    for points, triangles in chunks:
        vertices.append(points)
        indices.append(triangles + count)
        count += len(points)
    return np.concatenate(vertices).astype(dtype), np.concatenate(indices).astype(np.int32)


def led_lens(footprint, model, mesh):
    """Conservative opt-in emitter candidate; never light a diode's metal pins.

    CAD colors do not encode electrical state. Identify LED packages explicitly
    by their model/value, then select bright or translucent insulating optics.
    The viewer's LED switch still starts off; this is an appearance preview.
    """
    # Project/cache directory names describe storage, not the component. An
    # ordinary diode inside a project called "LED board" must stay unlit.
    filename = Path(str(model.filename).replace("\\", "/")).name
    description = f"{footprint.value} {filename}"
    is_led = bool(re.search(r"(?:^|[^A-Z])LED(?:[^A-Z]|$)", description.upper()))
    return bool(is_led and mesh.metallic < .5 and
                (mesh.opacity < .95 or max(mesh.color) >= .55))


def build_component_parts(snapshot, slot_count, progress=None):
    """Return (material-batched SceneParts, warnings), safe on a load worker."""
    import pyvista as pv
    from .geometry import ScenePart
    environment = model_environment(snapshot.project_dir)
    groups, warnings = {}, []
    resolved, loaded = {}, {}
    for footprint in snapshot.footprints:
        for model in footprint.models:
            if model.visible and model.opacity > 0 and model.filename not in resolved:
                resolved[model.filename] = resolve_model_path(model.filename, snapshot.project_dir, environment)
    preload_models([path for path in resolved.values() if path is not None], progress)
    _prefetch_cached_models([path for path in resolved.values() if path is not None], progress)
    for footprint in snapshot.footprints:
        if progress is not None and hasattr(progress, "check_cancel"):
            progress.check_cancel()
        for model in footprint.models:
            if not model.visible or model.opacity <= 0:
                continue
            if model.filename not in resolved:
                resolved[model.filename] = resolve_model_path(model.filename, snapshot.project_dir, environment)
            path = resolved[model.filename]
            if path is None:
                warning = f"3D model missing: {model.filename}"
                if warning not in warnings:
                    warnings.append(warning)
                continue
            if path not in loaded:
                if progress is not None and hasattr(progress, "info"):
                    progress.info(f"Loading component model {path.name}")
                try:
                    loaded[path] = load_model(path)
                except Exception as exc:
                    loaded[path] = []
                    warnings.append(f"3D model {path.name}: {exc}")
            transform = model_transform(footprint, model, snapshot.stackup.board_thickness_mm)
            model_class = (footprint.side, getattr(footprint, "mounting", ""),
                           bool(getattr(footprint, "dnp", False)),
                           bool(getattr(footprint, "exclude_from_pos", False)))
            meshes = loaded[path]
            shelled = len(meshes) > 1 and _metal_shell_model(path)
            connector = _is_connector(footprint)
            for mesh in meshes:
                if connector and getattr(mesh, "role", "") == PNP_CAP:
                    continue  # the pick-and-place cap is removed after assembly
                metallic, roughness, color = mesh.metallic, mesh.roughness, None
                if len(meshes) == 1 and metallic >= .5 and not _is_gold(mesh.color):
                    # A one-color model (a whole module or a placeholder export)
                    # carries no material intent; a grey body is not plated metal.
                    metallic, roughness = 0., .48
                elif shelled and metallic < .5 and _shell_grey(mesh.color, mesh.opacity):
                    metallic, roughness = 1., SHELL_ROUGHNESS
                    color = SHELL_COLOR
                if color is None:
                    color = metal_display_color(mesh.color) if metallic >= .5 else mesh.color
                material = (model_class, color, round(mesh.opacity * model.opacity, 6),
                            metallic, roughness, led_lens(footprint, model, mesh))
                points = mesh.points @ transform[:3, :3].T + transform[:3, 3]
                triangles = mesh.triangles
                if np.linalg.det(transform[:3, :3]) < 0:
                    triangles = triangles[:, [0, 2, 1]]
                groups.setdefault(material, []).append((points, triangles))
    parts = []
    for index, ((model_class, color, opacity, metallic, roughness, led), chunks) in enumerate(sorted(groups.items())):
        side = model_class[0]
        points, triangles = _merge_arrays(chunks)
        faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
        part = ScenePart(f"component:{side}:{index}", f"Components ({side})", "component", None,
                         0 if side == "top" else slot_count-1, pv.PolyData(points, faces), color, color)
        part.opacity = opacity
        part.metallic, part.roughness = metallic, roughness
        part.led = led
        part.model_class = model_class
        parts.append(part)
    return parts, warnings
