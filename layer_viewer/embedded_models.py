"""3D models embedded in a board file (KiCad 9+ ``kicad-embed://name``).

KiCad stores them in the ``.kicad_pcb`` itself, in ``(embedded_files (file
(name ...) (type model) (data |base64|)))`` blocks: base64 of a zstd frame.
They are extracted once, read only, into Layer View's model cache, where the
normal STEP/VRML loader and its caches take over. The board is never written.
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.util
import hashlib
import logging
import os
import re
import sys
import threading
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

SCHEME = "kicad-embed://"
_FILE = re.compile(r'\(file\s*\(name\s+"((?:[^"\\]|\\.)*)"\)\s*\(type\s+(\w+)\)\s*\(data\s*\|([^|]*)\|',
                   re.DOTALL)
_PARSED = {}
_LOCK = threading.Lock()
_ZSTD = None


def is_embedded(filename):
    return str(filename).strip().lower().startswith(SCHEME)


def _zstd_library():
    """ctypes handle on libzstd: KiCad's own copy first, then the system's."""
    global _ZSTD
    if _ZSTD is not None:
        return _ZSTD or None
    names = []
    if sys.platform == "win32":
        base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "KiCad"
        names += [str(p) for p in sorted(base.glob("*/bin/zstd.dll"), reverse=True)]
        local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "KiCad"
        names += [str(p) for p in sorted(local.glob("*/bin/zstd.dll"), reverse=True)]
        names += ["zstd.dll", "libzstd.dll"]
    elif sys.platform == "darwin":
        names += ["/Applications/KiCad/KiCad.app/Contents/Frameworks/libzstd.1.dylib",
                  "/opt/homebrew/lib/libzstd.dylib", "/usr/local/lib/libzstd.dylib"]
    found = ctypes.util.find_library("zstd")
    if found:
        names.append(found)
    names += ["libzstd.so.1", "libzstd.so"]
    for name in names:
        try:
            library = ctypes.CDLL(name)
            library.ZSTD_createDStream.restype = ctypes.c_void_p
            library.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
            library.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
            library.ZSTD_initDStream.restype = ctypes.c_size_t
            library.ZSTD_decompressStream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            library.ZSTD_decompressStream.restype = ctypes.c_size_t
            library.ZSTD_isError.argtypes = [ctypes.c_size_t]
            library.ZSTD_isError.restype = ctypes.c_uint
            library.ZSTD_DStreamOutSize.restype = ctypes.c_size_t
            _ZSTD = library
            return library
        except (OSError, AttributeError):
            continue
    _ZSTD = False
    return None


class _Buffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def _ctypes_decompress(data):
    library = _zstd_library()
    if library is None:
        raise RuntimeError("no zstd library (KiCad's zstd.dll or libzstd) found")
    stream = library.ZSTD_createDStream()
    if not stream:
        raise RuntimeError("zstd: cannot create a decompression stream")
    try:
        library.ZSTD_initDStream(stream)
        source = ctypes.create_string_buffer(data, len(data))
        chunk = int(library.ZSTD_DStreamOutSize())
        target = ctypes.create_string_buffer(chunk)
        inp = _Buffer(ctypes.cast(source, ctypes.c_void_p), len(data), 0)
        parts = []
        while True:
            out = _Buffer(ctypes.cast(target, ctypes.c_void_p), chunk, 0)
            result = library.ZSTD_decompressStream(stream, ctypes.byref(out), ctypes.byref(inp))
            if library.ZSTD_isError(result):
                raise RuntimeError("zstd: corrupt embedded file")
            parts.append(target.raw[:out.pos])
            if result == 0 and inp.pos >= inp.size:
                break
            if inp.pos >= inp.size and out.pos < chunk and result != 0:
                raise RuntimeError("zstd: truncated embedded file")
        return b"".join(parts)
    finally:
        library.ZSTD_freeDStream(stream)


def decompress(data):
    """zstd frame -> bytes, with any installed Python binding or libzstd."""
    for module, call in (("compression.zstd", "decompress"), ("zstandard", None), ("pyzstd", "decompress")):
        try:
            imported = __import__(module, fromlist=["x"])
        except ImportError:
            continue
        if call is None:  # zstandard: frames may omit their content size
            return imported.ZstdDecompressor().decompressobj().decompress(data)
        return getattr(imported, call)(data)
    return _ctypes_decompress(data)


def _board_files(board):
    """{name: base64 text} of every embedded file in ``board`` (cached per file state)."""
    stat = board.stat()
    key = (str(board), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        if key in _PARSED:
            return _PARSED[key]
    text = board.read_text(encoding="utf-8", errors="replace")
    files = {}
    if "(embedded_files" in text:
        for name, kind, data in _FILE.findall(text):
            if kind.lower() == "model":
                files.setdefault(name.replace('\\"', '"'), data)
    with _LOCK:
        _PARSED[key] = files
    return files


def _boards(project_dir, board_name=""):
    folder = Path(project_dir) if project_dir else None
    if folder is None or not folder.is_dir():
        return []
    boards = sorted(folder.glob("*.kicad_pcb"), key=lambda p: p.stat().st_mtime, reverse=True)
    if board_name:
        named = [p for p in boards if p.name == Path(board_name).name or p.stem == Path(board_name).stem]
        boards = named + [p for p in boards if p not in named]
    return boards


def _cache_dir():
    from .components import _cache_root
    return _cache_root() / "embedded"


def extract(filename, project_dir="", board_name=""):
    """Path of an extracted ``kicad-embed://`` model, or None when not found."""
    name = str(filename).strip()[len(SCHEME):].strip("/")
    if not name:
        return None
    for board in _boards(project_dir, board_name):
        try:
            data = _board_files(board).get(name)
        except OSError:
            continue
        if data is None:
            continue
        encoded = re.sub(r"\s+", "", data)
        digest = hashlib.sha256(encoded.encode("ascii", "ignore")).hexdigest()[:24]
        safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(name).name) or "model.step"
        target = _cache_dir() / digest / safe
        if target.is_file():
            return target
        try:
            payload = decompress(base64.b64decode(encoded))
        except Exception as exc:  # noqa: BLE001 - reported as an unloaded model
            log.warning("Embedded 3D model %s in %s: %s", name, board.name, exc)
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{safe}.{uuid.uuid4().hex}.tmp")
        temp.write_bytes(payload)
        os.replace(temp, target)
        return target
    return None
