"""KiCad 9+ ``kicad-embed://`` models stored inside the board file."""
import base64
import ctypes

import pytest

from layer_viewer import embedded_models
from layer_viewer.components import resolve_model_path


def _zstd_compress(data):
    library = embedded_models._zstd_library()
    if library is None:
        pytest.skip("no libzstd available")
    library.ZSTD_compressBound.restype = ctypes.c_size_t
    library.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    library.ZSTD_compress.restype = ctypes.c_size_t
    library.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_int]
    bound = library.ZSTD_compressBound(len(data))
    target = ctypes.create_string_buffer(bound)
    size = library.ZSTD_compress(target, bound, data, len(data), 3)
    assert not library.ZSTD_isError(size)
    return target.raw[:size]


def test_embedded_model_is_extracted_from_the_board(tmp_path, monkeypatch):
    monkeypatch.setenv("LAYER_VIEW_COMPONENT_CACHE_DIR", str(tmp_path / "cache"))
    payload = b"ISO-10303-21;\n" + b"DATA;\n" * 5000 + b"END-ISO-10303-21;\n"
    encoded = base64.b64encode(_zstd_compress(payload)).decode()
    wrapped = "\n\t\t\t\t".join(encoded[i:i + 76] for i in range(0, len(encoded), 76))
    project = tmp_path / "board"
    project.mkdir()
    (project / "demo.kicad_pcb").write_text(
        '(kicad_pcb (version 20250114)\n (embedded_files\n  (file\n   (name "part_x.step")\n'
        f'   (type model)\n   (data |{wrapped}|)\n   (checksum "0")\n  )\n )\n)\n', encoding="utf-8")
    path = resolve_model_path("kicad-embed://part_x.step", str(project))
    assert path is not None and path.read_bytes() == payload
    assert resolve_model_path("kicad-embed://part_x.step", str(project)) == path  # extracted once
    assert resolve_model_path("kicad-embed://missing.step", str(project)) is None
    assert (project / "demo.kicad_pcb").read_text(encoding="utf-8").startswith("(kicad_pcb")  # untouched
