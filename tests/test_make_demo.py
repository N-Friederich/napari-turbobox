"""Compatibility tests for docs/make_demo.py across supported napari versions."""

from __future__ import annotations

import ast
import importlib.util
import warnings
from pathlib import Path

import numpy as np
from qtpy.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "docs" / "make_demo.py"


def _load_make_demo():
    spec = importlib.util.spec_from_file_location("make_demo", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_world_to_canvas_and_frame_region_all_planes(make_napari_viewer):
    """frame_region and world_to_canvas work across napari 0.6.6, 0.7.0 and 0.10 without camera warnings."""
    mod = _load_make_demo()
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((140, 140, 400), dtype=np.uint8), name="image")
    viewer.window._qt_window.resize(800, 500)
    QApplication.processEvents()

    world = [
        sum(mod.REGION[0]) / 2,
        sum(mod.REGION[1]) / 2,
        sum(mod.REGION[2]) / 2,
    ]
    for order, axis in mod.PLANES:
        viewer.dims.order = order
        viewer.dims.set_point(axis, round(world[axis]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mod.frame_region(viewer)
            QApplication.processEvents()
            x, y = mod.world_to_canvas(viewer, world)
        cam_warns = [
            str(w.message)
            for w in caught
            if issubclass(w.category, DeprecationWarning) and "camera" in str(w.message).lower()
        ]
        assert not cam_warns, f"Deprecated camera warning for order={order}: {cam_warns}"
        assert np.isfinite(x) and np.isfinite(y)


def test_make_demo_uses_camera_helper_only():
    """Direct viewer.camera access must be confined to the _camera helper."""
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    direct_camera_lines = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._in_camera_helper = False

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            prev = self._in_camera_helper
            if node.name == "_camera":
                self._in_camera_helper = True
            self.generic_visit(node)
            self._in_camera_helper = prev

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if node.attr == "camera" and not self._in_camera_helper:
                direct_camera_lines.append(node.lineno)
            self.generic_visit(node)

    _Visitor().visit(tree)
    assert not direct_camera_lines, (
        f"Direct .camera access outside _camera at lines {direct_camera_lines}"
    )
