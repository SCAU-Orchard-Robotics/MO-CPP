from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PACKAGE_ROOT / "scripts"


def load_script(filename: str, module_name: str):
    sys.path.insert(0, str(SCRIPTS_DIR))
    sys.path.insert(0, str(PACKAGE_ROOT))
    try:
        path = SCRIPTS_DIR / filename
        spec = importlib.util.spec_from_file_location(module_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(PACKAGE_ROOT))
        sys.path.remove(str(SCRIPTS_DIR))


def test_fig9_renderer_exposes_png_paths_only():
    module = load_script("render_fig9.py", "mocpp_render_fig9_images_only")

    parameters = inspect.signature(module.main).parameters
    assert tuple(parameters) == ("config_path", "out_path")
    assert not hasattr(module, "RESULTS_PATH")
    assert not hasattr(module, "_result_rows")


def test_fig10_ablation_pipeline_returns_figure_paths_only():
    module = load_script(
        "run_rq4_ablation.py", "mocpp_rq4_ablation_images_only"
    )

    parameters = inspect.signature(module.main).parameters
    assert tuple(parameters) == ("figure_dir", "case_ids", "config_path")
    assert not hasattr(module, "OUTPUT_PATH")
    assert not hasattr(module, "TABLE_PATH")
    assert not hasattr(module, "_format_table_rows")


def test_common_helpers_do_not_offer_result_csv_writes():
    module = load_script("_common.py", "mocpp_common_images_only")

    assert not hasattr(module, "write_csv")
