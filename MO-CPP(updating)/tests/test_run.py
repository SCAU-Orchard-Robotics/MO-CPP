from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PACKAGE_ROOT / "main.py"
USAGE = "Usage: python main.py [1|2|3|all]"
EXACT_OUTPUT_PATHS = {
    "1": (
        "figures/fig6/fig6_coverage_methods.png",
        "figures/fig6/cases/A1_comparison.png",
        "figures/fig6/cases/A4_comparison.png",
    ),
    "2": (
        "figures/fig9/fig9_representative_scenarios.png",
    ),
    "3": (
        "figures/fig10/rq4_ablation/A2_rq4_ablation.png",
        "figures/fig10/rq4_ablation/A3_rq4_ablation.png",
        "figures/fig10/rq4_ablation/A5_rq4_ablation.png",
    ),
}


class TTYInput(io.StringIO):
    def isatty(self) -> bool:
        return True


class FlushTrackingOutput(io.StringIO):
    def __init__(self):
        super().__init__()
        self.flush_count = 0

    def flush(self):
        self.flush_count += 1
        super().flush()


def load_module(path: Path, name: str):
    assert path.exists(), f"expected entry point to exist: {path}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_run():
    return load_module(MAIN_PATH, "mocpp_main")


def recording_runner(return_codes=(0,)):
    calls = []
    codes = iter(return_codes)

    def runner(command, *, cwd):
        calls.append((command, cwd))
        return SimpleNamespace(returncode=next(codes))

    return runner, calls


def reported_output_paths(report):
    return tuple(line[2:] for line in report.splitlines() if line.startswith("  "))


def test_pipeline_mapping():
    run = load_run()

    assert run.PIPELINES == {
        "1": ("render_fig6.py",),
        "2": ("render_fig9.py",),
        "3": ("render_fig10.py",),
        "all": ("render_fig6.py", "render_fig9.py", "render_fig10.py"),
    }


def test_images_only_release_has_one_main_entry_point():
    assert MAIN_PATH.is_file()
    assert not (PACKAGE_ROOT / "run.py").exists()
    assert not (PACKAGE_ROOT / "run_all.py").exists()


def test_declared_outputs_are_png_files_only():
    run = load_run()

    declared = sum(run.OUTPUT_PATHS.values(), ())
    assert len(declared) == 7
    assert all(path.endswith(".png") for path in declared)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(" 1 ", "1"), (" 2\n", "2"), ("3", "3"), (" ALL ", "all")],
)
def test_normalize_selection_strips_whitespace_and_ignores_case(raw, expected):
    run = load_run()

    assert run.normalize_selection(raw) == expected


def test_normalize_selection_rejects_unknown_value():
    run = load_run()

    with pytest.raises(ValueError, match="Unknown experiment selection"):
        run.normalize_selection("figure6")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" 1 ", ("render_fig6.py",)),
        ("2", ("render_fig9.py",)),
        (" 3\n", ("render_fig10.py",)),
        (" ALL ", ("render_fig6.py", "render_fig9.py", "render_fig10.py")),
    ],
)
def test_scripts_for_selection_returns_normalized_pipeline(raw, expected):
    run = load_run()

    assert run.scripts_for_selection(raw) == expected


def test_scripts_for_selection_rejects_unknown_value_clearly():
    run = load_run()

    with pytest.raises(ValueError, match="Unknown experiment selection"):
        run.scripts_for_selection("figure6")


def test_positional_selection_launches_with_current_python_and_reports_outputs():
    run = load_run()
    runner, calls = recording_runner()
    stdout = io.StringIO()
    stderr = io.StringIO()

    result = run.main(
        [" 1 "], runner=runner, stdin=io.StringIO(), stdout=stdout, stderr=stderr
    )

    assert result == 0
    assert calls == [
        (
            [sys.executable, str(PACKAGE_ROOT / "scripts" / "render_fig6.py")],
            PACKAGE_ROOT,
        )
    ]
    assert "Selected experiment: 1" in stdout.getvalue()
    assert reported_output_paths(stdout.getvalue()) == EXACT_OUTPUT_PATHS["1"]
    assert stderr.getvalue() == ""


def test_selected_experiment_is_flushed_before_child_launch():
    run = load_run()
    stdout = FlushTrackingOutput()
    launch_observations = []

    def runner(command, *, cwd):
        launch_observations.append((stdout.flush_count, stdout.getvalue()))
        return SimpleNamespace(returncode=0)

    result = run.run_selection(
        "1", runner=runner, stdout=stdout, stderr=io.StringIO()
    )

    assert result == 0
    assert launch_observations == [(1, "Selected experiment: 1\n")]


def test_interactive_menu_accepts_selection():
    run = load_run()
    runner, calls = recording_runner()
    stdout = io.StringIO()

    result = run.main(
        [], runner=runner, stdin=TTYInput(" 2\n"), stdout=stdout, stderr=io.StringIO()
    )

    assert result == 0
    assert len(calls) == 1
    assert calls[0][0][1].endswith("render_fig9.py")
    assert "Select an experiment" in stdout.getvalue()
    assert "Selected experiment: 2" in stdout.getvalue()


def test_success_reporting_omits_unapproved_per_child_run_lines():
    run = load_run()
    runner, _ = recording_runner()
    stdout = io.StringIO()

    result = run.run_selection(
        "1", runner=runner, stdout=stdout, stderr=io.StringIO()
    )

    assert result == 0
    assert "[run]" not in stdout.getvalue()


def test_runner_oserror_returns_controlled_failure_without_traceback():
    run = load_run()
    stderr = io.StringIO()

    def runner(command, *, cwd):
        raise OSError("simulated launch failure")

    result = run.run_selection(
        "1", runner=runner, stdout=io.StringIO(), stderr=stderr
    )

    assert result == 1
    assert stderr.getvalue() == (
        "Unable to launch experiment 1: simulated launch failure\n"
    )
    assert "Traceback" not in stderr.getvalue()


@pytest.mark.parametrize("argv", [["invalid"], ["1", "2"]])
def test_invalid_or_extra_arguments_show_usage_without_launching(argv):
    run = load_run()
    runner, calls = recording_runner()
    stderr = io.StringIO()

    result = run.main(
        argv, runner=runner, stdin=io.StringIO(), stdout=io.StringIO(), stderr=stderr
    )

    assert result == 2
    assert USAGE in stderr.getvalue()
    assert calls == []


def test_interactive_eof_shows_usage_without_launching():
    run = load_run()
    runner, calls = recording_runner()
    stderr = io.StringIO()

    result = run.main(
        [], runner=runner, stdin=TTYInput(""), stdout=io.StringIO(), stderr=stderr
    )

    assert result == 2
    assert USAGE in stderr.getvalue()
    assert calls == []


def test_noninteractive_stdin_shows_usage_without_launching():
    run = load_run()
    runner, calls = recording_runner()
    stderr = io.StringIO()

    result = run.main(
        [],
        runner=runner,
        stdin=io.StringIO("1\n"),
        stdout=io.StringIO(),
        stderr=stderr,
    )

    assert result == 2
    assert USAGE in stderr.getvalue()
    assert calls == []


def test_pipeline_paths_do_not_depend_on_current_working_directory(
    tmp_path, monkeypatch
):
    run = load_run()
    runner, calls = recording_runner()
    monkeypatch.chdir(tmp_path)

    result = run.run_selection(
        "3", runner=runner, stdout=io.StringIO(), stderr=io.StringIO()
    )

    assert result == 0
    assert calls == [
        (
            [sys.executable, str(PACKAGE_ROOT / "scripts" / "render_fig10.py")],
            PACKAGE_ROOT,
        )
    ]


def test_all_stops_on_first_failure_and_preserves_partial_results(
    tmp_path, monkeypatch
):
    run = load_run()
    temporary_root = tmp_path / "package"
    monkeypatch.setattr(run, "ROOT", temporary_root)
    calls = []
    documented_output = temporary_root / EXACT_OUTPUT_PATHS["1"][0]

    def runner(command, *, cwd):
        assert cwd == temporary_root
        script = Path(command[1]).name
        calls.append(script)
        if script == "render_fig6.py":
            output_path = Path(cwd) / run.OUTPUT_PATHS["1"][0]
            output_path.parent.mkdir(parents=True)
            output_path.write_text("option 1 completed", encoding="ascii")
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=17)

    stdout = io.StringIO()
    stderr = io.StringIO()

    result = run.run_selection(
        "all", runner=runner, stdout=stdout, stderr=stderr
    )

    assert result == 17
    assert calls == ["render_fig6.py", "render_fig9.py"]
    assert documented_output.read_text(encoding="ascii") == "option 1 completed"
    report = stdout.getvalue() + stderr.getvalue()
    assert "Partial results: completed selections: 1" in report
    assert reported_output_paths(stderr.getvalue()) == EXACT_OUTPUT_PATHS["1"]
    assert "render_fig10.py" not in report


def test_all_success_reports_every_selection_and_documented_output():
    run = load_run()
    runner, calls = recording_runner((0, 0, 0))
    stdout = io.StringIO()

    result = run.run_selection(
        "ALL", runner=runner, stdout=stdout, stderr=io.StringIO()
    )

    assert result == 0
    assert len(calls) == 3
    report = stdout.getvalue()
    assert "Selected experiment: all" in report
    assert "Completed selections: 1, 2, 3" in report
    assert reported_output_paths(report) == sum(EXACT_OUTPUT_PATHS.values(), ())


def test_invalid_cli_from_another_cwd_returns_usage(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(MAIN_PATH), "bad"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert USAGE in completed.stderr
