from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
USAGE = "Usage: python main.py [1|2|3|all]"

PIPELINES = {
    "1": ("render_fig6.py",),
    "2": ("render_fig9.py",),
    "3": ("render_fig10.py",),
    "all": ("render_fig6.py", "render_fig9.py", "render_fig10.py"),
}

OUTPUT_PATHS = {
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

SCRIPT_SELECTIONS = {
    "render_fig6.py": "1",
    "render_fig9.py": "2",
    "render_fig10.py": "3",
}


def normalize_selection(selection: str) -> str:
    normalized = selection.strip().lower()
    if normalized not in PIPELINES:
        raise ValueError(f"Unknown experiment selection: {selection!r}")
    return normalized


def scripts_for_selection(value: str) -> tuple[str, ...]:
    return PIPELINES[normalize_selection(value)]


def _print_outputs(selections, stream) -> None:
    print("Output paths:", file=stream)
    for selection in selections:
        for output_path in OUTPUT_PATHS[selection]:
            print(f"  {output_path}", file=stream)


def run_selection(
    selection: str,
    runner=subprocess.run,
    *,
    stdout=None,
    stderr=None,
) -> int:
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    normalized = normalize_selection(selection)
    print(f"Selected experiment: {normalized}", file=stdout, flush=True)

    completed = []
    for script in scripts_for_selection(normalized):
        script_path = ROOT / "scripts" / script
        launch_error = None
        try:
            result = runner([sys.executable, str(script_path)], cwd=ROOT)
            return_code = int(getattr(result, "returncode", 0))
        except subprocess.CalledProcessError as error:
            return_code = error.returncode
        except OSError as error:
            return_code = 1
            launch_error = " ".join(str(error).splitlines())

        if return_code != 0:
            if launch_error is not None:
                print(
                    f"Unable to launch experiment {SCRIPT_SELECTIONS[script]}: {launch_error}",
                    file=stderr,
                )
            else:
                print(
                    f"Experiment {SCRIPT_SELECTIONS[script]} failed with code {return_code}.",
                    file=stderr,
                )
            if normalized == "all":
                if completed:
                    print(
                        f"Partial results: completed selections: {', '.join(completed)}",
                        file=stderr,
                    )
                    _print_outputs(completed, stderr)
                else:
                    print("Partial results: no selections completed.", file=stderr)
            return return_code

        completed.append(SCRIPT_SELECTIONS[script])

    print(f"Completed selections: {', '.join(completed)}", file=stdout)
    _print_outputs(completed, stdout)
    return 0


def _print_menu(stream) -> None:
    print("Select an experiment:", file=stream)
    print("  1 - Fig. 6", file=stream)
    print("  2 - Fig. 9", file=stream)
    print("  3 - Fig. 10", file=stream)
    print("  all - Run all three", file=stream)


def main(
    argv=None,
    *,
    runner=subprocess.run,
    stdin=None,
    stdout=None,
    stderr=None,
) -> int:
    argv = sys.argv[1:] if argv is None else argv
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr

    if len(argv) > 1:
        print(USAGE, file=stderr)
        return 2

    if argv:
        selection = argv[0]
    else:
        if not stdin.isatty():
            print(USAGE, file=stderr)
            return 2
        _print_menu(stdout)
        print("Selection: ", end="", file=stdout, flush=True)
        selection = stdin.readline()
        if selection == "":
            print(USAGE, file=stderr)
            return 2

    try:
        normalized = normalize_selection(selection)
    except ValueError:
        print(USAGE, file=stderr)
        return 2

    return run_selection(
        normalized, runner=runner, stdout=stdout, stderr=stderr
    )


if __name__ == "__main__":
    raise SystemExit(main())
