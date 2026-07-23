from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import PAPER_ROOT, as_bool, read_csv_rows
import mo_cpp_experiment_runner as runner


CONFIG_PATH = PAPER_ROOT / "configs" / "figure_cases.csv"
CASE_DIR = PAPER_ROOT / "figures" / "fig6" / "cases"
OUT_PATH = PAPER_ROOT / "figures" / "fig6" / "fig6_coverage_methods.png"


def _compose_case_montage(image_paths: list[Path], labels: list[str], out_path: Path) -> Path:
    images = [plt.imread(path) for path in image_paths]
    fig, axes = plt.subplots(len(images), 1, figsize=(20, 4.6 * len(images)), constrained_layout=True)
    if len(images) == 1:
        axes = [axes]

    for idx, (ax, image, label) in enumerate(zip(axes, images, labels)):
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(f"({chr(97 + idx)}) {label}", loc="left", fontweight="bold")

    fig.suptitle(
        "Comparison of coverage methods on representative synthetic blockage scenarios",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, metadata={"Software": None})
    plt.close(fig)
    return out_path


def main(
    config_path: Path = CONFIG_PATH,
    out_path: Path = OUT_PATH,
    case_dir: Path = CASE_DIR,
) -> Path:
    selected = [row for row in read_csv_rows(config_path) if as_bool(row["used_in_fig6"])]
    if not selected:
        raise RuntimeError(f"No cases marked with used_in_fig6 in {config_path}")

    catalog = runner.get_map_catalog()
    case_images: list[Path] = []
    case_labels: list[str] = []
    for row in selected:
        map_id = row["map_id"]
        if map_id not in catalog:
            raise KeyError(f"Case `{map_id}` is not available in runner.get_map_catalog()")
        bundle = runner.run_all_methods_for_map(map_id, catalog[map_id], mo_mode=runner.DEFAULT_MO_MODE)
        case_images.append(
            runner._plot_three_way(
                map_id,
                bundle,
                case_dir,
                figure_title=f"Coverage method comparison - {map_id}",
            )
        )
        case_labels.append(row["scenario_label"])

    return _compose_case_montage(case_images, case_labels, out_path)


if __name__ == "__main__":
    written = main()
    print(f"Fig. 6 written to: {written}")
