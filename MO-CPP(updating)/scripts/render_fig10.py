from __future__ import annotations

import run_rq4_ablation


def main():
    figures = run_rq4_ablation.main()
    for figure in figures:
        print(f"Fig. 10 panel written to: {figure}")
    return figures


if __name__ == "__main__":
    main()
