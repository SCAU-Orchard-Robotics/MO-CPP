# MO-CPP

This public package reproduces selected MO-CPP experiments.

## Environment

The canonical release-verified environment is Windows 10 or 11, Python 3.12.5,
and the exact dependency versions pinned in `requirements.txt`:

- `matplotlib==3.9.2`
- `numpy==2.1.2`
- `pillow==10.4.0`
- `pytest==9.0.1`

Python 3.10 through 3.12 on Windows or Linux is supported on a best-effort
basis, but those combinations are not release-verified.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

POSIX shells:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
. .venv/bin/activate
```

## Run The Experiments

Start the interactive selector:

```bash
python main.py
```

Run a selection directly:

```bash
python main.py 1
python main.py 2
python main.py 3
python main.py all
```

## Option Matrix

| Option | Cases | Experiment |
| --- | --- | --- |
| `1` | `A1`, `A4` | Seven coverage methods |
| `2` | `A2`, `A3`, `A5` | `PSC + A*` versus `MO-CPP` |
| `3` | `A2`, `A3`, `A5` | Five MO-CPP recovery variants |

Option 1 compares these seven methods:

- `Zigzag Sweep Coverage`
- `Zigzag Sweep Coverage + A*`
- `BSA + A*`
- `BCD + A*`
- `STC + A*`
- `PSC + A*`
- `MO-CPP`

Option 3 compares these five variants:

- `PSC + fixed-map A*`
- `MO-CPP without closed-loop state synchronization`
- `MO-CPP without risk-aware push evaluation`
- `MO-CPP without push-pruning constraints`
- `MO-CPP (full)`

## Generated Outputs

The seven generated output paths, matching `release_manifest.txt`, are:

- `figures/fig6/fig6_coverage_methods.png`
- `figures/fig6/cases/A1_comparison.png`
- `figures/fig6/cases/A4_comparison.png`
- `figures/fig9/fig9_representative_scenarios.png`
- `figures/fig10/rq4_ablation/A2_rq4_ablation.png`
- `figures/fig10/rq4_ablation/A3_rq4_ablation.png`
- `figures/fig10/rq4_ablation/A5_rq4_ablation.png`

## Map Labels

Grid values have the following meanings:

- `0`: free target cell
- `1`: static obstacle
- `2`: robot start cell
- `8`: movable obstacle

Windows PowerShell:

```powershell
$envName = "PYTHONDONTWRITEBYTECODE"
$noCachePlugin = "no" + [char]58 + "cacheprovider"
[Environment]::SetEnvironmentVariable($envName, "1", "Process")
python -m pytest -p $noCachePlugin
[Environment]::SetEnvironmentVariable($envName, $null, "Process")
```

POSIX shells:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no":"cacheprovider
```

Both forms set `PYTHONDONTWRITEBYTECODE=1` and pass pytest's cacheprovider
disable selector without creating bytecode or pytest cache files.

