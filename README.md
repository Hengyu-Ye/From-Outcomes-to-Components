# From Outcomes to Components

**A Counterfactual Evaluation Framework for LLM-Proposed Repairs**<br>
Hengyu Ye (ShanghaiTech University), Songhua Hu (City University of Hong Kong)

[![Paper](https://img.shields.io/badge/paper-TMLR%202026-8c1b13.svg)](https://openreview.net/forum?id=asgiTyY5T8)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](requirements.txt)
[![Replay](https://img.shields.io/badge/replay-offline-2ea44f.svg)](#replay-archived-experiments)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A repair action proposed by a large language model (LLM) specifies which records to change and how to change their values. **From Outcomes to Components** separates that decision into the selected records (*targets*) and the applied change (the *update*), and evaluates all four combinations of proposed and reference components against a specified reference repair. The four-cell replay shows when a failed action still carries a useful target set or update, and how the value of one component depends on its partner. We study numerical record repairs in traffic assignment, where affected demand must be identified from road counts, and in database repair, where affected rows must be identified from aggregate reports.

This repository is the paper's code and data release. It bundles frozen inputs, recorded repair actions, saved link-flow vectors, and local executors, so the reported results can be reproduced offline. Model requests are opt-in and are never issued by the default commands. The paper is accepted at TMLR and the review discussion is public on [OpenReview](https://openreview.net/forum?id=asgiTyY5T8).

---

## Code structure

- `analysis/traffic.py`: fault recognition, difficulty, components, fixed-target search, and two-city four-cell analysis.
- `analysis/preview.py`: same-OD-list proposals, candidate construction, panel-A selection, panel-B evaluation, and paired analyses.
- `analysis/database.py`: database four-cell scoring, heterogeneous faults, and conditional update fits.
- `analysis/feedback.py`: initial and feedback-informed traffic proposals.
- `analysis/plots.py`: figures from locally produced results.
- `repro/`: traffic assignment, database executor, scoring, model-visible tools, full prompts, and action schemas.
- `cities/`, `dataset/tntp/`: Sioux Falls and Anaheim network inputs.
- `data/actions/`: archived proposals, traffic flow vectors, and fixed-target multiplier curves.
- `data/studies/`: frozen traffic states, panel observations, heterogeneous database design, and complete model-visible request messages.
- `data/transactions.parquet`: anonymous 600,572-row healthy database for local execution.

Generated output goes to `runs/`, which is not part of the distribution.

## Installation

Use Python 3.12 from the extracted package directory. On PowerShell:

```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
```

On Bash, activate with `source .venv/bin/activate` before installing. Offline replay needs no model key, database download, or TPC-H extension.

## API configuration

Offline commands neither request models nor fall back to a provider when an archive is missing. For **new** proposals only, set `REPRO_ALLOW_API=1`, configure the relevant provider key separately, and pass `--actions live` to a traffic or feedback generator. The database `run` command also requires `REPRO_ALLOW_API=1`. Never put a key in this package. Shared prompt templates and action schemas are bundled in `repro/prompts.py` and `repro/schemas.py`; the comparison across settings also includes complete frozen model-visible requests.

## Replay archived experiments

Traffic `multiround` and all preview stages recompute GEH losses and recovery from saved *link-flow vectors* and frozen observations. Preview also rebuilds and checks candidate actions and materialized demand inputs. Database commands execute archived actions on the bundled healthy table and inject faults locally. Fixed-target search selects afresh from 28 archived **per-point scores** for each action; those curves do not contain per-point flow vectors. Fault-recognition and difficulty commands aggregate saved episode scores by default; `--reexecute` uses the bundled solver for available actions. Feedback traffic commands use the bundled solver and can take much longer.

### Two-city and database results

```bash
python -m analysis.traffic multiround
python -m analysis.preview propose
python -m analysis.preview select
python -m analysis.preview evaluate
python -m analysis.preview analyze
python -m analysis.database heterogeneous
python -m analysis.database conditional
python -m analysis.database score
```

`multiround` covers 192 four-cell actions in each traffic city. Preview covers 96 pairs in each city: for each condition and model, eight OD-list responses are paired in their generation order as (1, 2), (3, 4), (5, 6), and (7, 8). It constructs component crossing, geometric midpoint, and scalar-neighbor candidates from the recorded proposals. Panel A supplies selection observations; disjoint panel B supplies held-out evaluation observations. Its analysis includes four methods, per-method distinct physical inputs, confidence intervals across the four response-pair positions, and support-block sensitivity intervals. The preview result also reports each method's B-positive/zero/negative counts, crossing-versus-selection and crossing-versus-midpoint wins/ties/harms by model and condition, crossing differences by condition, and leave-one-affected-support-out comparisons; Anaheim's two intensity conditions with the same affected OD set are omitted together. A separate no-change sensitivity adds a zero-change candidate with A loss `J0` and B recovery zero to every method, with original candidates first on ties. It does not change the main candidate protocol or its results. Database commands reproduce 192 heterogeneous actions, 108 numerical-error four-cell actions, and conditional fits on the 108 target sets. The four-cell summary also reports generation-resampling ranges, the zero-event probability bound, threshold sensitivity, and paired evidence comparisons.

For an actual simulator reexecution of one archived traffic action:

```bash
python -m analysis.traffic multiround_solve --city sioux --slot SF-S01-DS-r02
python -m analysis.traffic multiround_solve --city anaheim --slot AN-A01-DS-r01
```

These compare a new solver run with the archived flow-vector loss. Reexecuting every action is substantially slower than vector rescoring.

### Other study cohorts

```bash
python -m analysis.traffic target_search
python -m analysis.traffic survey
python -m analysis.traffic analyze --study survey
python -m analysis.traffic fixed_evidence
python -m analysis.traffic analyze --study fixed_evidence
python -m analysis.traffic ladder
python -m analysis.traffic analyze --study ladder
python -m analysis.feedback run
python -m analysis.feedback analyze
```

Target search reconstructs the best of a 25-point log grid plus three refinements, weighted over 54 actions on 27 distinct physical state–target combinations. Its summary includes fault-cluster resampling, alternative weightings, and multiplier-error distributions by target accuracy. `python -m analysis.traffic target_search --reexecute` runs those points through the bundled solver from frozen inputs; this is very slow. The proposed multiplier is not automatically one of the 28 points. `python -m analysis.traffic survey --reexecute` runs the 77 saved actions through the simulator. Follow it with `python -m analysis.traffic analyze --study survey --reexecute` and `python -m analysis.plots survey runs/reexecuted_survey/analysis.json` to summarize and plot those executed outcomes. The difficulty score archive has 215 episodes: 175 numerical actions, 35 sensor-bias conditions, and 5 healthy controls. `python -m analysis.traffic ladder --reexecute` reexecutes the 175 archived numerical actions. The component diagnosis requires their solver episode outputs:

```bash
python -m analysis.traffic ladder --reexecute
python -m analysis.traffic analyze --study ladder --reexecute
python -m analysis.traffic components
```

These full solver steps are slow. The fault-recognition, difficulty, fixed-evidence, component, search, and feedback studies use Sioux Falls and are separate cohorts from the two-city rounds. Complete a cohort before interpreting its paper-level aggregate. Missing required archives or inputs raise an error.

## Generate new experiments

New model-generated actions require API access deliberately:

```bash
REPRO_ALLOW_API=1 python -m analysis.traffic survey --model kimi-k3 --actions live
REPRO_ALLOW_API=1 python -m analysis.feedback run --model kimi-k3 --actions live
REPRO_ALLOW_API=1 python -m analysis.database run --model kimi-k3 --rounds 3
```

Set the matching credential separately in the environment. Fresh generations are not the recorded paper actions. Offline replay never needs this section.

## Analysis and plots

```bash
python -m analysis.plots preview runs/preview/analysis.json
python -m analysis.plots target_search runs/archived_fixed_target_search/analysis.json
python -m analysis.plots survey runs/archived_survey/analysis.json
python -m analysis.plots ladder runs/archived_ladder/analysis.json
python -m analysis.check
```

The target-search figure shows the five component comparisons and search outcomes for the 27 distinct state–target combinations. The survey figure uses the 77-episode score archive and draws the 11-model, 7-condition recognition/recovery grid. The preview figure uses the two-city four-method analysis. Figures are saved under `runs/figures/` by default.

## Metrics and archived coverage

Traffic loss is mean squared GEH on the specified observed sensor panel; recovery is `(J0 - Jaction) / (J0 - Jreference)` for a loss-reducing reference (`Jreference < J0`). The reference is a specified executable repair, not a claim of an optimal inverse. Four-cell labels `R00`, `R01`, `R10`, and `R11` respectively retain both proposal components, replace only the update, replace only the targets, and use the reference action. Panel-A candidate selection never uses panel-B outcomes. Preview's primary paired interval uses variation across the four pair-generation rounds; support-block resampling is a sensitivity analysis.

The package has complete saved flows and actions for 384 two-city traffic four-cell slots and 192 preview pairs. The target-search archive has 54 × 28 point scores but not those points' solved flows. The bundled executors support fresh local reexecution. Survey and difficulty cohorts retain archived actions and frozen inputs. Output files identify their replay level.

## Data attribution

Sioux Falls and Anaheim road networks derive from the public Transportation Networks repository. The anonymous database is a prepared TPC-H scale-factor-0.1 derived table. Recorded actions, actual prompts, observations, and condition designs are included for offline verification. The release excludes credentials, request logs, service endpoint history, and machine-specific paths.

## Citation

If you use this code or data in your work, please cite the paper:

```bibtex
@article{ye2026components,
  title   = {From Outcomes to Components: A Counterfactual Evaluation Framework for {LLM}-Proposed Repairs},
  author  = {Ye, Hengyu and Hu, Songhua},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=asgiTyY5T8}
}
```

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).

## Contact

Questions, bug reports, and reproduction issues: please open an issue, or contact Songhua Hu (Songhua.Hu@cityu.edu.hk).

## License

The code and bundled data are released under the [MIT License](LICENSE), copyright (c) 2026 Hengyu Ye and Songhua Hu. Third-party network inputs follow the terms of their original sources; see [Data attribution](#data-attribution).
