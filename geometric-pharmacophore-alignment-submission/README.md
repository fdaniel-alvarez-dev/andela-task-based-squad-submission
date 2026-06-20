# Geometric Pharmacophore Alignment

This repository solves the first assessment task, `geometric-pharmacophore-alignment`. The QSM task in the supplied specification is out of scope.

The program reads five ligand targets from JSON, generates RDKit 3D conformers, aligns each conformer to pharmacophore interaction sites, rejects poses that clash with exclusion spheres, and writes one selected pose per target to `docked_poses.sdf`.

## Design

The solution is a geometric pharmacophore aligner. It does not score molecules in their original embedded coordinate frame. For each conformer, it detects ligand atoms compatible with the requested pharmacophore families, builds site-to-atom seed matches, computes Kabsch rigid-body transforms, applies each transform to the full heavy-atom conformer, then scores the transformed pose.

The code is split into small modules:

- `src/io_utils.py`: JSON validation and SDF writing.
- `src/features.py`: RDKit feature detection plus atom-rule fallback.
- `src/align.py`: Kabsch alignment and bounded alignment seed generation.
- `src/scoring.py`: official score and exclusion-volume clash checks.
- `src/dock.py`: CLI orchestration, conformer generation, optimization, pose selection, and SDF metadata.

## Algorithm Overview

1. Load targets in JSON key order.
2. Parse each SMILES with RDKit.
3. Add hydrogens for embedding and force-field optimization.
4. Generate conformers with ETKDGv3 using deterministic settings.
5. Optimize conformers with MMFF94s when possible, otherwise UFF.
6. Detect `Donor`, `Acceptor`, `Hydrophobe`, and `Aromatic` atoms.
7. Prioritize interaction sites by weight and create compatible site-to-atom candidates.
8. Generate bounded 4-point and 3-point Kabsch seeds.
9. Transform the full conformer into the pharmacophore coordinate system.
10. Score all transformed candidates with the official formula.
11. Reject poses with any heavy atom closer than `1.10 A` to an exclusion center.
12. Write the best surviving pose for each target.

If every pose clashes, the CLI still writes one molecule for the target. That fallback is marked in the SDF with `fallback_used=True` and `passes_clash_filter=False`, so the failure mode is visible instead of hidden.

## Feature Detection

Feature detection uses RDKit `BaseFeatures.fdef` first. RDKit families are mapped into the four challenge families. A simple atom-rule fallback is then added:

- Donor: N/O atoms with at least one attached hydrogen.
- Acceptor: N/O/S atoms with non-positive formal charge.
- Hydrophobe: carbon and common halogens.
- Aromatic: aromatic atoms.

The fallback does not invent features that are chemically absent. For example, a molecule with no valid donor atom receives zero contribution from donor sites.

## Scoring and Clashes

The score is implemented exactly as specified:

```text
score = sum(w_i * exp(-(d_i / 1.25)^2))
```

`d_i` is the distance from a pharmacophore site to the nearest transformed ligand atom in the same feature family. The maximum score is the sum of site weights. The SDF stores `score`, `max_score`, `score_fraction`, per-site contributions, and clash metadata.

Exclusion volumes are checked against all output heavy atoms. The supplied sphere radius is `1.2 A` and the task allows `0.1 A` tolerance, so the hard rejection threshold is `1.10 A`.

## Local Run

Install dependencies in an environment with RDKit available, then run:

```bash
python -m src.dock --input data/targets.json --output results/docked_poses.sdf --verbose
```

Useful options:

```bash
python -m src.dock --input data/targets.json --output results/docked_poses.sdf --seed 42
python -m src.dock --input data/targets.json --output results/docked_poses.sdf --max-confs 200
python -m src.dock --input data/targets.json --output results/docked_poses.sdf --strict
```

The official path also works:

```bash
python -m src.dock --input /root/data/targets.json --output /root/results/docked_poses.sdf
```

## Docker

The Docker image uses micromamba and conda-forge packages for RDKit reliability.

```bash
docker build -t geometric-pharmacophore-alignment .
docker run --rm \
  -v "$PWD/data:/root/data" \
  -v "$PWD/results:/root/results" \
  geometric-pharmacophore-alignment
```

After the run, the output should be:

```text
results/docked_poses.sdf
```

## Tests and Validation

Run the unit tests:

```bash
python -m pytest -q
```

Run docking and validate the generated SDF:

```bash
python -m src.dock --input data/targets.json --output results/docked_poses.sdf --verbose
python scripts/validate_output.py --input data/targets.json --sdf results/docked_poses.sdf
```

The validator checks molecule count, target order, conformers, required SDF properties, numeric scores, and declared clash-free poses.

## Expected Output

The SDF contains exactly one molecule per target, in the same order as `targets.json`. Each molecule preserves the original heavy-atom topology from the SMILES and has 3D coordinates from the selected aligned pose.

Important SDF properties include:

- `target_id`
- `smiles`
- `score`
- `max_score`
- `score_fraction`
- `min_exclusion_distance`
- `passes_clash_filter`
- `fallback_used`
- `conformer_id`
- `alignment_seed_size`
- `site_contributions`

## Limitations

This is a practical assessment solution, not a production docking engine. It uses ligand-only conformer generation and pharmacophore/exclusion geometry. It does not model protein flexibility, electrostatics, water networks, induced fit, or explicit receptor atoms. The alignment search is bounded so it can run inside a normal assessment container; increasing conformer and seed budgets may improve scores at higher runtime cost.

## Submission Package

The final ZIP should include the working repository files and exclude `.input/`, `.git/`, caches, bytecode, and local private material. The generated `results/docked_poses.sdf` is included so the reviewer can inspect the final poses immediately.
