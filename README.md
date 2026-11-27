# DecompCP-Mol reproduction materials

This package contains research code, audited compact result tables, and pinned public input identities. The archived tables can be read without a Python environment. Rebuilding fit-level results requires downloading the public inputs and fitting a new copy of the benchmark. Compile-time document tools, local application integrations, raw datasets, model checkpoints, and caches are outside this release.

## Verify the materials

Run `python src/verify_release.py` from the package root with Python 3.12 or later. The script verifies the staged file digests and matrix summaries without training. Use `python src/prepare_frozen_data.py --data-dir /path/to/existing/data` to check an existing public input copy independently of the package.

## Reproduce from public inputs

Use an isolated Python 3.12 environment and consult `records/run-environment.txt` for the recorded Windows package versions. Install the matching PyTorch CUDA wheel from the PyTorch wheel index before installing dependencies that use it. The graph models require a compatible CUDA setup for the archived protocol. The environment file records installed versions and is not a cross-platform lock file.

Commands below describe a fresh reproduction in a separate working copy.

1. `python src/prepare_frozen_data.py --download` retrieves only the pinned sources in `records/manifest.json` and verifies SHA-256. It stops if the public version cannot be matched. The human PPBR endpoint is derived with its original source-row identifiers.
2. `python src/splits.py` generates the frozen-protocol partitions from structure and seed definitions. `python src/verify_structural_splits.py` verifies conventional, scaffold, and Butina assignments. `python src/audit_mixed.py` writes the balanced-stream assignments.
3. `python src/benchmark.py --models RF XGBoost GINE AttentiveFP` fits the complete matrix, preserving per-case checkpoints and receipts. Completed fit receipts are skipped. On a fresh copy this is a full training run, and hardware-dependent numerical differences are possible.
4. `python src/fit_inventory.py`, `python src/coverage_tables.py`, `python src/table3.py`, `python src/table3_stats.py`, `python src/mixed_route_outcomes.py`, `python src/table3_representative_panels.py`, `python src/paired_inference.py`, and `python src/moleculeace_validation.py` build and audit the relevant output tables. `python src/verify_paired_ablations.py` derives the paired ablation table.

## Closure analyses

The closure modules read frozen molecule-level predictions and do not train a model. Use a separate analysis copy with the regenerated or author-provided frozen layout under experiments/, features/, data/ and tables/table3-per-seed.csv. The public staging directory carries source and compact summaries. The large prediction archive is not bundled. The fresh reproduction commands above generate the required hierarchy and may involve training in a separate copy.

- Run **python src/closure_selective.py** for A, **python src/closure_routing.py** for B, and **python src/closure_moleculeace.py** for C.
- Install RapidFuzz 3.14.3 for the pinned edit-distance computation in C. Other analysis dependencies follow the environment inventory.
- Run **python src/closure_summary.py** after all three analyses for aggregate tables and dependency records. Outputs go to submission_JCIM/closure_results. In a public reproduction layout, the private original-document freeze snapshot is absent. The summary still verifies the complete matrix and records hashes of the local prediction inputs.
- **python src/closure_figures.py** generates the closure plots from the summaries. Then run **python src/closure_case_figure.py** with the frozen molecule-level predictions and reconstructed-pair CSV to render the final Fig. 5 and TOC and write exact case provenance.

## D–F extensions

With the frozen predictions and features in place, run the existing closure analyses A, B and C above to generate their split-level files. In particular, B expects tables/table3-per-seed.csv, generated in step 4. If you already have the matching A–C results archive, extract its CSV files into submission_JCIM/closure_results/ instead of replaying A–C.

From the repository root, run:

    python src/closure_ext_run.py D
    python src/closure_ext_run.py E
    python src/closure_ext_run.py F

Add --smoke to any command to exercise three frozen cases without writing full results. The extensions perform no model training. Full runs write split-level metrics, blinding receipts and paired tests into submission_target/extension_results/. The compact audited summaries are in tables/extension-*.csv. The design and the required inputs are described in records/extension-protocol.md. Archived prediction files and checkpoints are supplied separately or recreated through the preceding benchmark workflow.
