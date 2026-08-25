# passk

Analysis code for the pass@k measurement study: estimators, sampling-surface
loaders, null/power analyses, and the figure and table generators used in the paper.

The published artifact is the set of sampling surfaces (integer `(n, c)` counts per
problem and temperature); this repository recomputes every reported number from those
counts.

## Install

```
pip install -e .          # or: uv pip install -e .
pip install -e '.[dev]'   # test suite
```

Python 3.11+. Heavy GPU dependencies (`vllm`, `torch`) are optional extras and are not
needed to reproduce the analysis.

## Layout

- `passk/analysis/`: estimators, bootstrap, curves, nulls, power, figures
- `passk/eval/`: sampling grid, scorers, trace stats
- `passk/release/`: surface manifest, loaders, tables
- `passk/data/`: dataset fetch and provenance
- `tests/`: offline test suite (`pytest`)

## License

Apache-2.0. See `LICENSE`.
