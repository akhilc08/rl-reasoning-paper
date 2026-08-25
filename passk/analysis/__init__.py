# passk/analysis/__init__.py
"""Curve-level summaries and paired-bootstrap inference (ADR-0004 revision #2).

curves    -- crossing location, area between curves, large-k delta
bootstrap -- paired bootstrap over problems and seeds, multiple-comparison correction
surface   -- SURFACE parquet -> (n, c) matrices; vectorized pass@k; pairing and exact tests
prereg    -- pre-registered calibration/eval-split selection (produces the headline table)
power     -- whether a benchmark can answer the coverage question at all
"""
