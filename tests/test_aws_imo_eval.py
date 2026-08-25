"""Static contracts for the paid IMO AWS evaluation launcher."""

from pathlib import Path


def test_imo_launcher_uses_separate_data_and_result_names():
    script = Path("scripts/aws_imo_eval.sh").read_text()

    assert "data/imo_answerbench.jsonl" in script
    assert "surface_imo_base" in script
    assert "surface_imo_s1_step150" in script
    assert '--env JSONL="/checkpoints/data/imo_answerbench.jsonl"' in script


def test_imo_launcher_defines_smoke_and_full_grids():
    script = Path("scripts/aws_imo_eval.sh").read_text()

    assert "smoke) N=32; TEMPS=1.0 ;;" in script
    assert "full) N=256; TEMPS=0.6,0.8,1.0,1.2 ;;" in script
    assert "Qwen/Qwen2.5-Math-1.5B" in script
    assert "/checkpoints/qwen_c0_s1/global_step_150/actor/huggingface" in script
    assert '"$SKY_BIN" jobs launch' in script
    assert "--no-instruction" not in script
