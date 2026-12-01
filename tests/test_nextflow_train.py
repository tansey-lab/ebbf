"""EBBF_TRAIN's inline script and trainScript() (used by EBBF_TRAIN_JOINT) must match.

EBBF_TRAIN's script block can't be refactored onto the shared helper without changing
its Nextflow task hash (see the header of nextflow/modules/local/train.nf), so the two
copies are kept and compared here instead.
"""

from pathlib import Path

TRAIN_NF = Path(__file__).resolve().parents[1] / "nextflow" / "modules" / "local" / "train.nf"


def _between(text: str, start: str, end: str) -> str:
    i = text.index(start) + len(start)
    return text[i : text.index(end, i)]


def _script_parts(block: str) -> tuple[list[str], str]:
    """Groovy locals (non-comment lines) and the triple-quoted script body."""
    locals_, _, rest = block.partition('    """')
    body = rest[: rest.rindex('"""')]
    lines = [ln.strip() for ln in locals_.splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("//")], body


def test_joint_train_script_matches_single_sample_script():
    src = TRAIN_NF.read_text()
    single = _between(src, "process EBBF_TRAIN {", "\n}\n")
    single_locals, single_body = _script_parts(single.split("    script:\n", 1)[1])

    helper = _between(src, "def trainScript(", "\n}\n").split("{\n", 1)[1]
    helper_locals, helper_body = _script_parts(helper)

    assert helper_locals == single_locals
    expected = single_body.replace("${dataset}", "${dataset_args}").replace(
        "${task.process}", "${process_name}"
    )
    joint_only = "  dataset_weighting: ${params.dataset_weighting}\n"
    assert joint_only in helper_body
    assert helper_body.replace(joint_only, "") == expected
