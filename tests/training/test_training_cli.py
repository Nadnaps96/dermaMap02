from __future__ import annotations

import json
from pathlib import Path

from dermamap_acnefusion.training.cli import main

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_REGISTRY = PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json"


def test_cli_executes_nonhuman_fixture_and_emits_machine_readable_result(
    tmp_path: Path,
    capsys,
) -> None:
    output = tmp_path / "cli-fixture"

    status = main(
        [
            "fixture",
            "--output",
            str(output),
            "--protected-registry",
            str(PROTECTED_REGISTRY),
            "--execute",
        ]
    )

    assert status == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "candidate_checkpoint_written"
    assert Path(payload["result"]["weights_path"]).is_file()
    assert Path(payload["result"]["training_state_path"]).is_file()
    assert Path(payload["result"]["receipt_path"]).is_file()
