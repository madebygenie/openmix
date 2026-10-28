"""CLI tests for the mixture pH and dose-basis commands."""

import json
import sys
from unittest.mock import patch

import pytest
import yaml

from openmix.cli.main import main


def _run(argv: list[str], capsys) -> tuple[int, str]:
    with patch.object(sys, "argv", ["openmix", *argv]):
        with pytest.raises(SystemExit) as exit_info:
            main()
    return exit_info.value.code, capsys.readouterr().out


@pytest.fixture
def toner(tmp_path):
    path = tmp_path / "toner.yaml"
    path.write_text(yaml.safe_dump({
        "name": "Glycolic toner",
        "target_ph": 3.8,
        "ingredients": [
            {"inci_name": "Water", "percentage": 91.0},
            {"inci_name": "Glycolic Acid", "percentage": 8.0},
            {"inci_name": "Phenoxyethanol", "percentage": 1.0},
        ],
    }))
    return path


def test_ph_unreachable_exits_one(toner, capsys):
    code, out = _run(["ph", str(toner)], capsys)
    assert code == 1
    assert "UNREACHABLE" in out


def test_ph_declared_override_and_json(toner, capsys):
    code, out = _run(["ph", str(toner), "--declared", "2.0", "--json"], capsys)
    assert code == 0
    payload = json.loads(out.split("--- JSON ---", 1)[1])
    assert payload["verdict"] == "consistent"
    assert payload["solution"]["activity"] == "davies"


def test_ph_ideal_flag(toner, capsys):
    code, out = _run(["ph", str(toner), "--declared", "2.0", "--ideal"], capsys)
    assert code == 0
    assert "ideal activity" in out


def test_ph_assume_inert(tmp_path, capsys):
    path = tmp_path / "gel.yaml"
    path.write_text(yaml.safe_dump({"ingredients": [
        {"inci_name": "Water", "percentage": 95.5},
        {"inci_name": "Lactic Acid", "percentage": 2.0},
        {"inci_name": "Sodium Lactate", "percentage": 2.0},
        {"inci_name": "Xanthan Gum", "percentage": 0.5},
    ]}))
    _, blocked = _run(["ph", str(path)], capsys)
    assert "not solved" in blocked
    code, solved = _run(["ph", str(path), "--assume-inert", "Xanthan Gum"], capsys)
    assert code == 0
    assert "Assumed inert by the caller: Xanthan Gum" in solved


def test_dose_known(capsys):
    code, out = _run(["dose", "Zinc Gluconate Anhydrous", "50"], capsys)
    assert code == 0
    assert "zinc" in out and "7.17" in out


def test_dose_ambiguous_exits_one(capsys):
    code, out = _run(["dose", "Zinc Gluconate", "50"], capsys)
    assert code == 1
    assert "ambiguous" in out


def test_dose_basis_and_json(capsys):
    code, out = _run(["dose", "Calcium Ascorbate Dihydrate", "1000", "--basis", "calcium",
                      "--json"], capsys)
    assert code == 0
    payload = json.loads(out.split("--- JSON ---", 1)[1])
    assert payload["status"] == "known"
    assert payload["basis"] == "calcium"


def test_ph_tolerance_flag(toner, capsys):
    code, out = _run(["ph", str(toner), "--declared", "2.2", "--tolerance", "0.05"], capsys)
    assert code == 1
    assert "0.05 tolerance" in out
