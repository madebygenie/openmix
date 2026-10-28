"""Tests for the MCP tools added for mixture pH and dose basis."""

import pytest

pytest.importorskip("mcp")

from openmix.mcp_server import convert_dose_basis, solve_mixture_ph  # noqa: E402

TONER = [
    {"inci_name": "Water", "percentage": 91.0},
    {"inci_name": "Glycolic Acid", "percentage": 8.0},
    {"inci_name": "Phenoxyethanol", "percentage": 1.0},
]


def test_solve_mixture_ph():
    assert "Mixture pH (charge balance, Davies activity)" in solve_mixture_ph(TONER)


def test_solve_mixture_ph_declared():
    out = solve_mixture_ph(TONER, declared_ph=3.8)
    assert "UNREACHABLE" in out
    assert "Sodium Hydroxide to reach it" in out


def test_solve_mixture_ph_assume_inert():
    gel = [*TONER, {"inci_name": "Xanthan Gum", "percentage": 0.5}]
    assert "not solved" in solve_mixture_ph(gel)
    assert "Assumed inert" in solve_mixture_ph(gel, assume_inert=["Xanthan Gum"])


def test_solve_mixture_ph_rejects_bad_input():
    assert solve_mixture_ph(TONER, activity="extended").startswith("Invalid activity")
    bad = [{"inci_name": "Water", "percentage": 150.0}]
    assert solve_mixture_ph(bad).startswith("Invalid input")


def test_convert_dose_basis():
    assert "7.17" in convert_dose_basis("Zinc Gluconate Anhydrous", 50)
    assert "ambiguous" in convert_dose_basis("Zinc Gluconate", 50)
    assert "unknown" in convert_dose_basis("Unobtainium Citrate")
    assert convert_dose_basis("Zinc Oxide", -1).startswith("Invalid input")


def test_tools_are_registered():
    import asyncio

    from openmix.mcp_server import mcp

    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert {"solve_mixture_ph", "convert_dose_basis"} <= names


def test_solve_mixture_ph_tolerance():
    from openmix.mixture_ph import solve_ph

    declared = solve_ph(TONER).ph + 0.3
    assert "consistent" in solve_mixture_ph(TONER, declared_ph=declared)
    assert "UNREACHABLE" in solve_mixture_ph(TONER, declared_ph=declared, tolerance=0.1)
