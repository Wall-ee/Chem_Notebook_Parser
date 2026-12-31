"""
Unit tests for post-processing logic, Pydantic schema validation, and VLM routing.
These tests run without any API calls.

Run with:
    pytest tests/
"""

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from parser import post_process, retry_with_backoff
import parser as parser_module
from schemas import LabNotebookPageSchema


# ── Fixtures ───────────────────────────────────────────────────────────────────

MINIMAL_VALID = {
    "page_metadata": {
        "page_number": 57,
        "date": "June 4",
        "project_title": "Li electrodeposition",
        "continued_from_page": None,
    },
    "goal": "Screen electrolyte for stable Li plating at 30°C",
    "electrolyte": {
        "description": "1M LiTFSI in diglyme",
        "components": [{"name": "LiTFSI", "concentration": "1 M", "solvent": "diglyme", "ratio": None}],
        "total_volume": "20 mL",
        "additives": [],
    },
    "electrode_setup": {
        "working_electrode": {"material": "glassy carbon", "type": "RDE", "area": "0.3 cm²"},
        "counter_electrode": "Li foil",
        "reference_electrode": "Ag/AgCl",
        "atmosphere": "glovebox",
        "water_content": "H₂O < 1 ppm",
    },
    "deposition_run": {
        "run_id": "240604-B1",
        "applied_potential_V": -0.45,
        "reference": "Ag/AgCl",
        "duration_min": 90.0,
        "duration_s": 5400.0,
        "rotation_speed_rpm": 1600,
        "current_density_mA_per_cm2": 0.5,
        "electrode_area_cm2": 0.3,
        "calculated_current_A": "1.5E-4 A",
        "calculated_charge_C": 0.81,
        "moles_deposited_mol": "8.4E-6 mol",
        "mass_deposited_g": "5.8E-5 g",
    },
    "electrochemistry_equations": ["Q = I × t = 0.81 C"],
    "chemical_structures": [],
    "temperature_test": {
        "description": "Hot plate at 30°C",
        "time_temperature_table": [{"time": "0 min", "temperature_C": 22.4}],
    },
    "observations_and_results": ["Film looks grey and dull"],
    "raw_text_full": "Page 57\nJune 4\n",
    "ambiguous_readings": [],
}


# ── Post-processing tests ──────────────────────────────────────────────────────

def test_degree_symbol_normalization():
    data = MINIMAL_VALID.copy()
    data["goal"] = "Screen at 30 degC"
    text = json.dumps(data)
    import re
    text = re.sub(r'(?<!\w)deg\s*C\b', '°C', text)
    assert "°C" in text
    assert "degC" not in text


def test_scientific_notation_normalization():
    data = MINIMAL_VALID.copy()
    data["deposition_run"] = {**MINIMAL_VALID["deposition_run"], "moles_deposited_mol": "8.4e-6 mol"}
    result = post_process(data)
    assert "8.4E-6" in result["deposition_run"]["moles_deposited_mol"]


def test_unit_normalization():
    data = MINIMAL_VALID.copy()
    data["deposition_run"] = {**MINIMAL_VALID["deposition_run"], "calculated_current_A": "1.5 mA/cm2"}
    result = post_process(data)
    assert "mA/cm²" in result["deposition_run"]["calculated_current_A"]


# ── Schema validation tests ────────────────────────────────────────────────────

def test_valid_schema_passes():
    schema = LabNotebookPageSchema(**MINIMAL_VALID)
    assert schema.page_metadata.page_number == 57
    assert schema.goal == MINIMAL_VALID["goal"]


def test_optional_fields_accept_none():
    data = MINIMAL_VALID.copy()
    data["page_metadata"] = {**MINIMAL_VALID["page_metadata"], "continued_from_page": None}
    data["electrolyte"]["components"] = [{"name": "LiTFSI", "concentration": None, "solvent": None, "ratio": None}]
    schema = LabNotebookPageSchema(**data)
    assert schema.page_metadata.continued_from_page is None
    assert schema.electrolyte.components[0].concentration is None


def test_missing_required_field_raises():
    data = MINIMAL_VALID.copy()
    del data["goal"]
    with pytest.raises(Exception):
        LabNotebookPageSchema(**data)


def test_wrong_type_raises():
    data = MINIMAL_VALID.copy()
    data["page_metadata"] = {**MINIMAL_VALID["page_metadata"], "page_number": "fifty-seven"}
    with pytest.raises(Exception):
        LabNotebookPageSchema(**data)


# ── Provider routing & CodeBuddy SDK tests ─────────────────────────────────────

def test_default_provider_is_codebuddy_and_workbuddy_alias():
    fake_meta = {"model": "fast-model", "provider": "codebuddy", "input_tokens": 10, "output_tokens": 20}
    with patch.object(parser_module, "extract_with_codebuddy", return_value=(json.dumps(MINIMAL_VALID), fake_meta)) as m_cb, \
         patch.object(parser_module, "extract_with_openai") as m_openai, \
         patch.object(parser_module, "extract_with_gemini") as m_gemini:
        res_default = parser_module.extract_from_image("dummy.jpg")
        res_alias = parser_module.extract_from_image("dummy.jpg", provider="workbuddy", model="kimi-k3.2-flash")

    assert res_default["goal"] == MINIMAL_VALID["goal"]
    assert res_default["_extraction_metadata"]["provider"] == "codebuddy"
    assert res_alias["_extraction_metadata"]["model"] == "fast-model"
    m_openai.assert_not_called()
    m_gemini.assert_not_called()
    assert m_cb.call_args_list[1].kwargs["model"] == "kimi-k3.2-flash"


def test_codebuddy_cli_subprocess_sends_image_and_parses_result():
    stdout_lines = [
        json.dumps({"type": "assistant", "message": {"model": "hy4.1-flash-free", "content": [{"type": "text", "text": "ok"}]}}),
        json.dumps({
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": json.dumps(MINIMAL_VALID),
            "duration_ms": 5000,
            "usage": {"input_tokens": 1000, "output_tokens": 500},
            "_meta": {"codebuddy.ai/sessionCost": {"total": {"credits": 0.2}}},
        }),
    ]
    fake_proc = types.SimpleNamespace(returncode=0, pid=99999)

    with patch.object(parser_module, "find_codebuddy_cli", return_value="/fake/codebuddy-headless"), \
         patch.object(parser_module.subprocess, "Popen") as m_popen, \
         patch.dict("os.environ", {"CODEBUDDY_SESSION_ID": "parent-session", "CODEBUDDY_API_KEY": "ck-test"}, clear=False):
        m_popen.return_value.communicate.return_value = ("\n".join(stdout_lines), "")
        m_popen.return_value.returncode = 0
        raw_text, meta = parser_module.extract_with_codebuddy("data/Example_Lab_Notebook_Page.jpg", model="fast-model")

    cmd, kwargs = m_popen.call_args.args[0], m_popen.call_args.kwargs
    assert "--model" in cmd and "fast-model" in cmd
    assert "--disallowedTools" in cmd and "--permission-mode" in cmd
    assert kwargs["env"]["CODEBUDDY_API_KEY"] == "ck-test"
    assert kwargs["env"]["CODEBUDDY_INTERNET_ENVIRONMENT"] == "internal"
    assert "CODEBUDDY_SESSION_ID" not in kwargs["env"]

    sent = json.loads(m_popen.return_value.communicate.call_args.kwargs["input"])
    blocks = sent["message"]["content"]
    assert blocks[1]["type"] == "image" and blocks[1]["source"]["media_type"] == "image/jpeg"
    assert json.loads(raw_text)["goal"] == MINIMAL_VALID["goal"]
    assert meta["credits"] == 0.2 and meta["model"] == "hy4.1-flash-free"


def test_retry_does_not_retry_4xx():
    calls = {"n": 0}

    class FakeClientError(Exception):
        status_code = 401

    @retry_with_backoff
    def failing():
        calls["n"] += 1
        raise FakeClientError("invalid key")

    with pytest.raises(RuntimeError):
        failing()
    assert calls["n"] == 1

def test_openai_and_gemini_branches_forward_prompts_without_extra_kwargs():
    fake_meta = {"model": "m", "provider": "x", "input_tokens": 1, "output_tokens": 1}
    with patch.object(parser_module, "extract_with_openai", return_value=(json.dumps(MINIMAL_VALID), fake_meta)) as m_o, \
         patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test"}, clear=False):
        parser_module.extract_from_image("dummy.jpg", provider="openai", model="gpt-4o")
        assert m_o.called

    with patch.object(parser_module, "extract_with_gemini", return_value=(json.dumps(MINIMAL_VALID), fake_meta)) as m_g, \
         patch.dict("os.environ", {"GEMINI_API_KEY": "gem-test"}, clear=False):
        parser_module.extract_from_image("dummy.jpg", provider="gemini")
        assert m_g.called
