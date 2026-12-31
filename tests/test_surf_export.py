"""
Unit tests for SURF (Simple User-Friendly Reaction Format) export.
Runs offline without any API calls.
"""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from schemas import OrganicReactionSchema
from surf_export import (
    SURF_CONST_COLS,
    SURF_LAST_COLS,
    reaction_to_surf_row,
    reactions_to_surf_file,
)


REACTION_SAMPLE = {
    "reaction_label": "rxn-001",
    "date": "7.12",
    "operator": None,
    "notebook_page": "0537251",
    "reaction_type": "SNAr",
    "temperature_c": 25.0,
    "time_h": 4.0,
    "atmosphere": "AIR",
    "stirring_shaking": "UNSPECIFIED",
    "components": [
        {
            "label": "1", "name": "chloro-substituted pyridine", "role": "startingmat",
            "smiles": "N#Cc1nc(SC)c(Cl)cc1Cl", "mw": 220.1, "mass_g": 1.09, "mmol": 4.54, "eq": 1.0,
        },
        {
            "label": "A", "name": "Boc-piperazine", "role": "startingmat",
            "smiles": "O=C(OC(C)(C)C)N1CCNCC1", "mw": 212.3, "mass_g": 1.01, "mmol": 4.77, "eq": 1.05,
        },
        {
            "label": "DIPEA", "name": "DIPEA", "role": "reagent",
            "smiles": "CC(C)NC(C)C", "mw": 129.2, "mass_g": 1.47, "mmol": 11.35, "eq": 2.5,
        },
        {
            "label": "THF", "name": "THF", "role": "solvent",
            "smiles": "C1CCOC1", "volume_ml": 20.0,
        },
        {
            "label": "2", "name": "product 2", "role": "product",
            "smiles": "Cc1sc(N2CCN(C(=O)OC(C)(C)C)CC2)c(C#N)cc1Cl",
        },
    ],
    "product_yield_pct": 95.6,
    "product_yield_type": "ISOLATED",
    "product_isolated_mass_g": 11.72,
    "product_appearance": "pale yellow solid (crude)",
    "procedure": "将化合物1溶于THF中\n加入A、DIPEA，室温反应4h。\t用EA萃取",
    "notes": "可以直接向后投，不需纯化",
    "raw_text_full": "raw...",
    "ambiguous_readings": [],
}


def test_reaction_schema_validates_sample():
    obj = OrganicReactionSchema(**REACTION_SAMPLE)
    assert obj.product_yield_pct == 95.6
    assert len(obj.components) == 5


def test_reaction_to_surf_row_values():
    row = reaction_to_surf_row(REACTION_SAMPLE, source_id="test_image.png")
    assert row["rxn_id"] == "rxn-001"
    assert row["source_type"] == "lab notebook"
    assert row["scale_mol"] == pytest.approx(0.00454)
    assert row["concentration_mol_l"] == pytest.approx(0.00454 / 0.020)
    assert row["startingmat_1_eq"] == 1.0 and row["startingmat_2_eq"] == 1.05
    assert row["reagent_1_eq"] == 2.5 and row["reagent_1_cas" if "reagent_1_cas" in row else "reagent_1_name"] == "DIPEA"
    assert row["solvent_1_fraction"] == 1.0
    assert "solvent_1_eq" not in row  # solvents use fraction, not eq
    assert row["product_1_yield"] == 95.6 and row["product_1_yieldtype"] == "ISOLATED"


def test_write_surf_is_valid_tab_delimited_and_ordered(tmp_path):
    out = tmp_path / "test.surf.txt"
    reactions_to_surf_file(REACTION_SAMPLE, str(out), source_id="test_image.png")

    text = out.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) == 2  # header + exactly 1 data row (embedded newlines stripped)

    headers = lines[0].split("\t")
    assert all(h.islower() and " " not in h for h in headers)
    expected_const = [c for c in SURF_CONST_COLS if c in headers]
    assert headers[:len(expected_const)] == expected_const
    # product columns come after educt FC columns, last_cols at the very end
    prod_pos = [i for i, h in enumerate(headers) if h.startswith("product_")]
    assert prod_pos and min(prod_pos) > max(i for i, h in enumerate(headers) if h.startswith("startingmat_"))
    assert headers[-len([c for c in SURF_LAST_COLS if c in headers]):] == [
        c for c in SURF_LAST_COLS if c in headers
    ]

    parsed = list(csv.DictReader(lines, delimiter="\t"))
    assert len(parsed) == 1
    assert parsed[0]["rxn_id"] == "rxn-001"
    assert "用EA萃取" in parsed[0]["procedure"]


def test_multi_reaction_export(tmp_path):
    out = tmp_path / "multi.tsv"
    reactions_to_surf_file({"reactions": [REACTION_SAMPLE, REACTION_SAMPLE]}, str(out))
    rows = list(csv.DictReader(out.open(encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 2


def test_post_process_reaction_drops_invalid_smiles():
    rdkit = pytest.importorskip("rdkit")
    from parser import post_process_reaction
    import copy

    data = copy.deepcopy(REACTION_SAMPLE)
    data["components"][0]["smiles"] = "N#Cc1nc(Sc)c(Cl)cc1Cl"  # invalid Sc tokenization
    out = post_process_reaction(data)
    assert out["components"][0]["smiles"] is None
    assert any("SMILES" in a["location"] for a in out["ambiguous_readings"])


def test_multi_reactions_dict_exports_multiple_surf_rows(tmp_path):
    import copy
    r2 = copy.deepcopy(REACTION_SAMPLE)
    r2["reaction_label"] = "rxn-002"
    r2["temperature_c"] = 50.0
    r2["product_yield_pct"] = 88.0
    out = tmp_path / "multi_surf.txt"
    reactions_to_surf_file({"reactions": [REACTION_SAMPLE, r2]}, str(out))

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # 1 header + 2 reaction rows
    rows = list(csv.DictReader(lines, delimiter="\t"))
    assert [r["rxn_id"] for r in rows] == ["rxn-001", "rxn-002"]
    assert [float(r["temperature_deg_c"]) for r in rows] == [25.0, 50.0]


def test_write_material_table_has_one_row_per_material(tmp_path):
    from surf_export import write_material_table

    out = tmp_path / "materials.txt"
    write_material_table(REACTION_SAMPLE, str(out))
    rows = list(csv.DictReader(out.open(encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 5  # 5 components in Material table -> 5 rows
    assert [r["label"] for r in rows] == ["1", "A", "DIPEA", "THF", "2"]
    assert float(rows[2]["mw"]) == pytest.approx(129.2)
    assert float(rows[2]["eq"]) == pytest.approx(2.5)


def test_post_process_reactions_validates_batch():
    from parser import post_process_reactions

    res = post_process_reactions({"reactions": [REACTION_SAMPLE, REACTION_SAMPLE]})
    assert len(res["reactions"]) == 2
    with pytest.raises(Exception):
        post_process_reactions({"reactions": []})
