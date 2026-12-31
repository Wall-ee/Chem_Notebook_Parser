"""
SURF export utilities — Simple User-Friendly Reaction Format.

Follows the official SURF specification (Mueller et al., Roche, Mol. Inf. 2024/2025,
https://github.com/alexarnimueller/surf):
- Tab-delimited TXT/TSV file, one reaction per row, lowercase snake_case headers.
- Constant columns (CC), numbered flexible columns (FC), and trailing last columns.
- Component roles: startingmat, reagent, additive, catalyst, ligand, solvent, product.
- Solvents use `<role>_<i>_fraction` (0-1); non-solvents use `<role>_<i>_eq`.
- Products use `<product>_yield` in percent (0-100) and `<product>_yieldtype`.
"""

import csv
import math
from pathlib import Path
from typing import Any, Optional


SURF_CONST_COLS = [
    "rxn_id",
    "source_id",
    "source_type",
    "rxn_date",
    "rxn_type",
    "rxn_name",
    "rxn_tech",
    "temperature_deg_c",
    "time_h",
    "atmosphere",
    "stirring_shaking",
    "scale_mol",
    "concentration_mol_l",
]

SURF_LAST_COLS = ["provenance", "comment", "procedure"]

# Non-product component roles (FC); products are placed after these.
SURF_EDUCT_ROLES = (
    "startingmat",
    "reagent",
    "additive",
    "catalyst",
    "ligand",
    "solvent",
)

_COMPONENT_FIELD_ORDER = {
    "cas": 0,
    "name": 1,
    "eq": 2,
    "fraction": 3,
    "smiles": 4,
}

_PRODUCT_FIELD_ORDER = {
    "cas": 0,
    "name": 1,
    "ms": 2,
    "nmr": 3,
    "smiles": 4,
    "yield": 5,
    "yieldtype": 6,
}


def _clean_cell(value: Any) -> Any:
    """Make a value safe for single-line TSV cells (no embedded tabs/newlines)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return round(value, 8)
    if isinstance(value, str):
        text = " ".join(value.replace("\t", " ").replace("\r", " ").replace("\n", " ").split())
        return text
    return value


def _sort_key_for_fc(col: str):
    parts = col.split("_")
    if len(parts) >= 3 and parts[-2].isdigit():
        role, idx_s, field = parts[0], parts[-2], parts[-1]
        idx = int(idx_s)
        if role == "product":
            return (1, idx, _PRODUCT_FIELD_ORDER.get(field, 9))
        role_rank = SURF_EDUCT_ROLES.index(role) if role in SURF_EDUCT_ROLES else 8
        return (0, role_rank, idx, _COMPONENT_FIELD_ORDER.get(field, 9))
    return (2, 99, 99, 99)


def order_surf_columns(rows: list[dict[str, Any]]) -> list[str]:
    """Order columns per official ord2surf.py and drop columns that are entirely empty."""
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())

    def non_empty(col: str) -> bool:
        return any(r.get(col) not in (None, "") for r in rows)

    const_present = [c for c in SURF_CONST_COLS if c in all_keys and non_empty(c)]
    last_present = [c for c in SURF_LAST_COLS if c in all_keys and non_empty(c)]
    fc_keys = [
        c for c in all_keys
        if c not in SURF_CONST_COLS and c not in SURF_LAST_COLS and non_empty(c)
    ]
    # Distinguish known FC prefixes from extra snake_case columns; place known ones properly
    known_fc = [c for c in fc_keys if c.split("_")[0] in SURF_EDUCT_ROLES + ("product",)]
    extra_fc = [c for c in fc_keys if c.split("_")[0] not in SURF_EDUCT_ROLES + ("product",)]
    known_fc.sort(key=_sort_key_for_fc)
    return const_present + known_fc + sorted(extra_fc) + last_present


def write_surf(rows: list[dict[str, Any]], output_path: str, delimiter: str = "\t") -> str:
    """
    Write a list of SURF row dicts to a TAB-delimited SURF file (.txt / .tsv).
    Returns the written file path as a string.
    """
    if not rows:
        raise ValueError("Cannot write an empty SURF file (no reaction rows provided).")

    clean_rows = [{k: _clean_cell(v) for k, v in r.items()} for r in rows]
    headers = order_surf_columns(clean_rows)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=headers,
            delimiter=delimiter,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(clean_rows)
    return str(out)


def _component_eq(comp: dict) -> Optional[float]:
    if comp.get("eq") is not None:
        return float(comp["eq"])
    if comp.get("mmol") is not None:
        return None
    return None


def reaction_to_surf_row(
    data: dict[str, Any],
    source_id: Optional[str] = None,
    default_rxn_id: Optional[str] = None,
) -> dict[str, Any]:
    """Map an OrganicReactionSchema dict to one official SURF row dict."""
    components = data.get("components", []) or []

    notebook_page = data.get("notebook_page")
    reaction_label = data.get("reaction_label")
    rxn_id = (
        reaction_label
        or default_rxn_id
        or (f"nb{notebook_page}_rxn1" if notebook_page else "rxn_1")
    )
    rxn_id = str(rxn_id).strip().replace(" ", "_")

    # Group components into SURF roles; fall back unknown roles to reagent
    grouped: dict[str, list[dict]] = {r: [] for r in SURF_EDUCT_ROLES + ("product",)}
    for comp in components:
        role = str(comp.get("role", "")).lower().strip()
        if role not in grouped:
            role = "reagent"
        grouped[role].append(comp)

    # Limiting substrate: startingmat with eq closest to 1.0, else first startingmat
    start_mats = grouped["startingmat"]
    scale_mol = None
    if start_mats:
        limiting = min(
            start_mats,
            key=lambda c: abs((c.get("eq") if c.get("eq") is not None else 1.0) - 1.0),
        )
        if limiting.get("mmol") is not None:
            scale_mol = float(limiting["mmol"]) / 1000.0
        elif limiting.get("mass_g") is not None and limiting.get("mw"):
            scale_mol = float(limiting["mass_g"]) / float(limiting["mw"])

    # Solvent fractions from volume_ml (default 1.0 when single solvent)
    solvents = grouped["solvent"]
    vols = [s.get("volume_ml") for s in solvents if s.get("volume_ml") is not None]
    total_vol_ml = sum(vols) if vols else None

    row: dict[str, Any] = {
        "rxn_id": rxn_id,
        "source_id": source_id or data.get("notebook_page") or "",
        "source_type": "lab notebook",
        "rxn_date": data.get("date"),
        "rxn_type": data.get("reaction_type"),
        "temperature_deg_c": data.get("temperature_c"),
        "time_h": data.get("time_h"),
        "atmosphere": (data.get("atmosphere") or "UNSPECIFIED").upper(),
        "stirring_shaking": (data.get("stirring_shaking") or "UNSPECIFIED").upper(),
        "scale_mol": round(scale_mol, 8) if scale_mol is not None else None,
        "concentration_mol_l": (
            round(scale_mol / (total_vol_ml / 1000.0), 6)
            if scale_mol and total_vol_ml and total_vol_ml > 0
            else None
        ),
    }

    # Educt FC columns
    for role in SURF_EDUCT_ROLES:
        for i, comp in enumerate(grouped[role], start=1):
            prefix = f"{role}_{i}"
            if comp.get("cas"):
                row[f"{prefix}_cas"] = comp["cas"]
            else:
                row[f"{prefix}_name"] = comp.get("name")
            if role == "solvent":
                frac = None
                if comp.get("volume_ml") is not None and total_vol_ml:
                    frac = round(float(comp["volume_ml"]) / total_vol_ml, 6)
                elif len(solvents) == 1:
                    frac = 1.0
                row[f"{prefix}_fraction"] = frac
            else:
                eq_val = _component_eq(comp)
                if eq_val is None and role == "startingmat" and i == 1:
                    eq_val = 1.0
                row[f"{prefix}_eq"] = eq_val
            row[f"{prefix}_smiles"] = comp.get("smiles")

    # Product FC columns
    for i, comp in enumerate(grouped["product"], start=1):
        prefix = f"product_{i}"
        if comp.get("cas"):
            row[f"{prefix}_cas"] = comp["cas"]
        else:
            row[f"{prefix}_name"] = comp.get("name")
        row[f"{prefix}_smiles"] = comp.get("smiles")
        yield_pct = data.get("product_yield_pct")
        row[f"{prefix}_yield"] = yield_pct
        yield_type = data.get("product_yield_type")
        if not yield_type and yield_pct is not None:
            yield_type = "ISOLATED" if data.get("product_isolated_mass_g") else "UNKNOWN"
        row[f"{prefix}_yieldtype"] = yield_type or ("UNKNOWN" if yield_pct is not None else None)
        row[f"{prefix}_ms"] = data.get("ms_data")
        row[f"{prefix}_nmr"] = data.get("nmr_data")

    # Last columns: provenance, comment, procedure
    provenance_parts = [p for p in [data.get("operator"), "lab notebook"] if p]
    row["provenance"] = " ".join(provenance_parts)

    comment_lines = []
    table_details = []
    for role in SURF_EDUCT_ROLES + ("product",):
        for comp in grouped[role]:
            details = []
            if comp.get("label"):
                details.append(f"label={comp['label']}")
            if comp.get("mw") is not None:
                details.append(f"M={comp['mw']}")
            if comp.get("mass_g") is not None:
                details.append(f"m={comp['mass_g']}g")
            if comp.get("mmol") is not None:
                details.append(f"n={comp['mmol']}mmol")
            if comp.get("eq") is not None:
                details.append(f"eq={comp['eq']}")
            if comp.get("volume_ml") is not None:
                details.append(f"V={comp['volume_ml']}mL")
            if details:
                table_details.append(f"{comp.get('name')}({', '.join(details)})")
    if data.get("reaction_label"):
        comment_lines.append(f"Reaction label: {data['reaction_label']}")
    if table_details:
        comment_lines.append("Material table: " + "; ".join(table_details))
    if data.get("product_appearance"):
        comment_lines.append(f"Product: {data['product_appearance']}")
    if data.get("product_isolated_mass_g") is not None:
        comment_lines.append(f"Isolated mass: {data['product_isolated_mass_g']} g")
    if data.get("notes"):
        comment_lines.append(f"Notes: {data['notes']}")
    row["comment"] = " | ".join(comment_lines) if comment_lines else None

    row["procedure"] = data.get("procedure")
    return row


def reactions_to_surf_file(
    data: dict[str, Any],
    output_path: str,
    source_id: Optional[str] = None,
) -> str:
    """Convert one OrganicReactionSchema dict (or {'reactions': [...]}) to a SURF file."""
    if isinstance(data, dict) and "reactions" in data and isinstance(data["reactions"], list):
        items = data["reactions"]
    else:
        items = [data]
    rows = [
        reaction_to_surf_row(item, source_id=source_id, default_rxn_id=f"rxn_{i + 1}")
        for i, item in enumerate(items)
    ]
    return write_surf(rows, output_path)


MATERIAL_TABLE_COLS = [
    "rxn_id",
    "reaction_label",
    "label",
    "role",
    "name",
    "cas",
    "smiles",
    "mw",
    "mass_g",
    "mmol",
    "eq",
    "volume_ml",
]


def write_material_table(data: dict[str, Any], output_path: str, delimiter: str = "\t") -> str:
    """
    Write a long-format (one row per material/component) TSV table mirroring the notebook's
    Material columns (label, role, name, CAS, SMILES, M, m, n, eq, volume).
    Accepts a single OrganicReactionSchema dict or a {'reactions': [...]} batch dict.
    """
    if isinstance(data, dict) and "reactions" in data and isinstance(data["reactions"], list):
        items = data["reactions"]
    else:
        items = [data]

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        notebook_page = item.get("notebook_page")
        reaction_label = item.get("reaction_label")
        rxn_id = str(
            reaction_label
            or (f"nb{notebook_page}_rxn{idx}" if notebook_page else f"rxn_{idx}")
        ).strip().replace(" ", "_")
        for comp in item.get("components", []) or []:
            row = {"rxn_id": rxn_id, "reaction_label": reaction_label}
            for col in MATERIAL_TABLE_COLS[2:]:
                row[col] = comp.get(col)
            rows.append({k: _clean_cell(v) for k, v in row.items()})

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=MATERIAL_TABLE_COLS,
            delimiter=delimiter,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        writer.writerows(rows)
    return str(out)
