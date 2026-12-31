"""
demo.py — Run the lab notebook parser and display a formatted extraction summary.

Usage:
    python demo.py                              # CodeBuddy platform models (account credits)
    python demo.py --model kimi-k3.2-flash      # pick a specific CodeBuddy model
    python demo.py --provider openai            # OpenAI (OPENAI_API_KEY)
    python demo.py --provider gemini            # Gemini (GEMINI_API_KEY)
    python demo.py --login                      # log in to CodeBuddy via browser first
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from parser import extract_from_image, login_codebuddy
from surf_export import reactions_to_surf_file


# ── Display ────────────────────────────────────────────────────────────────────

def print_summary(data: dict) -> None:
    """Print a human-readable tiered summary of the extracted notebook data."""
    sep = "─" * 60

    print(f"\n{'═' * 60}")
    print("  LAB NOTEBOOK PARSER — EXTRACTION SUMMARY")
    print(f"{'═' * 60}\n")

    meta = data["page_metadata"]
    print(f"📄 Page {meta['page_number']}  |  {meta['date']}  |  continued from p.{meta.get('continued_from_page', '?')}")
    print(f"   Project: {meta['project_title']}\n")

    # Tier 1 — Plain Text
    print(sep)
    print("TIER 1 — PLAIN TEXT (sample)")
    print(sep)
    lines = data["raw_text_full"].strip().split("\n")
    for line in lines[:8]:
        print(f"  {line}")
    print(f"  ... ({len(lines)} lines total)\n")

    # Tier 2 — Special Symbols & Units
    print(sep)
    print("TIER 2 — SPECIAL SYMBOLS & UNITS")
    print(sep)
    run = data["deposition_run"]
    print(f"  Applied potential:    {run['applied_potential_V']} V vs {run['reference']}")
    print(f"  Current density:      {run['current_density_mA_per_cm2']} mA/cm²")
    print(f"  Electrode area:       {run['electrode_area_cm2']} cm²")
    print(f"  Duration:             {run['duration_min']} min = {run['duration_s']} s")
    print(f"  Rotation speed (ω):   {run['rotation_speed_rpm']} rpm")
    print(f"  Charge (Q):           {run['calculated_charge_C']} C")
    print(f"  Moles deposited:      {run['moles_deposited_mol']}")
    print(f"  Mass deposited:       {run['mass_deposited_g']}")
    print()
    print("  Temperature ramp:")
    for row in data["temperature_test"]["time_temperature_table"]:
        print(f"    {row['time']:>12}  →  {row['temperature_C']}°C")
    print()

    # Tier 3 — Chemistry
    print(sep)
    print("TIER 3 — CHEMISTRY")
    print(sep)
    elec = data["electrolyte"]
    print(f"  Electrolyte: {elec['description']}")
    for comp in elec["components"]:
        print(f"    • {comp['name']}  [{comp.get('concentration', '—')}]")
    for add in elec["additives"]:
        print(f"    + Additive: {add['name']} ({add['amount']})  — {add['preparation']}")
    print()
    print("  Electrodes:")
    es = data["electrode_setup"]
    print(f"    WE:  {es['working_electrode']['material']} {es['working_electrode']['type']}  ({es['working_electrode']['area']})")
    print(f"    CE:  {es['counter_electrode']}")
    print(f"    RE:  {es['reference_electrode']}")
    print(f"    Atm: {es.get('atmosphere', '—')},  {es.get('water_content', '—')}")
    print()
    print("  Reactions / equations:")
    for eq in data["electrochemistry_equations"]:
        print(f"    {eq}")
    print()
    print("  Chemical structures identified:")
    for struct in data["chemical_structures"]:
        smiles = struct.get("smiles") or "—"
        print(f"    [{struct['type']}] {struct['name']}")
        print(f"      SMILES: {smiles}")
        print(f"      Role:   {struct['role_in_experiment']}")
    print()

    # Tier 4 — Experiment Interpretation
    print(sep)
    print("TIER 4 — EXPERIMENT INTERPRETATION")
    print(sep)
    print(f"  Goal:    {data['goal']}")
    print(f"  Run ID:  {data['deposition_run']['run_id']}")
    print()
    print("  Observations:")
    for obs in data["observations_and_results"]:
        print(f"    • {obs}")
    print()

    # Ambiguous readings
    if data.get("ambiguous_readings"):
        print(sep)
        print("⚠  AMBIGUOUS READINGS (flagged)")
        print(sep)
        for amb in data["ambiguous_readings"]:
            print(f"  [{amb['location']}]")
            print(f"    Raw:  \"{amb['raw_text']}\"")
            print(f"    → {amb['interpretation']}")
        print()

    # Extraction metadata
    if "_extraction_metadata" in data:
        m = data["_extraction_metadata"]
        print(sep)
        print(f"  Model: {m['model']}  |  Tokens: {m['input_tokens']} in / {m['output_tokens']} out")

    print(f"{'═' * 60}\n")


def print_reaction_summary(data: dict, surf_path: str | None = None) -> None:
    """Print a human-readable summary of an organic reaction extraction."""
    sep = "─" * 60
    print(f"\n{'═' * 60}")
    print("  ORGANIC REACTION — EXTRACTION SUMMARY")
    print(f"{'═' * 60}\n")
    print(f"  Date: {data.get('date')}  |  Page: {data.get('notebook_page')}  |  Type: {data.get('reaction_type')}")
    print(f"  Temp: {data.get('temperature_c')} °C  |  Time: {data.get('time_h')} h  |  Atm: {data.get('atmosphere')}")
    print(f"  Yield: {data.get('product_yield_pct')}% ({data.get('product_yield_type')}), "
          f"isolated mass: {data.get('product_isolated_mass_g')} g  {data.get('product_appearance') or ''}\n")
    print(sep)
    print("  COMPONENTS (label | role | name | M | m(g) | n(mmol) | eq | vol(mL))")
    print(sep)
    for c in data.get("components", []):
        print(f"  {str(c.get('label')):>6} | {c.get('role'):11} | {c.get('name')}")
        print(f"         M={c.get('mw')}  m={c.get('mass_g')}g  n={c.get('mmol')}mmol  eq={c.get('eq')}  V={c.get('volume_ml')}mL")
        print(f"         SMILES: {c.get('smiles')}")
    print()
    print(sep)
    print("  PROCEDURE (verbatim)")
    print(sep)
    print(f"  {data.get('procedure')}\n")
    if data.get("ambiguous_readings"):
        print("  AMBIGUOUS READINGS:")
        for a in data["ambiguous_readings"]:
            print(f"    [{a['location']}] '{a['raw_text']}' → {a['interpretation']}")
        print()
    m = data.get("_extraction_metadata", {})
    print(f"  Model: {m.get('model')} | Credits: {m.get('credits')} | Tokens: {m.get('input_tokens')} in / {m.get('output_tokens')} out")
    if surf_path:
        print(f"  SURF exported → {surf_path}")
    print(f"{'═' * 60}\n")


# ── Entry Point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Lab Notebook Parser")
    parser.add_argument(
        "--image",
        default="data/Example_Lab_Notebook_Page.jpg",
        help="Path to the lab notebook image (default: data/Example_Lab_Notebook_Page.jpg)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (default: output/parsed_notebook.json for json, output/<image>.surf.txt for surf)",
    )
    parser.add_argument(
        "--provider",
        choices=["codebuddy", "workbuddy", "openai", "gemini"],
        default="codebuddy",
        help="Model provider (default: codebuddy — uses CodeBuddy credits and bundled models)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id override (e.g. kimi-k3.1-pro, kimi-k3.2-flash, hy4.1-flash, gpt-4o)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL override (e.g. http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--format",
        choices=["json", "surf"],
        default="json",
        help="Export format: json (default) or SURF (Simple User-Friendly Reaction Format, TAB-delimited TXT)",
    )
    parser.add_argument(
        "--mode",
        choices=["electrochemistry", "reaction"],
        default=None,
        help="Extraction schema mode (default: reaction for SURF export, electrochemistry otherwise)",
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="Log in to CodeBuddy via browser first, then run extraction",
    )
    args = parser.parse_args()

    if args.login:
        login_codebuddy()

    mode = args.mode or ("reaction" if args.format == "surf" else "electrochemistry")
    data = extract_from_image(
        args.image,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        mode=mode,
    )

    surf_path = None
    if args.format == "surf":
        surf_path = args.output or f"output/{Path(args.image).stem}.surf.txt"
        reactions_to_surf_file(data, surf_path, source_id=args.image)
        # Also save the structured extraction JSON alongside for reference
        json_path = Path(surf_path).with_suffix("").with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ SURF file saved → {surf_path}  (structured JSON → {json_path})\n")
        print_reaction_summary(data, surf_path)
    else:
        out = args.output or "output/parsed_notebook.json"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ Full JSON saved → {out}\n")
        if mode == "reaction":
            print_reaction_summary(data)
        else:
            print_summary(data)


if __name__ == "__main__":
    main()