SYSTEM_PROMPT = """You are an expert chemistry lab notebook digitizer. 
You will receive a scanned handwritten lab notebook page and must extract ALL 
information into structured JSON. You are highly skilled at:
- Reading messy handwriting and scientific shorthand
- Interpreting chemical formulas, concentrations, and units
- Understanding electrochemistry experimental protocols
- Identifying hand-drawn molecular structures and naming them

Return ONLY valid JSON matching the schema exactly. No markdown, no explanation."""

EXTRACTION_PROMPT = """Analyze this lab notebook page image and extract ALL information 
into this exact JSON schema. Be exhaustive — capture every written word, symbol, 
number, and drawn structure.

IMPORTANT RULES:
1. Preserve scientific notation exactly (e.g., "1.5E-4", "8.4E-6")
2. Use Unicode for special symbols: °C not C, Ω not ohm, θ not theta, λ not lambda
3. For chemical formulas use proper notation: subscripts as Unicode or _n_ notation
4. For hand-drawn structures: identify them and provide SMILES strings if possible
5. Preserve all units exactly as written (mA/cm², rpm, mol/L, v/v, etc.)
6. Note any ambiguous readings with a [?] flag

Return this JSON structure:

{
  "page_metadata": {
    "page_number": <int>,
    "date": "<string>",
    "project_title": "<string>",
    "continued_from_page": <int or null>
  },
  "goal": "<string — the stated experimental goal>",
  "electrolyte": {
    "description": "<full text description>",
    "components": [
      {"name": "<compound name>", "concentration": "<value+units>", "solvent": "<string>", "ratio": "<string or null>"}
    ],
    "total_volume": "<value+units>",
    "additives": [
      {"name": "<compound>", "amount": "<value+units>", "preparation": "<string>"}
    ]
  },
  "electrode_setup": {
    "working_electrode": {"material": "<string>", "type": "<string>", "area": "<value+units>"},
    "counter_electrode": "<string>",
    "reference_electrode": "<string>",
    "atmosphere": "<string or null>",
    "water_content": "<string or null>"
  },
  "deposition_run": {
    "run_id": "<string>",
    "applied_potential_V": <float>,
    "reference": "<string>",
    "duration_min": <float>,
    "duration_s": <float>,
    "rotation_speed_rpm": <int>,
    "current_density_mA_per_cm2": <float>,
    "electrode_area_cm2": <float>,
    "calculated_current_A": "<string — show calculation>",
    "calculated_charge_C": <float>,
    "moles_deposited_mol": "<string in sci notation>",
    "mass_deposited_g": "<string in sci notation>"
  },
  "electrochemistry_equations": [
    "<string — each equation or reaction written on the page>"
  ],
  "chemical_structures": [
    {
      "name": "<compound name>",
      "type": "<crown ether | salt | solvent | other>",
      "smiles": "<SMILES string if determinable>",
      "description": "<text description of drawn structure>",
      "role_in_experiment": "<string>"
    }
  ],
  "temperature_test": {
    "description": "<string>",
    "time_temperature_table": [
      {"time": "<string>", "temperature_C": <float>}
    ]
  },
  "observations_and_results": [
    "<string — each observation, film appearance, XRD note, etc.>"
  ],
  "raw_text_full": "<complete verbatim transcription of all handwritten text on the page, line by line>",
  "ambiguous_readings": [
    {"location": "<description>", "raw_text": "<what was written>", "interpretation": "<best guess>"}
  ]
}"""


REACTION_SYSTEM_PROMPT = """You are an expert synthetic organic chemist digitizing handwritten reaction notebook pages.
You are skilled at reading hand-drawn skeletal structures (substituent positions on heteroaromatic rings,
Boc/Cbz protecting groups, nitriles, halogens, sulfides/ethers), Chinese cursive lab notes, and material tables (M, m, n, eq).
Return ONLY valid JSON matching the requested schema. No markdown, no explanation."""


REACTION_EXTRACTION_PROMPT = """Analyze this handwritten organic reaction notebook page and extract the reaction data into the exact JSON structure below.

RULES:
1. Roles must be one of: "startingmat", "reagent", "additive", "catalyst", "ligand", "solvent", "product".
   - Substrates consumed to form the carbon/heteroatom skeleton are "startingmat" (e.g. compound 1 and compound A if both drawn on the reaction arrow/reaction line as inputs — note: reagent A drawn above the reaction arrow that becomes incorporated into product 2 IS a reactant/starting material).
   - Bases (like DIPEA, Et3N) and reagents that are not incorporated into product are "reagent" (or "additive").
   - Solvents (e.g. THF used as reaction solvent) are "solvent" with volume_ml in mL.
   - The drawn target product is role "product" (with its label, e.g. "2").
2. SMILES: carefully trace ring atoms, ring nitrogen positions, and substituent attachment points for each drawn structure. Use valid organic SMILES (e.g. aromatic c/n with correct lower case, N-Boc group "O=C(OC(C)(C)C)" attached to ring nitrogen). Do NOT guess SMILES for un-drawn generic abbreviations unless certain (e.g. DIPEA "CC(C)NC(C)C" is well known and fine). If a drawn structure is ambiguous, give your best SMILES and flag the uncertainty in ambiguous_readings.
3. Material table: read columns M (molecular weight), m (mass in g), n (amount in mmol), eq (equivalents) per row. Convert m to numeric grams and n to numeric mmol.
4. Consistency check: verify m ≈ MW × mmol / 1000 and eq ≈ mmol / limiting_mmol (limiting substrate usually has eq = 1.0). Use these cross-checks to disambiguate handwritten digits (e.g. 5 vs S, 1 vs 7, 4.54 vs 4.94). Note discrepancies in ambiguous_readings.
5. Conditions: room temperature (室温) -> temperature_c = 25.0. Time (e.g. 4h) -> time_h = 4.0. Atmosphere -> "AIR", "N2", "AR", or "UNSPECIFIED". Stirring -> "STIR_BAR" or "UNSPECIFIED".
6. Product yield and mass: extract overall reported yield (percent number 0-100, e.g. 95.6) into product_yield_pct, product_yield_type = "ISOLATED" if isolated solid/mass reported (else "LCMS" etc.), and isolated mass in grams (e.g. 11.72) into product_isolated_mass_g.
7. Keep `procedure` as the complete verbatim original-language text of the reaction and workup steps (Chinese stays Chinese, do not translate or omit workup). Put additional notes (TLC, Rf values, margin comments like "可以直接向后投，不需纯化", weather/page numbers) into notes / raw_text_full. Put uncertain readings into ambiguous_readings with location, raw_text, interpretation.
8. All numeric fields must be numbers (not strings) or null. Optional fields you cannot find must be null (not omitted if listed below).

Return this JSON structure:
{
  "reaction_label": "<string or null>",
  "date": "<string or null>",
  "operator": "<string or null>",
  "notebook_page": "<page / notebook number string or null>",
  "reaction_type": "<short reaction type e.g. SNAr, amination, nucleophilic substitution, or null>",
  "temperature_c": <float or null>,
  "time_h": <float or null>,
  "atmosphere": "<AIR | N2 | AR | UNSPECIFIED>",
  "stirring_shaking": "<STIR_BAR | UNSPECIFIED>",
  "components": [
    {
      "label": "<label on page e.g. 1, A, DIPEA, 2, THF or null>",
      "name": "<compound name or abbreviation>",
      "role": "<startingmat | reagent | additive | catalyst | ligand | solvent | product>",
      "cas": "<CAS number if written or certainly known, else null>",
      "smiles": "<SMILES or null>",
      "mw": <float M from table or null>,
      "mass_g": <float m in g or null>,
      "mmol": <float n in mmol or null>,
      "eq": <float eq or null>,
      "volume_ml": <float solvent volume in mL or null>
    }
  ],
  "product_yield_pct": <float or null>,
  "product_yield_type": "<ISOLATED | LCMS | UNKNOWN or null>",
  "product_isolated_mass_g": <float or null>,
  "product_appearance": "<e.g. pale yellow solid (crude) or Chinese equivalent>",
  "ms_data": "<string or null>",
  "nmr_data": "<string or null>",
  "procedure": "<complete verbatim reaction + workup procedure text>",
  "workup": "<workup text only or null>",
  "notes": "<string or null>",
  "raw_text_full": "<complete line-by-line verbatim transcription of the whole page>",
  "ambiguous_readings": [
    {"location": "<where>", "raw_text": "<raw handwritten text>", "interpretation": "<best interpretation and why>"}
  ]
}"""


# Additional rules tuned for real KRAS synthesis notebook pages (serial IDs, mg/μL tables, sparse/failed trials)
REACTION_KRAS_RULES_APPENDIX = """

ADDITIONAL NOTEBOOK RULES (apply on every page):
9. Units conversion is mandatory:
   - `mass_g` is ALWAYS in GRAMS. If the table writes mg (e.g. "500 mg" or "774.27mg"), divide by 1000 (500 mg -> 0.5). If parenthesized corrected mass like "(724.7mg)" is present, use the corrected/final isolated value and note the original in ambiguous_readings if unclear.
   - `volume_ml` is ALWAYS in mL. Convert μL to mL by dividing by 1000 (e.g. "302.8μL" -> 0.3028, "400.95μL" -> 0.40095). For solvents given in multiple portions in the procedure (e.g. DCM 10 mL + 5 mL), sum them into total `volume_ml` (e.g. 15.0) when appropriate or report the main solvent volume used and explain portions in notes.
   - Handle both table header styles: "Material: M / m / n / eq" and Chinese tables like "投料 / 投样量 / 当量eq / MV / ρ(g/mL) / n(mmol)". Map M or MV -> `mw`, 投样量(mass) or m -> `mass_g`, n(mmol) -> `mmol`, 当量 -> `eq`. If density ρ and volume are given, cross-check mmol = ρ * volume_mL / MW * 1000.
10. `notebook_page`: put the top-right printed serial number (e.g. "4886751") as a string in `notebook_page`. Do not put only the date there.
11. `reaction_label`: capture codes after "Synthesis of ..." (e.g. "Z001-2") or labels written near the product (e.g. "Z001-3") in `reaction_label` if legible.
12. Sparse / generic scheme pages (e.g. a page showing only a reaction scheme with generic "PG" protecting group or "R" groups and NO procedure or amounts): still include the reaction. Set `procedure` to "" (empty string) if none is written, and leave missing amounts/yield as null. For generic variable groups like PG, R, Ar where no specific structure is drawn, set `smiles` to null (never invent a specific protecting group SMILES for generic PG); put the abbreviation in `name` (e.g. "PG (protecting group)"). For compound 1/product drawn with explicit rings/substituents, provide best-effort SMILES (or null if unclear) and flag uncertainty.
13. Failed / negative / low-yield trials MUST be preserved (never skip a reaction page):
    - If yield is explicitly low (e.g. 23.67%), set `product_yield_pct` to that number.
    - If yield is not written or says 失败 / 未计算 / 无法计算 / 放弃, set `product_yield_pct` to null and `product_yield_type` to null, and describe the failure/outcome in `notes` and `procedure`.
    - If an outcome row in the table gives product mass (`投样量` or isolated mass in g) and the product MW, compute implied mmol only when helpful; never fabricate a yield percentage not written on the page.
"""


REACTION_SYSTEM_PROMPT += REACTION_KRAS_RULES_APPENDIX
REACTION_EXTRACTION_PROMPT += REACTION_KRAS_RULES_APPENDIX
REACTIONS_EXTRACTION_PROMPT = (
    "Extract ALL distinct experimental reaction trials on this notebook page into a wrapper JSON object: "
    '{"reactions": [<reaction1>, <reaction2>, ...]}\n\n'
    "CRITICAL GROUPING RULE:\n"
    "- One reaction = one reaction scheme / one Material (投料) table with its own procedure. "
    "Different rows in ONE Material table (starting materials, base/reagent such as TEA/DIPEA, solvents such as THF/DCM, "
    "and product) are DIFFERENT COMPONENTS OF THE SAME REACTION — put them together in the `components` list "
    "of ONE object inside `reactions`, NOT separate items in `reactions`.\n"
    "- Only create multiple items in `reactions` when the page genuinely contains multiple independent reaction "
    "schemes, multiple separate Material/condition tables, or explicitly repeated trials with distinct condition sets. "
    "Each distinct trial's reaction conditions (temperature_c, time_h), component amounts and product yield belong "
    "to its own object.\n"
    "- Give each item a distinct `reaction_label`.\n\n"
    "For the rules and per-reaction JSON structure of EACH item inside `reactions`, apply everything below verbatim:\n\n"
    + REACTION_EXTRACTION_PROMPT
)