# Lab Notebook Parser

A domain-aware parser that extracts structured, machine-readable JSON from handwritten chemistry lab notebook pages using Vision-Language Models (VLMs), with native export to **SURF** (Simple User-Friendly Reaction Format) for organic synthesis reactions.

Built to digitize dense experimental records — electrochemistry pages (Li electrodeposition, glyme electrolytes) and organic synthesis pages (reaction schemes, material tables `M / m / n / eq`, Chinese procedure & workup notes) — by combining VLM vision with strict Pydantic schema validation, ambiguity flagging, and optional RDKit SMILES verification.

---

## Why Standard OCR Fails

Off-the-shelf OCR (Tesseract, Google Cloud Vision) is optimized for printed, flat text. Handwritten scientific notebooks break it in three specific ways:

**Glyph ambiguity** — a researcher's `1`, `l`, and `I` can be identical strokes; `5` and `S` look alike; `z` written without a crossbar looks like `2`. Cross-checking against chemical constraints (e.g. `m = M × n`, equivalents, yield × MW) resolves values OCR cannot.

**Semantically load-bearing shorthand** — superscripts, subscripts, and symbols (`mA/cm²`, `2θ = 2.1°`, `ω = 1600 rpm`, Boc protecting groups) carry critical scientific meaning. OCR strips formatting or outputs corrupt Unicode.

**Non-textual content** — hand-drawn skeletal chemical structures (crown ethers, heteroaromatics, bicyclic scaffolds) require chemistry domain knowledge to interpret, name, and convert to SMILES notation.

This parser uses a VLM backbone — **CodeBuddy platform built-in models** (default, consuming CodeBuddy/WorkBuddy account credits or a `CODEBUDDY_API_KEY`), **OpenAI** vision models (e.g. `gpt-4o`), or **Google Gemini** (`gemini-2.5-flash`). Anthropic/Claude is not used.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                   Input: Notebook page image                 │
└──────────────────────────────┬───────────────────────────────┘
                               │ base64 image + prompt
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                    VLM Provider Layer                        │
│  • Default: CodeBuddy headless CLI (stream-json single-shot) │
│    - uses codebuddy-agent-sdk bundled binary or PATH binary  │
│    - strips inherited IDE session/broker CODEBUDDY_* vars    │
│    - --disallowedTools + --permission-mode dontAsk (no hang) │
│    - process-group isolation & timeout kill                  │
│  • Optional: OpenAI (OPENAI_API_KEY / OPENAI_BASE_URL)       │
│  • Optional: Gemini (GEMINI_API_KEY)                         │
└──────────────────────────────┬───────────────────────────────┘
                               │ raw JSON string
                               ▼
┌──────────────────────────────────────────────────────────────┐
│              Post-Processing & Validation Layer              │
│  mode="electrochemistry": unit / sci-notation normalization  │
│      -> LabNotebookPageSchema (Pydantic)                     │
│  mode="reaction":                                           │
│      -> OrganicReactionSchema (Pydantic)                     │
│      -> optional RDKit SMILES validation (invalid -> null    │
│         + flagged in ambiguous_readings)                    │
└──────────────────────────────┬───────────────────────────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                 ▼
┌─────────────────────────────┐   ┌────────────────────────────┐
│   Output: Structured JSON   │   │ Output: SURF (.surf.txt)   │
│   --format json (default)   │   │ --format surf (TSV TXT)    │
└─────────────────────────────┘   └────────────────────────────┘
```

### Key design decisions

**Two extraction modes**
- `mode="electrochemistry"` (default for JSON): uses `LabNotebookPageSchema` with the original electrodeposition fields (`deposition_run`, `electrolyte`, etc.).
- `mode="reaction"` (default for SURF): uses `OrganicReactionSchema` for organic synthesis pages — component roles (`startingmat`, `reagent`, `additive`, `catalyst`, `ligand`, `solvent`, `product`), `M` / `m(g)` / `n(mmol)` / `eq` / `volume_ml`, SMILES, reaction conditions, yield, isolated mass, verbatim `procedure`, `notes`, and `ambiguous_readings`.

**SMILES generation with null fallback & RDKit check** — SMILES are generated from drawn structures. When `rdkit` is installed, `post_process_reaction()` validates every SMILES; unparseable SMILES are set to `null` (protecting downstream pipelines from garbage strings) and preserved in `ambiguous_readings` for manual review.

**Cross-checking + ambiguity flagging** — the reaction prompt instructs the model to cross-check `m ≈ M × n / 1000`, equivalents, and theoretical yield mass (`n × M_product × yield%`) to disambiguate handwritten digits, and to flag remaining uncertainties rather than silently guessing.

**Reliable CodeBuddy CLI invocation** — CodeBuddy's `codebuddy-headless` ignores `--tools ""` (commander treats `""` as falsy), and default permission mode blocks non-interactive runs on tool approval prompts. This parser therefore passes explicit `--disallowedTools` with `--permission-mode dontAsk`, `--max-turns 3`, and `--no-session-persistence`, strips inherited IDE `CODEBUDDY_*` session/broker variables, and runs the child in its own process group so timeouts cleanly kill the whole tree.

---

## Repository Structure

```
labnotebook-parser/
├── src/
│   ├── __init__.py
│   ├── parser.py          # Core orchestration, CodeBuddy/OpenAI/Gemini callers, .env loader, post-processing
│   ├── prompts.py         # Electrochemistry + organic reaction system/extraction prompts
│   ├── schemas.py         # Pydantic schemas: LabNotebookPageSchema and OrganicReactionSchema
│   └── surf_export.py     # Official SURF TSV mapping, column ordering, and file writer
├── data/
│   ├── Example_Lab_Notebook_Page.jpg   # Electrochemistry sample page
│   └── test_image.png                  # Organic synthesis sample page (scheme + M/m/n/eq table + procedure)
├── tests/
│   ├── __init__.py
│   ├── test_parser.py     # Post-processing, schema, CodeBuddy CLI subprocess mock & routing tests
│   └── test_surf_export.py # SURF mapping, TSV formatting, column order & RDKit filter tests
├── output/                # Generated JSON and SURF files (git-ignored)
├── demo.py                # CLI entry point
├── batch_pdf_surf.py      # Concurrent PDF batch extractor with per-page cache -> combined SURF
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

Requires Python >= 3.10. `codebuddy-agent-sdk` ships the `codebuddy-headless` binary inside its wheel, so **no separate `npm install` of the CodeBuddy CLI is needed** (an existing `codebuddy` binary on `PATH` is also supported).

```bash
git clone https://github.com/VAP2999/Lab_Notebook_Parser.git
cd labnotebook-parser

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

# Optional: enables automatic SMILES validation (drops invalid SMILES to null)
pip install rdkit
```

---

## Usage

### Run with CodeBuddy platform models (default — consumes account credits)

Authentication has two options:

**Option A: `.env` API Key (recommended for scripts — verified end-to-end)**

1. Get an API Key (`ck_` or `pt_` prefix):
   - China edition: <https://copilot.tencent.com/profile/>
   - Overseas edition: <https://www.codebuddy.ai/profile/keys>
2. Put it in `.env` at the project root (`.env` is in `.gitignore`; `codebuddy_key` and `CODEBUDDY_API_KEY` are both accepted):

```dotenv
codebuddy_key=ck-your-api-key
CODEBUDDY_INTERNET_ENVIRONMENT=internal
```

`load_dotenv()` in `src/parser.py` loads `.env` automatically without overriding existing environment variables, and maps `codebuddy_key` to `CODEBUDDY_API_KEY`. When an API key is used and `CODEBUDDY_INTERNET_ENVIRONMENT` is unset, it defaults to `internal` (China). You can also export env vars manually:

```bash
export CODEBUDDY_API_KEY="ck-your-api-key"
export CODEBUDDY_INTERNET_ENVIRONMENT=internal   # China edition required; overseas leaves unset
python demo.py
```

**Option B: one-time browser login (reuses stored CLI login credentials)**

```bash
python demo.py --login        # opens browser to authorize; credentials saved to ~/.codebuddy / Keychain
python demo.py
```

```python
from src.parser import login_codebuddy
login_codebuddy(environment="internal")  # China default; pass None for overseas
```

> **Note**: browser login needs access to macOS Keychain and writes to `~/.codebuddy`. If running from inside an agent/IDE sandbox that blocks those, run `--login` in a regular terminal once, then subsequent API calls work. `.env` API key authentication avoids interactive login entirely.

### Model selection and vision compatibility on CodeBuddy headless CLI

Default model is `kimi-k3.2-flash` (override with `--model` or `CODEBUDDY_MODEL`).

**Important**: not every model in the WorkBuddy IDE dropdown accepts inline base64 images through the headless CLI:
- **Verified to receive inline images and read pages correctly**: `kimi-k3.1-pro`, `kimi-k3-2`, `qwen4-max`, `glm-5.4`, `step-5` (and `hy4.1-flash-free`).
- **HY4 (`hy4std`) / `hy`**: in headless CLI tests, text responds in ~4s, but image requests only deliver the file path to the model — HY4 itself replies *“我目前只有图片路径，没有图片内容”*. Do **not** use `hy4std` for image OCR via this CLI path.
- Avoid tier aliases like `fast-model` when cost predictability matters: `fast-model` is a dynamic alias that resolved to free `hy4.1-flash-free` on one call and paid `step-5` on another. Explicit model IDs give predictable pricing.

Reference credit multipliers (China edition; check your own account model list for exact rates):

| Model ID | Credit multiplier | Notes |
|---|---|---|
| `hy4.1-flash` | x0.03 | Cheapest flash tier |
| `glm-5.3-flash` | x0.08 | Low-cost flash |
| `kimi-k3.2-flash` | x0.10 | Default model |
| `glm-5.4` | x0.69 | Mid-high end, inline vision verified |
| `kimi-k3.1-pro` | x0.97 | High-end vision (strong structure/SMILES + consistency checks) |
| `kimi-k3-2` | x1.62 | High-end Kimi K3, inline vision verified, fast on simple queries |
| `fast-model` | x0.15 (varies) | Tier alias — backing model varies, avoid for batch cost control |

### Export in SURF format (Simple User-Friendly Reaction Format)

SURF is the tabular reaction format proposed by Mueller et al. (Roche, *Molecular Informatics*, DOI [`10.1002/minf.202400361`](https://doi.org/10.1002/minf.202400361), reference repo `alexarnimueller/surf`).

`surf_export.py` writes files matching the official conventions:
- **TAB-delimited `.txt` (TSV)**, UTF-8, **one physical line per reaction** (tabs/newlines inside text cells are collapsed to spaces), lowercase `snake_case` headers.
- **Official column order**: `SURF_CONST_COLS` (`rxn_id`, `source_id`, `source_type`, `rxn_date`, `rxn_type`, `temperature_deg_c`, `time_h`, `atmosphere`, `stirring_shaking`, `scale_mol`, `concentration_mol_l`) → non-product FC columns (`startingmat_*`, `reagent_*`, `additive_*`, `catalyst_*`, `ligand_*`, `solvent_*`) → `product_<i>_*` columns → trailing `provenance`, `comment`, `procedure`. Columns that are completely empty across all rows are omitted.
- **Component mapping**:
  - Identifiers: `<role>_<i>_cas` when CAS is known, otherwise `<role>_<i>_name` (both supported by official converters).
  - Stoichiometry: `<role>_<i>_eq` for starting materials/reagents; `solvent_<i>_fraction` (0–1, computed from solvent volumes) for solvents.
  - `scale_mol` is computed from the limiting starting material (`mmol / 1000`), and `concentration_mol_l` from `scale_mol / total_solvent_volume_L` when solvent volume is known.
  - `product_<i>_yield` is written as a **percentage in 0–100** (e.g. `95.6`) with `product_<i>_yieldtype` (e.g. `ISOLATED`), plus `ms`/`nmr` if reported.
  - Detailed `M / m / n / eq` values and product appearance/notes are preserved in `comment`, and the verbatim procedure in `procedure`.

Run it:

```bash
# test_image.png -> mode="reaction" -> SURF .txt + sidecar .json
python demo.py --image data/test_image.png --format surf --model kimi-k3.1-pro
# Writes:
#   output/test_image.surf.txt  (SURF file)
#   output/test_image.json      (full validated OrganicReactionSchema dict + metadata)

# If a page genuinely has MULTIPLE independent reactions/trials (separate schemes or
# separate Material/condition tables), use --mode reactions to export MULTIPLE SURF rows.
# Note: rows inside ONE Material table are materials of ONE reaction, not separate SURF rows.
python demo.py --image multi_rxn_page.png --format surf --mode reactions --model kimi-k3-2

# If you instead want one row per material (mirroring the Material table with M/m/n/eq columns):
python demo.py --image data/test_image.png --format materials
# Writes output/test_image.materials.txt (TAB-delimited; columns:
# rxn_id, reaction_label, label, role, name, cas, smiles, mw, mass_g, mmol, eq, volume_ml)
# Also available as a library: write_material_table(data, "out.tsv") from src.surf_export.

# Electrochemistry page to JSON (default):
python demo.py

# Custom image / output path:
python demo.py --image path/to/page.png --format surf --output path/to/reaction.txt
python demo.py --image path/to/page.png --output path/to/result.json

# Batch: whole scanned PDF -> combined SURF written next to the PDF (resumes via per-page cache)
python batch_pdf_surf.py "/path/to/notebook.pdf" --model kimi-k3-2 --workers 4

# Switch provider explicitly:
python demo.py --image data/test_image.png --format surf --provider openai --model gpt-4o
python demo.py --image data/test_image.png --format surf --provider gemini
```

### Use as a library

```python
from src.parser import extract_from_image, extract_to_surf

# 1. Electrochemistry page (default mode, default model kimi-k3.2-flash)
result = extract_from_image("data/Example_Lab_Notebook_Page.jpg")
print(result["deposition_run"]["calculated_charge_C"])
print(result["_extraction_metadata"])  # includes model, tokens, credits, duration_ms

# 2. Organic reaction page -> validated dict (no file write)
rxn = extract_from_image("data/test_image.png", mode="reaction", model="kimi-k3.1-pro")

# 3. Organic reaction page -> SURF file directly
result, surf_path = extract_to_surf("data/test_image.png", output_path="output/rxn.surf.txt", model="kimi-k3.1-pro")

# 4. Convert already-extracted reaction dicts to SURF manually
from src.surf_export import reactions_to_surf_file, write_surf, reaction_to_surf_row
reactions_to_surf_file(rxn, "output/rxn.txt")
# Multiple reactions (multiple rows in one SURF file):
reactions_to_surf_file({"reactions": [rxn, rxn]}, "output/batch.surf.txt")
```

---

## Output Schemas

### `LabNotebookPageSchema` (`mode="electrochemistry"`, default)

| Field | Type | Description |
|---|---|---|
| `page_metadata` | object | Page number, date, project title, continuation link |
| `goal` | string | Stated experimental goal |
| `electrolyte` | object | Components, concentrations, volumes, additives |
| `electrode_setup` | object | WE/CE/RE materials, area, atmosphere |
| `deposition_run` | object | Applied potential, current, charge, moles, mass |
| `electrochemistry_equations` | list[str] | All equations written on the page |
| `chemical_structures` | list[dict] | Name, type, SMILES, description per drawn structure |
| `temperature_test` | object | Time → temperature table |
| `observations_and_results` | list[str] | Film observations, XRD peaks, notes |
| `raw_text_full` | string | Complete verbatim transcription, line by line |
| `ambiguous_readings` | list[dict] | Flagged uncertain readings with best-guess interpretations |

### `OrganicReactionSchema` (`mode="reaction"`, SURF source data)

| Field | Type | Description |
|---|---|---|
| `reaction_label` / `notebook_page` / `date` / `operator` | string \| null | Identifiers / provenance from the page |
| `reaction_type` | string \| null | Short reaction type (e.g. `SNAr`) |
| `temperature_c` / `time_h` | float \| null | Temperature in °C (room temp = 25) and time in hours |
| `atmosphere` / `stirring_shaking` | string \| null | `AIR`/`N2`/`AR`/`UNSPECIFIED`, `STIR_BAR`/`UNSPECIFIED` |
| `components` | list[dict] | Each: `label`, `name`, `role`, `cas`, `smiles`, `mw`, `mass_g`, `mmol`, `eq`, `volume_ml` |
| `product_yield_pct` / `product_yield_type` | float / string \| null | Percent yield (0–100) and type (`ISOLATED` etc.) |
| `product_isolated_mass_g` / `product_appearance` | float / string \| null | Isolated product mass and appearance |
| `procedure` / `workup` / `notes` | string / string / string \| null | Verbatim procedure, workup, extra notes (TLC, margins) |
| `raw_text_full` / `ambiguous_readings` | string / list[dict] | Full transcription and uncertainty flags |

---

## Token & Credit Usage Reference

CodeBuddy responses return `input_tokens`, `output_tokens`, `duration_ms`, and actual `credits` consumed (from CLI session cost metadata) in `result["_extraction_metadata"]`. Measured examples on this machine:

| Image | Model (requested → actual) | Input / Output tokens | Credits | Wall time |
|---|---|---|---|---|
| `Example_Lab_Notebook_Page.jpg` (electrochemistry) | `fast-model` → `step-5` | 5,483 / 15,065 | 8.01 | ~210 s |
| `data/test_image.png` (organic → SURF) | `kimi-k3.1-pro` | 55,263 / 15,256 | 39.48 | ~277 s |

> Why `kimi-k3.1-pro` used many input/output tokens on `test_image.png`: the model attempted disallowed tool calls (each denied and fed back into context under `--max-turns 3`) and generated long reasoning. For cheaper runs, use explicit low-multiplier models (`kimi-k3.2-flash` x0.10, `hy4.1-flash` x0.03) or OpenAI/Gemini providers.

OpenAI and Gemini per-page costs follow their official per-token pricing (~1,850 input and ~1,650 output tokens for the electrochemistry prompt).

---

## Testing

Unit tests run offline with mocked providers/subprocesses (no API calls, no credits consumed):

```bash
pytest tests/
# If running inside an IDE sandbox where /var/folders temp creation is restricted:
pytest tests/ --basetemp=.pytest_cache/tmp
```

Coverage includes post-processing/unit normalization, both Pydantic schemas, SURF column ordering and TSV escaping, multi-row export, CodeBuddy provider routing & env sanitization, non-retryable 4xx handling, and RDKit invalid-SMILES filtering.

---

## Extending This

**SURF → ORD / UDM / Reaction SMILES** — SURF `.txt` outputs can be fed directly to the official `alexarnimueller/surf` scripts (`surf2ord.py`, `surf2udm.py`, `surf2rxnsmiles.py`).

**RDKit extensions** — basic SMILES validity checking is built in; can be extended to canonicalization enforcement, 2D structure rendering, or RDKit MW-vs-table MW consistency checks.

**Confidence scoring** — add a second pass prompting the model to score per-field confidence (0–1) for human review.

**Database adapter** — the Pydantic model dumps map directly to relational tables, and SURF rows are already flat tabular records.

**Batch processing** — wrap `extract_from_image()` or `extract_to_surf()` over a directory of images and concatenate with `write_surf(rows, "all.surf.txt")`.
