"""
Lab Notebook Parser — Core Module

Extracts structured data from handwritten chemistry lab notebook pages
using a Vision-Language Model (VLM) with tiered extraction and post-processing.

Supported backends (no Anthropic/Claude):
- CodeBuddy platform built-in models via official `codebuddy-agent-sdk`
  (consumes CodeBuddy/WorkBuddy account credits, e.g. fast-model, kimi-k3.2-flash)
- OpenAI official or any OpenAI-compatible API (`OPENAI_API_KEY` / `OPENAI_BASE_URL`)
- Google Gemini (`GEMINI_API_KEY`)

Default provider: `codebuddy` (CodeBuddy platform credits).
"""

import os
import asyncio
import signal
import shutil
import subprocess
import base64
import json
import re
import sys
import time
from pathlib import Path

try:
    from prompts import (
        SYSTEM_PROMPT,
        EXTRACTION_PROMPT,
        REACTION_SYSTEM_PROMPT,
        REACTION_EXTRACTION_PROMPT,
        REACTIONS_EXTRACTION_PROMPT,
    )
    from schemas import LabNotebookPageSchema, OrganicReactionSchema, OrganicReactionBatchSchema
    from surf_export import reactions_to_surf_file, write_material_table
except ImportError:
    try:
        from src.prompts import (
            SYSTEM_PROMPT,
            EXTRACTION_PROMPT,
            REACTION_SYSTEM_PROMPT,
            REACTION_EXTRACTION_PROMPT,
            REACTIONS_EXTRACTION_PROMPT,
        )
        from src.schemas import LabNotebookPageSchema, OrganicReactionSchema, OrganicReactionBatchSchema
        from src.surf_export import reactions_to_surf_file, write_material_table
    except ImportError:
        sys.path.append(str(Path(__file__).parent))
        from prompts import (
            SYSTEM_PROMPT,
            EXTRACTION_PROMPT,
            REACTION_SYSTEM_PROMPT,
            REACTION_EXTRACTION_PROMPT,
            REACTIONS_EXTRACTION_PROMPT,
        )
        from schemas import LabNotebookPageSchema, OrganicReactionSchema, OrganicReactionBatchSchema
        from surf_export import reactions_to_surf_file, write_material_table


MEDIA_TYPE_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

CODEBUDDY_DEFAULT_MODEL = "kimi-k3.2-flash"
CODEBUDDY_PROVIDERS = ("codebuddy", "workbuddy")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_dotenv(env_path: Path | None = None) -> None:
    """
    Lightweight `.env` loader (no external dependency). Loads KEY=VALUE pairs from
    `<project_root>/.env` (or given path) without overriding existing env vars.
    Maps lowercase `codebuddy_key` to `CODEBUDDY_API_KEY` if not set.
    """
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    if os.environ.get("codebuddy_key") and "CODEBUDDY_API_KEY" not in os.environ:
        os.environ["CODEBUDDY_API_KEY"] = os.environ["codebuddy_key"]

def load_image_as_base64(image_path: str) -> tuple[str, str]:
    """Load an image file and return (base64_data, media_type)."""
    path = Path(image_path)
    media_type = MEDIA_TYPE_MAP.get(path.suffix.lower(), "image/jpeg")
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, media_type


def post_process(raw: dict) -> dict:
    """
    Normalize units, fix common OCR artifacts, and standardize scientific notation.
    Validates the result against the Pydantic schema before returning.
    """
    text = json.dumps(raw)

    # Normalize degree symbols
    text = re.sub(r'(?<!\w)deg\s*C\b', '°C', text)
    text = re.sub(r'(?<!\w)degC\b', '°C', text)

    # Standardize scientific notation (e.g. 1.5e-4 → 1.5E-4)
    text = re.sub(r'(\d+\.\d+)[eE](-?\d+)', lambda m: f"{m.group(1)}E{m.group(2)}", text)

    # Normalize unit abbreviations
    unit_replacements = {
        r'\bmA/cm2\b': 'mA/cm²',
        r'\bcm2\b': 'cm²',
        r'\bv/v\b': 'v/v',
    }
    for pattern, replacement in unit_replacements.items():
        text = re.sub(pattern, replacement, text)

    processed_dict = json.loads(text)
    validated = LabNotebookPageSchema(**processed_dict)
    return validated.model_dump()


def post_process_reaction(raw: dict) -> dict:
    """
    Validate and serialize an extracted organic reaction against OrganicReactionSchema.
    When RDKit is installed, validates component SMILES; unparseable SMILES are set to
    None (protecting downstream pipelines from garbage structures) and flagged in
    ambiguous_readings with the original text.
    """
    validated = OrganicReactionSchema(**raw)
    result = validated.model_dump()

    try:
        from rdkit import Chem
    except ImportError:
        return result

    ambiguous = result.setdefault("ambiguous_readings", [])
    for comp in result.get("components", []):
        smiles = comp.get("smiles")
        if smiles and not Chem.MolFromSmiles(smiles):
            ambiguous.append({
                "location": f"SMILES of component '{comp.get('name')}' ({comp.get('role')})",
                "raw_text": smiles,
                "interpretation": "RDKit SMILES parse failed; SMILES omitted (set to null) pending manual check.",
            })
            comp["smiles"] = None
    return result


def post_process_reactions(raw: dict) -> dict:
    """Validate a multi-reaction page (OrganicReactionBatchSchema) and apply per-reaction checks."""
    if not isinstance(raw, dict) or not isinstance(raw.get("reactions"), list) or not raw["reactions"]:
        raise ValueError("Multi-reaction extraction returned no reactions.")
    validated = OrganicReactionBatchSchema(**raw)
    return {
        "reactions": [
            post_process_reaction(r.model_dump()) for r in validated.reactions
        ]
    }


# ── Retry Logic ────────────────────────────────────────────────────────────────

def retry_with_backoff(api_call_func):
    """
    Decorator that retries an API call up to 5 times with exponential backoff
    (delays: 1s, 2s, 4s, 8s, 16s). Non-retryable client errors (4xx except
    408/409/429) are raised immediately. Raises RuntimeError after retries fail.
    """
    def wrapper(*args, **kwargs):
        delays = [1, 2, 4, 8, 16]
        for attempt, delay in enumerate(delays):
            try:
                return api_call_func(*args, **kwargs)
            except Exception as e:
                status_code = getattr(e, "status_code", None)
                non_retryable = (
                    isinstance(status_code, int)
                    and 400 <= status_code < 500
                    and status_code not in (408, 409, 429)
                )
                if non_retryable or attempt == len(delays) - 1:
                    raise RuntimeError(
                        f"API call failed (attempt {attempt + 1}/{len(delays)}). "
                        f"Original error: {e}"
                    ) from e
                time.sleep(delay)
    return wrapper


# ── Provider Callers ───────────────────────────────────────────────────────────

def login_codebuddy(environment: str | None = "internal") -> str:
    """
    Perform a one-time browser login for CodeBuddy SDK/CLI and cache credentials locally.
    Pass environment="internal" for China edition (default), or None for overseas edition.
    """
    import webbrowser
    from codebuddy_agent_sdk import authenticate

    async def _login():
        auth = await authenticate(environment=environment)
        if auth.auth_url:
            print(f"Open this URL in your browser to log in to CodeBuddy:\n  {auth.auth_url}\n")
            webbrowser.open(auth.auth_url)
        result = await auth.wait(timeout=300)
        return result.userinfo.user_name or result.userinfo.user_id

    username = asyncio.run(_login())
    print(f"✓ Logged in to CodeBuddy as {username}. Credentials saved for future runs.")
    return username


def find_codebuddy_cli() -> str:
    """Locate `codebuddy-headless` (bundled with codebuddy-agent-sdk) or `codebuddy` on PATH."""
    env_path = os.environ.get("CODEBUDDY_CODE_PATH")
    if env_path and Path(env_path).is_file():
        return env_path

    binary_name = "codebuddy-headless.exe" if sys.platform.startswith("win") else "codebuddy-headless"
    try:
        import codebuddy_agent_sdk

        bundled = Path(codebuddy_agent_sdk.__file__).resolve().parent / "bin" / binary_name
        if bundled.is_file():
            return str(bundled)
    except ImportError:
        pass

    for name in (binary_name, "codebuddy", "cbc"):
        found = shutil.which(name)
        if found:
            return found

    raise RuntimeError(
        "CodeBuddy CLI not found. Install it via: pip install codebuddy-agent-sdk "
        "(bundles codebuddy-headless) or npm install -g @tencent-ai/codebuddy-code."
    )


def extract_with_codebuddy(
    image_path: str,
    model: str | None = None,
    api_key: str | None = None,
    internet_environment: str | None = None,
    timeout: float = 300.0,
    system_prompt: str = SYSTEM_PROMPT,
    extraction_prompt: str = EXTRACTION_PROMPT,
) -> tuple[str, dict]:
    """
    Call CodeBuddy/WorkBuddy platform built-in models via the headless CLI single-shot
    stream-json pipe (`codebuddy-headless -p --input-format stream-json`), consuming
    account credits (or using `CODEBUDDY_API_KEY`).

    - Disables built-in tools (`--tools ""`) and session persistence for pure VLM calls.
    - Strips inherited IDE/broker CODEBUDDY_* env vars so child CLI runs cleanly.
    """
    cli_path = find_codebuddy_cli()
    resolved_model = model or os.environ.get("CODEBUDDY_MODEL") or CODEBUDDY_DEFAULT_MODEL
    image_data, media_type = load_image_as_base64(image_path)

    # Strip inherited IDE session / sandbox-broker vars that interfere with a child CLI
    keep_keys = {"CODEBUDDY_CODE_PATH", "PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "SHELL", "TZ"}
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("CODEBUDDY_") or k in keep_keys
    }
    # Keep proxy / SSL vars needed for outbound HTTPS
    for k, v in os.environ.items():
        if k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "ssl_cert_file", "ssl_cert_dir"):
            env[k] = v

    resolved_key = api_key or os.environ.get("CODEBUDDY_API_KEY")
    if resolved_key:
        env["CODEBUDDY_API_KEY"] = resolved_key
    region = (
        internet_environment
        or os.environ.get("CODEBUDDY_INTERNET_ENVIRONMENT")
        or ("internal" if resolved_key else None)
    )
    if region:
        env["CODEBUDDY_INTERNET_ENVIRONMENT"] = region

    user_msg = {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "text", "text": extraction_prompt},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data,
                    },
                },
            ],
        },
    }

    print(f"[2/4] Sending to CodeBuddy platform model ({resolved_model})...")
    # Note: `--tools ""` is ignored by commander.js; explicitly deny built-in tools and use
    # dontAsk permission mode so the CLI never blocks on interactive tool approval prompts.
    cmd = [
        cli_path,
        "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--model", resolved_model,
        "--system-prompt", system_prompt,
        "--disallowedTools",
        "Bash,PowerShell,Write,Edit,NotebookEdit,Read,Glob,Grep,Agent,WebFetch,WebSearch,TaskCreate,TaskGet,TaskUpdate,TaskList,TaskStop,TaskOutput",
        "--permission-mode", "dontAsk",
        "--max-turns", "3",
        "--no-session-persistence",
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_text, stderr_text = proc.communicate(input=json.dumps(user_msg) + "\n", timeout=timeout)
    except subprocess.TimeoutExpired as e:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise RuntimeError(f"CodeBuddy CLI timed out after {timeout}s.") from e

    result_obj = None
    assistant_texts: list[str] = []
    model_used = resolved_model

    for line in (stdout_text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") == "result":
            result_obj = obj
        elif obj.get("type") == "assistant":
            model_used = (obj.get("message") or {}).get("model") or model_used
            for block in (obj.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text":
                    assistant_texts.append(block.get("text", ""))

    if result_obj is None or result_obj.get("is_error"):
        err_detail = ""
        if result_obj:
            err_detail = str(result_obj.get("result") or result_obj.get("errors") or result_obj.get("subtype"))
        raise RuntimeError(
            f"CodeBuddy CLI failed (exit={proc.returncode}). {err_detail}\n"
            f"{(stderr_text or '')[-1500:]}"
        )

    raw_text = (result_obj.get("result") or "".join(assistant_texts)).strip()
    if not raw_text:
        raise RuntimeError(f"CodeBuddy model returned empty output: {(stderr_text or '')[-1000:]}")

    usage = result_obj.get("usage") or {}
    session_cost = ((result_obj.get("_meta") or {}).get("codebuddy.ai/sessionCost") or {}).get("total") or {}
    metadata = {
        "model": model_used,
        "requested_model": resolved_model,
        "provider": "codebuddy",
        "input_tokens": usage.get("input_tokens", 0) or 0,
        "output_tokens": usage.get("output_tokens", 0) or 0,
        "credits": session_cost.get("credits"),
        "duration_ms": result_obj.get("duration_ms", 0) or 0,
    }
    return raw_text, metadata


@retry_with_backoff
def extract_with_openai(
    image_path: str,
    api_key: str,
    model: str = "gpt-4o",
    base_url: str | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    extraction_prompt: str = EXTRACTION_PROMPT,
) -> tuple[str, dict]:
    """Send image to OpenAI or an OpenAI-compatible endpoint and return raw JSON + metadata."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    image_data, media_type = load_image_as_base64(image_path)

    print(f"[2/4] Sending to OpenAI-compatible Vision API ({model})...")
    response = client.chat.completions.create(
        model=model,
        max_tokens=4096,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": extraction_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_data}",
                        },
                    },
                ],
            },
        ],
    )

    raw_text = (response.choices[0].message.content or "").strip()
    usage = getattr(response, "usage", None)
    metadata = {
        "model": model,
        "provider": "openai",
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
    }
    if base_url:
        metadata["base_url"] = base_url
    return raw_text, metadata


@retry_with_backoff
def extract_with_gemini(
    image_path: str,
    api_key: str,
    model: str = "gemini-2.5-flash",
    system_prompt: str = SYSTEM_PROMPT,
    extraction_prompt: str = EXTRACTION_PROMPT,
) -> tuple[str, dict]:
    """Send image to Google Gemini and return raw JSON text + metadata."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    image_bytes = Path(image_path).read_bytes()
    mime_type = MEDIA_TYPE_MAP.get(Path(image_path).suffix.lower(), "image/jpeg")

    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        temperature=0.1,
    )

    print(f"[2/4] Sending to Gemini Vision API ({model})...")
    response = client.models.generate_content(
        model=model,
        contents=[image_part, extraction_prompt],
        config=config,
    )

    raw_text = response.text.strip()
    metadata = {
        "model": model,
        "provider": "gemini",
        "input_tokens": getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
        "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
    }
    return raw_text, metadata


# ── Orchestration ──────────────────────────────────────────────────────────────

def extract_from_image(
    image_path: str,
    provider: str = "codebuddy",
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    codebuddy_environment: str | None = None,
    mode: str = "electrochemistry",
    timeout: float = 300.0,
) -> dict:
    """
    Main extraction entry point.

    Args:
        image_path: Path to the lab notebook image file.
        provider:   "codebuddy" (default, consumes CodeBuddy credits) | "openai" | "gemini".
                    "workbuddy" is accepted as an alias for "codebuddy".
        api_key:    Optional API key override (CODEBUDDY_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY).
        model:      Optional model id override (e.g. kimi-k3.1-pro, gpt-4o).
        base_url:   Optional OpenAI-compatible base URL override (OpenAI provider only).
        codebuddy_environment: Optional CodeBuddy environment ("internal" for China, etc.).
        timeout:    Per-call timeout in seconds for the CodeBuddy CLI (default: 300).
        mode:       "electrochemistry" (LabNotebookPageSchema), "reaction"
                    (single OrganicReactionSchema), or "reactions" (batch of all
                    independent reactions on the page for multi-row SURF export).

    Returns:
        Validated structured dict matching the selected schema.
    """
    provider = provider.lower()
    if provider in CODEBUDDY_PROVIDERS:
        provider = "codebuddy"
    if provider not in ("codebuddy", "openai", "gemini"):
        raise ValueError(
            f"Unknown provider '{provider}'. Choose from codebuddy, openai, gemini."
        )
    mode = mode.lower()
    if mode not in ("electrochemistry", "reaction", "reactions"):
        raise ValueError(
            f"Unknown mode '{mode}'. Choose from electrochemistry, reaction, reactions."
        )

    load_dotenv()
    print(f"[1/4] Loading image: {image_path}")

    if mode == "reactions":
        sys_prompt, ext_prompt = REACTION_SYSTEM_PROMPT, REACTIONS_EXTRACTION_PROMPT
    elif mode == "reaction":
        sys_prompt, ext_prompt = REACTION_SYSTEM_PROMPT, REACTION_EXTRACTION_PROMPT
    else:
        sys_prompt, ext_prompt = SYSTEM_PROMPT, EXTRACTION_PROMPT

    if provider == "codebuddy":
        raw_text, metadata = extract_with_codebuddy(
            image_path,
            model=model,
            api_key=api_key,
            internet_environment=codebuddy_environment,
            system_prompt=sys_prompt,
            extraction_prompt=ext_prompt,
            timeout=timeout,
        )
    elif provider == "openai":
        resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        openai_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or ("not-needed" if resolved_base_url else None)
        )
        if not openai_key:
            raise ValueError("No OpenAI API key found. Set OPENAI_API_KEY or pass api_key.")
        raw_text, metadata = extract_with_openai(
            image_path,
            api_key=openai_key,
            model=model or os.environ.get("OPENAI_MODEL") or "gpt-4o",
            base_url=resolved_base_url,
            system_prompt=sys_prompt,
            extraction_prompt=ext_prompt,
        )
    else:
        gemini_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not gemini_key:
            raise ValueError("No Gemini API key found. Set GEMINI_API_KEY or pass api_key.")
        raw_text, metadata = extract_with_gemini(
            image_path,
            api_key=gemini_key,
            model=model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash",
            system_prompt=sys_prompt,
            extraction_prompt=ext_prompt,
        )

    print("[3/4] Parsing response...")
    raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text)
    raw_text = re.sub(r'\s*```$', '', raw_text)

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as e:
        print(f"  WARNING: JSON parse failed, attempting recovery... ({e})")
        match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
        else:
            raise ValueError("Could not extract valid JSON from model response.") from e

    print("[4/4] Post-processing and validating...")
    if mode == "reactions":
        result = post_process_reactions(parsed)
    elif mode == "reaction":
        result = post_process_reaction(parsed)
    else:
        result = post_process(parsed)
    result["_extraction_metadata"] = {
        **metadata,
        "image_path": str(image_path),
        "mode": mode,
    }

    return result


def extract_to_surf(
    image_path: str,
    output_path: str | None = None,
    provider: str = "codebuddy",
    model: str | None = None,
    api_key: str | None = None,
    mode: str = "reaction",
) -> tuple[dict, str]:
    """
    Extract organic synthesis page(s) and export in official SURF format.
    Use mode="reaction" for one reaction per page (default), or mode="reactions"
    to extract all distinct reaction trials on the page into multiple SURF rows.

    Returns (validated reaction dict or {'reactions': [...]}, SURF file path).
    """
    result = extract_from_image(
        image_path,
        provider=provider,
        api_key=api_key,
        model=model,
        mode=mode,
    )
    out = output_path or f"output/{Path(image_path).stem}.surf.txt"
    surf_path = reactions_to_surf_file(result, out, source_id=str(image_path))
    result["_extraction_metadata"]["surf_output_path"] = surf_path
    return result, surf_path


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    cli = argparse.ArgumentParser(description="Lab Notebook Parser")
    cli.add_argument("image_path", help="Path to the lab notebook image")
    cli.add_argument(
        "output_json_path",
        nargs="?",
        default=None,
        help="Output path (default: output/parsed_notebook.json or output/<image>.surf.txt)",
    )
    cli.add_argument(
        "--provider",
        choices=["codebuddy", "workbuddy", "openai", "gemini"],
        default="codebuddy",
        help="Model provider (default: codebuddy — consumes CodeBuddy account credits)",
    )
    cli.add_argument(
        "--model",
        default=None,
        help="Model id override (e.g. kimi-k3.1-pro, kimi-k3.2-flash, hy4.1-flash, gpt-4o)",
    )
    cli.add_argument("--base-url", default=None, help="OpenAI-compatible base URL override")
    cli.add_argument(
        "--mode",
        choices=["electrochemistry", "reaction", "reactions"],
        default=None,
        help="Extraction schema mode (default: reaction for surf/materials, else electrochemistry)",
    )
    cli.add_argument(
        "--format",
        choices=["json", "surf", "materials"],
        default="json",
        help="Output format: json, SURF (one row per reaction, TSV), or materials (one row per material, TSV)",
    )
    args = cli.parse_args()

    mode = args.mode or ("reaction" if args.format in ("surf", "materials") else "electrochemistry")
    result = extract_from_image(
        args.image_path,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        mode=mode,
    )

    out_path = args.output_json_path
    if args.format == "surf":
        out_path = out_path or f"output/{Path(args.image_path).stem}.surf.txt"
        reactions_to_surf_file(result, out_path, source_id=args.image_path)
    elif args.format == "materials":
        out_path = out_path or f"output/{Path(args.image_path).stem}.materials.txt"
        write_material_table(result, out_path)
    else:
        out_path = out_path or "output/parsed_notebook.json"
        output_path = Path(out_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Saved structured output → {out_path}")
    print(f"  Tokens used: {result['_extraction_metadata']['input_tokens']} in / "
          f"{result['_extraction_metadata']['output_tokens']} out")


if __name__ == "__main__":
    main()
