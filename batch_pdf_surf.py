"""
batch_pdf_surf.py — Batch-extract organic synthesis reactions from a scanned PDF
using CodeBuddy vision models and export a combined SURF file (.surf.txt) next to the PDF.

Features:
- Renders PDF pages to JPG via PyMuPDF (no poppler needed).
- Concurrent page recognition with ThreadPoolExecutor.
- Per-page JSON cache for resume/re-run (successful pages are not re-billed).
- Per-page retry on failure; failed pages reported and never silently dropped.
- Unique rxn_id per reaction derived from notebook serial number (fallback PDF page index).
- RDKit SMILES validation applied via post_process_reaction (invalid SMILES -> null + flagged).

Usage:
    python batch_pdf_surf.py "/path/to/file.pdf" --model kimi-k3-2 --workers 4
    python batch_pdf_surf.py "/path/to/file.pdf" --limit 1 --force   # pilot on page 1 only
"""

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from parser import extract_from_image, load_dotenv
from surf_export import reaction_to_surf_row, write_surf, SURF_CONST_COLS, SURF_LAST_COLS


def render_pdf_pages(pdf_path: Path, dpi: int, work_dir: Path) -> list[Path]:
    import pymupdf

    work_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    paths = []
    for i, page in enumerate(doc, start=1):
        out = work_dir / f"page_{i:03d}.jpg"
        if not out.exists():
            pix = page.get_pixmap(dpi=dpi)
            pix.save(str(out), jpg_quality=92)
        paths.append(out)
    return paths


def process_one_page(
    page_index: int,
    page_img: Path,
    cache_path: Path,
    model: str,
    mode: str,
    force: bool,
) -> tuple[int, dict | None, str | None]:
    """Returns (page_index, result_dict_or_None, error_or_None)."""
    if cache_path.exists() and not force:
        try:
            return page_index, json.loads(cache_path.read_text(encoding="utf-8")), None
        except Exception:
            pass

    for attempt in (1, 2):
        try:
            result = extract_from_image(str(page_img), provider="codebuddy", model=model, mode=mode)
            result["_extraction_metadata"]["pdf_page_index"] = page_index
            cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            return page_index, result, None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if attempt == 2:
                return page_index, None, err
            time.sleep(5)
    return page_index, None, "unknown error"


def main():
    parser = argparse.ArgumentParser(description="Batch PDF -> SURF reaction extraction via CodeBuddy models")
    parser.add_argument("pdf_path", help="Path to the scanned synthesis-record PDF")
    parser.add_argument("--model", default="kimi-k3-2", help="CodeBuddy model id (default: kimi-k3-2)")
    parser.add_argument("--mode", choices=["reaction", "reactions"], default="reactions",
                        help="reaction = 1 reaction/page; reactions = 1+ independent trials/page (default: reactions)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent page workers (default: 4)")
    parser.add_argument("--dpi", type=int, default=180, help="Render DPI (default: 180)")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: PDF's directory)")
    parser.add_argument("--cache-dir", default=None, help="Cache directory for per-page JSON results")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N pages (for pilot tests)")
    parser.add_argument("--force", action="store_true", help="Re-run pages even if cached results exist")
    args = parser.parse_args()

    load_dotenv()
    pdf_path = Path(args.pdf_path).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else pdf_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        Path(args.cache_dir).expanduser().resolve()
        if args.cache_dir
        else Path(tempfile.gettempdir()) / "chem_surf_batch_cache" / pdf_path.stem
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Rendering PDF pages: {pdf_path.name} (DPI={args.dpi})")
    page_imgs = render_pdf_pages(pdf_path, args.dpi, cache_dir / "pages")
    if args.limit is not None:
        page_imgs = page_imgs[: args.limit]
    print(f"      Pages to process: {len(page_imgs)}, model={args.model}, mode={args.mode}, workers={args.workers}")

    results: dict[int, dict] = {}
    errors: dict[int, str] = {}
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for idx, img in enumerate(page_imgs, start=1):
            cache_path = cache_dir / f"page_{idx:03d}.json"
            fut = pool.submit(process_one_page, idx, img, cache_path, args.model, args.mode, args.force)
            futures[fut] = idx

        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                _, result, err = fut.result()
            except Exception as e:
                result, err = None, f"{type(e).__name__}: {e}"
            if result is not None:
                results[idx] = result
                m = result.get("_extraction_metadata", {})
                n_rxns = len(result.get("reactions", [])) if "reactions" in result else 1
                print(f"  [OK] page {idx:03d}: {n_rxns} reaction(s), model={m.get('model')}, "
                      f"credits={m.get('credits')}, elapsed_so_far={round(time.time() - t0)}s", flush=True)
            else:
                errors[idx] = err or "unknown"
                print(f"  [FAIL] page {idx:03d}: {err}", flush=True)

    print(f"[2/3] Combining extracted reactions into SURF rows...")
    all_items: list[dict] = []
    surf_rows: list[dict] = []
    used_rxn_ids: set[str] = set()
    page_items: dict[int, list[dict]] = {}

    for idx in sorted(results.keys()):
        data = results[idx]
        items = data["reactions"] if "reactions" in data else [data]
        page_items[idx] = items
        for j, item in enumerate(items, start=1):
            base = str(item.get("notebook_page") or f"pdfpage_{idx:03d}").strip().replace(" ", "_")
            candidate = base if len(items) == 1 else f"{base}_{j}"
            suffix = 2
            uniq = candidate
            while uniq in used_rxn_ids:
                uniq = f"{candidate}_{suffix}"
                suffix += 1
            used_rxn_ids.add(uniq)

            item["_source_pdf_page"] = idx
            item["_assigned_rxn_id"] = uniq
            all_items.append(item)

            row = reaction_to_surf_row(item, source_id=pdf_path.name)
            row["rxn_id"] = uniq
            surf_rows.append(row)

    surf_out = output_dir / f"{pdf_path.stem}.surf.txt"
    json_out = output_dir / f"{pdf_path.stem}_extracted.json"

    if surf_rows:
        write_surf(surf_rows, str(surf_out))
    else:
        print("WARNING: No reactions extracted successfully — SURF file not written.")

    total_credits = 0.0
    for data in results.values():
        c = (data.get("_extraction_metadata") or {}).get("credits")
        if isinstance(c, (int, float)):
            total_credits += c

    payload = {
        "pdf_path": str(pdf_path),
        "model_requested": args.model,
        "total_pdf_pages": len(page_imgs),
        "succeeded_pages": sorted(results.keys()),
        "failed_pages": [{"pdf_page_index": k, "error": v} for k, v in sorted(errors.items())],
        "total_surf_rows": len(surf_rows),
        "total_credits_this_run": round(total_credits, 4),
        "reactions": all_items,
    }
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[3/3] Done in {round(time.time() - t0, 1)}s")
    print(f"  Succeeded pages: {len(results)}/{len(page_imgs)}, failed pages: {sorted(errors.keys())}")
    print(f"  SURF reaction rows: {len(surf_rows)}")
    print(f"  Total credits consumed this run: {round(total_credits, 2)}")
    print(f"  SURF file → {surf_out if surf_rows else '(not written)'}")
    print(f"  JSON detail → {json_out}")

    # Per-row quick preview
    print("\n  Per-reaction overview:")
    for r in surf_rows:
        smi_cols = [k for k in r if k.endswith("_smiles") and r[k]]
        yield_val = r.get("product_1_yield", "")
        print(f"    {r['rxn_id']:<16} | scale={str(r.get('scale_mol', '')):<9} | T={str(r.get('temperature_deg_c', '')):<5} | "
              f"yield={str(yield_val):<6} | SMILES={len(smi_cols)}")
    for k, v in sorted(errors.items()):
        print(f"    [FAILED page {k}] {v[:200]}")

    if errors and not surf_rows:
        sys.exit(2)


if __name__ == "__main__":
    main()
