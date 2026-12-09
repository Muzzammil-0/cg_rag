import pymupdf
from pathlib import Path
import json
import logging
from typing import Dict, Any, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def extract_text_from_pdf(pdf_path: Path) -> str | None:
    """Extract text from a PDF.

    Returns:
        str:  extracted text (may be empty string if PDF is image-only/scanned)
        None: extraction failed (corrupt file, encrypted without password, IO error)
    """
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            if doc.is_encrypted and not doc.authenticate(""):
                logging.warning(f"{pdf_path.name} is encrypted — skipped.")
                return None
            # Generator join: O(n) total, no peak-memory list of pages
            text = "\n".join(page.get_text() for page in doc)
        logging.info(f"Extracted {len(text):>7} chars from {pdf_path.name}")
        return text
    except pymupdf.PdfError as e:
        logging.error(f"PDF error in {pdf_path.name}: {e}")
        return None
    except Exception as e:
        logging.error(f"Unexpected error in {pdf_path.name}: {e}")
        return None


def extract_text_from_txt(txt_path: Path) -> str | None:
    """Read a text file. Returns None on failure."""
    try:
        return txt_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logging.error(f"TXT not found: {txt_path}")
        return None
    except UnicodeDecodeError as e:
        logging.error(f"Encoding error in {txt_path.name}: {e}")
        return None
    except Exception as e:
        logging.error(f"Unexpected error in {txt_path.name}: {e}")
        return None


def run_extraction():
    """Discover, extract, and persist text from all PDF and TXT files."""
    raw_dirs: List[tuple[Path, str]] = [
        (PROJECT_ROOT / "data/raw/central_acts", "act"),
        (PROJECT_ROOT / "data/raw/cg_acts",      "act"),
        (PROJECT_ROOT / "data/raw/judgments",    "judgment"),
    ]

    output_file: Path = PROJECT_ROOT / "data/processed/extracted_text.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    extracted: Dict[str, Any] = {}
    stats = {
        "pdfs_ok": 0, "pdfs_empty": 0, "pdfs_failed": 0,
        "txts_ok": 0, "txts_empty": 0, "txts_failed": 0,
    }
    empty_pdfs: List[Path] = []

    for raw_dir, doc_type in raw_dirs:
        if not raw_dir.exists():
            logging.warning(f"Directory missing, skipping: {raw_dir}")
            continue

        logging.info("─" * 60)
        logging.info(f"Scanning {raw_dir}  [doc_type={doc_type}]")

        # ── PDFs ─────────────────────────────────────────────
        pdf_files = sorted(
            p for p in raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".pdf"
        )
        for pdf in pdf_files:
            text = extract_text_from_pdf(pdf)
            if text is None:
                stats["pdfs_failed"] += 1
                continue
            if not text.strip():
                stats["pdfs_empty"] += 1
                empty_pdfs.append(pdf)
                logging.warning(
                    f"Empty extraction from {pdf.name} — likely scanned/image-only (needs OCR)."
                )
                continue
            stats["pdfs_ok"] += 1
            extracted[pdf.name] = {"text": text, "doc_type": doc_type}

        # ── TXTs ─────────────────────────────────────────────
        txt_files = sorted(
            p for p in raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt"
        )
        for txt in txt_files:
            text = extract_text_from_txt(txt)
            if text is None:
                stats["txts_failed"] += 1
                continue
            if not text.strip():
                stats["txts_empty"] += 1
                logging.warning(f"Empty TXT: {txt.name}")
                continue
            stats["txts_ok"] += 1
            extracted[txt.name] = {"text": text, "doc_type": doc_type}

    # ── Save ─────────────────────────────────────────────────
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(extracted, f, indent=2, ensure_ascii=False)
    except IOError as e:
        logging.critical(f"Could not write {output_file}: {e}")
        return

    # ── Summary ──────────────────────────────────────────────
    logging.info("=" * 60)
    logging.info("EXTRACTION SUMMARY")
    logging.info("=" * 60)
    logging.info(f"Documents indexed: {len(extracted)}")
    logging.info(
        f"  PDFs  OK={stats['pdfs_ok']:>4}  "
        f"EMPTY={stats['pdfs_empty']:>3}  "
        f"FAILED={stats['pdfs_failed']:>3}"
    )
    logging.info(
        f"  TXTs  OK={stats['txts_ok']:>4}  "
        f"EMPTY={stats['txts_empty']:>3}  "
        f"FAILED={stats['txts_failed']:>3}"
    )

    if empty_pdfs:
        logging.warning(
            f"⚠️  {len(empty_pdfs)} PDFs produced no text "
            f"(likely scanned, need OCR). First 5:"
        )
        for p in empty_pdfs[:5]:
            logging.warning(f"    - {p.relative_to(PROJECT_ROOT)}")

    logging.info(f"✅ Saved to {output_file}")


if __name__ == "__main__":
    run_extraction()