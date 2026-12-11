"""
Document loader for the RAG knowledge assistant.

Routes an uploaded file to the correct extractor based on its extension
and returns a list of {"text", "metadata"} records. Metadata carries the
source filename (and page number for PDFs) so answers can cite sources.

Supported: .pdf .docx .pptx .xlsx .xls .csv .tsv .rtf .html .htm .md .txt .json
Images and the legacy binary .doc format are not supported.

File health: inspect_document() gives every file exactly one status
(LOADED, LOCKED, PARTIAL, FAILED, SCANNED, EMPTY) plus a short plain reason,
so nothing fails silently. Passwords are used in memory only, never saved or logged.
"""

import io
import os
import json
import unicodedata
import zipfile

import pandas as pd
from pypdf import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation
from striprtf.striprtf import rtf_to_text
from bs4 import BeautifulSoup
import markdown as md_lib


# Extensions this loader can read
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xls",
    ".csv", ".tsv", ".rtf", ".html", ".htm",
    ".md", ".txt", ".json",
}


SUPPORTED_EXTENSIONS_NAMES = {e.lstrip(".") for e in SUPPORTED_EXTENSIONS}


def _clean(text):
    """Collapse excess whitespace and strip blank lines."""
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


# ---------- File health ----------

LOADED, LOCKED, PARTIAL, FAILED, SCANNED, EMPTY = (
    "LOADED", "LOCKED", "PARTIAL", "FAILED", "SCANNED", "EMPTY")

DAMAGED_MSG = "File looks damaged. Re-save it and upload again."
OFFICE_EXTENSIONS = {".docx", ".pptx", ".xlsx", ".xls"}
MAX_FILE_MB = 20          # embedding runs at roughly 13 s per MB of text on a laptop CPU
NON_ENGLISH_WARNING = ("Mostly non-English text. Search may be unreliable because the "
                       "embedding model is English-focused.")
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".html", ".htm", ".rtf"}


class FileLocked(Exception):
    """File is password protected (or the password given was wrong)."""


class Unreadable(Exception):
    """File cannot be read. The message is safe to show the user."""


def _bad_part(ctx, label, err):
    """Record a page/sheet/slide that failed. With no ctx (strict mode) re-raise."""
    if ctx is None:
        raise err
    ctx.setdefault("bad_parts", []).append(label)


def _sniff(path):
    """Real file type from the first bytes: pdf, docx, pptx, xlsx, zip, ole, png, jpeg, gif or None."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"\x89PNG"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"GIF8"):
        return "gif"
    if head.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        return "ole"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
        except Exception:
            return "zip"
        for prefix, kind in (("word/", "docx"), ("ppt/", "pptx"), ("xl/", "xlsx")):
            if any(n.startswith(prefix) for n in names):
                return kind
        return "zip"
    return None


def _extension_mismatch(path, ext):
    """A friendly message if the content is clearly a different type than the extension says."""
    real = _sniff(path)
    if real is None:
        return None
    allowed = {".pdf": {"pdf"}, ".docx": {"docx", "zip", "ole"}, ".pptx": {"pptx", "zip", "ole"},
               ".xlsx": {"xlsx", "zip", "ole"}, ".xls": {"ole", "xlsx", "zip"}}.get(ext)
    if allowed is None:
        allowed = set() if ext in TEXT_EXTENSIONS else None
    if allowed is None or real in allowed:
        return None
    name = {"ole": "old Office"}.get(real, real.upper())
    hint = f" Rename it to .{real} and upload again." if real in SUPPORTED_EXTENSIONS_NAMES else " This type is not supported."
    return f"This is really a {name} file, not {ext}.{hint}"


def _non_english_share(text, limit=5000):
    """Share of letters (in the first `limit` characters) that are not Latin script."""
    letters = non_latin = 0
    for ch in text[:limit]:
        if ch.isalpha():
            letters += 1
            if not unicodedata.name(ch, "").startswith("LATIN"):
                non_latin += 1
    return non_latin / letters if letters >= 20 else 0.0


def _read_text(path, ctx=None):
    """
    Decode a text file strictly: utf-8 (BOM ok), then Windows-1252.
    Binary files raise Unreadable. If neither works, decode with replacement
    characters and add a warning instead of silently indexing junk.
    """
    with open(path, "rb") as f:
        raw = f.read()
    sample = raw[:8192]
    controls = sum(1 for b in sample if b < 32 and b not in (9, 10, 13))
    if b"\x00" in sample or (sample and controls / len(sample) > 0.02):
        raise Unreadable("Looks like a binary file, not text.")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    if "\ufffd" in text and ctx is not None:
        ctx.setdefault("warnings", []).append(
            "Some characters could not be read and were replaced. Check the file encoding.")
    return text


def _maybe_decrypt_office(path, password):
    """
    Returns None if the file is not encrypted, or a BytesIO with the decrypted
    content (in memory only). Raises FileLocked if a password is needed or wrong.
    """
    import msoffcrypto
    from msoffcrypto.exceptions import InvalidKeyError
    try:
        with open(path, "rb") as f:
            office = msoffcrypto.OfficeFile(f)
            if not office.is_encrypted():
                return None
            if not password:
                raise FileLocked("Password protected. Enter the password to unlock it.")
            office.load_key(password=password)
            out = io.BytesIO()
            office.decrypt(out)
            out.seek(0)
            return out
    except FileLocked:
        raise
    except InvalidKeyError:
        raise FileLocked("Wrong password. Try again.")
    except Exception:
        return None  # not a recognisable Office file; the normal loader will report it


# ---------- Per-format extractors ----------
# Each takes (path, source, ctx=None). ctx is a dict the health check fills in:
#   in:  "password"   out: "bad_parts", "warnings", "pages_total"
# With ctx=None a bad page/sheet raises, as before.

def _load_pdf(path, source, ctx=None):
    reader = PdfReader(path)
    if reader.is_encrypted:
        password = (ctx or {}).get("password")
        if not reader.decrypt("") and not (password and reader.decrypt(password)):
            raise FileLocked("Wrong password. Try again." if password
                             else "Password protected. Enter the password to unlock it.")
    pages = reader.pages
    if ctx is not None:
        ctx["pages_total"] = len(pages)
    records = []
    for i, page in enumerate(pages, start=1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception as e:
            _bad_part(ctx, f"page {i}", e)
            continue
        if text:
            records.append({"text": text, "metadata": {"source": source, "page": i}})
    return records


def _load_docx(path, source, ctx=None):
    doc = DocxDocument(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    # Include table cell text
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = _clean("\n".join(parts))
    return [{"text": text, "metadata": {"source": source}}] if text else []


def _load_pptx(path, source, ctx=None):
    prs = Presentation(path)
    records = []
    for i, slide in enumerate(prs.slides, start=1):
        try:
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        line = "".join(run.text for run in para.runs).strip()
                        if line:
                            parts.append(line)
            text = _clean("\n".join(parts))
        except Exception as e:
            _bad_part(ctx, f"slide {i}", e)
            continue
        if text:
            records.append({"text": text, "metadata": {"source": source, "slide": i}})
    return records


def _load_spreadsheet(path, source, ctx=None, sep=None):
    # Use the source name for the extension: path may be an in-memory stream.
    ext = os.path.splitext(source)[1].lower()
    records = []
    if ext in (".xlsx", ".xls"):
        book = pd.ExcelFile(path)
        for name in book.sheet_names:
            try:
                text = _clean(book.parse(name).to_csv(index=False))
            except Exception as e:
                _bad_part(ctx, f"sheet '{name}'", e)
                continue
            if text:
                records.append({"text": text, "metadata": {"source": source, "sheet": name}})
    else:
        delimiter = "\t" if ext == ".tsv" else (sep or ",")
        df = pd.read_csv(io.StringIO(_read_text(path, ctx)), sep=delimiter)
        text = _clean(df.to_csv(index=False))
        if text:
            records.append({"text": text, "metadata": {"source": source}})
    return records


def _load_rtf(path, source, ctx=None):
    text = _clean(rtf_to_text(_read_text(path, ctx)))
    return [{"text": text, "metadata": {"source": source}}] if text else []


def _load_html(path, source, ctx=None):
    soup = BeautifulSoup(_read_text(path, ctx), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = _clean(soup.get_text(separator="\n"))
    return [{"text": text, "metadata": {"source": source}}] if text else []


def _load_markdown(path, source, ctx=None):
    html = md_lib.markdown(_read_text(path, ctx))
    text = _clean(BeautifulSoup(html, "lxml").get_text(separator="\n"))
    return [{"text": text, "metadata": {"source": source}}] if text else []


def _load_txt(path, source, ctx=None):
    text = _clean(_read_text(path, ctx))
    return [{"text": text, "metadata": {"source": source}}] if text else []


def _load_json(path, source, ctx=None):
    data = json.loads(_read_text(path, ctx))
    text = _clean(json.dumps(data, indent=2, ensure_ascii=False))
    return [{"text": text, "metadata": {"source": source}}] if text else []


# ---------- Dispatcher ----------

_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
    ".xlsx": _load_spreadsheet,
    ".xls": _load_spreadsheet,
    ".csv": _load_spreadsheet,
    ".tsv": _load_spreadsheet,
    ".rtf": _load_rtf,
    ".html": _load_html,
    ".htm": _load_html,
    ".md": _load_markdown,
    ".txt": _load_txt,
    ".json": _load_json,
}


def load_document(path, ctx=None):
    """
    Extract text from a single file.

    Args:
        path: Path to the file on disk.

    Returns:
        List of {"text": str, "metadata": dict} records. Empty list if the
        file has no readable text.

    Raises:
        ValueError: If the file type is not supported.
    """
    source = os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    return loader(path, source, ctx)


def inspect_document(path, password=None):
    """
    Read one file and give it exactly one health status.

    Args:
        path:     Path to the file on disk.
        password: Optional password for a locked file. Used in memory only.

    Returns a dict:
        source    filename
        status    LOADED | LOCKED | PARTIAL | FAILED | SCANNED | EMPTY
        reason    short plain-language explanation for the user
        records   list of {"text", "metadata"} (empty unless usable text was found)
        bad_parts pages/sheets/slides that could not be read
        warnings  non-fatal notes (for example replaced characters)
    """
    source = os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()
    ctx = {"password": password}
    result = {"source": source, "status": FAILED, "reason": DAMAGED_MSG,
              "records": [], "bad_parts": [], "warnings": []}

    def finish(status, reason, records=()):
        result.update(status=status, reason=reason, records=list(records),
                      bad_parts=ctx.get("bad_parts", []),
                      warnings=ctx.get("warnings", []))
        return result

    loader = _LOADERS.get(ext)
    if loader is None:
        return finish(FAILED, f"Unsupported file type {ext or '(none)'}.")
    try:
        size = os.path.getsize(path)
        if size == 0:
            return finish(EMPTY, "File is empty (0 bytes).")
        if size > MAX_FILE_MB * 1024 * 1024:
            return finish(FAILED, f"File is {size / 1048576:.0f} MB. Files over {MAX_FILE_MB} MB are "
                                  "not supported because indexing would be very slow. Split it and upload the parts.")
        mismatch = _extension_mismatch(path, ext)
        if mismatch:
            return finish(FAILED, mismatch)

        target = path
        if ext in OFFICE_EXTENSIONS:
            target = _maybe_decrypt_office(path, password) or path
        records = loader(target, source, ctx)
    except FileLocked as e:
        return finish(LOCKED, str(e))
    except Unreadable as e:
        return finish(FAILED, str(e))
    except json.JSONDecodeError:
        return finish(FAILED, "Not valid JSON. Fix the file and upload again.")
    except Exception:
        return finish(FAILED, DAMAGED_MSG)
    finally:
        ctx.pop("password", None)

    bad = ctx.get("bad_parts", [])
    warnings = ctx.get("warnings", [])
    if bad and not records:
        return finish(FAILED, "None of the pages could be read. " + DAMAGED_MSG)
    if bad:
        return finish(PARTIAL, "Could not read: " + ", ".join(bad) + ". The rest was kept.", records)
    if not records:
        if ext == ".pdf" and ctx.get("pages_total"):
            return finish(SCANNED, "Looks like a scan, text not readable.")
        return finish(EMPTY, "No readable text found in this file.")
    sample_text = " ".join(r["text"][:2500] for r in records[:3])
    if _non_english_share(sample_text) > 0.3:
        warnings = warnings + [NON_ENGLISH_WARNING]
        ctx["warnings"] = warnings
    reason = "Read fine."
    if warnings:
        reason = " ".join(warnings)
    elif ext == ".pdf" and ctx.get("pages_total") and len(records) < ctx["pages_total"]:
        blank = ctx["pages_total"] - len(records)
        reason = f"{blank} page(s) had no text (possibly scanned)."
    return finish(LOADED, reason, records)


def load_documents_with_status(paths, passwords=None):
    """
    Extract text from many files and report one status per file.

    Args:
        paths:     Iterable of file paths.
        passwords: Optional {filename: password} for locked files.

    Returns:
        (records, statuses)
          records:  combined list of {"text", "metadata"} from all usable files
          statuses: one dict per file: source, status, reason, bad_parts, warnings
    """
    passwords = passwords or {}
    records, statuses = [], []
    for path in paths:
        result = inspect_document(path, passwords.get(os.path.basename(path)))
        records.extend(result.pop("records"))
        statuses.append(result)
    return records, statuses


def load_documents(paths):
    """
    Extract text from many files. Files that fail are skipped and reported.
    Kept for backward compatibility; use load_documents_with_status for details.

    Args:
        paths: Iterable of file paths.

    Returns:
        (records, errors)
          records: combined list of {"text", "metadata"} from all files
          errors:  list of {"source", "error"} for files that failed or are locked
    """
    records, statuses = load_documents_with_status(paths)
    errors = [{"source": s["source"], "error": s["reason"]}
              for s in statuses if s["status"] in (FAILED, LOCKED)]
    return records, errors
