"""
Build small broken files for trying the File Health Check in the UI.

Run:  python make_bad_files.py
Output: sample_docs/bad_files/   (password for the locked files: northwind123)
"""

import io
import os
import zipfile

from msoffcrypto.format.ooxml import OOXMLFile
from pypdf import PdfReader, PdfWriter

ROOT = os.path.dirname(os.path.abspath(__file__))
GOOD = os.path.join(ROOT, "sample_docs", "northwind_test_files")
OUT = os.path.join(ROOT, "sample_docs", "bad_files")
PASSWORD = "northwind123"


def save(name, data):
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(data)


def good(name):
    with open(os.path.join(GOOD, name), "rb") as f:
        return f.read()


def pdf_bytes(writer):
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


os.makedirs(OUT, exist_ok=True)

# LOCKED: password protected
writer = PdfWriter()
for page in PdfReader(os.path.join(GOOD, "company_handbook.pdf")).pages:
    writer.add_page(page)
writer.encrypt(PASSWORD)
save("locked_handbook.pdf", pdf_bytes(writer))
for name in ("hauler_x2_spec.docx", "q3_sales_review.pptx", "parts_inventory.xlsx"):
    out = io.BytesIO()
    OOXMLFile(io.BytesIO(good(name))).encrypt(PASSWORD, out)
    save("locked_" + name, out.getvalue())

# FAILED: damaged or unreadable
save("truncated.pdf", (lambda d: d[: len(d) // 3])(good("company_handbook.pdf")))
zbuf = io.BytesIO()
with zipfile.ZipFile(zbuf, "w") as z:
    z.writestr("hello.txt", "this is a zip, not a Word file")
save("corrupted.docx", zbuf.getvalue())
save("binary_renamed.txt", bytes(range(256)) * 20)
save("broken.json", b'{"name": "Northwind", "items": ')

# SCANNED: pages with no text layer
writer = PdfWriter()
writer.add_blank_page(width=595, height=842)
writer.add_blank_page(width=595, height=842)
save("scanned_like.pdf", pdf_bytes(writer))

# EMPTY
save("empty.txt", b"")
save("blank_lines.txt", b"   \n\n  \n")

# LOADED with a warning: bytes that are not valid text
save("bad_encoding.txt", b"Northwind warranty is 24 months \x81\x8d see terms.")

# FAILED: content does not match the extension
save("report_really_a_pdf.txt", good("company_handbook.pdf"))
save("spec_really_a_docx.xlsx", good("hauler_x2_spec.docx"))
save("photo_renamed.txt", b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4)

# LOADED with a note: non-English text and an emoji file name
save("tamil_notes.txt", ("ஹாலர் X2 இயந்திரத்தின் அதிகபட்ச சுமை 1500 கிலோ ஆகும். "
                         "ஊழியர்கள் ஆண்டுக்கு 24 நாட்கள் விடுப்பு பெறுகிறார்கள்.").encode("utf-8"))
save("\U0001F4CA Q3 notes \U0001F680.txt", b"Q3 notes: the support code for the pilot is 4711.")

print("Wrote", len(os.listdir(OUT)), "files to", OUT)
