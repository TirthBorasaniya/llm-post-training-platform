"""Turn an uploaded file into the text of a contract."""

import codecs
import io
from contextlib import suppress

# ============= Constants =============

MAX_UPLOAD_MEGABYTES = 5
MAX_PDF_PAGES = 100
FILE_TYPES = ("pdf", "txt")
PDF_START = b"%PDF-"


# ============= Reading =============


def clean_text(text: str) -> str:
    """Return text with plain line ends and without characters that cannot be written as UTF-8."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    return text.encode("utf-8", errors="ignore").decode("utf-8").lstrip("\ufeff").strip()


def read_pdf(data: bytes) -> str:
    """Return the text layer of a PDF; raise ``ValueError`` with the reason when there is none."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("The PDF is protected with a password.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
        text = "\n".join(page.extract_text() for page in reader.pages)
    except (PyPdfError, KeyError, IndexError, AttributeError, RecursionError) as error:
        raise ValueError("The PDF is damaged or uses a format that cannot be read.") from error
    if not text.strip():
        raise ValueError("The PDF has no text. It may be a scan.")
    return text


def read_upload(data: bytes) -> str:
    """Return the text of an uploaded PDF or text file; raise ``ValueError`` with the reason."""
    if len(data) > MAX_UPLOAD_MEGABYTES * 2**20:
        raise ValueError(f"The file is larger than {MAX_UPLOAD_MEGABYTES} MB.")
    if data.startswith(PDF_START):
        return clean_text(read_pdf(data))
    marked = data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    if marked or b"\0" not in data:
        # any even number of bytes is valid UTF-16, so it is tried only when the file says so
        for encoding in ("utf-16",) if marked else ("utf-8-sig", "cp1252"):
            with suppress(UnicodeError):
                return clean_text(data.decode(encoding))
    raise ValueError("The file is neither a PDF nor plain text.")
