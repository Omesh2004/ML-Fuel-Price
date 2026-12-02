from pathlib import Path
import json
from pypdf import PdfReader

paths = {
    "midsemester": Path("docs/btp_mid_semester_report.pdf"),
    "endsemester": Path(r"C:/Users/omesh/Downloads/BTP Petrol Forecasting End-Semester.pdf"),
}

out = {}
for name, path in paths.items():
    reader = PdfReader(str(path))
    out[name] = {
        "path": str(path.resolve()),
        "pages": len(reader.pages),
        "text": [page.extract_text() or "" for page in reader.pages],
    }

Path("tmp").mkdir(exist_ok=True)
Path("tmp/report_source_text.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for name, item in out.items():
    Path(f"tmp/{name}_extracted.txt").write_text(
        "\n\n".join(f"--- Page {idx + 1} ---\n{text}" for idx, text in enumerate(item["text"])),
        encoding="utf-8",
    )
    print(f"{name}: {item['pages']} pages")
