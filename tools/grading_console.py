#!/usr/bin/env python3
"""Offline browser console for Track A clinician severity grading.

Serves one case at a time (all three views side by side) from the governed
store on localhost, captures IGA 0-4 plus PIH burden, scar presence/type and
predominant morphology, and appends each decision to a grade CSV in the
governed store's ``derived/`` root.

Design constraints, all deliberate:

- Binds to 127.0.0.1 only and serves nothing outside the configured archive.
- Never shows locked-test cases unless explicitly unlocked for adjudication
  after the evaluation is frozen, which this tool does not do.
- Images are streamed downscaled for display; no pixels are written anywhere.
- The CSV is append-only and re-entrant: a grader can stop and resume, and
  re-grading a case replaces only that grader's own row.
- Keyboard driven: 0-4 grades and advances, so a full case takes one keystroke.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermamap_acnefusion.contracts.grading import (  # noqa: E402
    GRADE_CSV_HEADER,
    GradingContractViolation,
    parse_grade_csv,
)
from dermamap_acnefusion.data.inventory import (  # noqa: E402
    SplitRole,
    load_cohort_inventory,
    load_frozen_splits,
)

Image.MAX_IMAGE_PIXELS = 120_000_000
DISPLAY_LONG_EDGE_PX = 1400
_WRITE_LOCK = threading.Lock()

PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>DermaMap Track A grading</title>
<style>
 :root{color-scheme:dark}
 body{margin:0;background:#111418;color:#e8eaed;font:15px/1.5 system-ui,sans-serif}
 header{display:flex;gap:1.5rem;align-items:baseline;padding:.7rem 1rem;background:#181c22;
        border-bottom:1px solid #2a2f37;position:sticky;top:0;z-index:10;flex-wrap:wrap}
 h1{font-size:1rem;margin:0;font-weight:600}
 .muted{color:#9aa3af;font-size:.85rem}
 .views{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:.5rem;padding:.5rem}
 .views figure{margin:0}
 .views img{width:100%;border-radius:6px;background:#000;cursor:zoom-in}
 .views figcaption{font-size:.75rem;color:#9aa3af;padding:.2rem}
 form{padding:1rem;display:grid;gap:1rem;max-width:1100px}
 fieldset{border:1px solid #2a2f37;border-radius:8px;padding:.7rem 1rem;margin:0}
 legend{font-size:.8rem;color:#9aa3af;padding:0 .4rem}
 .opts{display:flex;gap:.5rem;flex-wrap:wrap}
 label.opt{border:1px solid #2a2f37;border-radius:6px;padding:.45rem .8rem;
            cursor:pointer;background:#1c2129}
 label.opt:hover{border-color:#4a90d9}
 input[type=radio],input[type=checkbox]{margin-right:.4rem}
 label.opt:has(input:checked){background:#1d3a5c;border-color:#4a90d9}
 kbd{background:#2a2f37;border-radius:3px;padding:0 .3rem;font-size:.75rem}
 button{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:.6rem 1.4rem;
        font-size:.95rem;cursor:pointer}
 button.secondary{background:#374151}
 .row{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap}
 input[type=text]{background:#1c2129;border:1px solid #2a2f37;color:#e8eaed;border-radius:6px;
                  padding:.5rem;min-width:22rem}
 .done{padding:3rem 1rem;text-align:center}
 dialog{background:#000;border:0;padding:0;max-width:96vw;max-height:96vh}
 dialog img{max-width:96vw;max-height:96vh;display:block}
</style></head><body>
<header>
  <h1>Case __CASE__</h1>
  <span class="muted">__PROGRESS__ &middot; grader <b>__GRADER__</b>
   &middot; assessability __ASSESS__ &middot; tone confidence __TONECONF__</span>
  <span class="muted">Press <kbd>0</kbd>&ndash;<kbd>4</kbd> to set IGA,
   <kbd>Enter</kbd> to save</span>
</header>
<div class="views">__VIEWS__</div>
<form method="POST" action="/save" id="f">
 <input type="hidden" name="case_id" value="__CASE__">
 <fieldset><legend>IGA severity (required)</legend><div class="opts">
  <label class="opt"><input type="radio" name="iga" value="0"><kbd>0</kbd> Clear</label>
  <label class="opt"><input type="radio" name="iga" value="1"><kbd>1</kbd> Almost clear</label>
  <label class="opt"><input type="radio" name="iga" value="2"><kbd>2</kbd> Mild</label>
  <label class="opt"><input type="radio" name="iga" value="3"><kbd>3</kbd> Moderate</label>
  <label class="opt"><input type="radio" name="iga" value="4"><kbd>4</kbd> Severe</label>
  <label class="opt"><input type="radio" name="iga" value="NA"> Not assessable</label>
 </div></fieldset>
 <fieldset><legend>PIH burden (post-inflammatory hyperpigmentation)</legend><div class="opts">
  <label class="opt"><input type="radio" name="pih" value="0" checked> None</label>
  <label class="opt"><input type="radio" name="pih" value="1"> Mild</label>
  <label class="opt"><input type="radio" name="pih" value="2"> Moderate</label>
  <label class="opt"><input type="radio" name="pih" value="3"> Severe</label>
 </div></fieldset>
 <fieldset><legend>Predominant morphology</legend><div class="opts">
  <label class="opt"><input type="radio" name="morph" value="comedonal"> Comedonal</label>
  <label class="opt"><input type="radio" name="morph" value="papulopustular" checked>
    Papulopustular</label>
  <label class="opt"><input type="radio" name="morph" value="nodulocystic">
    Nodulocystic</label>
  <label class="opt"><input type="radio" name="morph" value="mixed"> Mixed</label>
 </div></fieldset>
 <fieldset><legend>Scarring</legend><div class="row">
  <label class="opt"><input type="checkbox" name="scar" value="1"> Scars present</label>
  <select name="scar_type" style="background:#1c2129;color:#e8eaed;border:1px solid #2a2f37;
          border-radius:6px;padding:.5rem">
   <option value="">(type unspecified)</option>
   <option value="icepick">icepick</option><option value="boxcar">boxcar</option>
   <option value="rolling">rolling</option>
   <option value="atrophic_untyped">atrophic untyped</option>
   <option value="hypertrophic">hypertrophic</option>
   <option value="keloid">keloid</option>
   <option value="raised_untyped">raised untyped</option>
  </select>
 </div></fieldset>
 <fieldset><legend>Notes (required if not assessable)</legend>
  <input type="text" name="notes" placeholder="e.g. frontal view motion blurred">
 </fieldset>
 <div class="row">
  <button type="submit">Save and next &rarr;</button>
  <button type="submit" class="secondary" name="skip" value="1" formnovalidate>Skip</button>
 </div>
</form>
<dialog id="zoom" onclick="this.close()"><img id="zoomimg"></dialog>
<script>
 document.querySelectorAll('.views img').forEach(function(i){
   i.onclick=function(){document.getElementById('zoomimg').src=i.src;document.getElementById('zoom').showModal()};
 });
 document.addEventListener('keydown', function(e){
   if(e.target.tagName==='INPUT'&&e.target.type==='text') return;
   if(e.key>='0'&&e.key<='4'){
     var r=document.querySelector('input[name=iga][value="'+e.key+'"]');
     if(r){r.checked=true;e.preventDefault();}
   }
   if(e.key==='Enter'){document.getElementById('f').submit();}
 });
</script></body></html>
"""


class Console:
    def __init__(self, args: argparse.Namespace) -> None:
        self.archive_root = args.archive_root
        self.grader_id = args.grader_id
        self.csv_path = args.output
        inventory = load_cohort_inventory(args.inventory)
        splits = load_frozen_splits(args.splits)
        roles = {SplitRole.TRAIN, SplitRole.VALIDATION}
        self.inventory = inventory
        self.queue = tuple(
            case_id for case_id in inventory.case_ids if splits.role_of(case_id) in roles
        )
        if args.only_cases:
            wanted = set(args.only_cases.split(","))
            self.queue = tuple(c for c in self.queue if c in wanted)

    def graded_by_me(self) -> set[str]:
        if not self.csv_path.exists():
            return set()
        try:
            records = parse_grade_csv(self.csv_path.read_text(encoding="utf-8"))
        except GradingContractViolation:
            return set()
        return {r.case_id for r in records if r.grader_id == self.grader_id}

    def next_case(self) -> str | None:
        done = self.graded_by_me()
        for case_id in self.queue:
            if case_id not in done:
                return case_id
        return None

    def append(self, row: list[str]) -> None:
        with _WRITE_LOCK:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.csv_path.exists()
            existing: list[list[str]] = []
            if not new:
                with self.csv_path.open(newline="", encoding="utf-8") as stream:
                    existing = [line for line in csv.reader(stream)][1:]
            existing = [
                line
                for line in existing
                if not (len(line) >= 2 and line[0] == row[0] and line[1] == row[1])
            ]
            existing.append(row)
            existing.sort(
                key=lambda item: (
                    (0, f"{int(item[0]):08d}") if item[0].isdigit() else (1, item[0]),
                    item[1],
                )
            )
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(GRADE_CSV_HEADER)
                writer.writerows(existing)


def make_handler(console: Console) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:  # quiet
            return

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _redirect(self, location: str) -> None:
            self.send_response(303)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/image":
                self._serve_image(parse_qs(parsed.query))
                return
            if parsed.path not in ("/", "/next"):
                self._send(b"not found", "text/plain", 404)
                return
            case_id = console.next_case()
            if case_id is None:
                done = len(console.graded_by_me())
                self._send(
                    f"<body style='background:#111418;color:#e8eaed;font:16px system-ui'>"
                    f"<div class='done' style='padding:3rem;text-align:center'>"
                    f"<h2>All {done} assigned cases graded.</h2>"
                    f"<p>CSV: {html.escape(str(console.csv_path))}</p></div></body>".encode(),
                    "text/html; charset=utf-8",
                )
                return
            self._send(self._render(case_id).encode("utf-8"), "text/html; charset=utf-8")

        def _render(self, case_id: str) -> str:
            case = console.inventory.case(case_id)
            figures = []
            for view in case.views:
                figures.append(
                    f'<figure><img loading="lazy" src="/image?path='
                    f'{html.escape(view.relative_path)}">'
                    f"<figcaption>{html.escape(view.view_role.value)} &middot; "
                    f"{view.width_px}&times;{view.height_px} &middot; "
                    f"focus {view.focus_laplacian_var:.0f}</figcaption></figure>"
                )
            done = len(console.graded_by_me())
            return (
                PAGE.replace("__CASE__", html.escape(case_id))
                .replace("__VIEWS__", "".join(figures))
                .replace("__GRADER__", html.escape(console.grader_id))
                .replace("__PROGRESS__", f"{done}/{len(console.queue)} graded")
                .replace("__ASSESS__", case.assessability.value)
                .replace("__TONECONF__", case.tone_confidence.value)
            )

        def _serve_image(self, query: dict[str, list[str]]) -> None:
            relative = (query.get("path") or [""])[0]
            target = (console.archive_root / relative).resolve()
            root = console.archive_root.resolve()
            if not target.is_relative_to(root) or not target.is_file():
                self._send(b"forbidden", "text/plain", 403)
                return
            with Image.open(target) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail(
                    (DISPLAY_LONG_EDGE_PX, DISPLAY_LONG_EDGE_PX),
                    Image.Resampling.LANCZOS,
                )
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=88)
            self._send(buffer.getvalue(), "image/jpeg")

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/save":
                self._send(b"not found", "text/plain", 404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            fields = parse_qs(self.rfile.read(length).decode("utf-8"))

            def field(name: str, default: str = "") -> str:
                return (fields.get(name) or [default])[0].strip()

            case_id = field("case_id")
            if field("skip") == "1" or not case_id:
                self._redirect("/next")
                return
            iga = field("iga")
            notes = field("notes").replace("\n", " ")[:2000]
            if iga == "NA":
                row = [
                    case_id,
                    console.grader_id,
                    "NA",
                    "",
                    "",
                    "",
                    "",
                    notes or "marked not assessable",
                ]
            elif iga in {"0", "1", "2", "3", "4"}:
                scar = field("scar") == "1"
                row = [
                    case_id,
                    console.grader_id,
                    iga,
                    field("pih", "0"),
                    "true" if scar else "false",
                    field("scar_type") if scar else "",
                    field("morph", "papulopustular"),
                    notes,
                ]
            else:
                self._redirect("/next")
                return
            console.append(row)
            self._redirect("/next")

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument(
        "--splits",
        type=Path,
        default=PROJECT_ROOT / "governance" / "frozen_splits.v1.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grader-id", required=True)
    parser.add_argument("--only-cases", default="")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    console = Console(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(console))
    print(f"Track A grading console for grader '{args.grader_id}'")
    print(f"  cases queued : {len(console.queue)} (train + validation only)")
    print(f"  already done : {len(console.graded_by_me())}")
    print(f"  writing to   : {args.output}")
    print(f"\n  open http://127.0.0.1:{args.port}/   (Ctrl-C to stop)\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped; progress is saved after every case")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
