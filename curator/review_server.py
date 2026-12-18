r"""
Local Browser Review UI for Questionable Clips (Stage 1b).
Usage:
    uv run python review_server.py --work "e:\Datasets\_work\Kiriko" --port 8765
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RVC Dataset Review</title>
<style>
  :root {
    --bg: #0f1117; --card: #181c25; --border: #2a3040; --text: #e6ebf5; --muted: #8b95a8;
    --keep: #22c55e; --drop: #ef4444; --warn: #f59e0b; --accent: #6366f1;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { position: sticky; top: 0; z-index: 10; background: #141821ee; backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between; }
  h1 { margin: 0; font-size: 18px; font-weight: 600; }
  .stats { display: flex; gap: 12px; font-size: 13px; color: var(--muted); }
  .stats b { color: var(--text); }
  .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  button, select { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  .btn-keep { border-color: var(--keep); color: var(--keep); }
  .btn-keep.active { background: var(--keep); color: #06180d; font-weight: 600; }
  .btn-drop { border-color: var(--drop); color: var(--drop); }
  .btn-drop.active { background: var(--drop); color: #fff; font-weight: 600; }
  .help { font-size: 12px; color: var(--muted); padding: 8px 20px; background: #13161f; border-bottom: 1px solid var(--border); }
  kbd { background: #262c3a; border: 1px solid #3a4256; border-radius: 4px; padding: 1px 5px; font-size: 11px; color: var(--text); }
  main { max-width: 1150px; margin: 16px auto; padding: 0 16px 80px; display: flex; flex-direction: column; gap: 10px; }
  .clip { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: center; transition: border-color 0.12s; }
  .clip.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .clip.dec-KEEP { border-left: 4px solid var(--keep); }
  .clip.dec-REJECT { border-left: 4px solid var(--drop); opacity: 0.72; }
  .meta { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; margin-bottom: 6px; }
  .sub { font-size: 15px; font-weight: 600; }
  .tag { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #23293a; color: var(--muted); }
  .tag.skin { color: #c4b5fd; background: #2e2648; }
  .tag.bucket { color: #fcd34d; background: #3b2f13; }
  .tag.sanity { color: #6ee7b7; background: #14332a; }
  .scores { font-size: 12px; color: var(--muted); display: flex; gap: 14px; flex-wrap: wrap; }
  .scores span b { color: var(--text); }
  .audio-row { display: flex; gap: 10px; align-items: center; margin-top: 8px; }
  audio { height: 32px; width: 320px; max-width: 100%; }
  .actions { display: flex; flex-direction: column; gap: 6px; }
  .status-pill { font-size: 12px; color: var(--keep); }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title">RVC Dataset Review</h1>
    <div class="stats" id="stats">Loading...</div>
  </div>
  <div class="controls">
    <select id="filterMode">
      <option value="queue">Questionable + Sanity Check</option>
      <option value="review_only">Questionable Only (REVIEW)</option>
      <option value="sanity_only">Sanity Check Only (Lowest KEEP)</option>
      <option value="all_skins">Non-Default Skins</option>
    </select>
    <select id="audioSource">
      <option value="dry">Audio: Dereverbed (Dry)</option>
      <option value="wet">Audio: Pre-Dereverb (Wet)</option>
    </select>
    <button onclick="bulkSet('KEEP')">Keep All Shown</button>
    <button onclick="bulkSet('REJECT')">Drop All Shown</button>
    <span class="status-pill" id="saveStatus">Saved</span>
  </div>
</header>
<div class="help">
  Shortcuts: <kbd>Space</kbd> Play/Pause &nbsp;|&nbsp; <kbd>K</kbd> Keep &amp; Next &nbsp;|&nbsp; <kbd>D</kbd> Drop &amp; Next &nbsp;|&nbsp; <kbd>&uarr;</kbd>/<kbd>&darr;</kbd> Navigate &nbsp;|&nbsp; Changes auto-save to <code>decisions.json</code>.
</div>
<main id="list"></main>

<script>
let allClips = [];
let decisions = {};
let shownClips = [];
let selectedIdx = 0;

async function init() {
  const res = await fetch('/api/data');
  const data = await res.json();
  document.getElementById('title').textContent = `${data.hero} — Questionable Clip Review`;
  allClips = data.clips;
  decisions = data.decisions || {};
  // Pre-fill defaults: REVIEW -> REJECT unless already decided; KEEP -> KEEP
  for (const c of allClips) {
    if (!(c.clip_id in decisions)) {
      decisions[c.clip_id] = c.decision === 'KEEP' ? 'KEEP' : 'REJECT';
    }
  }
  render();
}

function getFiltered() {
  const mode = document.getElementById('filterMode').value;
  return allClips.filter(c => {
    if (mode === 'queue') return c.decision === 'REVIEW' || c.review_bucket === 'sanity_check';
    if (mode === 'review_only') return c.decision === 'REVIEW';
    if (mode === 'sanity_only') return c.review_bucket === 'sanity_check';
    if (mode === 'all_skins') return c.skin.toLowerCase() !== 'default' && c.stage2_wav;
    return false;
  });
}

function updateStats() {
  const rev = allClips.filter(c => c.decision === 'REVIEW');
  const revKept = rev.filter(c => decisions[c.clip_id] === 'KEEP').length;
  const totalKeep = allClips.filter(c => (c.decision === 'KEEP' || c.decision === 'REVIEW') && decisions[c.clip_id] === 'KEEP').length;
  document.getElementById('stats').innerHTML =
    `<span>Review queue: <b>${rev.length}</b> (${revKept} kept)</span>` +
    `<span>Shown: <b>${shownClips.length}</b></span>` +
    `<span>Total projected KEEP: <b>${totalKeep}</b></span>`;
}

function render() {
  shownClips = getFiltered();
  selectedIdx = Math.min(selectedIdx, Math.max(0, shownClips.length - 1));
  const srcType = document.getElementById('audioSource').value;
  const list = document.getElementById('list');
  list.innerHTML = '';

  shownClips.forEach((c, idx) => {
    const dec = decisions[c.clip_id] || 'REJECT';
    const card = document.createElement('div');
    card.className = `clip dec-${dec}` + (idx === selectedIdx ? ' selected' : '');
    card.id = `clip-${idx}`;
    card.onclick = () => selectClip(idx, false);

    const bucketClass = c.review_bucket === 'sanity_check' ? 'sanity' : 'bucket';
    const audioUrl = `/audio/${srcType}/${encodeURIComponent(c.clip_id)}.wav`;

    card.innerHTML = `
      <div>
        <div class="meta">
          <span class="sub">${escapeHtml(c.raw_subtitle || c.clip_id)}</span>
          <span class="tag skin">${escapeHtml(c.skin)}</span>
          <span class="tag">${escapeHtml(c.category)}</span>
          <span class="tag ${bucketClass}">${escapeHtml(c.reason)}</span>
        </div>
        <div class="scores">
          <span>Dur: <b>${Number(c.trimmed_dur_s).toFixed(2)}s</b></span>
          <span>ECAPA: <b>${fmtNum(c.ecapa_sim, 3)}</b></span>
          <span>UTMOS: <b>${fmtNum(c.utmos, 2)}</b></span>
          <span>Reverb &Delta;: <b>${fmtNum(c.reverb_delta_db, 2)} dB</b></span>
          <span>RMS: <b>${fmtNum(c.rms_db, 1)} dB</b></span>
        </div>
        <div class="audio-row">
          <audio controls preload="none" src="${audioUrl}" id="audio-${idx}"></audio>
        </div>
      </div>
      <div class="actions">
        <button class="btn-keep ${dec === 'KEEP' ? 'active' : ''}" onclick="event.stopPropagation(); setDecision(${idx}, 'KEEP')">Keep (K)</button>
        <button class="btn-drop ${dec === 'REJECT' ? 'active' : ''}" onclick="event.stopPropagation(); setDecision(${idx}, 'REJECT')">Drop (D)</button>
      </div>
    `;
    list.appendChild(card);
  });
  updateStats();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}
function fmtNum(v, d) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : '—';
}

function selectClip(idx, autoplay) {
  if (idx < 0 || idx >= shownClips.length) return;
  document.querySelectorAll('audio').forEach(a => a.pause());
  selectedIdx = idx;
  document.querySelectorAll('.clip').forEach((el, i) => el.classList.toggle('selected', i === idx));
  const el = document.getElementById(`clip-${idx}`);
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  if (autoplay) {
    const a = document.getElementById(`audio-${idx}`);
    if (a) a.play().catch(() => {});
  }
}

async function setDecision(idx, dec, advance = false) {
  const c = shownClips[idx];
  if (!c) return;
  decisions[c.clip_id] = dec;
  const card = document.getElementById(`clip-${idx}`);
  if (card) {
    card.classList.remove('dec-KEEP', 'dec-REJECT');
    card.classList.add(`dec-${dec}`);
    card.querySelector('.btn-keep').classList.toggle('active', dec === 'KEEP');
    card.querySelector('.btn-drop').classList.toggle('active', dec === 'REJECT');
  }
  updateStats();
  await saveDecisions();
  if (advance && idx + 1 < shownClips.length) {
    selectClip(idx + 1, true);
  }
}

async function bulkSet(dec) {
  for (const c of shownClips) decisions[c.clip_id] = dec;
  render();
  await saveDecisions();
}

async function saveDecisions() {
  const st = document.getElementById('saveStatus');
  st.textContent = 'Saving...';
  await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(decisions),
  });
  st.textContent = 'Saved ✓';
}

document.getElementById('filterMode').onchange = () => { selectedIdx = 0; render(); };
document.getElementById('audioSource').onchange = () => render();

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    const a = document.getElementById(`audio-${selectedIdx}`);
    if (a) a.paused ? a.play() : a.pause();
  } else if (e.key === 'k' || e.key === 'K') {
    e.preventDefault();
    setDecision(selectedIdx, 'KEEP', true);
  } else if (e.key === 'd' || e.key === 'D') {
    e.preventDefault();
    setDecision(selectedIdx, 'REJECT', true);
  } else if (e.key === 'ArrowDown') {
    e.preventDefault();
    selectClip(selectedIdx + 1, true);
  } else if (e.key === 'ArrowUp') {
    e.preventDefault();
    selectClip(selectedIdx - 1, true);
  }
});

init();
</script>
</body>
</html>
"""


def make_handler(work_dir: Path):
    manifest_path = work_dir / "manifest.csv"
    decisions_path = work_dir / "decisions.json"
    dry_dir = work_dir / "dry_wav"
    wet_dir = work_dir / "stage2_wav"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # keep terminal clean

        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/data":
                clips = []
                hero = work_dir.name
                with open(manifest_path, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        hero = row.get("hero", hero)
                        clips.append(row)
                decisions = {}
                if decisions_path.exists():
                    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
                self._send_json({"hero": hero, "clips": clips, "decisions": decisions})
                return

            if parsed.path.startswith("/audio/"):
                parts = parsed.path.split("/")
                if len(parts) == 4:
                    kind, fname = parts[2], parts[3]
                    base = dry_dir if kind == "dry" else wet_dir
                    fpath = (base / Path(fname).name).resolve()
                    if not fpath.exists() and kind == "dry":
                        fpath = (wet_dir / Path(fname).name).resolve()
                    if fpath.exists() and fpath.is_file():
                        data = fpath.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Accept-Ranges", "bytes")
                        self.end_headers()
                        self.wfile.write(data)
                        return
                self.send_error(404)
                return

            self.send_error(404)

        def do_POST(self):
            if self.path == "/api/save":
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                decisions_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                self._send_json({"ok": True, "count": len(data)})
                return
            self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Browser Review UI for RVC Triage")
    parser.add_argument("--work", required=True, help="Path to hero _work directory (contains manifest.csv)")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = auto-pick free port)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work)
    if not (work_dir / "manifest.csv").exists():
        raise FileNotFoundError(f"manifest.csv not found in {work_dir}")

    handler = make_handler(work_dir)
    try:
        server = HTTPServer(("127.0.0.1", args.port), handler)
    except OSError:
        server = HTTPServer(("127.0.0.1", 0), handler)

    actual_port = server.server_port
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"Review UI running at {url}  (Press Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReview server stopped.")


if __name__ == "__main__":
    main()
