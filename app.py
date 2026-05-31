import json
import time

import numpy as np
from flask import Flask, Response, render_template_string, request

from ldpc_code import LDPCCode
from polar_code import PolarCode
from wireless_channel import bpsk_modulate, urban_fading_channel

app = Flask(__name__)

HTML = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Correcteur d'Erreurs — Simulation</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0d1117;
    color: #e6edf3;
    font-family: 'Courier New', monospace;
    display: flex;
    flex-direction: column;
    height: 100vh;
  }
  header {
    background: #161b22;
    border-bottom: 1px solid #30363d;
    padding: 14px 24px;
    display: flex;
    align-items: center;
    gap: 12px;
  }
  header h1 { font-size: 1rem; color: #58a6ff; letter-spacing: 0.05em; }
  header span { font-size: 0.75rem; color: #8b949e; }

  .layout {
    display: flex;
    flex: 1;
    overflow: hidden;
  }

  /* ── Controls panel ── */
  .controls {
    width: 260px;
    min-width: 260px;
    background: #161b22;
    border-right: 1px solid #30363d;
    padding: 20px 16px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    overflow-y: auto;
  }
  .controls h2 { font-size: 0.7rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.1em; }
  .field { display: flex; flex-direction: column; gap: 6px; }
  .field label { font-size: 0.75rem; color: #8b949e; }
  .field input[type=range] { width: 100%; accent-color: #58a6ff; }
  .field .val { font-size: 0.8rem; color: #e6edf3; }
  .radio-group { display: flex; gap: 8px; }
  .radio-group label {
    flex: 1; text-align: center;
    padding: 6px 0;
    border: 1px solid #30363d;
    border-radius: 6px;
    cursor: pointer;
    font-size: 0.78rem;
    color: #8b949e;
    transition: all 0.15s;
  }
  .radio-group input { display: none; }
  .radio-group input:checked + label {
    border-color: #58a6ff;
    color: #58a6ff;
    background: #1c2a3a;
  }
  .sep { border: none; border-top: 1px solid #30363d; }
  .btn {
    width: 100%;
    padding: 9px;
    border: none;
    border-radius: 6px;
    font-family: inherit;
    font-size: 0.82rem;
    cursor: pointer;
    transition: opacity 0.15s;
  }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-demo { background: #238636; color: #fff; }
  .btn-test { background: #1f6feb; color: #fff; }
  .btn-stop { background: #da3633; color: #fff; }

  /* ── Terminal output ── */
  .terminal {
    flex: 1;
    overflow-y: auto;
    padding: 16px 20px;
    font-size: 0.8rem;
    line-height: 1.7;
  }
  .frame-block { margin-bottom: 10px; }
  .frame-header { color: #e6edf3; font-weight: bold; }
  .ber-before { color: #f0b72f; }
  .ber-after  { color: #3fb950; }
  .row { display: flex; gap: 6px; align-items: baseline; }
  .row-label { color: #8b949e; min-width: 80px; }
  .bits { letter-spacing: 0.05em; word-break: break-all; }
  .b-ok    { color: #484f58; }
  .b-err   { color: #f85149; font-weight: bold; }
  .b-fixed { color: #3fb950; }
  .b-bad   { color: #f85149; font-weight: bold; }
  .note-ok  { color: #3fb950; }
  .note-err { color: #f85149; }
  .note-none{ color: #484f58; }
  .divider  { border: none; border-top: 1px solid #21262d; margin: 4px 0 10px; }
  .summary  { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px 18px; margin-top: 10px; }
  .summary h3 { color: #58a6ff; font-size: 0.85rem; margin-bottom: 8px; }
  .summary .row { gap: 10px; }
  .progress-bar-wrap {
    height: 3px; background: #21262d; border-radius: 2px; margin-bottom: 14px;
  }
  .progress-bar { height: 100%; background: #58a6ff; border-radius: 2px; width: 0%; transition: width 0.2s; }
  .placeholder { color: #484f58; margin-top: 40px; text-align: center; }
</style>
</head>
<body>

<header>
  <h1>&#9881; Simulation de Correction d'Erreurs</h1>
  <span>canal urbain BPSK + fading Rayleigh</span>
</header>

<div class="layout">
  <!-- Controls -->
  <aside class="controls">
    <h2>Schema</h2>
    <div class="radio-group">
      <input type="radio" name="scheme" id="r-ldpc" value="ldpc" checked>
      <label for="r-ldpc">LDPC</label>
      <input type="radio" name="scheme" id="r-polar" value="polar">
      <label for="r-polar">Polaire</label>
    </div>

    <hr class="sep">
    <h2>Parametres</h2>

    <div class="field">
      <label>SNR (dB) : <span class="val" id="snr-val">6.0</span></label>
      <input type="range" id="snr" min="0" max="12" step="0.5" value="6">
    </div>

    <div class="field">
      <label>Trames : <span class="val" id="frames-val">30</span></label>
      <input type="range" id="frames" min="5" max="100" step="5" value="30">
    </div>

    <div class="field" id="delay-field">
      <label>Delai / trame (s) : <span class="val" id="delay-val">0.5</span></label>
      <input type="range" id="delay" min="0" max="2" step="0.1" value="0.5">
    </div>

    <hr class="sep">
    <h2>Actions</h2>
    <button class="btn btn-demo" id="btn-demo" onclick="run('demo')">&#9654; Lancer Demo</button>
    <button class="btn btn-test" id="btn-test" onclick="run('test')">&#10003; Lancer Test</button>
    <button class="btn btn-stop" id="btn-stop" onclick="stop()" style="display:none">&#9632; Arreter</button>
  </aside>

  <!-- Terminal -->
  <main class="terminal" id="terminal">
    <div class="placeholder">Choisissez un schema et lancez la demo ou le test.</div>
  </main>
</div>

<script>
let es = null;

document.getElementById('snr').addEventListener('input', e =>
  document.getElementById('snr-val').textContent = parseFloat(e.target.value).toFixed(1));
document.getElementById('frames').addEventListener('input', e =>
  document.getElementById('frames-val').textContent = e.target.value);
document.getElementById('delay').addEventListener('input', e =>
  document.getElementById('delay-val').textContent = parseFloat(e.target.value).toFixed(1));

function stop() {
  if (es) { es.close(); es = null; }
  setRunning(false);
}

function setRunning(on) {
  document.getElementById('btn-demo').disabled = on;
  document.getElementById('btn-test').disabled = on;
  document.getElementById('btn-stop').style.display = on ? '' : 'none';
}

function bits(arr, ref, mode) {
  // mode: 'orig' | 'recv' | 'corr'
  return arr.map((b, i) => {
    let cls, ch = b.toString();
    if (mode === 'orig') {
      cls = 'b-ok';
    } else if (mode === 'recv') {
      cls = (b !== ref[i]) ? 'b-err' : 'b-ok';
    } else { // corr
      cls = (b === ref[i]) ? 'b-fixed' : 'b-bad';
    }
    return `<span class="${cls}">${ch}</span>`;
  }).join('');
}

function run(mode) {
  if (es) es.close();
  const scheme = document.querySelector('input[name=scheme]:checked').value;
  const snr    = document.getElementById('snr').value;
  const frames = document.getElementById('frames').value;
  const delay  = mode === 'test' ? 0 : document.getElementById('delay').value;

  const term = document.getElementById('terminal');
  const label = scheme === 'ldpc' ? 'Code LDPC (BP min-sum)' : 'Code Polaire (SC)';
  const k = scheme === 'ldpc' ? 64 : 32;
  const n = scheme === 'ldpc' ? 96 : 64;

  term.innerHTML = `
    <div style="color:#58a6ff;font-weight:bold;margin-bottom:2px">
      ${'='.repeat(60)}<br>
      &nbsp;&nbsp;${mode === 'demo' ? 'Demo' : 'Test'} — ${label}<br>
      ${'='.repeat(60)}
    </div>
    <div style="color:#8b949e;margin-bottom:12px">
      &nbsp;&nbsp;SNR = ${parseFloat(snr).toFixed(1)} dB &nbsp;|&nbsp; k = ${k} bits info &nbsp;|&nbsp; n = ${n} bits codes<br>
      &nbsp;&nbsp;${frames} trames
    </div>
    <div class="progress-bar-wrap"><div class="progress-bar" id="pbar"></div></div>
    <div id="frames-out"></div>`;

  setRunning(true);

  const url = `/stream?scheme=${scheme}&snr=${snr}&frames=${frames}&delay=${delay}&mode=${mode}`;
  es = new EventSource(url);

  es.onmessage = e => {
    const d = JSON.parse(e.data);

    if (d.type === 'frame') {
      document.getElementById('pbar').style.width = (d.frame / d.total * 100) + '%';
      const out = document.getElementById('frames-out');
      const orig = d.original;
      const recv = d.received;
      const corr = d.corrected;

      let note;
      if (d.errors_before === 0)
        note = `<span class="note-none">aucune erreur canal</span>`;
      else if (d.errors_after === 0)
        note = `<span class="note-ok">toutes les erreurs corrigees (${d.errors_before})</span>`;
      else
        note = `<span class="note-err">${d.errors_after} erreur(s) residuelle(s) sur ${d.errors_before} en entree</span>`;

      const half = orig.length / 2;
      const o1 = orig.slice(0,half), o2 = orig.slice(half);
      const r1 = recv.slice(0,half), r2 = recv.slice(half);
      const c1 = corr.slice(0,half), c2 = corr.slice(half);

      out.insertAdjacentHTML('beforeend', `
        <div class="frame-block">
          <div class="frame-header">
            Trame ${String(d.frame).padStart(3)}/${d.total}
            &nbsp;&nbsp;(BER avant:<span class="ber-before">${d.ber_before.toFixed(4)}</span>
            &nbsp;apres:<span class="ber-after">${d.ber_after.toFixed(4)}</span>)
          </div>
          <div class="row"><span class="row-label">Original :</span><span class="bits">${bits(o1,o1,'orig')} ${bits(o2,o2,'orig')}</span></div>
          <div class="row"><span class="row-label">Recu &nbsp;&nbsp;&nbsp;&nbsp;:</span><span class="bits">${bits(r1,o1,'recv')} ${bits(r2,o2,'recv')}</span></div>
          <div class="row"><span class="row-label">Corrige &nbsp;:</span><span class="bits">${bits(c1,o1,'corr')} ${bits(c2,o2,'corr')}</span></div>
          <div style="margin-left:86px">${note}</div>
        </div>
        <hr class="divider">`);
      term.scrollTop = term.scrollHeight;
    }

    if (d.type === 'done') {
      document.getElementById('pbar').style.width = '100%';
      const pct = d.total_errors_before > 0
        ? (100 * (1 - d.total_errors_after / d.total_errors_before)).toFixed(1)
        : '100.0';
      const passed = d.passed;
      document.getElementById('frames-out').insertAdjacentHTML('beforeend', `
        <div class="summary">
          <h3>${mode === 'test'
            ? (passed ? '&#10003; TEST PASSE' : '&#10007; TEST ECHOUE')
            : 'Resultats finaux'}</h3>
          <div class="row"><span class="row-label" style="min-width:220px">BER avant correction :</span>
            <span class="ber-before">${d.ber_before.toFixed(5)}</span>
            <span style="color:#484f58">(${d.total_errors_before} erreurs)</span></div>
          <div class="row"><span class="row-label" style="min-width:220px">BER apres correction :</span>
            <span class="ber-after">${d.ber_after.toFixed(5)}</span>
            <span style="color:#484f58">(${d.total_errors_after} erreurs)</span></div>
          <div class="row"><span class="row-label" style="min-width:220px">Taux de correction &nbsp;&nbsp;:</span>
            <span class="ber-after">${pct}%</span></div>
        </div>`);
      term.scrollTop = term.scrollHeight;
      es.close(); es = null;
      setRunning(false);
    }
  };

  es.onerror = () => { setRunning(false); if (es) { es.close(); es = null; } };
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/stream")
def stream():
    scheme   = request.args.get("scheme", "ldpc")
    snr_db   = float(request.args.get("snr", 6.0))
    n_frames = int(request.args.get("frames", 30))
    delay    = float(request.args.get("delay", 0.5))
    mode     = request.args.get("mode", "demo")

    def generate():
        rng = np.random.default_rng(2026)
        code = PolarCode(n=64, k=32) if scheme == "polar" else LDPCCode(k=64, parity=32, column_weight=3)

        total_bits = total_before = total_after = 0

        for i in range(n_frames):
            info    = rng.integers(0, 2, size=code.k, dtype=np.int8)
            coded   = code.encode(info)
            tx      = bpsk_modulate(coded)
            _, llr  = urban_fading_channel(tx, snr_db, rng)
            decoded = code.decode(llr)
            rx_hard = (llr < 0.0).astype(np.int8)
            info_rx = rx_hard[: code.k]

            eb = int(np.count_nonzero(info_rx != info))
            ea = int(np.count_nonzero(decoded  != info))
            total_bits  += code.k
            total_before += eb
            total_after  += ea

            payload = {
                "type":          "frame",
                "frame":         i + 1,
                "total":         n_frames,
                "ber_before":    total_before / total_bits,
                "ber_after":     total_after  / total_bits,
                "original":      info.tolist(),
                "received":      info_rx.tolist(),
                "corrected":     decoded.tolist(),
                "errors_before": eb,
                "errors_after":  ea,
            }
            yield f"data: {json.dumps(payload)}\n\n"

            if mode == "demo":
                time.sleep(delay)

        summary = {
            "type":                "done",
            "ber_before":          total_before / total_bits,
            "ber_after":           total_after  / total_bits,
            "total_errors_before": total_before,
            "total_errors_after":  total_after,
            "passed":              total_before > 0 and total_after < total_before,
        }
        yield f"data: {json.dumps(summary)}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(debug=True, threaded=True, port=5000)
