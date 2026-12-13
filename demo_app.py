"""Standalone Flask demo UI for MiniMax-H3 HyperFlow FL2VA.

Run this file from the IDE. The generation engine remains unchanged.
"""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request, send_from_directory
from werkzeug.utils import secure_filename

from engine.pipeline import generate_h3_fl2va_to_file
from management import settings

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "videos"
UPLOAD_DIR = VIDEO_DIR / ".uploads"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
LOCK = threading.RLock()
CANCEL = threading.Event()
WORKER: threading.Thread | None = None
STATE: dict[str, Any] = {
    "status": "idle", "stage": "Ready", "message": "Configure a render and press Generate.",
    "progress": 0, "total": 0, "step": 0, "steps": 0, "elapsed": 0.0,
    "output": None, "error": None, "started": None, "block_seconds": None,
    "active_block": None,
}


def _set_state(**values: Any) -> None:
    with LOCK:
        STATE.update(values)
        if STATE.get("started") is not None:
            STATE["elapsed"] = round(time.perf_counter() - STATE["started"], 1)


def _snapshot() -> dict[str, Any]:
    with LOCK:
        data = dict(STATE)
        now = time.perf_counter()
        if data.get("started") is not None:
            data["elapsed"] = round(now - data["started"], 1)
        progress = int(data.get("progress") or 0)
        total = int(data.get("total") or 0)
        block_seconds = data.get("block_seconds")
        if data.get("status") == "running" and block_seconds is not None and 0 < progress < total:
            data["eta"] = round((total - progress) * float(block_seconds), 1)
        else:
            data["eta"] = None
        return data


def _save_upload(storage, label: str) -> Path | None:
    if storage is None or not storage.filename:
        return None
    original = secure_filename(storage.filename)
    suffix = Path(original).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"{label} must be PNG, JPG or WEBP")
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}_{label}{suffix}"
    storage.save(target)
    return target


def _run_generation(config: dict[str, Any], first_image: Path | None, last_image: Path | None) -> None:
    started = time.perf_counter()
    _set_state(status="running", stage="Starting", message="Preparing the generation pipeline.",
               progress=0, total=config["steps"] * 47, step=0, steps=config["steps"],
               output=None, error=None, started=started, block_seconds=None, active_block=None)
    output = VIDEO_DIR / config["filename"]

    def stage(name: str) -> None:
        _set_state(stage=name.replace("_", " ").title(), message=f"Running {name.replace('_', ' ')}.")

    def step_done(step: int, total: int) -> None:
        _set_state(step=step, steps=total, message=f"Denoising · step {step} of {total}")

    last_block_at: float | None = None
    recent_block_seconds: list[float] = []

    def block_start(step: int, stored: int, logical: int) -> None:
        complete = (step - 1) * 47 + stored + 1
        total = config["steps"] * 47
        _set_state(active_block=complete, active_step=step,
                   message=f"Running transformer block {complete}/{total} · step {step}/{config['steps']}")

    def block_done(step: int, stored: int, logical: int) -> None:
        nonlocal last_block_at
        now = time.perf_counter()
        if last_block_at is not None:
            recent_block_seconds.append(now - last_block_at)
            if len(recent_block_seconds) > 8:
                del recent_block_seconds[:-8]
        last_block_at = now
        average_block_seconds = (
            sum(recent_block_seconds) / len(recent_block_seconds)
            if recent_block_seconds else None
        )
        complete = (step - 1) * 47 + stored + 1
        total = config["steps"] * 47
        _set_state(progress=complete, total=total, step=step, active_block=None,
                   block_seconds=average_block_seconds,
                   message=f"Transformer blocks · {complete}/{total} · step {step}/{config['steps']}")

    def mux_done(frame: int, total: int) -> None:
        _set_state(stage="Writing MP4", message=f"Encoding video · {frame}/{total} frames",
                   mux_frame=frame, mux_total=total)

    try:
        settings.WORKING_SET_TRIM_BLOCK_INTERVAL = config["trim_interval"]
        result = generate_h3_fl2va_to_file(
            output_path=output,
            prompt=config["prompt"],
            num_frames=config["frames"],
            width=config["width"],
            height=config["height"],
            num_inference_steps=config["steps"],
            sigma_sequence=(1.0, 0.0) if config["steps"] == 1 else None,
            seed=config["seed"],
            image=first_image,
            last_image=last_image,
            attention_backend=config["attention"],
            video_decoder_backend=config["video_decoder"],
            update_form=config["update_form"],
            stochastic_sampling=config["stochastic"],
            on_stage=stage,
            on_denoise_step=step_done,
            on_transformer_block=block_done,
            on_transformer_block_start=block_start,
            on_mux_frame=mux_done,
            should_abort=CANCEL.is_set,
        )
        _set_state(status="complete", stage="Complete", message="Video and audio are ready.",
                   progress=config["steps"] * 47, total=config["steps"] * 47, active_block=None,
                   output=output.name, frames=int(result.video.shape[2]),
                   resolution=[int(result.video.shape[4]), int(result.video.shape[3])],
                   duration=round(result.geometry.duration_seconds, 3),
                   sample_rate=result.sample_rate, error=None)
        del result
    except InterruptedError:
        output.unlink(missing_ok=True)
        _set_state(status="cancelled", stage="Cancelled", message="Generation was cancelled.",
                   output=None)
    except Exception as exc:
        output.unlink(missing_ok=True)
        _set_state(status="failed", stage="Failed", message=str(exc)[:500],
                   error=type(exc).__name__, output=None)
    finally:
        for path in (first_image, last_image):
            if path is not None:
                path.unlink(missing_ok=True)
        CANCEL.clear()
        _set_state(started=None, elapsed=round(time.perf_counter() - started, 1))


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/status")
def api_status():
    return jsonify(_snapshot())


@app.post("/api/generate")
def api_generate():
    global WORKER
    with LOCK:
        if WORKER is not None and WORKER.is_alive():
            return jsonify({"error": "A generation is already running."}), 409

    first_path = last_path = None
    try:
        prompt = request.form.get("prompt", "").strip()
        if not prompt:
            raise ValueError("Enter a prompt before generating.")
        frames = int(request.form.get("frames", "39"))
        width = int(request.form.get("width", "512"))
        height = int(request.form.get("height", "288"))
        steps = int(request.form.get("steps", "1"))
        seed = int(request.form.get("seed", "1234"))
        trim = int(request.form.get("trim_interval", "7"))
        if frames < 1 or frames > 485:
            raise ValueError("Frame count must be between 1 and 485.")
        if width < 32 or height < 32 or width > 1280 or height > 1280 or width % 32 or height % 32:
            raise ValueError("Width and height must be multiples of 32, from 32 to 1280.")
        if steps not in (1, 4, 6, 8):
            raise ValueError("Choose 1 diagnostic step or an official 4, 6 or 8-step schedule.")
        if trim < 1:
            raise ValueError("Working-set trim interval must be positive.")
        video_decoder = request.form.get("video_decoder", "hyperflow")
        if video_decoder not in ("hyperflow", "minimax"):
            raise ValueError("Invalid video decoder.")
        attention = request.form.get("attention", "sdpa")
        if attention != "sdpa":
            raise ValueError("Only PyTorch SDPA is supported.")
        update_form = request.form.get("update_form", "blend")
        if update_form not in ("blend", "velocity"):
            raise ValueError("Invalid update mode.")
        stochastic = request.form.get("stochastic") == "on"
        if stochastic and update_form != "blend":
            raise ValueError("Stochastic sampling requires Blend update mode.")
        filename = secure_filename(request.form.get("filename", "").strip())
        if not filename:
            filename = f"h3_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        if not filename.lower().endswith(".mp4"):
            filename += ".mp4"
        first_path = _save_upload(request.files.get("first_image"), "first")
        last_path = _save_upload(request.files.get("last_image"), "last")
        config = {
            "prompt": prompt, "frames": frames, "width": width, "height": height,
            "steps": steps, "seed": seed, "trim_interval": trim,
            "attention": attention, "video_decoder": video_decoder, "update_form": update_form,
            "stochastic": stochastic, "filename": filename,
        }
    except (ValueError, TypeError) as exc:
        for path in (first_path, last_path):
            if path is not None:
                path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400

    CANCEL.clear()
    WORKER = threading.Thread(target=_run_generation, args=(config, first_path, last_path), daemon=True)
    WORKER.start()
    return jsonify({"status": "started"})


@app.post("/api/cancel")
def api_cancel():
    if _snapshot()["status"] != "running":
        return jsonify({"error": "There is no active generation."}), 409
    CANCEL.set()
    _set_state(message="Cancellation requested · stopping at the next safe checkpoint.")
    return jsonify({"status": "cancelling"})


@app.get("/videos/<path:filename>")
def video_file(filename: str):
    return send_from_directory(VIDEO_DIR, filename, as_attachment=False)


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 Studio · HyperFlow</title>
<style>
:root{color-scheme:dark;--bg:#10110f;--panel:#191b18;--panel2:#20231f;--line:#343831;--muted:#969d91;--text:#f0f1e9;--lime:#c6ed76;--lime2:#a8d75c;--orange:#e3a36c;--red:#e17d72}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 10% 0%,#252a20 0,transparent 38%),var(--bg);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
.shell{max-width:1440px;margin:auto;padding:28px 34px 50px}.top{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);padding-bottom:22px;margin-bottom:28px}
.brand{display:flex;align-items:center;gap:13px}.mark{width:38px;height:38px;border:1px solid #65744b;border-radius:12px;display:grid;place-items:center;color:var(--lime);font-weight:800;font-size:17px}
.eyebrow{font-size:10px;letter-spacing:.19em;text-transform:uppercase;color:var(--muted);font-weight:700}.brand h1{font-size:18px;letter-spacing:.02em;margin:1px 0 0}.topmeta{display:flex;gap:22px;color:var(--muted);font-size:12px}.topmeta b{color:var(--text);font-weight:600}
.layout{display:grid;grid-template-columns:minmax(440px, .95fr) minmax(440px,1.05fr);gap:22px;align-items:start}
.panel{background:linear-gradient(155deg,#1c1f1a,#171915);border:1px solid var(--line);border-radius:17px;overflow:hidden;box-shadow:0 18px 55px #0002}
.panelhead{padding:20px 23px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center}.panelhead h2{margin:2px 0 0;font-size:16px;font-weight:650}.panelbody{padding:22px 23px}
.sectionlabel{font-size:10px;letter-spacing:.16em;text-transform:uppercase;color:var(--lime);font-weight:750;margin:0 0 13px}
.field{margin-bottom:17px}.field label{display:flex;justify-content:space-between;gap:12px;margin-bottom:7px;color:#d6d9cf;font-size:12px;font-weight:600}.hint{font-size:10px;color:var(--muted);font-weight:400}
input,textarea,select{width:100%;background:#11130f;border:1px solid #3a4035;border-radius:9px;padding:11px 12px;color:var(--text);font:inherit;outline:none;transition:border .15s,box-shadow .15s}
input:focus,textarea:focus,select:focus{border-color:var(--lime2);box-shadow:0 0 0 3px #c6ed7617}textarea{min-height:112px;resize:vertical;line-height:1.55}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
input[type=file]{padding:8px;font-size:11px;color:var(--muted)}input[type=file]::file-selector-button{background:#2a3024;border:0;border-radius:6px;color:var(--lime);padding:7px 9px;margin-right:9px;font-weight:650}
.checkrow{display:flex;align-items:center;gap:9px;color:#d6d9cf;font-size:12px}.checkrow input{width:15px;height:15px;accent-color:var(--lime)}
.actions{display:flex;gap:10px;margin-top:21px}.btn{border:0;border-radius:9px;padding:12px 17px;font-weight:750;cursor:pointer;font-size:12px;transition:transform .15s,filter .15s}.btn:hover{filter:brightness(1.08);transform:translateY(-1px)}.primary{background:var(--lime);color:#1b2112;flex:1}.secondary{background:#2b3028;color:#d9dfce;border:1px solid #444b3d}.danger{background:#432522;color:#ffd2ca;border:1px solid #714139}.btn:disabled{opacity:.4;cursor:not-allowed;transform:none}
.preview{background:#0b0d0a;aspect-ratio:16/9;display:grid;place-items:center;position:relative}.preview video{width:100%;height:100%;object-fit:contain;background:#080908}.placeholder{text-align:center;color:var(--muted);padding:25px}.placeholder .glyph{font-size:38px;color:#69765a;margin-bottom:8px}.placeholder p{font-size:12px;margin:5px 0}
.activity{padding:20px 22px}.statusline{display:flex;justify-content:space-between;align-items:center;margin-bottom:13px}.status{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:700}.dot{width:7px;height:7px;border-radius:50%;background:#777}.dot.running{background:var(--lime);box-shadow:0 0 12px #c6ed7690;animation:pulse 1.5s infinite}.dot.complete{background:#8bd59b}.dot.failed,.dot.cancelled{background:var(--red)}
@keyframes pulse{50%{opacity:.35}}.stage{font-size:11px;color:var(--muted)}.progressbar{height:7px;background:#30352c;border-radius:10px;overflow:hidden;margin:10px 0 8px}.progressfill{height:100%;width:0;background:linear-gradient(90deg,#91b94e,var(--lime));border-radius:10px;transition:width .3s}
.progressmeta{display:flex;justify-content:space-between;color:var(--muted);font-size:10px;font-variant-numeric:tabular-nums}.message{margin-top:16px;background:#121510;border:1px solid #2c3228;border-radius:9px;padding:12px;color:#c7ccbf;font-size:11px;min-height:43px}
.resultmeta{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:13px}.metric{background:#121510;border:1px solid #2c3228;border-radius:8px;padding:10px}.metric span{display:block;color:var(--muted);font-size:9px;text-transform:uppercase;letter-spacing:.1em}.metric b{display:block;font-size:13px;margin-top:4px;font-variant-numeric:tabular-nums}
.foot{color:#72796d;font-size:10px;text-align:center;margin-top:25px}.pill{border:1px solid #41483a;border-radius:30px;padding:5px 9px;color:var(--muted);font-size:10px}
@media(max-width:980px){.layout{grid-template-columns:1fr}.shell{padding:20px 16px 35px}.topmeta{display:none}}@media(max-width:520px){.grid2,.grid3{grid-template-columns:1fr 1fr}.panelbody,.activity{padding:17px}.panelhead{padding:17px}}
</style>
</head>
<body><main class="shell">
<header class="top"><div class="brand"><div class="mark">H3</div><div><div class="eyebrow">Standalone generation</div><h1>HyperFlow Studio</h1></div></div><div class="topmeta"><span>MODEL <b>MiniMax-H3 FL2VA</b></span><span>ENGINE <b>Low-VRAM</b></span><span>FPS <b>24</b></span></div></header>
<div class="layout">
<section class="panel"><div class="panelhead"><div><div class="eyebrow">01 / Compose</div><h2>Generation settings</h2></div><span class="pill">VIDEO + AUDIO</span></div>
<div class="panelbody"><form id="form" enctype="multipart/form-data">
<div class="sectionlabel">Prompt</div>
<div class="field"><label for="prompt">Describe your scene <span class="hint">Required</span></label><textarea id="prompt" name="prompt" required placeholder="Describe the scene...">A woman with blonde hair looks at the camera.</textarea></div>
<div class="sectionlabel">Output geometry</div>
<div class="grid3">
<div class="field"><label for="frames">Frames</label><input id="frames" name="frames" type="number" min="1" max="485" value="39"></div>
<div class="field"><label for="width">Width</label><input id="width" name="width" type="number" min="32" max="1280" step="32" value="512"></div>
<div class="field"><label for="height">Height</label><input id="height" name="height" type="number" min="32" max="1280" step="32" value="288"></div>
</div>
<div class="hint" style="margin:-8px 0 17px">Dimensions must be multiples of 32 · Output runs at a fixed 24 FPS.</div>
<div class="sectionlabel">Sampling</div>
<div class="grid2">
<div class="field"><label for="steps">Inference steps</label><select id="steps" name="steps"><option value="1" selected>1 · Diagnostic</option><option value="4">4 · Quick preview</option><option value="6">6 · Balanced</option><option value="8">8 · More refinement</option></select></div>
<div class="field"><label for="seed">Seed</label><input id="seed" name="seed" type="number" value="1234"></div>
<div class="field"><label for="attention">Attention backend</label><select id="attention" name="attention"><option value="sdpa" selected>PyTorch SDPA</option></select></div>
<div class="field"><label for="update_form">Update mode</label><select id="update_form" name="update_form"><option value="blend" selected>Blend · default</option><option value="velocity">Velocity</option></select></div>
</div>
<div class="field"><label for="trim_interval">Working-set trim interval <span class="hint">Completed blocks</span></label><input id="trim_interval" name="trim_interval" type="number" min="1" max="47" value="7"></div>
<div class="field"><label for="video_decoder">Video decoder</label><select id="video_decoder" name="video_decoder"><option value="hyperflow" selected>HyperFlow · current</option><option value="minimax">MiniMax-H3 · native 3-axis RoPE</option></select><div class="hint">Both use the same video VAE checkpoint.</div></div>
<label class="checkrow"><input type="checkbox" name="stochastic"> Enable stochastic sampling <span class="hint">Blend mode only</span></label>
<div style="height:22px"></div><div class="sectionlabel">Optional image conditioning</div>
<div class="grid2">
<div class="field"><label for="first_image">First frame <span class="hint">Image-to-video</span></label><input id="first_image" name="first_image" type="file" accept="image/png,image/jpeg,image/webp"></div>
<div class="field"><label for="last_image">Last frame <span class="hint">End-frame anchor</span></label><input id="last_image" name="last_image" type="file" accept="image/png,image/jpeg,image/webp"></div>
</div>
<div class="field"><label for="filename">Output filename <span class="hint">Saved in /videos</span></label><input id="filename" name="filename" type="text" placeholder="h3_preview.mp4"></div>
<div class="actions"><button class="btn primary" id="generate" type="submit">Generate video <span aria-hidden="true">↗</span></button><button class="btn danger" id="cancel" type="button" disabled>Cancel</button></div>
</form></div></section>
<section class="panel"><div class="panelhead"><div><div class="eyebrow">02 / Live activity</div><h2>Render monitor</h2></div><div style="display:flex;gap:8px"><span class="pill" id="elapsed">00:00:00</span><span class="pill" id="eta">ETA —</span></div></div>
<div class="preview" id="preview"><div class="placeholder" id="placeholder"><div class="glyph">◫</div><p>Your generated video appears here.</p><p>Video and audio are rendered together.</p></div><video id="player" controls playsinline hidden></video></div>
<div class="activity">
<div class="statusline"><div class="status"><span class="dot" id="dot"></span><span id="status">READY</span></div><span class="stage" id="stage">Waiting for a render</span></div>
<div class="progressbar"><div class="progressfill" id="fill"></div></div><div class="progressmeta"><span id="progress">0 / 47 transformer blocks</span><span id="percent">0%</span></div>
<div class="message" id="message">Configure your prompt and settings, then start a generation.</div>
<div class="resultmeta"><div class="metric"><span>Resolution</span><b id="resolution">—</b></div><div class="metric"><span>Duration</span><b id="duration">—</b></div><div class="metric"><span>Frames</span><b id="framecount">—</b></div></div>
<div class="actions" style="margin-top:13px"><a class="btn secondary" id="openfile" href="#" target="_blank" style="text-decoration:none;display:none">Open MP4 ↗</a></div>
</div></section>
</div><div class="foot">HYPERFLOW H3 · LOCAL INFERENCE · YOUR CHECKPOINTS STAY ON THIS MACHINE</div></main>
<script>
const $=id=>document.getElementById(id);let poll=null;
function fmt(s){s=Math.max(0,Math.floor(s||0));const h=Math.floor(s/3600),m=Math.floor((s%3600)/60),v=s%60;return [h,m,v].map(x=>String(x).padStart(2,'0')).join(':')}
function render(s){
 const running=s.status==='running';$('dot').className='dot '+s.status;$('status').textContent=(s.status||'idle').toUpperCase();$('stage').textContent=s.stage||'Ready';
 $('message').textContent=s.message||'';$('elapsed').textContent='ELAPSED '+fmt(s.elapsed);$('eta').textContent=s.eta==null?'ETA —':'ETA '+fmt(s.eta);
 const p=s.total?Math.round((s.progress||0)/s.total*100):0;$('fill').style.width=p+'%';$('percent').textContent=p+'%';
 const active=s.active_block?(' · running '+s.active_block+'/'+(s.total||0)) : '';
 $('progress').textContent=(s.progress||0)+' / '+(s.total||0)+' blocks complete'+active;
 $('generate').disabled=running;$('cancel').disabled=!running;
 if(s.status==='complete'&&s.output){const url='/videos/'+encodeURIComponent(s.output)+'?v='+Date.now();$('player').src=url;$('player').hidden=false;$('placeholder').hidden=true;$('openfile').href='/videos/'+encodeURIComponent(s.output);$('openfile').style.display='inline-block';$('resolution').textContent=(s.resolution||[]).join(' × ');$('duration').textContent=(s.duration||0)+' s';$('framecount').textContent=s.frames||'—'}
 if(s.status==='failed'||s.status==='cancelled'){$('openfile').style.display='none'}
 if(s.status==='running')$('openfile').style.display='none';
}
async function refresh(){try{const r=await fetch('/api/status');render(await r.json())}catch(e){}}
$('form').addEventListener('submit',async e=>{e.preventDefault();$('player').hidden=true;$('placeholder').hidden=false;$('openfile').style.display='none';$('resolution').textContent=$('duration').textContent=$('framecount').textContent='—';
 const b=$('generate');b.disabled=true;try{const r=await fetch('/api/generate',{method:'POST',body:new FormData($('form'))});const data=await r.json();if(!r.ok)throw new Error(data.error||'Could not start generation.');await refresh();if(!poll)poll=setInterval(refresh,1000)}catch(err){$('message').textContent=err.message;b.disabled=false}});
$('cancel').addEventListener('click',async()=>{try{const r=await fetch('/api/cancel',{method:'POST'});const d=await r.json();if(!r.ok)throw new Error(d.error);$('message').textContent='Cancellation requested.'}catch(e){$('message').textContent=e.message}});
refresh();poll=setInterval(refresh,1000);
</script></body></html>
"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
