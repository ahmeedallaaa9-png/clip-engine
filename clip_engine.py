#!/usr/bin/env python3
"""
clip_engine.py - automated vertical clip finisher (the "CapCut work", no GUI).

Input : a source video (local file or Twitch/YouTube URL) + a chosen moment.
Output: 1080x1920 mp4, cut to the moment, reframed, captions burned in,
        hook text on screen, creator credit, ready to post.

Usage (CLI):
  python3 clip_engine.py job.json
  python3 clip_engine.py --source URL --start 3712.5 --end 3741.0 --hook "TEXT" --out /downloads/clip.mp4

Usage (server, for the island to call):
  python3 clip_engine.py serve --port 8787 --token SECRET --outdir /tmp/clips
  POST /clip  {"source": "...", "start": 12.0, "end": 40.0, "hook": "..."}  ->  {"ok": true, "path": ...}
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, shutil

W, H = 1080, 1920
LAYOUT = {
    # full-bleed: the gameplay is cropped to the vertical frame, no blurred fill
    # the source carries a pink watermark at the very top of the game band (source y 8-70);
    # the crop starts below it and 565x1004 keeps the 9:16 ratio
    "game":   {"crop": (565, 1004, 701, 76),   "out": (1080, 1920), "xy": (0, 0)},
    "face":   {"crop": (250, 232, 80, 456),    "out": (300, 278),   "xy": (36, 1390)},
    "hook":   {"size": 82, "margin_v": 90},
    "cap":    {"size": 58, "margin_v": 520},
}
FONT = "Noto Sans"

PROFANITY = {"fuck", "fucking", "fucked", "fucker", "motherfucker", "motherfuckers",
             "shit", "shitting", "bitch", "bitches", "asshole", "nigga", "nigger",
             "dick", "pussy", "cunt", "bastard", "goddamn"}


def _clean(w):
    return re.sub(r"[^a-z]", "", w.lower())


def _sharp_profile(path, t0, dur, fps=4):
    """Frame sharpness over the clip window, used to avoid cutting on motion blur."""
    import numpy as np
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix="sharp-")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                        "-i", path, "-vf", f"fps={fps},scale=320:-1",
                        "-y", os.path.join(tmp, "f%04d.png")], check=True)
        vals, prev = [], None
        for f in sorted(os.listdir(tmp)):
            a = np.asarray(Image.open(os.path.join(tmp, f)).convert("L"), dtype=np.float32)
            vals.append(float(np.var(np.diff(a, axis=1)) + np.var(np.diff(a, axis=0))))
            prev = a
        return vals
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _motion_profile(path, t0, dur, fps=4):
    """Mean frame-to-frame difference: high while the camera pans or a transition runs."""
    import numpy as np
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix="motion-")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
                        "-i", path, "-vf", f"fps={fps},scale=160:-1",
                        "-y", os.path.join(tmp, "f%04d.png")], check=True)
        frames = [np.asarray(Image.open(os.path.join(tmp, f)).convert("L"), dtype=np.float32)
                  for f in sorted(os.listdir(tmp))]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return [float(np.mean(np.abs(frames[i] - frames[i - 1]))) for i in range(1, len(frames))]


def plan_intervals(path, t0, dur, guard=True, fps=4, ratio=0.45, min_run=0.45, min_keep=0.35):
    """Split the window around stretches of unusable motion. Returns (keep_intervals, removed)."""
    if not guard:
        return [(0.0, dur)], []
    import statistics
    vals = _sharp_profile(path, t0, dur, fps)
    if len(vals) < 4:
        return [(0.0, dur)], []
    med = statistics.median(vals)
    mot = _motion_profile(path, t0, dur, fps)
    if mot:
        mmed = statistics.median(mot) or 1.0
        for i, m in enumerate(mot[:len(vals)]):
            # unusable = soft picture (menu, blur, cross-fade) or a fast pan that keeps detail
            soft = vals[i] < 0.65 * med
            pan = vals[i] < 0.45 * med and m > 1.3 * mmed
            if soft or pan:
                vals[i] = 0.0
    # the first frame is the thumbnail: never open on a pan. Find the first sharp
    # sample near the head (stricter bar than the mid-clip threshold) and drop before it.
    head_t = 0.0
    for i in range(min(len(vals), int(2.0 * fps))):
        if vals[i] >= 0.90 * med:
            head_t = i / fps
            break
    runs, i = [], 0
    if head_t > 0:
        runs.append([0.0, head_t])
    while i < len(vals):
        if vals[i] < ratio * med:
            j = i
            while j + 1 < len(vals) and vals[j + 1] < ratio * med:
                j += 1
            runs.append([i / fps, min(dur, (j + 1) / fps)])
            i = j + 1
        else:
            i += 1
    runs = [r for r in runs if r[1] - r[0] >= min_run]
    if not runs:
        return [(0.0, dur)], []
    keep, cur = [], 0.0
    for a, b in runs:
        if a - cur >= min_keep:
            keep.append((cur, a))
        cur = max(cur, b)
    if dur - cur >= min_keep:
        keep.append((cur, dur))
    if not keep:
        return [(0.0, dur)], []
    # a stub of a shot is worse than no shot: fold anything under 1.2s into the cut
    solid, dropped = [], []
    for a, b in keep:
        if b - a >= 1.2:
            solid.append((a, b))
        else:
            dropped.append((a, b))
    if not solid:
        return [(0.0, dur)], []
    return solid, [(a, b) for a, b in runs] + dropped


def remap_captions(captions, removed):
    """Shift caption times onto the cut timeline.

    A card that straddles a cut keeps the words that were kept: dropping the whole
    card swallowed the line at the hook moment, because the menu cut clipped its
    first second and the rest of the line went with it."""
    out = []
    for c in captions:
        a, b = c["start"], c["end"]
        ws = c.get("words") or []
        if ws:
            keepw = [w for w in ws
                     if not any(w[0] < rb and w[1] > ra for ra, rb in removed)]
            if len(keepw) < 2:
                continue
            text = " ".join(w[2] for w in keepw)
        else:
            if any(not (b <= ra or a >= rb) for ra, rb in removed):
                continue
            keepw, text = [], c["text"]
        shift = sum(rb - ra for ra, rb in removed if rb <= a)
        out.append({**c, "start": max(0.0, a - shift), "end": max(0.0, b - shift),
                    "text": text, "words": keepw})
    return out


def drop_unsure(captions, min_mean=0.55, min_word=0.30):
    """A missing caption is invisible; a wrong one is not. Drop a card whisper was
    not sure about on average, or one holding a word it was guessing at, and drop
    one-word cards that are not a whole utterance."""
    keep = []
    for c in captions:
        confs = [w[3] for w in (c.get("words") or []) if len(w) > 3] or [c.get("conf")]
        confs = [x for x in confs if x is not None]
        if confs:
            mean = sum(confs) / len(confs)
            if mean < min_mean or min(confs) < min_word:
                continue
        if len(c["text"].split()) < 2:  # a lone word left over is not a line
            continue
        keep.append(c)
    return keep


def mask_captions(captions):
    """Mask profanity in the caption text and return the spans to mute in the audio."""
    spans = []
    for c in captions:
        ws = c.get("words")
        if not ws:
            out = []
            for tok in c["text"].split():
                out.append(tok[0] + "*" * (len(tok) - 1) if _clean(tok) in PROFANITY else tok)
            c["text"] = " ".join(out)
            continue
        out = []
        for a, b, w, *_ in ws:
            if _clean(w) in PROFANITY:
                spans.append((max(0.0, a - 0.05), b + 0.05))
                out.append(w[0] + "*" * max(2, len(w) - 1))
            else:
                out.append(w)
        c["text"] = " ".join(out)
    return spans


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({cmd[0]}):\n{p.stderr[-3000:]}")
    return p.stdout


def fetch_source(url, start, end, workdir, pad=2.0):
    """Download just the needed section of a remote VOD."""
    pre = max(0.0, start - pad)
    dur = (end - start) + pad + 1.0
    fmt = f"*{int(pre//3600):02d}:{int(pre%3600//60):02d}:{pre%60:06.3f}-{int((pre+dur)//3600):02d}:{int((pre+dur)%3600//60):02d}:{(pre+dur)%60:06.3f}"
    out = os.path.join(workdir, "source.%(ext)s")
    run(["yt-dlp", "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
         "--download-sections", fmt, "--force-keyframes-at-cuts",
         "-o", out, url])
    raw = next((os.path.join(workdir, f) for f in os.listdir(workdir)
                if f.startswith("source.")), None)
    if not raw:
        raise RuntimeError("download produced no file")
    # re-cut so the file starts exactly at the chosen moment: downloaded sections can
    # begin on an earlier keyframe, which would shift every later timestamp
    exact = os.path.join(workdir, "section.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start - pre:.3f}", "-i", raw,
         "-t", f"{end - start + 0.5:.3f}", "-c:v", "libx264", "-preset", "ultrafast",
         "-crf", "18", "-c:a", "aac", "-movflags", "+faststart", exact])
    return exact, 0.0


def _load_audio(path):
    """Decode with ffmpeg and hand faster-whisper a float32 array (no PyAV decoding)."""
    import numpy as np
    import wave
    tmp = os.path.join(tempfile.mkdtemp(prefix="aud-"), "a.wav")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path,
                        "-ar", "16000", "-ac", "1", "-f", "wav", tmp], check=True)
        with wave.open(tmp, "rb") as w:
            raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0
    finally:
        shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)


def transcribe(path, model_size="medium.en"):
    """Word-timestamped transcript -> caption chunks (seconds, relative to path start)."""
    from faster_whisper import WhisperModel
    m = WhisperModel(model_size, device="cpu", compute_type="int8",
                     download_root=os.path.expanduser("~/.cache/faster-whisper"))
    audio = _load_audio(path)
    segs, _ = m.transcribe(audio, language="en", vad_filter=True,
                           word_timestamps=True, beam_size=5)
    words = []
    for s in segs:
        # a segment the model is unsure about, or one it thinks is not speech, is dropped
        if getattr(s, "avg_logprob", 0) < -1.0 or getattr(s, "no_speech_prob", 0) > 0.6:
            continue
        for w in (s.words or []):
            t = w.word.strip()
            if t:
                words.append((w.start, w.end, t, float(getattr(w, "probability", 1.0))))
    return chunk_words(words)


def chunk_words(words, max_words=7, max_dur=3.6, max_gap=0.6):
    """Group words into caption cards that follow sentences.

    A fixed 4-word window cuts mid-clause and prints fragments like "a car there's".
    Cards now break where whisper heard punctuation, so a card is a whole spoken
    sentence (or a clause), and long ones are wrapped onto lines when drawn."""
    chunks, cur = [], []
    for i, (a, b, t, pr) in enumerate(words):
        if cur:
            gap = a - cur[-1][1]
            if len(cur) >= max_words or (b - cur[0][0]) > max_dur or gap > max_gap:
                chunks.append(cur); cur = []
        cur.append((a, b, t, pr))
        if t.endswith((".", "?", "!")):
            chunks.append(cur); cur = []
        elif t.endswith(",") and len(cur) >= 4:
            chunks.append(cur); cur = []
    if cur:
        chunks.append(cur)
    out = []
    for c in chunks:
        text = " ".join(w[2] for w in c)
        conf = min(w[3] for w in c)
        out.append({"start": round(c[0][0], 3), "end": round(c[-1][1] + 0.12, 3),
                    "text": text, "conf": round(conf, 3),
                    "words": [[round(w[0], 3), round(w[1], 3), w[2], round(w[3], 3)] for w in c]})
    # never let a card outlive the next one
    for i in range(len(out) - 1):
        out[i]["end"] = min(out[i]["end"], out[i + 1]["start"])
    return out


def ts(t):
    t = max(0.0, t)
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def esc(t):
    return t.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", "\\N")


def wrap(text, per_line):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > per_line:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def build_ass(hook, captions, credit, path, cfg=None):
    L = LAYOUT
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,{FONT},{L['hook']['size']},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,2,0,1,9,4,8,70,70,{L['hook']['margin_v']},1
Style: Cap,{FONT},{L['cap']['size']},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,7,3,2,90,90,{L['cap']['margin_v']},1
Style: Credit,{FONT},26,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,4,0,1,40,40,24,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    hold = float(cfg.get("hook_dur", 3.5)) if isinstance(cfg, dict) else 3.5
    if hook:
        hk = hook.upper()
        hook_lines = [x.strip() for x in hk.split("\n")] if "\n" in hk else wrap(hk, 17)
        hook_lines = [x for x in hook_lines if x]
        assert all("  " not in x for x in hook_lines), "hook has a double space"
        assert "".join(hook_lines).replace(" ", "") == hk.replace("\n", "").replace(" ", ""), \
            "hook lost or glued a character while wrapping: " + repr(hook_lines)
        size = {1: 88, 2: 80}.get(len(hook_lines), 68)
        txt = "\\N".join(esc(x) for x in hook_lines)
        dur = hold  # the hook clears early and gives the top of the frame back
        ev.append(f"Dialogue: 1,{ts(0)},{ts(dur)},Hook,,0,0,0,,{{\\fad(0,300)\\fs{size}}}{txt}")
    for c in captions:
        toks = c["text"].split()
        lines = [" ".join(toks[i:i + 3]) for i in range(0, len(toks), 3)]
        ev.append(f"Dialogue: 2,{ts(c['start'])},{ts(c['end'])},Cap,,0,0,0,,"
                  + "\\N".join(esc(x) for x in lines))
    if credit:
        ev.append(f"Dialogue: 3,{ts(0)},{ts(dur)},Credit,,0,0,0,,{{\\fad(0,300)\\pos(40,42)}}{esc(credit)}")
    open(path, "w").write(head + "\n".join(ev) + "\n")
    return path


def compose(src, src_offset, dur, captions, hook, credit, out, fps=30, crf=20, workdir=None, mute_spans=None, intervals=None, cfg=None):
    ass = os.path.join(workdir or ".", "caps.ass")
    build_ass(hook, captions, credit, ass, cfg)
    g = LAYOUT["game"]; f = LAYOUT["face"]
    pre, vbase, fbase, abase = "", "[0:v]", "[0:v]", "[0:a]"
    trimmed = bool(intervals) and (len(intervals) > 1
                                   or intervals[0][0] > 0.01
                                   or intervals[0][1] < dur - 0.01)
    if trimmed:
        legs = ""
        for i, (a, b) in enumerate(intervals):
            legs += (f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}];"
                     f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{i}];")
        pairs = "".join(f"[v{i}][a{i}]" for i in range(len(intervals)))
        legs += f"{pairs}concat=n={len(intervals)}:v=1:a=1[cv][ca];[cv]split=2[cg][cf];"
        pre, vbase, fbase, abase = legs, "[cg]", "[cf]", "[ca]"
    fc = pre + (
        f"{vbase}crop={g['crop'][0]}:{g['crop'][1]}:{g['crop'][2]}:{g['crop'][3]},"
        f"scale={g['out'][0]}:{g['out'][1]}:flags=lanczos,unsharp=5:5:0.45:5:5:0.0,setsar=1[game];"
        f"{fbase}crop={f['crop'][0]}:{f['crop'][1]}:{f['crop'][2]}:{f['crop'][3]},"
        f"scale={f['out'][0]}:{f['out'][1]}:flags=lanczos,setsar=1[fc];"
        f"[game][fc]overlay={f['xy'][0]}:{f['xy'][1]}[t2];"
        f"[t2]drawbox=x={f['xy'][0]}:y={f['xy'][1]}:w={f['out'][0]}:h={f['out'][1]}:"
        f"color=white@0.85:t=3[t3];"
        f"[t3]ass={ass},format=yuv420p[v];"
        f"{abase}{_audio_filter(mute_spans)},aresample=async=1[a]"
    )
    cmd = ["ffmpeg", "-hide_banner", "-y", "-ss", f"{src_offset:.3f}", "-t", f"{dur:.3f}", "-i", src,
           "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-r", str(fps), "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
    run(cmd)
    return out


def _audio_filter(spans):
    parts = []
    for a, b in (spans or []):
        parts.append(f"volume=enable='between(t,{a:.3f},{b:.3f})':volume=0")
    parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
    return ",".join(parts)


def make_clip(job, workdir=None):
    src = job["source"]
    start, end = float(job["start"]), float(job["end"])
    if end <= start:
        raise ValueError("end must be after start")
    own_tmp = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="clip-")
    try:
        offset = 0.0
        if re.match(r"^https?://", src):
            src, offset = fetch_source(src, start, end, workdir)
        else:
            offset = start  # local file: the moment is a timestamp inside the file
        captions = job.get("captions")
        if not captions:
            captions = transcribe(src)
            # drop words outside the chosen window
            captions = drop_unsure([c for c in captions
                                    if c["end"] > offset and c["start"] < offset + (end - start)])
            for c in captions:
                c["start"] = max(0.0, c["start"] - offset)
                c["end"] = min(end - start, c["end"] - offset)
                for w in c.get("words") or []:  # word times ride along, or a cut cannot trim them
                    w[0] = max(0.0, w[0] - offset)
                    w[1] = max(0.0, w[1] - offset)
        intervals, removed = plan_intervals(src, offset, end - start,
                                            guard=job.get("blur_guard", True))
        if removed:
            captions = remap_captions(captions, removed)
            for i in range(len(captions) - 1):  # two lines must never share the screen
                captions[i]["end"] = min(captions[i]["end"], captions[i + 1]["start"])
        mute = mask_captions(captions) if job.get("bleep", True) else []
        out = job.get("out") or os.path.join(workdir, "clip.mp4")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        compose(src, offset, end - start, captions, job.get("hook", ""), job.get("credit", ""),
                out, fps=int(job.get("fps", 30)), crf=int(job.get("crf", 20)),
                workdir=workdir, mute_spans=mute, intervals=intervals, cfg=job)
        meta = {"out": out, "duration": round(sum(b - a for a, b in intervals), 2),
                "removed_blur": [[round(a, 2), round(b, 2)] for a, b in removed],
                "captions": captions,
                "muted": mute,
                "hook": job.get("hook", ""), "credit": job.get("credit", "")}
        open(out + ".json", "w").write(json.dumps(meta, ensure_ascii=False, indent=1))
        return meta
    finally:
        if own_tmp:
            shutil.rmtree(workdir, ignore_errors=True)


def serve(port, token, outdir):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    os.makedirs(outdir, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/clip":
                return self._send(404, {"error": "not found"})
            if token and self.headers.get("X-Clip-Token") != token:
                return self._send(401, {"error": "bad token"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                job = json.loads(self.rfile.read(n) or b"{}")
                job.setdefault("out", os.path.join(outdir, f"clip-{int(time.time())}.mp4"))
                meta = make_clip(job)
                return self._send(200, {"ok": True, "path": meta["out"],
                                        "duration": meta["duration"],
                                        "captions": len(meta["captions"])})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)[:1500]})

        def log_message(self, *a):
            sys.stderr.write("[clip] " + (a[0] % a[1:]) + "\n")

    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", nargs="?")
    ap.add_argument("--source"); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--hook", default=""); ap.add_argument("--credit", default="")
    ap.add_argument("--out", default="clip.mp4"); ap.add_argument("--fps", default=30)
    ap.add_argument("--crf", default=20)
    ap.add_argument("--serve", action="store_true"); ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--token", default=""); ap.add_argument("--outdir", default="/tmp/clips")
    a = ap.parse_args()
    if a.serve:
        return serve(a.port, a.token, a.outdir)
    job = json.load(open(a.job)) if a.job else {
        "source": a.source, "start": a.start, "end": a.end,
        "hook": a.hook, "credit": a.credit, "out": a.out, "fps": a.fps, "crf": a.crf}
    print(json.dumps(make_clip(job), ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
