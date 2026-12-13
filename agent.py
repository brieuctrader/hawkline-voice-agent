"""Hawkline voice agent: hold a key, talk, hear the answer. Everything runs locally except Hawkline's API."""

import json
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import sounddevice as sd
from openai import OpenAI
from pynput import keyboard

ROOT = Path(__file__).parent
API = "https://api.hawklinevision.com"
MIC_RATE = 16_000
MAX_TOOL_CHARS = 12_000  # shortcut: hard cut on huge tool answers to protect small contexts; summarise instead if it bites
SLOW_AFTER = 4.0  # seconds a tool call may run before the agent speaks again
DIM, RESET = "\033[2m", "\033[0m"
KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"
# A lone tap on the Windows key opens the Start menu, so the reset key is right Ctrl off the Mac.
DEFAULT_KEYS = {"talk": "alt_r", "reset": "cmd_r" if MAC else "ctrl_r"}
MIC_HELP = ("System Settings > Privacy & Security > Microphone" if MAC
            else "Settings > Privacy & security > Microphone" if WINDOWS else "your sound settings")

TOOL_KINDS = {
    "overview": "brief", "brief": "brief",
    "asset": "markets", "moves": "markets", "fx": "markets", "equities": "markets", "equity": "markets",
    "sector": "markets", "sectors": "markets", "regime": "markets", "divergences": "markets",
    "base_rate": "history", "event_study": "history",
    "calendar": "calendar", "release": "calendar", "rate_path": "rates",
    "crowd": "crowd", "crowd_event": "crowd", "crowd_base_rate": "crowd",
    "positioning": "positioning",
    "news": "news", "anomalies": "news", "country": "news",
    "resolve": "resolve", "ontology": "resolve",
}

# Per language: Kokoro voice, the reply rule for the model, and what it says while Hawkline works.
LANGS = {
    "en": {
        "voice": "af_heart", "tts": "en-us", "rule": "Always answer in English.",
        "failed": "Sorry, the language model failed.",
        "brief": ["Let me see what's moving today.", "Pulling up today's picture.", "One moment, checking the desk's brief."],
        "markets": ["Checking the markets.", "Pulling up the latest prices.", "Let me look at the chart.", "Give me a moment, checking the numbers."],
        "calendar": ["Checking the calendar.", "Let me look at the macro data.", "One moment, pulling up the releases."],
        "crowd": ["Checking the prediction markets.", "Let me see what the crowd is pricing."],
        "rates": ["Checking what's priced for the central bank.", "Let me look at the rate path."],
        "history": ["Going through the history.", "Let me see what happened the other times."],
        "positioning": ["Looking at the positioning.", "Let me check where speculators stand."],
        "news": ["Checking the wires.", "Let me see what's being reported.", "Looking at the world feeds."],
        "resolve": ["Looking it up.", "Let me find that.", "One moment."],
        "generic": ["Give me a moment.", "Looking it up.", "One moment.", "Let me check."],
        "slow": ["Still on it.", "Bear with me, this one takes a moment.", "Almost there.", "Hawkline is crunching that, one moment."],
    },
    "fr": {
        "voice": "ff_siwis", "tts": "fr-fr",
        "rule": "Always answer in French, the way a French speaker says it out loud (1,5 %, 3 milliards).",
        "failed": "Désolé, le modèle de langage a planté.",
        "brief": ["Je regarde ce qui bouge aujourd'hui.", "Je sors le point du jour.", "Une seconde, je regarde le brief."],
        "markets": ["Je regarde les marchés.", "Je sors les derniers prix.", "Je regarde le graphique.", "Une seconde, je vérifie les chiffres."],
        "calendar": ["Je regarde le calendrier.", "Je regarde les données macro.", "Une seconde, je sors les publications."],
        "crowd": ["Je regarde les marchés de prédiction.", "Je regarde ce que la foule anticipe."],
        "rates": ["Je regarde ce qui est pricé pour la banque centrale.", "Je regarde le chemin des taux."],
        "history": ["Je regarde l'historique.", "Je regarde ce qui s'est passé les autres fois."],
        "positioning": ["Je regarde le positionnement.", "Je regarde où sont les spéculateurs."],
        "news": ["Je regarde les dépêches.", "Je regarde ce qui se dit.", "Je regarde les flux."],
        "resolve": ["Je cherche.", "Je trouve ça.", "Une seconde."],
        "generic": ["Une seconde.", "Je regarde.", "Je vérifie."],
        "slow": ["J'y suis encore.", "Celle-là prend un peu de temps.", "Presque.", "Hawkline calcule, une seconde."],
    },
}

SYSTEM = """You are Hawkline's voice research assistant. The user talks to you through a microphone and hears your \
answer read aloud. Today is {today} (UTC).
- Use the Hawkline tools for anything about markets, macro, prediction markets, positioning, news or world events. \
Never guess an id (asset, series, event): call resolve first when you only have words, with the English name of \
a market (gold, oil, the S&P 500). Prefer one well-chosen call over several. Why a market moved: moves. What a \
central bank is expected to do: rate_path. What a market usually did after a kind of event: event_study.
- Your answer is spoken: plain sentences, no markdown, no lists, no tables, no ids or URLs. Two or three sentences, \
under 60 words, the answer first, numbers rounded the way a person would say them. The user will ask if they want more.
- Say only what the results say. A move's candidates (what landed around it) are not causes. Say "gold fell as the \
Fed's statement came out", never "gold fell because of the Fed" or "driven by" or "explained by". If no result gives \
a candidate, say you have none.
- Every result says when it is from (as_of, session, stale_days, a timestamp). Say which day a figure is from, \
and never call a past session's move "today". `equity` and `equities` are daily models that trail the market by \
at least one session; for what a market is doing now use `asset` (resolve with kind "asset" first). If no tool \
gives today's move, say so rather than answering with an older one.
- It is research, not advice: never tell the user to buy or sell.
- {rule}"""


def die(msg):
    sys.exit(msg)


def filler(tool, lang="en"):
    return random.choice(LANGS[lang][TOOL_KINDS.get(tool, "generic")])


def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv[:-1] else None


def load_config():
    cfg = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    cfg["keys"] = {**DEFAULT_KEYS, **cfg.get("keys", {})}
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.partition("=")
            if sep and not k.strip().startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    cfg["language"] = arg("--lang") or cfg.get("language", "en")
    if cfg["language"] not in LANGS:
        die(f"language must be one of {', '.join(LANGS)}, not {cfg['language']!r}")
    lang, tts = LANGS[cfg["language"]], cfg.setdefault("tts", {})
    tts["voice"] = tts.get("voice") or lang["voice"]
    tts["lang"] = tts.get("lang") or lang["tts"]
    return cfg


def load_stt(model):
    import onnx_asr

    # CPU beats CoreML here: 40 ms per utterance on an M4 and no minute-long graph compile at start
    return onnx_asr.load_model(model, providers=["CPUExecutionProvider"])


def pull(cfg):
    """Download every model up front: Kokoro, the STT model, and the LLM when it's served by Ollama."""
    ensure_kokoro()
    print(f"downloading {cfg['stt']['model']}...", flush=True)
    load_stt(cfg["stt"]["model"])
    model = cfg["llm"]["model"]
    if ":11434" in cfg["llm"]["base_url"] and shutil.which("ollama"):
        print(f"ollama pull {model}", flush=True)
        subprocess.run(["ollama", "pull", model], check=True)
    else:
        print(f"load {model} in your LLM server ({cfg['llm']['base_url']})")
    print("done.")


class Hawkline:
    def __init__(self, mode, key, allow):
        self.mode, self.instructions = mode, ""
        self.http = httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=60)
        if mode == "mcp":
            init = self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                            "clientInfo": {"name": "hawkline-voice-agent", "version": "0.1"}})
            self.instructions = init.get("instructions", "")
            self._rpc("notifications/initialized")
            specs = [(t["name"], t["description"], slim_schema(t["inputSchema"])) for t in self._rpc("tools/list")["tools"]]
        elif mode == "rest":
            self.paths, specs = {}, []
            for path, ops in self.http.get(f"{API}/v1/openapi.json").raise_for_status().json()["paths"].items():
                op = ops["get"]
                self.paths[op["operationId"]] = path
                specs.append((op["operationId"], f'{op.get("summary", "")}. {op.get("description", "")}', params_schema(op)))
        else:
            die(f'hawkline.mode must be "mcp" or "rest", not {mode!r}')
        self.tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": p}}
                      for n, d, p in specs if not allow or n in allow]

    def _rpc(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})}
        if not method.startswith("notifications/"):
            msg["id"] = 1
        r = self.http.post(f"{API}/mcp", json=msg, headers={"Accept": "application/json, text/event-stream"})
        r.raise_for_status()
        if "id" not in msg:
            return None
        if sid := r.headers.get("mcp-session-id"):
            self.http.headers["mcp-session-id"] = sid
        body = r.text
        if r.headers.get("content-type", "").startswith("text/event-stream"):
            body = [ln[5:] for ln in body.splitlines() if ln.startswith("data:")][-1]
        out = json.loads(body)
        if "error" in out:
            raise RuntimeError(out["error"].get("message", out["error"]))
        return out["result"]

    def call(self, name, args):
        try:
            if self.mode == "mcp":
                res = self._rpc("tools/call", {"name": name, "arguments": args})
                text = "\n".join(c.get("text", "") for c in res.get("content", []))
            else:
                path, query = self.paths[name], dict(args)
                for k in re.findall(r"{(\w+)}", path):
                    path = path.replace(f"{{{k}}}", str(query.pop(k, "")))
                text = self.http.get(f"{API}/v1{path}", params=query).text
        except Exception as e:  # the model sees the error and can recover (bad id) or tell the user (plan)
            text = json.dumps({"error": str(e)})
        return text[:MAX_TOOL_CHARS]


def slim_prop(s):
    s = dict(s)
    s.pop("title", None)  # pydantic's titles repeat the name: tokens for nothing
    alts = [a for a in s.get("anyOf", []) if a.get("type") != "null"]
    if len(alts) == 1:  # Optional[x] -> x: small models choke on anyOf-with-null
        s.pop("anyOf")
        s.update(alts[0])
    return s


def slim_schema(schema):
    props = {k: slim_prop(v) for k, v in schema.get("properties", {}).items()}
    return {"type": "object", "properties": props, "required": schema.get("required", [])}


def params_schema(op):
    props, required = {}, []
    for p in op.get("parameters", []):
        s = slim_prop(p.get("schema", {}))
        s.setdefault("description", p.get("description", ""))
        props[p["name"]] = s
        if p.get("required"):
            required.append(p["name"])
    return {"type": "object", "properties": props, "required": required}


def clean_for_speech(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_`#>|~]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def sentences(chunks, min_len=20):
    """Re-cut a token stream into speakable pieces as early as possible."""
    buf = ""
    for c in chunks:
        buf += c
        # a boundary needs the whitespace after it, so "3." waits to see whether it is "3.5"
        while m := re.search(r"[.!?;:](?=\s)|\n", buf[min_len:]):
            cut = min_len + m.end()
            yield buf[:cut]
            buf = buf[cut:]
    if buf.strip():
        yield buf


def ensure_kokoro():
    d = ROOT / "models"
    d.mkdir(exist_ok=True)
    for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        if not (d / f).exists():
            print(f"downloading {f}...")
            urllib.request.urlretrieve(KOKORO_URL + f, d / f".{f}.part")
            (d / f".{f}.part").rename(d / f)
    return d / "kokoro-v1.0.onnx", d / "voices-v1.0.bin"


class Agent:
    def __init__(self, cfg):
        from kokoro_onnx import Kokoro

        if not os.environ.get("HAWKLINE_API_KEY"):
            die("HAWKLINE_API_KEY missing: copy .env.example to .env and paste your key (hawklinevision.com/agents/console).")
        self.cfg, self.verbose, self.midline = cfg, cfg.get("verbose", False) or "-v" in sys.argv, False
        self.lang = cfg["language"]
        print("connecting to Hawkline...")
        h = cfg["hawkline"]
        self.hawk = Hawkline(h["mode"], os.environ["HAWKLINE_API_KEY"], h.get("tools") or [])
        print(f"  {len(self.hawk.tools)} tools over {h['mode'].upper()}")
        print("loading speech models (first run downloads ~3 GB)...")
        stt = cfg["stt"]["model"]
        self.stt = load_stt(stt)
        # Parakeet detects the language itself; Whisper and Canary need to be told
        self.stt_kw = {"language": self.lang} if "whisper" in stt or "canary" in stt else {}
        self.tts = Kokoro(*map(str, ensure_kokoro()))
        self.llm = OpenAI(base_url=cfg["llm"]["base_url"], api_key=os.environ.get("LLM_API_KEY", "local"))
        self.turn = 0  # bumping it cancels whatever the previous turn is still saying or generating
        self.say_q, self.play_q = queue.Queue(), queue.Queue()
        self.recording, self.frames, self.mic = False, [], None
        self.reset(quiet=True)
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()
        self._warm_up()

    def reset(self, quiet=False):
        self.turn += 1
        # date only: a prompt that changes every minute would re-process ~8k tokens of tool schemas on each reset
        today = datetime.now(timezone.utc).strftime("%A %d %B %Y")
        system = SYSTEM.format(today=today, rule=LANGS[self.lang]["rule"])
        self.history = [{"role": "system", "content": system + "\n\n" + self.hawk.instructions}]
        if not quiet:
            print("\n[context reset]")

    def _warm_up(self):
        print(f"warming up {self.cfg['llm']['model']}...")
        t = time.perf_counter()
        try:
            # Ollama (MLX runner) only keeps a reusable prompt cache once two requests share a prefix: send two
            for q in ("Reply with: ok", "Say hello."):
                self._complete(self.history + [{"role": "user", "content": q}], max_tokens=8)
        except Exception as e:
            die(f"LLM not reachable at {self.cfg['llm']['base_url']} ({e}). Is Ollama running and the model pulled?")
        print(f"  ready in {time.perf_counter() - t:.1f}s" + (f" (system prompt + tool schemas: {len(json.dumps(self.hawk.tools)) + len(self.history[0]['content'])} chars)" if self.verbose else ""))

    def _complete(self, messages, **kw):
        c = self.cfg["llm"]
        return self.llm.chat.completions.create(model=c["model"], messages=messages, tools=self.hawk.tools or None,
                                                temperature=c.get("temperature", 0.3), extra_body=c.get("extra"), **kw)

    # Key callbacks run inside macOS's event tap: anything slow here freezes the whole keyboard, so they only flip flags.
    def on_press(self, key):
        key = same_key(key)
        if key == self.talk_key and not self.recording:
            self.turn += 1  # barge-in
            self.frames, self.recording = [], True
            print("\n🎙  listening...", flush=True)
        self.lone_reset = key == self.reset_key

    def on_release(self, key):
        key = same_key(key)
        if key == self.talk_key and self.recording:
            self.recording = False
            audio = np.concatenate(self.frames)[:, 0] if self.frames else np.zeros(0, np.float32)
            threading.Thread(target=self._turn, args=(audio, self.turn), daemon=True).start()
        elif key == self.reset_key and self.lone_reset:
            self.reset()

    def log(self, st, msg):
        if self.verbose:
            if self.midline:
                print()
                self.midline = False
            print(f"{DIM}  [{time.perf_counter() - st['t0']:6.2f}s] {msg}{RESET}", flush=True)

    @staticmethod
    def _stats():
        return {"t0": time.perf_counter(), "llm": [], "tools": [], "tts": [], "first_audio": None, "stt": 0.0}

    def _turn(self, audio, turn):
        st = self._stats()
        if len(audio) < MIC_RATE * 0.3:
            return print("(too short, hold the key while you talk)")
        if not np.abs(audio).max():
            return print(f"(mic gives pure silence: allow your terminal in {MIC_HELP})")
        text = self.stt.recognize(audio, sample_rate=MIC_RATE, **self.stt_kw).strip()
        st["stt"] = time.perf_counter() - st["t0"]
        self.log(st, f"stt: {len(audio) / MIC_RATE:.1f}s of audio transcribed in {st['stt']:.2f}s")
        if not text:
            return print("(heard nothing)")
        if turn != self.turn:  # reset or a new press while transcribing
            return
        self._respond(text, turn, st)

    def _respond(self, text, turn, st):
        print(f"you: {text}")
        self.history.append({"role": "user", "content": text})
        print("agent: ", end="", flush=True)
        self.midline = True
        for s in sentences(self._reply(self.history, turn, st)):
            if turn != self.turn:
                break
            st["spoke"] = True
            self.say_q.put((turn, s, st))
        if self.midline:
            print()
            self.midline = False
        self.say_q.put((turn, None, st))  # end marker: the player reports latency once the last sentence is heard

    def _reply(self, history, turn, st):
        """Stream the model's words; run tool calls until it answers in plain text."""
        # usage arrives in a final chunk, and not every server supports asking for it
        kw = {"stream_options": {"include_usage": True}} if self.verbose else {}
        said_before = False  # text from an earlier round ("let me check...") must not run into this one
        while turn == self.turn:
            text, calls, usage, first, t = "", {}, None, None, time.perf_counter()
            try:
                for chunk in self._complete(history, stream=True, **kw):
                    if turn != self.turn:
                        break
                    usage = chunk.usage or usage
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if first is None and delta and (delta.content or delta.tool_calls):
                        first = time.perf_counter() - t
                    if delta and delta.content:
                        if said_before and not text:
                            yield "\n\n"
                        text += delta.content
                        print(delta.content, end="", flush=True)
                        self.midline = True
                        yield delta.content
                    for tc in (delta and delta.tool_calls) or []:
                        c = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                        c["id"] = tc.id or c["id"]
                        c["name"] += (tc.function and tc.function.name) or ""
                        c["args"] += (tc.function and tc.function.arguments) or ""
            except Exception as e:
                print(f"\n[llm error: {e}]")
                yield LANGS[self.lang]["failed"]
                return
            r = {"first": first or 0.0, "total": time.perf_counter() - t, "usage": usage}
            st["llm"].append(r)
            gen = r["total"] - r["first"]  # ~0 when the server sends a tool call in one chunk: no rate to show then
            tok = (f", prompt {usage.prompt_tokens} tok, output {usage.completion_tokens} tok"
                   + (f" ({usage.completion_tokens / gen:.0f} tok/s)" if gen > 0.2 else "")) if usage else ""
            self.log(st, f"llm round {len(st['llm'])}: first token {r['first']:.2f}s, done in {r['total']:.2f}s{tok}"
                         + (f" -> {len(calls)} tool call(s)" if calls else ""))
            if turn != self.turn or not calls:
                if text:
                    history.append({"role": "assistant", "content": text})
                return
            said_before = said_before or bool(text.strip())
            history.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": c["id"] or f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                for i, c in calls.items()]})
            for i, c in calls.items():
                try:
                    args = json.loads(c["args"] or "{}")
                except json.JSONDecodeError:
                    args = None
                if self.midline:
                    print()
                print(f"  ↳ {c['name']}({c['args']})", flush=True)
                self.midline = False
                call_id = c["id"] or f"call_{i}"
                if not st.get("spoke"):
                    self._say(turn, filler(c["name"], self.lang), st)
                slow = threading.Timer(SLOW_AFTER, lambda: self._say(turn, random.choice(LANGS[self.lang]["slow"]), st))
                slow.start()
                t = time.perf_counter()
                result = self.hawk.call(c["name"], args) if isinstance(args, dict) else '{"error": "arguments were not valid JSON"}'
                slow.cancel()
                st["tools"].append((c["name"], time.perf_counter() - t))
                self.log(st, f"hawkline {c['name']}: {st['tools'][-1][1]:.2f}s, {len(result)} chars returned:")
                if self.verbose:
                    print(f"{DIM}    {result}{RESET}", flush=True)
                history.append({"role": "tool", "tool_call_id": call_id, "content": result})

    def _say(self, turn, phrase, st):
        if turn == self.turn:
            st["spoke"] = True
            self.log(st, f"filler: {phrase}")
            self.say_q.put((turn, phrase, st))

    def _summary(self, st):
        llm, tools, tts = st["llm"], st["tools"], st["tts"]
        last = next((r["usage"] for r in reversed(llm) if r["usage"]), None)
        out_tok = sum(r["usage"].completion_tokens for r in llm if r["usage"])
        rows = [
            ("stt", st["stt"], ""),
            ("llm", sum(r["total"] for r in llm),
             f"{len(llm)} round(s): " + " + ".join(f"{r['total']:.2f}s" for r in llm)
             + f"; first token {llm[0]['first']:.2f}s" + (f"; context {last.prompt_tokens} tok, {out_tok} tok out" if last else "")),
            ("hawkline", sum(d for _, d in tools), ", ".join(f"{n} {d:.2f}s" for n, d in tools) or "no calls"),
            ("tts", sum(d for d, _ in tts), f"{len(tts)} piece(s), first {tts[0][0]:.2f}s, {sum(a for _, a in tts):.1f}s of speech" if tts else ""),
        ]
        print(f"{DIM}  ── latency ──────────────────────────────")
        for name, secs, note in rows:
            print(f"  {name:<12}{secs:6.2f}s   {note}")
        if st["first_audio"] is not None:
            print(f"  {'first audio':<12}{st['first_audio']:6.2f}s   after key release")
        print(f"  {'turn done':<12}{time.perf_counter() - st['t0']:6.2f}s   end of playback{RESET}", flush=True)

    # Synthesis and playback run on separate threads so sentence 2 is ready when sentence 1 ends.
    def _synth_loop(self):
        t = self.cfg["tts"]
        while True:
            turn, s, st = self.say_q.get()
            if turn != self.turn:
                continue
            if s is None:
                self.play_q.put((turn, None, 0, st))
            elif s := clean_for_speech(s):
                t0 = time.perf_counter()
                audio, rate = self.tts.create(s, voice=t["voice"], speed=t.get("speed", 1.0), lang=t["lang"])
                st["tts"].append((time.perf_counter() - t0, len(audio) / rate))
                self.play_q.put((turn, audio, rate, st))

    def _play_loop(self):
        out = None
        while True:
            turn, audio, rate, st = self.play_q.get()
            if turn != self.turn:
                continue
            if audio is None:
                if self.verbose:
                    self._summary(st)
                continue
            if out is None or out.samplerate != rate:
                out = sd.OutputStream(samplerate=rate, channels=1, dtype="float32")
                out.start()
            if st["first_audio"] is None:
                st["first_audio"] = time.perf_counter() - st["t0"]
            for i in range(0, len(audio), rate // 10):  # 100 ms slices so barge-in cuts in fast
                if turn != self.turn:
                    break
                out.write(audio[i:i + rate // 10].astype(np.float32))

    def run(self):
        k = self.cfg["keys"]
        self.talk_key, self.reset_key, self.lone_reset = parse_key(k["talk"]), parse_key(k["reset"]), False
        # the mic stays open and frames are kept only while the key is held: opening CoreAudio per press can block
        self.mic = sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="float32",
                                  callback=lambda d, *_: self.recording and self.frames.append(d.copy()))
        self.mic.start()
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()
        listener.wait()  # IS_TRUSTED is only filled in once the listener thread is up
        trusted = getattr(listener, "IS_TRUSTED", True) is not False  # macOS only
        if not trusted:
            print("! if the keys don't respond: allow your terminal in System Settings > Privacy & Security > "
                  "Accessibility and Input Monitoring, then restart it.")
        print(f"\nready ({self.lang}). hold [{k['talk']}] to talk, tap [{k['reset']}] to reset, ctrl+c to quit.")
        while listener.is_alive():  # a bare join() can't be interrupted by ctrl+c on Windows
            listener.join(0.5)


def parse_key(name):
    return same_key(getattr(keyboard.Key, name, None) or keyboard.KeyCode.from_char(name))


def same_key(key):
    # on AZERTY and most non-US layouts the right Alt key is AltGr
    return keyboard.Key.alt_r if key == keyboard.Key.alt_gr else key


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows pipes default to the ANSI code page
        stream.reconfigure(encoding="utf-8")
    if WINDOWS:
        os.system("")  # turns on ANSI colours in the classic console
    try:
        cfg = load_config()
        pull(cfg) if "--pull" in sys.argv else Agent(cfg).run()
    except KeyboardInterrupt:
        print("\nbye")
    sys.stdout.flush()
    os._exit(0)  # don't wait on audio/listener threads at shutdown: ctrl+c must always quit
