#!/usr/bin/env python3
"""
MCP server that connects to KAME's embedded IPython kernel.

Provides Claude (or any MCP client) with the ability to execute Python code
in KAME's interpreter, where Root(), Snapshot(), Transaction() etc. are
pre-imported.

Requirements:
    pip install mcp jupyter_client

Usage (stdio transport, launched by Claude Code):
    python kame_mcp_server.py
"""
import base64
import functools
import inspect
import json
import os
import re
import sys
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

# Both mcp lines are supported.  2.0 renamed the class and moved the module
# (mcp.server.fastmcp.FastMCP -> mcp.server.MCPServer), and moved transport
# options from settings into run(); everything this server actually uses is
# otherwise identical, including mcp.types.ToolAnnotations and the tool
# decorator's annotations= keyword.  Verified against 1.29.0 and 2.0.0.
try:
    from mcp.server.fastmcp import FastMCP as MCPServerClass, Image
    MCP_MAJOR = 1
except ImportError:
    try:
        from mcp.server import MCPServer as MCPServerClass
        # NOT re-exported by mcp.server, unlike the server class itself.
        from mcp.server.mcpserver import Image
        MCP_MAJOR = 2
    except ImportError:
        try:
            from importlib.metadata import version as _v
            _have = f" (found mcp {_v('mcp')})"
        except Exception:
            _have = ""
        print(f"Error: no usable 'mcp' package{_have}: neither the 1.x "
              "mcp.server.fastmcp nor the 2.x mcp.server.MCPServer could be "
              "imported. Run:", file=sys.stderr)
        print(f"  {sys.executable} -m pip install mcp jupyter_client",
              file=sys.stderr)
        sys.exit(1)
from mcp.types import ToolAnnotations
#The per-request Context, which both lines hand to a tool that declares a
#parameter of this type.  mcp 2.x has no other way to reach the request (1.x
#also had server.get_context()); _logged asks for it to name the client.
try:
    if MCP_MAJOR == 1:
        from mcp.server.fastmcp import Context as _MCPContext
    else:
        from mcp.server.mcpserver import Context as _MCPContext
except ImportError:
    _MCPContext = None
try:
    import jupyter_client
except ImportError:
    print("Error: 'jupyter_client' package not installed. Run:", file=sys.stderr)
    print(f"  {sys.executable} -m pip install jupyter_client", file=sys.stderr)
    sys.exit(1)

#CSI sequences only: IPython's traceback colouring is all SGR, and a
#narrow pattern cannot eat anything from the user's own output.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# Which KAME this server serves.  ~/.kame_kernel_connection.json names the
# KAME that launched its notebook last, and a client started any other way (a
# desktop app's registered launcher) has only that.  But two KAMEs running at
# once is ordinary -- a second opened to read a journal -- so a KAME points
# every client it starts at its own copy through KAME_KERNEL_CONNECTION, and a
# server it started never reaches the other one, not even once the other takes
# over the shared file.  Bound while that KAME runs; after it has gone the
# shared file again, as before there were copies: a client session outlives a
# KAME restart and has to find the new one.
_SHARED_CONN_INFO = Path.home() / ".kame_kernel_connection.json"
_OWN_CONN_INFO = os.environ.get("KAME_KERNEL_CONNECTION")


def _pid_running(pid: int) -> bool:
    if os.name == "nt":
        # A private WinDLL, so these prototypes (a HANDLE is not an int on
        # 64-bit) are not imposed on anything else in the process.
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = wintypes.DWORD()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def _conn_info_path() -> Path:
    if _OWN_CONN_INFO:
        own = Path(_OWN_CONN_INFO)
        # Gone, not merely missing its copy: a KAME without a notebook yet is
        # still the one to wait for, and a crashed one leaves its copy behind.
        m = re.fullmatch(r"kame-(\d+)\.json", own.name)
        if not m or _pid_running(int(m.group(1))):
            return own
    return _SHARED_CONN_INFO


def _shown(path: Path) -> str:
    return str(path).replace(str(Path.home()), "~", 1)


API_DOC_PATH = Path(__file__).parent / "kame_python_api.md"
MANUAL_DOC_PATHS = [
    Path(__file__).parent / "kame-9-en.md",  # deployed (e.g. Contents/Resources)
    Path(__file__).parent.parent.parent / "doc" / "manual" / "kame-9-en.md",  # source tree
]

# ---------------------------------------------------------------------------
# Tool-call logging (JSONL)
#
# The MCP server is the single choke point for every tool the assistant
# invokes, so it is the right place to journal *what the assistant did* —
# for experiment provenance (reconstructing a report's Methods section) and
# a rough cost estimate. It CANNOT see the LLM's prompt, response, model, or
# real token usage — those live entirely in the client. What is recorded is
# the tool name, its arguments (the executed code is the provenance gold),
# the result, timing, a lightweight KAME-state tag captured passively
# from the activity watcher (no kernel round-trip), the name and version
# the client gave for itself when it connected, and -- from KAME's own agent,
# which sends them with each call -- the model and the run behind the call.
#
# The `est_tokens_*` figures are a bytes/4 heuristic of the TOOL PAYLOAD
# ONLY — a relative "how heavy was this call" gauge, NOT the LLM's real
# token accounting.
#
# Off/on and destination are controlled by env vars KAME_MCP_LOG_DIR /
# KAME_MCP_NO_LOG and the CLI --log-dir / --no-log (see __main__).
# ---------------------------------------------------------------------------
_LOG_ENABLED = os.environ.get("KAME_MCP_NO_LOG") is None
_LOG_DIR = Path(os.environ.get("KAME_MCP_LOG_DIR",
                               str(Path.home() / ".kame_mcp_log")))
_SESSION_ID = uuid.uuid4().hex[:8]
_LOG_LOCK = threading.Lock()
_NOT_FOUND = "__kame_mcp_not_found__:"

# Every figure a tool call produces is ALSO written under <log dir>/plots/.
# The image itself travels to the model as MCP ImageContent, which not every
# client shows the user -- the Pydantic AI web UI renders only images the
# model generates, never a tool's -- so a file gives each client a second
# route: a path for a person, and a URL path for a web UI that serves the
# directory (kame_pydantic_ai.kame_web_plots() mounts it at /plots).  Bounded
# by count, not switched by a flag: the newest _PLOT_KEEP files stay.
_PLOT_KEEP = 200


def _save_plot(png: bytes) -> str:
    """Write one returned figure to <log dir>/plots/ and say where, or ''."""
    try:
        d = _LOG_DIR / "plots"
        d.mkdir(parents=True, exist_ok=True)
        # Milliseconds keep several figures from one cell distinct; the
        # sortable name doubles as the pruning order.
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3] + ".png"
        (d / name).write_bytes(png)
        for old in sorted(d.glob("*.png"))[:-_PLOT_KEEP]:
            try:
                old.unlink()
            except OSError:
                pass
        return f"[figure saved: {d / name} ; URL path /plots/{name} in a web UI that serves that directory]"
    except Exception:
        return ""
_LOG_SEQ = 0
_ARG_CHARS_CAP = 200_000     # keep code args essentially whole (provenance)
_RESULT_CHARS_CAP = 20_000   # truncate long result text stored in the log


def _clip(s: str, cap: int) -> str:
    return s if len(s) <= cap else s[:cap] + f"\n...[truncated {len(s) - cap} chars]"


def _bound_args(fn, args, kwargs) -> dict:
    """Map a call's positional/keyword args to their parameter names."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        out = {}
        for k, v in bound.arguments.items():
            out[k] = _clip(v, _ARG_CHARS_CAP) if isinstance(v, str) else v
        return out
    except Exception:
        return {"args": [str(a)[:200] for a in args],
                "kwargs": {k: str(v)[:200] for k, v in kwargs.items()}}


def _summarize_result(res):
    """Return (text, n_images) from a tool's return value."""
    if isinstance(res, list):
        texts, n_images = [], 0
        for r in res:
            (texts.append(r) if isinstance(r, str) else None)
            n_images += 0 if isinstance(r, str) else 1
        return "\n".join(texts), n_images
    if res is None:
        return "", 0
    return (res if isinstance(res, str) else str(res)), 0


def _kame_context() -> dict:
    """Lightweight measurement-state tag from the passive activity watcher."""
    a = globals().get("_activity")
    if not isinstance(a, dict):
        return {}
    lines = (a.get("code") or "").strip().splitlines()
    return {
        "kernel_state": a.get("state"),
        "cell_exec_count": a.get("execution_count"),
        "running_cell_first_line": lines[0][:200] if lines else "",
    }


def _client_info(ctx=None):
    """{name, version} the client sent in its MCP `initialize` (Claude Code,
    Codex, KAME's Pydantic AI agent ...), or None outside a request or when it
    sent none.  Self-reported, so a label rather than an identity -- but it is what
    tells several assistants apart in one log: the notebook's HTTP server is
    shared by every client that connects to it, all under one session_id."""
    try:
        if ctx is None:
            ctx = server.get_context()          # 1.x only
        params = ctx.session.client_params
        info = params and (getattr(params, "clientInfo", None)       # 1.x
                           or getattr(params, "client_info", None))  # 2.x
        return {"name": info.name, "version": info.version} if info else None
    except Exception:
        return None


def _request_meta(ctx):
    """The calling request's MCP `_meta`, as a dict ({} when there is none).
    KAME's own agent puts the model and run behind each call there
    (kame/model, kame/run_id), which the server cannot otherwise see."""
    try:
        meta = ctx.request_context.meta
    except Exception:
        return {}
    if meta is None:
        return {}
    if isinstance(meta, dict):
        return meta
    out = dict(getattr(meta, "model_extra", None) or {})
    try:
        out.update(meta.model_dump(by_alias=True, exclude_none=True))
    except Exception:
        pass
    return out


def _write_log(tool, arg_dict, result, t0, t1, error, ctx=None):
    global _LOG_SEQ
    text, n_images = _summarize_result(result)
    chars_in = sum(len(v) for v in arg_dict.values() if isinstance(v, str))
    chars_out = len(text)
    with _LOG_LOCK:
        _LOG_SEQ += 1
        meta = _request_meta(ctx) if ctx is not None else {}
        rec = {
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "session_id": _SESSION_ID,
            "seq": _LOG_SEQ,
            "client": _client_info(ctx),
            "tool": tool,
            "args": arg_dict,
            "ok": error is None,
            "error": error,
            "duration_ms": int((t1 - t0) * 1000),
            "result_text": _clip(text, _RESULT_CHARS_CAP),
            "n_images": n_images,
            "payload_chars_in": chars_in,
            "payload_chars_out": chars_out,
            # bytes/4 heuristic of the TOOL PAYLOAD only — NOT LLM tokens
            "est_tokens_in": chars_in // 4,
            "est_tokens_out": chars_out // 4,
            "kame": _kame_context(),
        }
        # Only a client that says (KAME's agent does): no model is a guess.
        for key in ("model", "run_id"):
            if meta.get("kame/" + key):
                rec[key] = str(meta["kame/" + key])
        try:
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = _LOG_DIR / f"mcp-{datetime.now().strftime('%Y-%m-%d')}.jsonl"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass  # a full disk / bad path must not break the tool call


_CTX_ARG = "kame_mcp_ctx"    # FastMCP refuses parameter names that start with "_"


def _logged(fn):
    """Wrap a tool so every call is journaled to JSONL (never raises).

    The wrapper also declares a Context parameter, so the server fills it in
    on every call; it is left out of the tool's schema, as context parameters
    are, and fn never sees it."""
    @functools.wraps(fn)  # preserves signature so FastMCP builds the schema
    def wrapper(*args, **kwargs):
        ctx = kwargs.pop(_CTX_ARG, None)
        t0 = time.time()
        result = None
        error = None
        try:
            result = fn(*args, **kwargs)
            return result
        except Exception as e:
            error = repr(e)
            raise
        finally:
            if _LOG_ENABLED:
                try:
                    _write_log(fn.__name__, _bound_args(fn, args, kwargs),
                               result, t0, time.time(), error, ctx)
                except Exception:
                    pass  # logging must never break a tool call
    sig = inspect.signature(fn)
    if _MCPContext is not None and not any(
            p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        # Both lines find the context parameter through get_type_hints, and
        # build the schema from the signature, minus that parameter.
        wrapper.__signature__ = sig.replace(parameters=[
            *sig.parameters.values(),
            inspect.Parameter(_CTX_ARG, inspect.Parameter.KEYWORD_ONLY,
                              default=None, annotation=_MCPContext)])
        wrapper.__annotations__ = {**getattr(fn, "__annotations__", {}),
                                   _CTX_ARG: _MCPContext}
    return wrapper


server = MCPServerClass("kame", instructions="""You are connected to a running KAME measurement application
via its embedded IPython kernel. The `kame` module is pre-imported:
Root(), Snapshot(), Transaction() are available directly.

IMPORTANT: Call kame_api first to learn the Python API before writing code.
For end-user topics (UI operation, driver-specific settings, NMR measurement
workflow, installation), consult kame_manual.

Camera/2D images: read quantitative values through 2D math tools, whose
functors receive the raw uint32 count matrix (see kame_api, "2D Math
Tools"). to_png() is the gamma-encoded display image: fine for viewing
and for binary segmentation / mask generation (rank-based thresholds,
1:1 pixel coordinates), but never read signal values from its pixels.

Motion safety: writing a motor/positioner driver's `Target` starts a
physical move that may be IRREVERSIBLE — many stages report only an
open-loop estimated position (or none, for piezo positioners) and a
probe/coil/sample/tuning-capacitor can be driven somewhere it cannot
return from. Never jump a motor to an arbitrary Target from generated
code: confirm axis/direction/magnitude/safe-range with the user, then
step in small increments while watching another driver's response as
feedback. For LC tuning prefer the Auto LC Tuner driver over commanding
motors directly. NEVER issue GoHomeMotor unprompted: homing with no
home sensor spins the motor forever, and neither KAME nor the hardware
knows whether a sensor exists — only the user — so ask the user to
confirm a home sensor is present on that axis first.
See kame_manual("Motor Controller").
A tripped Scalar Interlock means a watched condition left its safe
range and it stopped motors / switched off lasers, RF or outputs: NEVER
press its Reset, untick Armed, or change its conditions or actions to
get a move or an output through — report its Status to the user and let
them clear it. See kame_manual("Scalar Interlock").

Temperature safety: in a cryogenic setup, raising a controller's
TargetTemp above ~295 K (room temperature) needs explicit user
confirmation (warming a cold cryostat can boil off cryogen or exceed
limits). The loop can overshoot >=10% (a 300 K target may peak ~330 K),
so leave margin below any threshold. Only approach higher temperatures
by monitoring the real temperature (Scalar Entry / poll Stabilized)
while waiting — step TargetTemp up gradually — never set a high target
and walk away.

NMR RF-power safety: excess average RF power destroys the amplifier/
probe. Unless the user directs otherwise, keep pulser pulse widths
PW1/PW2/CombPW <= min(Tau*0.3, 15) us (<=30% of Tau, max 15 us) and
never set RT below 15 ms (Tau/PW in us, RT in ms). On a Thamway PROT,
once OutputLevel is >=100 do not raise it past the most-recently-used
value without confirming with the user.

Notebook cell editing: the user's measurements live in notebook cells.
Workflow: notebook_status (kernel busy? which cell is running?) →
notebook_read → notebook_edit. Edits change the .ipynb on disk only —
never a running execution — and after EVERY edit you must relay the
reload instruction to the user. While the kernel is busy executing a
cell, execute_code queues behind it; the notebook_* tools keep working.

Key patterns:
- Read: shot = Snapshot(node); float(shot[node]) or str(shot[node])
- List children: shot.list(node) returns list[XNode], use child.getName()
- Write single: node["Child"] = value (auto-transactional)
- Write atomic (multi-step):
      def tx(tr):
          tr[a] = v1
          tr[b] = float(tr[a]) * 2   # read-after-write in same tr
      node.iterate_commit(tx)
  ⚠️ The closure may be re-invoked on conflict — keep it idempotent.
     Do external side effects (file I/O, hardware commands) AFTER
     iterate_commit returns, not inside the closure.
- Conditional commit: node.iterate_commit_if(fn) — return True to commit, False to retry
- Bounded retry:      node.iterate_commit_while(fn) — return False to give up
- Drivers: Root()["Drivers"]["DriverName"]
- Scalar entry value: entry["Value"] is XDoubleNode, float(shot[entry["Value"]])

NOTE: This MCP session runs at `Priority.SCRIPTING`, and so does every
thread it starts: execute_code_async jobs and any threading.Thread your
code creates enter SCRIPTING before running. SCRIPTING is a revocable
tier — privilege your Tx claims can be taken back, so it cannot pin
the measurement loop — and a Tx starved for ~10 s raises
`KAMEError: STM starvation ...` instead of retrying forever (report it
to the user; retry later). **SCRIPTING is a one-way trapdoor**:
`kame.setCurrentPriorityMode(...)` to any other level raises
`RuntimeError`. Do not try to work around it. If an operation truly
needs NORMAL priority, ask the user to run it as a sequence from
KAME's Script pane (its own thread, at NORMAL). Their Jupyter notebook
is not a way out: it shares this kernel, which you have locked.

NOTE: print() in KAME's kernel produces HTML, not plain text.
In execute_code, use expression results (last line as bare expression)
instead of print(). Example: use `result` not `print(result)`.
""")

_client = None

def _get_client() -> jupyter_client.BlockingKernelClient:
    """Connect to KAME's embedded IPython kernel (reuses connection)."""
    global _client
    if _client is not None and _client.is_alive():
        return _client
    conn_info = _conn_info_path()
    if not conn_info.exists():
        raise RuntimeError(
            f"KAME is not connected (no {_shown(conn_info)}). "
            "The file is written when KAME launches its Jupyter notebook: "
            "ask the user to start KAME and click 'Jupyter notebook' in the "
            "Script pane, then retry."
        )
    with open(conn_info) as f:
        info = json.load(f)
    cf = info["connection_file"]
    if not os.path.exists(cf):
        raise RuntimeError(
            f"Kernel connection file not found: {cf} — stale from a previous "
            "KAME run. Ask the user to relaunch the Jupyter notebook from "
            "KAME's Script pane, then retry.")
    client = jupyter_client.BlockingKernelClient()
    client.load_connection_file(cf)
    client.start_channels()
    try:
        client.wait_for_ready(timeout=5)
    except RuntimeError:
        client.stop_channels()
        raise RuntimeError("KAME kernel is not responding.")
    # Enable inline matplotlib so plots produce image/png. Pin the format
    # to PNG at a modest dpi with a tight bbox so figures come back crisp
    # but compact (fast over MCP); a bare `plt.plot(...)` in a cell is
    # captured automatically at cell end — no explicit display() needed.
    #
    # stop_on_error=False on ALL of these pipelined setups: with the default
    # True, one setup raising (e.g. `%matplotlib inline` on a kernel without
    # matplotlib) makes ipykernel ABORT every already-queued request behind
    # it — including the caller's first real execute, which then produces no
    # iopub output at all and times out. Observed live: every fresh
    # connection's first tool call timed out, the second was instant.
    #
    # `%matplotlib inline` ends in enable_gui() for a gui that ipykernel maps
    # to no loop, which takes KAME's `%gui kamepybind11` hook away with it:
    # kame_pybind_one_iteration() stops, and Open Measurement and every other
    # Script-pane start sit at "starting" for ever (seen on IPython 8.25 /
    # ipykernel 6.29, 2026-11 and 2026-12).  KAME itself now refuses that
    # (_kame_keep_loop_on_gui_off in xpythonsupport.py); this does the same,
    # for this one call, for a KAME that predates it.  It has to keep the loop
    # from changing at all: switching it back afterwards (None -> loop) makes
    # ipykernel start a second enter_eventloop() chain, and on ipykernel 7,
    # which no longer checks its queue before re-entering the hook, two hooks
    # answer each request only when the next one arrives.
    client.execute(
        "_kame_ip = get_ipython()\n"
        "_kame_had = 'enable_gui' in vars(_kame_ip)\n"
        "_kame_eg = _kame_ip.enable_gui\n"
        "def _kame_keep_loop(gui=None):\n"
        "    from ipykernel.eventloops import loop_map\n"
        "    k = getattr(_kame_ip, 'kernel', None)\n"
        "    if (k is not None and k.eventloop is not None\n"
        "            and k.eventloop is loop_map.get('kamepybind11')\n"
        "            and gui in loop_map and loop_map[gui] is None):\n"
        "        return\n"
        "    return _kame_eg(gui)\n"
        "_kame_ip.enable_gui = _kame_keep_loop\n"
        "try:\n"
        "    _kame_ip.run_line_magic('matplotlib', 'inline')\n"
        "finally:\n"
        "    if _kame_had:\n"
        "        _kame_ip.enable_gui = _kame_eg\n"
        "    else:\n"
        "        del _kame_ip.enable_gui\n"
        "    del _kame_ip, _kame_had, _kame_eg, _kame_keep_loop\n",
        stop_on_error=False,
    )
    client.execute(
        "try:\n"
        "    import matplotlib as _mpl\n"
        "    _mpl.rcParams['figure.dpi'] = 100\n"
        "    _mpl.rcParams['savefig.bbox'] = 'tight'\n"
        "    get_ipython().run_line_magic('config', "
        "\"InlineBackend.figure_formats = {'png'}\")\n"
        "except Exception:\n"
        "    pass\n",
        stop_on_error=False,
    )
    # MCP-driven Tx are external scripting — should yield to the
    # measurement loop for the first ~1 s of any contention before
    # claiming privilege.  Falls back silently on older KAME builds
    # without the Priority binding.
    client.execute(
        "try:\n"
        "    import kame\n"
        "    kame.setCurrentPriorityMode(kame.Priority.SCRIPTING)\n"
        "except (AttributeError, ImportError):\n"
        "    pass\n",
        stop_on_error=False,
    )
    # Barrier handshake, AFTER the setup burst, for two reasons at once.
    # (a) ZMQ slow-joiner: the iopub SUB subscription completes
    # asynchronously and anything published before that is silently lost, so
    # without an iopub echo the first tool call can miss its whole output.
    # (b) Some embedded kernels drop a shell request that arrives in the
    # middle of a pipelined burst — observed live on the development Mac
    # (embedded Python 3.14.7, ipykernel 7.2.0): the request following the
    # three setups vanished with neither an iopub trace nor a shell reply
    # (an abort would at least reply status='aborted'), on every fresh
    # connection, while other hosts are fine. A silent no-op is re-sent
    # until its idle status echoes back: a dropped no-op is retried
    # harmlessly — which a resend of the CALLER's code must never be, on an
    # instrument-control kernel — and once it echoes, the burst has drained
    # and the caller's first execute travels alone.
    _joined = False
    _hs_deadline = time.monotonic() + 15
    while not _joined and time.monotonic() < _hs_deadline:
        _mid = client.execute("pass", silent=True, store_history=False)
        _round = time.monotonic() + 0.3
        while time.monotonic() < _round:
            try:
                _msg = client.get_iopub_msg(timeout=0.3)
            except queue.Empty:
                break
            if (_msg["parent_header"].get("msg_id") == _mid
                    and _msg["msg_type"] == "status"
                    and _msg["content"].get("execution_state") == "idle"):
                _joined = True
                break
    _client = client
    return client


def _execute(code: str, timeout: float = 30.0) -> list:
    """Execute code on the kernel and collect output (text and images)."""
    client = _get_client()
    try:
        msg_id = client.execute(code)
        outputs = []  # str for text, Image for images
        # A cell that calls plt.show() AND ends with the figure as its last
        # expression yields the same PNG twice: once as display_data, once as
        # the execute_result repr -- and our own "end with a bare expression"
        # advice invites exactly that.  Every client then showed the plot
        # twice, and the file was saved twice.  Drop byte-identical repeats
        # within one execution; the model need not know to plt.close().
        seen_png = set()
        while True:
            try:
                msg = client.get_iopub_msg(timeout=timeout)
            except queue.Empty:
                outputs.append("[Timeout waiting for output]")
                break
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            msg_type = msg["msg_type"]
            content = msg["content"]
            if msg_type == "stream":
                outputs.append(content["text"])
            elif msg_type in ("execute_result", "display_data"):
                data = content.get("data", {})
                # Return images via MCP Image content
                if "image/png" in data:
                    png = base64.b64decode(data["image/png"])
                    if png in seen_png:
                        continue
                    seen_png.add(png)
                    outputs.append(Image(data=png, format="png"))
                    saved = _save_plot(png)
                    if saved:
                        outputs.append(saved)
                else:
                    # Prefer text/plain; skip HTML object reprs
                    text = data.get("text/plain", "")
                    if "HTML object" not in text:
                        outputs.append(text)
            elif msg_type == "error":
                # IPython colours its traceback, and those escapes reached the
                # client verbatim: a third of the payload was SGR codes wrapping
                # every token, spent on a reader that cannot render them.  The
                # summary line stays first so the failure is readable without
                # parsing the traceback at all.
                tb = _ANSI_RE.sub("", "\n".join(content.get("traceback", [])))
                outputs.append(f"ERROR: {content.get('ename')}: {content.get('evalue')}\n{tb}")
            elif msg_type == "status" and content.get("execution_state") == "idle":
                break
        if not outputs:
            return ["(no output)"]
        return outputs
    except Exception:
        # Reset client on error so next call reconnects
        global _client
        _client = None
        raise


def _execute_text(code: str, timeout: float = 30.0) -> str:
    """Execute code and return only text output (no images).

    The fixed tools end their code with a bare string expression, and
    IPython hands a bare expression back as its repr -- so kame_status came
    back as 'PID: ...\\nDrivers (0):' with quotes and a literal \\n, and the
    JSON from execute_code_async as '{"job_id": ...}'.  One model copied that
    id quotes and all into stop_job, which then wrote a marker file named
    '_mcp_...'.stop and reported a stop it had not made.  When the whole
    output is one string literal, unwrap it; mixed output, tracebacks and
    non-string reprs are left exactly as they were.  execute_code itself is
    not routed through here, so user code keeps IPython's semantics."""
    results = _execute(code, timeout)
    text = "\n".join(r for r in results if isinstance(r, str)).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        try:
            import ast
            unwrapped = ast.literal_eval(text)
            if isinstance(unwrapped, str):
                text = unwrapped
        except (ValueError, SyntaxError):
            pass
    return text or "(no output)"


def _path_parts(path: str) -> list:
    """Node names of a slash-separated path, as data.

    These used to be spliced into Python source (`Root()["a"]["b"]`), so a
    name holding a quote broke the tool -- and, the tool being declared
    read-only, a crafted path could run any expression through it.  The
    list is passed with !r and walked on the kernel; nothing here is code."""
    parts = [p for p in path.strip("/").split("/") if p != ""]
    if any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid node path {path!r}")
    return parts


def _doc_section(path, section: str, tool: str) -> str:
    """Table of contents, or one heading's body, from a Markdown file.

    Shared by kame_api and kame_manual so both stay navigable the same way.
    Returning a whole reference on every call is not free: these documents are
    read at the start of essentially every session, and the API one alone is
    ~26 kB, which is context the model then does not have for the task.
    """
    lines = path.read_text().splitlines()
    headings = []  # (level, title, line_idx)
    in_fence = False
    for i, ln in enumerate(lines):
        if ln.startswith("```"):
            in_fence = not in_fence
            continue
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", ln)
        if m and not in_fence:
            headings.append((len(m.group(1)), m.group(2), i))
    if not section.strip():
        toc = [f"Table of contents — call {tool}(<heading>) to read one:"]
        toc += ["  " * (lvl - 1) + "- " + title for lvl, title, _ in headings]
        return "\n".join(toc)
    sec = section.strip().lower()
    idx = next((k for k, h in enumerate(headings) if h[1].lower() == sec), None)
    if idx is None:
        idx = next((k for k, h in enumerate(headings) if sec in h[1].lower()), None)
    if idx is None:
        return (f"Section {section!r} not found. Call {tool}() for the table "
                "of contents.")
    lvl, _, start = headings[idx]
    end = next((h[2] for h in headings[idx + 1:] if h[0] <= lvl), len(lines))
    body = "\n".join(lines[start:end]).strip()
    # Image references are dead weight over MCP (text-only consumers)
    return re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)


@server.tool(annotations=ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def kame_api(topic: str = "") -> str:
    """Return the KAME Python API reference, one topic at a time.

    Call this FIRST, before writing any code. With no argument it returns the
    list of topics; pass one to read it. Start with "MCP tool selection" and
    the topic your task needs, e.g. "Writing Values", "Driver lifecycle",
    "Transactional Patterns", "2D Math Tools".

    Args:
        topic: Heading to retrieve, case-insensitive substring match.
               Empty string returns the table of contents.
    """
    if not API_DOC_PATH.exists():
        return "API documentation not found at " + str(API_DOC_PATH)
    return _doc_section(API_DOC_PATH, topic, "kame_api")


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def kame_manual(section: str = "") -> str:
    """Return the KAME user's manual (Markdown), whole-section at a time.

    The manual covers installation, basic UI operation, driver-specific
    settings (DMM, DSO, lock-in amplifier, magnet power supply, temperature
    controller, NMR pulser, ...), NMR measurement workflow, scripting, and
    STM internals.

    Args:
        section: Heading to retrieve, case-insensitive substring match
                 (e.g. "Lock-in", "NMR Pulser", "Script Control").
                 Empty string returns the table of contents.
    """
    path = next((p for p in MANUAL_DOC_PATHS if p.exists()), None)
    if path is None:
        return "Manual not found: " + ", ".join(str(p) for p in MANUAL_DOC_PATHS)
    return _doc_section(path, section, "kame_manual")


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True))
@_logged
def execute_code(code: str) -> list:
    """Execute Python code in KAME's interpreter.

    The kame module is pre-imported. Available globals include:
    - Root() — measurement root node
    - Snapshot(node) — immutable read view of a subtree
    - Transaction(node) — optimistic write access
    - sleep(sec) — KAME-aware sleep (use instead of time.sleep)

    IMPORTANT: print() produces HTML in KAME's kernel. Use a bare expression
    as the last line to return results. Example:
        snap = Snapshot(Root()["Drivers"]["DMM1"])
        float(snap[Root()["Drivers"]["DMM1"]["Value"]])
    NOT:
        print(float(...))

    Returns the stdout/stderr output, execution results, and matplotlib plots.
    Each plot is also saved as a PNG under ~/.kame_mcp_log/plots/ and the
    output names the file (and its /plots/<name> URL path, for a web UI that
    serves that directory) right after the image.  plt.show() is enough to
    return a figure; a figure repeated as the cell's last expression is the
    same image and is dropped.
    """
    return _execute(code)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True))
@_logged
def execute_code_async(code: str) -> str:
    """Execute long-running Python code asynchronously.

    Use this for experiments that take minutes or hours (sweeps, scans,
    relaxation measurements). The code runs in a background thread on the
    kernel while the kernel remains responsive for other tool calls.

    Inside the code, call mcp_checkpoint(progress) at every loop
    iteration. It (a) publishes a progress string readable via
    get_result, and (b) terminates the job (status "stopped") if
    stop_job was called — code that never checkpoints cannot be
    stopped. Prefer short sleeps inside a loop over one long sleep so
    checkpoints are reached promptly.

    Store results in global variables so you can read them afterward
    with execute_code. Example:

        execute_code_async('''
        results = []
        fields = [0, 1, 2, 3, 4, 5]
        for i, field in enumerate(fields):
            mcp_checkpoint(f"{i}/{len(fields)} field={field} T")
            dc_source["Value"] = field
            sleep(1.0)
            snap = Snapshot(root)
            results.append({"field": field, "signal": float(snap[nmr_val])})
        ''')

    Then check status/progress with get_result(job_id), stop early with
    stop_job(job_id), and when done, use execute_code to read and plot
    the results variable.

    CAUTION: The background thread shares globals() with the kernel.
    KAME node operations (Snapshot, Transaction, node[]=) are thread-safe,
    but report progress via mcp_checkpoint rather than reading the job's
    Python variables from other tools while it is still writing to them.
    Wait for "done" or "stopped" status before reading result variables.

    Returns a job_id string for use with get_result() / stop_job().
    """
    job_id = _new_job_id()
    jobdir = str(_JOB_DIR)
    wrapper = f"""
import threading as _th, traceback as _tb
_mcp_jobs = globals().setdefault("_mcp_jobs", {{}})
_mcp_tls = globals().setdefault("_mcp_tls", _th.local())
if "_McpStopped" not in globals():
    class _McpStopped(Exception):
        pass
if "_mcp_publish" not in globals():
    import json as _mcp_json, os as _mcp_os, time as _mcp_time
    def _mcp_publish(job_id, job):
        # Runs on the WORKER thread, which keeps going even when the kernel's
        # message loop is starved -- that is the whole point of writing it.
        try:
            _mcp_os.makedirs({jobdir!r}, exist_ok=True)
            _p = _mcp_os.path.join({jobdir!r}, job_id + ".json")
            with open(_p + ".tmp", "w", encoding="utf-8") as _f:
                _mcp_json.dump(dict(job, ts=_mcp_time.time()), _f)
            _mcp_os.replace(_p + ".tmp", _p)
        except Exception:
            pass
    def _mcp_stop_requested(job_id):
        try:
            return _mcp_os.path.exists(
                _mcp_os.path.join({jobdir!r}, job_id + ".stop"))
        except Exception:
            return False
if "mcp_checkpoint" not in globals():
    def mcp_checkpoint(progress=None):
        _job = getattr(_mcp_tls, "job", None)
        if _job is None:
            return
        if progress is not None:
            _job["progress"] = str(progress)
        _jid = _job.get("id", "")
        _mcp_publish(_jid, _job)
        if _job.get("stop") or _mcp_stop_requested(_jid):
            raise _McpStopped()
_mcp_jobs[{job_id!r}] = {{"status": "running", "progress": "", "id": {job_id!r}}}
def _mcp_run():
    # STM priority is per OS thread and a new one starts at NORMAL, so the
    # connect-time SCRIPTING lock does not reach this worker by itself.  Lock
    # it before the job's code runs.  Newer kernels also do this in
    # threading.Thread.start (xpythonsupport.py); this line covers older ones.
    try:
        import kame as _mcp_kame
        _mcp_kame.setCurrentPriorityMode(_mcp_kame.Priority.SCRIPTING)
    except (AttributeError, ImportError):
        pass
    _job = _mcp_jobs[{job_id!r}]
    _mcp_tls.job = _job
    try:
        exec({code!r}, globals())
        _job["status"] = "done"
    except _McpStopped:
        _job["status"] = "stopped"
    except Exception:
        _job["status"] = "error"
        _job["error"] = _tb.format_exc()
    _mcp_publish({job_id!r}, _job)
_th.Thread(target=_mcp_run, daemon=True).start()
{job_id!r}
"""
    return _execute_text(wrapper)


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def get_result(job_id: str) -> str:
    """Check the status of an async job started with execute_code_async.

    Args:
        job_id: The job ID returned by execute_code_async.

    Returns JSON with "status" ("running", "done", "stopped", or "error")
    and "progress" (the latest string the job passed to mcp_checkpoint).
    If error, includes "error" with the traceback.
    """
    _check_job_id(job_id)
    code = f"""
import json as _json
_json.dumps(globals().get("_mcp_jobs", {{}}).get({repr(job_id)}, {{"status": "unknown"}}))
"""
    try:
        out = _execute_text(code)
        if out and "unknown" not in out:
            return out
    except Exception:
        out = None
    #The kernel is busy or wedged; the job records its own state for this.
    return _job_from_disk(job_id) or out or json.dumps({"status": "unknown"})


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
@_logged
def stop_job(job_id: str) -> str:
    """Request a cooperative stop of an async job.

    Sets the job's stop flag; the job terminates (status "stopped") at
    its next mcp_checkpoint() call, or within about a second while it is
    in KAME's sleep(), which checks for it too. Code that does neither
    (a busy loop, time.sleep) cannot be stopped this way.

    Args:
        job_id: The job ID returned by execute_code_async.

    Returns JSON with the job's status at the time of the request.
    """
    # Drop the marker FIRST, from this process.  A job that has wedged the
    # kernel's message loop is exactly the job you cannot reach by executing
    # code on the kernel, and it is also the one you most need to stop; the
    # worker thread reads this file at its next checkpoint regardless.
    _check_job_id(job_id)
    marker = None
    marker_error = None
    try:
        _JOB_DIR.mkdir(parents=True, exist_ok=True)
        _job_stopfile(job_id).write_text("stop\n", encoding="utf-8")
        marker = str(_job_stopfile(job_id))
    except Exception as e:
        marker_error = f"{type(e).__name__}: {e}"
    code = f"""
import json as _json
_job = globals().get("_mcp_jobs", {{}}).get({job_id!r})
if _job is None:
    _r = {{"status": "unknown"}}
elif _job["status"] == "running":
    _job["stop"] = True
    _r = {{"status": "running", "stop_requested": True}}
else:
    _r = {{"status": _job["status"], "stop_requested": False,
           "note": "already finished; nothing to stop"}}
_json.dumps(_r)
"""
    kernel_reply = None
    try:
        kernel_reply = _execute_text(code)
        reply = json.loads(kernel_reply)
    except Exception:
        reply = None
    if reply is not None and reply.get("status") != "unknown":
        # The kernel knows the job; its answer is authoritative.  A finished
        # job gets no marker left behind to confuse the next reader.
        if not reply.get("stop_requested") and marker:
            try:
                os.remove(marker)
            except OSError:
                pass
        return json.dumps(reply)
    if reply is not None:
        # The kernel answered and has no such job: the marker can stop
        # nothing.  This used to come back as stop_requested=true.
        if marker:
            try:
                os.remove(marker)
            except OSError:
                pass
        state = _job_from_disk(job_id)
        if state:
            d = json.loads(state)
            d["stop_requested"] = False
            d["note"] = ("the kernel has no such job (finished before a "
                         "restart, or never existed); this is its last "
                         "recorded state")
            return json.dumps(d)
        return json.dumps({"status": "unknown", "stop_requested": False,
                           "note": "no job with this id in the kernel or on disk"})
    # The kernel did not answer: the marker is the only route, and only a
    # marker that was written counts as a request.
    if marker:
        return json.dumps({
            "stop_requested": True,
            "via": "stop marker on disk",
            "note": ("The kernel did not answer, so the request went through "
                     "the marker file the job checks at each mcp_checkpoint(). "
                     "Code that never checkpoints still cannot be stopped."),
            "marker": marker,
        })
    raise RuntimeError(
        f"Could not request a stop for {job_id}: the kernel did not answer "
        f"and the stop marker could not be written ({marker_error}).")


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def tree(path: str = "", depth: int = 2) -> str:
    """List child nodes at a given path as an indented tree.

    Args:
        path: Slash-separated path from Root (empty string for root children).
              e.g. "Drivers" or "Drivers/DMM1"
        depth: Max depth to traverse (default 2, max 5). 1 = immediate children only.

    Returns compact indented tree: name (type) = value
    """
    depth = max(1, min(depth, 5))
    parts = _path_parts(path)
    code = f"""
def _mcp_walk(_parts):
    _node = Root()
    for _i, _p in enumerate(_parts):
        try:
            _next = _node[_p]
        except Exception:
            _next = None
        if _next is None:
            return None, "/".join(_parts[:_i + 1])
        _node = _next
    return _node, None
def _mcp_tree(_node, _depth, _max_depth, _indent=0):
    _shot = Snapshot(_node)
    _lines = []
    for _child in _shot.list(_node):
        _name = _child.getName()
        _typ = _child.getTypename()
        try:
            _val = str(_child)
            # Skip verbose object reprs
            if _val.startswith("<node["):
                _val = None
        except Exception:
            _val = None
        _prefix = "  " * _indent
        if _val is not None:
            _lines.append(f"{{_prefix}}{{_name}} ({{_typ}}) = {{_val}}")
        else:
            _lines.append(f"{{_prefix}}{{_name}} ({{_typ}})")
        if _depth < _max_depth:
            try:
                _lines.extend(_mcp_tree(_child, _depth + 1, _max_depth, _indent + 1))
            except Exception:
                pass
    return _lines
_node, _missing = _mcp_walk({parts!r})
("{_NOT_FOUND}" + _missing) if _missing is not None else "\\n".join(_mcp_tree(_node, 1, {depth}))
"""
    out = _execute_text(code)
    if out.startswith(_NOT_FOUND):
        raise ValueError(f"Node path not found: {out[len(_NOT_FOUND):]}")
    if out in ("", "(no output)"):
        where = "/".join(parts) or "Root"
        return f"({where} has no child nodes)"
    return out


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def kame_status() -> str:
    """Check if KAME is running and show basic measurement info."""
    # Say what to DO, not just what is wrong: the connection file only
    # appears when KAME launches its Jupyter notebook, so a plain "not
    # running" sent an assistant speculating about ports and build options
    # when the fix was one menu action away.
    conn_info = _conn_info_path()
    if not conn_info.exists():
        return (f"KAME is not connected: {_shown(conn_info)} does "
                "not exist. It is written when KAME launches its Jupyter "
                "notebook — ask the user to start KAME and click 'Jupyter "
                "notebook' in the Script pane (or Script menu), then retry. "
                "No other diagnosis is useful before that.")
    try:
        code = """
import os as _os
_drivers = Root()["Drivers"]
_dshot = Snapshot(_drivers)
_lines = [f"PID: {_os.getpid()}", f"Drivers ({_dshot.size(_drivers)}):"]
for _d in _dshot.list(_drivers):
    _lines.append(f"  {_d.getName()} ({_d.getTypename()})")
"\\n".join(_lines)
"""
        return _execute_text(code, timeout=10)
    except Exception as e:
        return f"KAME kernel error: {e}"


# ---------- Jupyter notebook document access (contents API) ----------
# The kernel (ZMQ) knows nothing about the notebook *document*; cells are
# read/edited through the Jupyter server's REST API. KAME generates the
# server token itself and records it (with the workspace dir) in
# ~/.kame_kernel_connection.json, so the server can be located among the
# Jupyter runtime info files.

_nb_server_cache = None


def _conn_info() -> dict:
    conn_info = _conn_info_path()
    if not conn_info.exists():
        raise RuntimeError(
            f"KAME is not running (no {_shown(conn_info)}). "
            "Start KAME and use Script → Launch Jupyter notebook.")
    with open(conn_info) as f:
        return json.load(f)


def _match_server_file(runtime_dir: Path, want_token, want_dir):
    """Pick KAME's notebook server among Jupyter runtime info files.

    Match by the token KAME generated, or by the workspace dir; always
    authenticate with the token found in the runtime file itself."""
    candidates = []
    for p in list(runtime_dir.glob("jpserver-*.json")) \
            + list(runtime_dir.glob("nbserver-*.json")):
        try:
            with open(p) as f:
                s = json.load(f)
            mtime = p.stat().st_mtime
        except (OSError, ValueError):
            continue
        root = s.get("root_dir") or s.get("notebook_dir")
        if (want_token and s.get("token") == want_token) \
                or (want_dir and root == want_dir):
            candidates.append((mtime, s))
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


def _notebook_server():
    """(base_url, token) of KAME's Jupyter notebook server."""
    global _nb_server_cache
    if _nb_server_cache is not None:
        return _nb_server_cache
    info = _conn_info()
    from jupyter_core.paths import jupyter_runtime_dir
    s = _match_server_file(Path(jupyter_runtime_dir()),
                           info.get("notebook_token"), info.get("notebook_dir"))
    if s is None:
        raise RuntimeError(
            "KAME's Jupyter notebook server was not found. Is the notebook "
            "running? (Older KAME builds don't record notebook_token — "
            "relaunch the notebook from a current build.)")
    url = s.get("url") or \
        f"http://127.0.0.1:{s.get('port', 8888)}{s.get('base_url', '/')}"
    _nb_server_cache = (url.rstrip("/"), s.get("token", ""))
    return _nb_server_cache


def _nb_api(path: str, method: str = "GET", body=None):
    global _nb_server_cache
    base, token = _notebook_server()
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Authorization": f"token {token}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"Jupyter API {method} {path}: HTTP {e.code} {e.read()[:300]!r}")
    except urllib.error.URLError as e:
        _nb_server_cache = None  # stale port — rediscover on next call
        raise RuntimeError(f"Jupyter server unreachable ({e}); retry once.")
    return json.loads(raw) if raw else {}


# Watch the kernel's iopub broadcasts on a dedicated ZMQ connection.
# A busy kernel cannot answer execute_code, but iopub still broadcasts
# execute_input/status for cells started from the notebook browser — this
# is the only way to see WHAT is running during a measurement cell.
_activity = {"state": "unknown", "execution_count": None, "code": "",
             "since": None}
_watcher_lock = threading.Lock()
_watcher_started = False


def _start_activity_watcher():
    global _watcher_started
    with _watcher_lock:
        if _watcher_started:
            return
        info = _conn_info()
        client = jupyter_client.BlockingKernelClient()
        client.load_connection_file(info["connection_file"])
        client.start_channels()

        def run():
            while True:
                try:
                    msg = client.get_iopub_msg(timeout=60)
                except queue.Empty:
                    continue
                except Exception:
                    time.sleep(2)
                    continue
                typ, content = msg["msg_type"], msg["content"]
                if typ == "status":
                    _activity["state"] = content.get("execution_state",
                                                     "unknown")
                elif typ == "execute_input":
                    _activity["execution_count"] = content.get(
                        "execution_count")
                    _activity["code"] = content.get("code", "")
                    _activity["since"] = time.time()

        threading.Thread(target=run, daemon=True).start()
        _watcher_started = True


def _cell_source(cell) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def _default_notebook(path: str) -> str:
    if path.strip():
        return path.strip().lstrip("/")
    sessions = [s for s in _nb_api("/api/sessions")
                if s.get("type", "notebook") == "notebook"]
    if len(sessions) == 1:
        return sessions[0]["path"]
    names = ", ".join(s.get("path", "?") for s in sessions) or "(none)"
    raise RuntimeError(f"Specify the notebook path; open sessions: {names}")


def _kernel_busy() -> bool:
    try:
        return any(k.get("execution_state") == "busy"
                   for k in _nb_api("/api/kernels"))
    except RuntimeError:
        return False


RELOAD_NOTICE = (
    "⚠️ The edit is saved to the .ipynb on disk only. TELL THE USER NOW to "
    "reload the notebook browser tab before touching it — the open tab "
    "still holds the old version, and saving from it would silently "
    "overwrite this edit. The change does NOT affect any execution already "
    "in progress.")


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def notebook_status() -> str:
    """KAME notebook overview: open notebooks, kernel busy/idle, and the
    currently (or last) started cell.

    ALWAYS call this before notebook_edit. If the kernel is busy, the
    shown cell is probably still running: do not edit that cell, and any
    execute_code call would queue behind it until it finishes (KAME's
    sleep() inside the cell does not release the kernel).
    """
    watcher_note = ""
    try:
        _start_activity_watcher()
    except Exception as e:
        watcher_note = f"(cell watcher unavailable: {e})"
    sessions = _nb_api("/api/sessions")
    kernels = {k.get("id"): k for k in _nb_api("/api/kernels")}
    lines = []
    for s in sessions:
        kid = (s.get("kernel") or {}).get("id")
        k = kernels.get(kid, s.get("kernel") or {})
        lines.append(f"notebook: {s.get('path')}  "
                     f"kernel: {k.get('execution_state', '?')}")
    if not sessions:
        # This used to fall through to the watcher footnote alone, whose
        # "state above" then referred to nothing.
        lines.append("No notebook sessions: no notebook tab has connected to "
                     "KAME's kernel (the browser tab may be closed).")
        try:
            names = [e["path"] for e in _nb_api("/api/contents").get("content", [])
                     if e.get("type") == "notebook"]
        except Exception:
            names = []
        if names:
            lines.append("Notebooks in the workspace: " + ", ".join(sorted(names))
                         + "  -- open one in the browser (its tab must be live "
                         "for notebook_edit), or pass its path to notebook_read.")
        if watcher_note:
            lines.append(watcher_note)
        return "\n".join(lines)
    a = dict(_activity)
    if a["execution_count"] is not None:
        ago = f", started {int(time.time() - a['since'])}s ago" \
            if a["since"] else ""
        code = a["code"] if len(a["code"]) <= 2000 \
            else a["code"][:2000] + "\n...[truncated]"
        lines.append(f"last started cell: In[{a['execution_count']}] "
                     f"(kernel now {a['state']}{ago}):")
        lines.append(code)
    else:
        lines.append("(cell watcher sees only cells started after it "
                     "attaches — the busy/idle state above is authoritative)")
    if watcher_note:
        lines.append(watcher_note)
    return "\n".join(lines) if lines else "No notebook sessions."


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True))
@_logged
def notebook_read(path: str = "", with_outputs: bool = False) -> str:
    """Read a notebook's cells with indices (for notebook_edit).

    Args:
        path: Path relative to the Jupyter workspace (see notebook_status).
              Empty: the single open notebook session.
        with_outputs: include trimmed text outputs.
    """
    path = _default_notebook(path)
    model = _nb_api("/api/contents/" + urllib.parse.quote(path))
    cells = (model.get("content") or {}).get("cells", [])
    out = [f"{path} — {len(cells)} cells"]
    for i, c in enumerate(cells):
        ec = c.get("execution_count")
        out.append(f"--- cell {i} [{c.get('cell_type')}]"
                   + (f" In[{ec}]" if ec else "") + " ---")
        out.append(_cell_source(c))
        if with_outputs:
            for o in c.get("outputs", [])[:5]:
                txt = o.get("text") or (o.get("data") or {}).get(
                    "text/plain") or ""
                txt = "".join(txt) if isinstance(txt, list) else str(txt)
                if txt:
                    out.append("  out: " + (txt[:500] + "...[truncated]"
                                            if len(txt) > 500 else txt))
    return "\n".join(out)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False))
@_logged
def notebook_edit(path: str, index: int, source: str = "",
                  mode: str = "replace", cell_type: str = "code") -> str:
    """Replace/insert/delete a notebook cell on disk via the Jupyter API.

    Args:
        path: notebook path ("" = the single open notebook).
        index: cell index from notebook_read. For insert, the new cell is
               placed at this index (-1 = append).
        source: new cell source (replace/insert).
        mode: "replace", "insert", or "delete".
        cell_type: for insert: "code" or "markdown".

    Check notebook_status first; never edit the cell that is currently
    executing. After a successful edit, relay the reload notice in the
    response to the user — this is mandatory, not optional.
    """
    path = _default_notebook(path)
    model = _nb_api("/api/contents/" + urllib.parse.quote(path))
    content = model.get("content") or {}
    cells = content.get("cells", [])
    busy = _kernel_busy()
    if mode == "insert":
        cell = {"cell_type": cell_type, "metadata": {}, "source": source}
        if cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        if any("id" in c for c in cells):
            cell["id"] = uuid.uuid4().hex[:8]
        pos = len(cells) if index == -1 else index
        if not 0 <= pos <= len(cells):
            return f"Bad index {index}; notebook has {len(cells)} cells."
        cells.insert(pos, cell)
        action = f"Inserted {cell_type} cell at index {pos}."
    elif mode in ("replace", "delete"):
        if not 0 <= index < len(cells):
            return f"Bad index {index}; notebook has {len(cells)} cells."
        old_src = _cell_source(cells[index])
        if busy and _activity.get("code") \
                and old_src.strip() == _activity["code"].strip():
            return (f"REFUSED: cell {index} appears to be the one currently "
                    "executing (kernel busy). Wait for it to finish or have "
                    "the user stop it first.")
        if mode == "delete":
            cells.pop(index)
            action = f"Deleted cell {index}."
        else:
            cells[index]["source"] = source
            if cells[index].get("cell_type") == "code":
                cells[index]["outputs"] = []
                cells[index]["execution_count"] = None
            action = f"Replaced source of cell {index}."
    else:
        return f"Unknown mode {mode!r} (use replace/insert/delete)."
    _nb_api("/api/contents/" + urllib.parse.quote(path), method="PUT",
            body={"type": "notebook", "content": content})
    note = ("\nNOTE: the kernel is BUSY — a cell is still executing; this "
            "edit does not affect it.") if busy else ""
    return f"{action} ({path}){note}\n\n{RELOAD_NOTICE}"


# ---------------------------------------------------------------------------
# Async-job state on disk
#
# get_result and stop_job used to work only by executing code on the kernel,
# which is exactly the thing that stops working when a job wedges the kernel's
# message loop: the job becomes unstoppable and unobservable at the moment you
# most need both.  The WORKER thread is still running in that state -- only the
# main thread is starved -- so a channel that does not go through the kernel's
# shell socket reaches it.  Each checkpoint writes a small JSON file, and looks
# for a stop marker beside it.  The kernel path stays primary because it is
# authoritative and immediate; these files are the fallback.
# ---------------------------------------------------------------------------
_JOB_DIR = _LOG_DIR / "jobs"


# Every job id has this shape, and every tool that takes one checks it first:
# the id names files under _JOB_DIR, and an unchecked "../x" read or wrote
# outside it.  The generator and the pattern move together.
_JOB_ID_RE = re.compile(r"^_mcp_[0-9]+$")
_JOB_ID_LOCK = threading.Lock()
_last_job_ms = 0


def _new_job_id() -> str:
    """_mcp_<ms>, strictly increasing within this process so two calls in
    the same millisecond cannot share a state file."""
    global _last_job_ms
    with _JOB_ID_LOCK:
        ms = int(time.time() * 1000)
        if ms <= _last_job_ms:
            ms = _last_job_ms + 1
        _last_job_ms = ms
    return f"_mcp_{ms}"


def _check_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
        raise ValueError(
            f"Invalid job id {job_id!r}: ids look like _mcp_1712345678901, "
            "exactly as execute_code_async returned it (no quotes).")
    return job_id


def _job_file(job_id: str) -> Path:
    return _JOB_DIR / f"{_check_job_id(job_id)}.json"


def _job_stopfile(job_id: str) -> Path:
    return _JOB_DIR / f"{_check_job_id(job_id)}.stop"


def _job_from_disk(job_id: str) -> str | None:
    """Last state the job itself recorded, or None if it never wrote one."""
    try:
        with open(_job_file(job_id), encoding="utf-8") as f:
            d = json.load(f)
        d["source"] = "file (the kernel did not answer; the job writes this itself)"
        return json.dumps(d)
    except Exception:
        return None


def _serve(server, transport, host=None, port=None):
    """Start `server` on `transport`, binding host/port the way this mcp wants.

    The two lines are exact opposites here, so this cannot be papered over
    with one call.  In 1.x, run() takes only (transport, mount_path) and
    host/port are settings -- passing them to run() raises
    `TypeError: ... unexpected keyword argument 'host'` and the HTTP
    transport never comes up (KAME then reports the exit code and falls back
    to stdio).  In 2.x they are run() keywords, forwarded to
    run_streamable_http_async(host=, port=, ...), and settings no longer
    carries them.
    """
    if transport == "stdio" or host is None:
        server.run(transport=transport)
        return
    if MCP_MAJOR >= 2:
        server.run(transport=transport, host=host, port=port)
        return
    for _obj in (getattr(server, "settings", None), server):
        if _obj is None:
            continue
        try:
            _obj.host, _obj.port = host, port
            break
        except Exception:
            continue
    server.run(transport=transport)


def _run_http_with_token(server, host, port, token):
    """Run streamable-http server with Bearer-token middleware.

    Used when the launching process supplies --token; clients must send
    `Authorization: Bearer <token>` on every request. Mitigates the
    "any local user can hit 127.0.0.1 and execute Python in KAME"
    failure mode.

    Falls back to plain server.run() if the underlying Starlette app
    isn't exposed (older mcp versions): the warning is loud so the
    deployer knows to upgrade.
    """
    try:
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.responses import Response
        import uvicorn
        app = server.streamable_http_app()
        expected = f"Bearer {token}"

        class _AuthMW(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):
                if request.headers.get("authorization", "") != expected:
                    return Response("Unauthorized", status_code=401)
                return await call_next(request)

        app.add_middleware(_AuthMW)
        uvicorn.run(app, host=host, port=port, log_level="warning")
    except (AttributeError, ImportError) as e:
        print(
            f"Warning: token auth unavailable ({e}); falling back to "
            f"unauthenticated streamable-http on {host}:{port}.",
            file=sys.stderr)
        _serve(server, "streamable-http", host, port)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="KAME MCP server")
    p.add_argument("--transport", choices=["stdio", "sse", "http"],
                   default="stdio",
                   help="MCP transport (default: stdio)")
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address for sse/http (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=0,
                   help="port for sse/http (0 = OS-assigned)")
    p.add_argument("--token", default="",
                   help="DEPRECATED: pass the bearer token in KAME_MCP_TOKEN "
                        "instead. A token in argv is readable by every local "
                        "user through ps for the life of the process, which "
                        "defeats the point of having one.")
    p.add_argument("--log-dir", default="",
                   help="directory for JSONL tool-call logs "
                        "(default: ~/.kame_mcp_log; env KAME_MCP_LOG_DIR)")
    p.add_argument("--no-log", action="store_true",
                   help="disable tool-call logging (env KAME_MCP_NO_LOG)")
    args = p.parse_args()

    if args.no_log:
        _LOG_ENABLED = False
    elif args.log_dir:
        _LOG_DIR = Path(args.log_dir)
    if _LOG_ENABLED:
        print(f"kame-mcp: logging tool calls to {_LOG_DIR} "
              f"(session {_SESSION_ID})", file=sys.stderr)

    if args.transport == "stdio":
        _serve(server, "stdio")
    elif args.transport == "sse":
        _serve(server, "sse", args.host, args.port)
    else:
        # streamable-http is the MCP 1.0+ recommended transport.
        # KAME_MCP_TOKEN is the supported way in: the environment of a process
        # is private to its owner, whereas argv is world-readable through ps
        # (and gets copied into crash reports, sudo logs and support dumps),
        # so a token on the command line is legible to exactly the local users
        # this token exists to keep out. The env var is popped so the token is
        # not inherited by anything the server itself may spawn.
        _token = os.environ.pop("KAME_MCP_TOKEN", "") or args.token
        if args.token:
            print("kame-mcp: --token is deprecated and exposes the token to "
                  "`ps`; pass it in KAME_MCP_TOKEN instead.", file=sys.stderr)
        if _token:
            _run_http_with_token(server, args.host, args.port, _token)
        else:
            _serve(server, "streamable-http", args.host, args.port)
