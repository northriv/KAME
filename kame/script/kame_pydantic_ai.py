#!/usr/bin/env python3
"""Pydantic AI chat client wired to KAME's MCP server.

A vendor-neutral counterpart to the Claude/Codex quick-launch links: the same
KAME MCP server, driven by whatever model Pydantic AI can reach — cloud or
local (an OpenAI-compatible endpoint such as Ollama works via
OPENAI_BASE_URL).  The KAME safety rules ride in automatically: the MCP
toolset includes the server's `instructions` string, which is where the core
motion/temperature/RF rules live for every MCP client alike.

Connection: HTTP only, from ~/.kame_mcp_url, which KAME writes when its
Jupyter notebook is launched.  No stdio fallback — that would drag the mcp +
jupyter_client requirements into this interpreter for no benefit while KAME
is the thing being controlled and is therefore running anyway.

Usage:
    kame_pydantic_ai.py [--model provider:name] [--web] [--check]

Settings: ~/.kame_pyai.env and <cwd>/.env are read on import (NAME=value
lines; KAME's "settings" link creates and opens the first).  Anything already
in the environment wins, so a shell export still works, but none is needed.
Model resolution: --model, else KAME_PYAI_MODEL, else PYDANTIC_AI_MODEL — from
the environment or those files.  A comma-separated list binds the first and
offers the rest in the web UI's menu.  `sakana:<model>` (fugu, namazu) is
resolved here against SAKANA_API_KEY, and `bionic:` / `ollama:` /
`local:<model>` against that local server's address, so they coexist with
the OpenAI key; every other provider:name is pydantic-ai's own.
`--web` serves this module's own web app (`kame_pydantic_ai:app`: the chat UI
plus KAME's saved figures at /plots) with uvicorn, falling back to `clai web`
when uvicorn is absent — that fallback cannot show figures.
`--check` connects, prints the tool roster, and exits — no model needed.

For an agent of your own (KAME puts this module on PYTHONPATH when it launches
one):
    from kame_pydantic_ai import kame_mcp, kame_toolset, kame_settings
    agent = Agent('anthropic:claude-opus-5-5', capabilities=[kame_mcp()])
kame_mcp() is KAME's MCP server as a capability, kame_history_budget() keeps
the conversation under a token budget (old tool results and images are
trimmed first), kame_model_identity() tells the model which model it is,
kame_toolset() the server as a toolset, kame_settings() the
dict read from the files above — importing this
module has already put them into os.environ.  kame_models() is the menu the
present keys reach, asked of each provider at start-up (kame_default_model()
its first entry), for `Agent.to_web(models=kame_models())`.  kame_usage_logging() is the
per-request usage recorder (usage.jsonl) as capabilities; kame_web_plots(app)
serves the figures KAME's server saves so `![…](/plots/<name>.png)` renders in
the web UI, with FIGURE_INSTRUCTIONS the line that tells the model to do that.

Requires: pydantic-ai (and `clai` for --web) in THIS interpreter --
    uv pip install --python <python> pydantic-ai clai uvicorn
    <python> -m pip install pydantic-ai clai uvicorn       (pip venvs only;
                                                    uv venvs carry no pip)
"""
import argparse
import contextvars
import json
import os
import re
import sys
import threading
from datetime import datetime, timezone

URL_FILE = os.path.join(os.path.expanduser('~'), '.kame_mcp_url')
#A KAME starting this names its own copy of the hand-off file here; its
#'mcp_url' is what URL_FILE holds for the KAME that launched its notebook last,
#which with two running need not be this one.  \sa _own_info_file()
OWN_INFO_FILE = os.environ.get('KAME_KERNEL_CONNECTION')
SETTINGS_FILE = os.path.join(os.path.expanduser('~'), '.kame_pyai.env')
#Sakana AI (fugu, namazu) serves an OpenAI-compatible API but is not a
#provider pydantic-ai knows, so `sakana:<model>` is resolved here rather than
#by making the user repurpose OPENAI_BASE_URL / OPENAI_API_KEY -- which would
#also shut out real OpenAI models in the same file.
SAKANA_BASE_URL = 'https://api.sakana.ai/v1'
#Local servers get prefixes of their own for the same reason: pointing
#OPENAI_BASE_URL at Bionic would hijack the OpenAI key in the same settings
#file, so `bionic:<model>` and `ollama:<model>` carry their own address and
#leave OPENAI_* meaning OpenAI.  `local:<model>` is any other OpenAI-compatible
#server, at KAME_PYAI_LOCAL_URL.
LOCAL_SERVERS = {
    'bionic': ('KAME_PYAI_BIONIC_URL', 'http://127.0.0.1:1234/v1'),
    'ollama': ('KAME_PYAI_OLLAMA_URL', 'http://127.0.0.1:11434/v1'),
    'local':  ('KAME_PYAI_LOCAL_URL',  ''),
}
#Prefixes only this module understands; never handed to clai's -m.
KAME_PREFIXES = ('sakana:',) + tuple(k + ':' for k in LOCAL_SERVERS)


def _model_where(model):
    """(name, host[:port] it is served from, or None) of a pydantic-ai model:
    what the tool log records against each call, and what the model is told
    about itself."""
    from urllib.parse import urlparse
    name = getattr(model, 'model_name', None) or str(model)
    try:
        u = urlparse(str(getattr(model, 'base_url', '') or ''))
        host = u.hostname and u.hostname + (':%d' % u.port if u.port else '')
    except ValueError:
        host = None
    return name, host or None


def _bionic_cli():
    """Path of the `lms` command Bionic installs (LM Studio's CLI), or None."""
    import shutil
    p = os.path.join(os.path.expanduser('~'), '.lmstudio', 'bin', 'lms')
    return shutil.which('lms') or (p if os.path.isfile(p) else None)


def _bionic_reported_url():
    """Where Bionic says its server is, or None when it cannot say.

    The port is a Bionic setting, and 1234 is only its default: a server
    found answering on 1235 was simply missing from the menu.  `lms server
    status --json` reports the port in a fraction of a second, so ask rather
    than scan.  Bounded, since `lms server start` has been seen to hang."""
    cli = _bionic_cli()
    if not cli:
        return None
    import subprocess
    try:
        st = json.loads(subprocess.run([cli, 'server', 'status', '--json'],
                                       capture_output=True, text=True,
                                       timeout=3).stdout)
    except Exception:
        return None
    port = st.get('port') if isinstance(st, dict) and st.get('running') else None
    return 'http://127.0.0.1:{}/v1'.format(port) if isinstance(port, int) else None


def _local_server(kind):
    """(base_url, key) of a local server kind, or None when it has no address.

    An address in the settings wins; Bionic is otherwise asked for its port."""
    var, default = LOCAL_SERVERS[kind]
    url = (os.environ.get(var)
           or (kind == 'bionic' and _bionic_reported_url())
           or default)
    return (url, os.environ.get('KAME_PYAI_LOCAL_KEY') or kind) if url else None


def _read_env_file(path):
    """NAME=value lines as a dict; {} when the file is absent.

    Accepts comments, blank lines, an optional `export `, and matching quotes
    around the value; skips what it cannot parse.  The same grammar KAME uses
    to read the model back out (xpythonsupport._pyai_read_env)."""
    import re
    out = {}
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                if line.startswith('export '):
                    line = line[7:].lstrip()
                k, v = line.split('=', 1)
                k, v = k.strip(), v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
                    v = v[1:-1]
                if re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', k):
                    out[k] = v
    except OSError:
        pass
    return out


def _load_settings():
    """Put ~/.kame_pyai.env, then <cwd>/.env, into os.environ; the environment
    itself wins over both.  Returns what the files held.

    Neither pydantic-ai nor clai reads a .env, and KAME (a GUI process) does
    not see shell exports -- so without this the agent KAME ships could only be
    configured by editing a shell profile.  One file, created by KAME's
    "settings" link, is the whole configuration instead.  Runs at import so
    the clai path (`clai -a kame_pydantic_ai:agent`) gets it too, and so does
    a user's own module that imports this one for kame_mcp()."""
    merged = _read_env_file(SETTINGS_FILE)
    merged.update(_read_env_file(os.path.join(os.getcwd(), '.env')))
    for k, v in merged.items():
        if v and not os.environ.get(k):
            os.environ[k] = v
    return merged


_SETTINGS = _load_settings()


def kame_settings():
    """The settings read from ~/.kame_pyai.env and <cwd>/.env, as a dict."""
    return dict(_SETTINGS)


def _first_model(spec):
    """The model to bind from a KAME_PYAI_MODEL value, which may list several
    (comma or space separated) to fill the web UI's menu."""
    import re
    parts = [x for x in re.split(r'[,\s]+', spec or '') if x]
    return parts[0] if parts else None

# ---------------------------------------------------------------------------
# LLM usage logging
#
# Who called which model, how many times, and for how many tokens.  Providers
# do not always report this back -- seat-billed plans need not itemise tokens,
# and a model you run yourself has no provider at all -- so for cost tracking
# and for any usage a funder wants evidenced, the client is the only place the
# numbers exist.  Counts only: no prompt or response text is written there.
# KAME_USAGE_CONTENT opts in to a second file holding the text (below).
#
# One row per MODEL REQUEST, not per agent run, because `elapsed_s` is meant to
# stand in for inference time.  A KAME agent run blocks for minutes inside
# instrument sweeps, so run wall-clock would overstate it by orders of
# magnitude; the model-request span measures the request alone.  Run rows are
# still emitted for reference, with every summed field zeroed and the wall
# clock in `wall_s`, so totalling the file cannot double-count them.
#
#   KAME_MCP_LOG_DIR   where to write (shared with the MCP tool log)
#   KAME_USAGE_NO_LOG  disable.  Deliberately NOT KAME_MCP_NO_LOG: that one
#                      silences a convenience log that records whole code
#                      payloads, and reaching for it must not also discard
#                      usage evidence, which cannot be reconstructed later.
#   KAME_USAGE_TAG     label for `model_key`, for keying an external ledger;
#                      defaults to the model spec string.
#   KAME_USAGE_CONTENT also write what each row's span carried -- the
#                      instructions, tool definitions, messages sent and
#                      reply of every model request, and each run's whole
#                      history -- to content-<date>.jsonl beside usage.jsonl,
#                      so a run can be replayed later.  Off by default: rows
#                      run to megabytes, and hold whatever the conversation
#                      held.  Needs the usage log on (no KAME_USAGE_NO_LOG).
# ---------------------------------------------------------------------------
USAGE_ENABLED = os.environ.get('KAME_USAGE_NO_LOG') is None
USAGE_CONTENT = os.environ.get('KAME_USAGE_CONTENT') is not None
USAGE_LOG_DIR = os.environ.get(
    'KAME_MCP_LOG_DIR', os.path.join(os.path.expanduser('~'), '.kame_mcp_log'))
USAGE_LOG_PATH = os.path.join(USAGE_LOG_DIR, 'usage.jsonl')
_USAGE_LOCK = threading.Lock()
#A tracer provider keeps every processor it is given, so installing twice
#exports every span twice and doubles the reported token count.  One per
#process, however many agents get built.
_USAGE_INSTALLED = False


def _usage_write(row):
    """Append one row.  Never raises: usage accounting must not break a run."""
    try:
        with _USAGE_LOCK:
            os.makedirs(USAGE_LOG_DIR, exist_ok=True)
            with open(USAGE_LOG_PATH, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    except Exception:
        pass


def _content_write(row):
    """Append one row to content-<date>.jsonl.  Never raises, as _usage_write."""
    try:
        path = os.path.join(USAGE_LOG_DIR,
                            'content-%s.jsonl' % datetime.now().strftime('%Y-%m-%d'))
        with _USAGE_LOCK:
            os.makedirs(USAGE_LOG_DIR, exist_ok=True)
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    except Exception:
        pass


def _span_content(span, attrs, op):
    """The conversation a model-request ('chat') or run ('invoke_agent') span
    carries.  pydantic-ai keeps it in the span's attributes as JSON text
    (Instrumentation's include_content, on by default); parsed here so a row
    is one nested object, and kept as text when it will not parse."""
    def parsed(key):
        v = attrs.get(key)
        if v is None:
            return None
        try:
            return json.loads(v)
        except Exception:
            return v
    out = {
        'span_id': format(span.context.span_id, '016x') if span.context else None,
        'started': datetime.fromtimestamp(span.start_time / 1e9, timezone.utc).isoformat(),
    }
    if op == 'chat':
        #What the model was sent -- after kame_history_budget() trimmed it, so
        #the input a replay has to reproduce -- and what it answered.
        out.update({
            'request': {k[len('gen_ai.request.'):]: v for k, v in attrs.items()
                        if k.startswith('gen_ai.request.')},
            'system_instructions': parsed('gen_ai.system_instructions'),
            'tools': parsed('gen_ai.tool.definitions'),
            'input_messages': parsed('gen_ai.input.messages'),
            'output_messages': parsed('gen_ai.output.messages'),
        })
    else:
        #The run's whole history, untrimmed, and what it returned (text as
        #is: a str output is stored unencoded, so it is not parsed).
        out.update({
            'agent': attrs.get('gen_ai.agent.name'),
            'conversation_id': attrs.get('gen_ai.conversation.id') or None,
            'all_messages': parsed('pydantic_ai.all_messages'),
            'final_result': attrs.get('final_result'),
        })
    return out


def _install_usage_logging(model_spec):
    """Attach the usage recorder, and return the Agent capabilities to use.

    Instrumentation is OpenTelemetry-based, so this degrades to no logging
    rather than failing when the SDK is absent (`pydantic-ai-slim` need not
    pull it in) or when a tracer provider is already installed by the host.
    """
    global _USAGE_INSTALLED
    if not USAGE_ENABLED:
        return []
    try:
        from pydantic_ai.capabilities import Instrumentation
    except ImportError:
        return []
    if _USAGE_INSTALLED:
        return [Instrumentation()]
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            SimpleSpanProcessor, SpanExporter, SpanExportResult)
    except ImportError:
        return [Instrumentation()]

    tag = os.environ.get('KAME_USAGE_TAG') or model_spec

    class _UsageExporter(SpanExporter):
        #Simple, not Batch: a batch processor can still be holding the last
        #spans when the CLI exits, and a lost row is a lost record.
        def export(self, spans):
            for s in spans:
                try:
                    self._row(s)
                except Exception:
                    pass
            return SpanExportResult.SUCCESS

        def _row(self, s):
            a = dict(s.attributes or {})
            op = a.get('gen_ai.operation.name')
            if op not in ('chat', 'invoke_agent'):
                return
            secs = (s.end_time - s.start_time) / 1e9
            row = {
                'ts': datetime.now(timezone.utc).isoformat(),
                'model_key': tag,
                'provider': a.get('gen_ai.provider.name') or a.get('gen_ai.system'),
                'model_id': (a.get('gen_ai.response.model')
                             or a.get('gen_ai.request.model')
                             or a.get('model_name') or model_spec),
                #Where the request went, from the span itself: host[:port].
                #(This was OPENAI_BASE_URL, which a bionic:/ollama: model --
                #and every other provider -- leaves unset.)
                'server': (str(a['server.address'])
                           + (':%s' % a['server.port'] if a.get('server.port') else '')
                           if a.get('server.address') else None),
                'run_id': format(s.context.trace_id, '032x') if s.context else None,
            }
            if op == 'chat':
                row.update({
                    'elapsed_s': round(secs, 4),
                    'requests': 1,
                    'input_tokens': int(a.get('gen_ai.usage.input_tokens') or 0),
                    'output_tokens': int(a.get('gen_ai.usage.output_tokens') or 0),
                    #pydantic-ai's names (the GenAI conventions, and its own
                    #details.*); the gen_ai.usage.cache_*_tokens read here
                    #before are not among them, so every row said 0.
                    'cache_read_tokens': int(a.get('gen_ai.usage.cache_read.input_tokens')
                                             or a.get('gen_ai.usage.details.cache_read_tokens')
                                             or 0),
                    'cache_write_tokens': int(a.get('gen_ai.usage.cache_creation.input_tokens')
                                              or a.get('gen_ai.usage.details.cache_write_tokens')
                                              or 0),
                })
                if s.status is not None and getattr(s.status, 'is_ok', True) is False:
                    #A failed call is still billed, so it has to be recorded.
                    row['note'] = 'FAILED: ' + str(getattr(s.status, 'description', '') or 'error')
            else:
                #Reference only -- zeroed so summing the file stays correct.
                row.update({
                    'elapsed_s': 0.0, 'requests': 0,
                    'input_tokens': 0, 'output_tokens': 0,
                    'cache_read_tokens': 0, 'cache_write_tokens': 0,
                    'record': 'run', 'wall_s': round(secs, 3),
                })
            _usage_write(row)
            if USAGE_CONTENT:
                _content_write(dict(row, **_span_content(s, a, op)))

        def shutdown(self):
            pass

    try:
        provider = trace.get_tracer_provider()
        if not hasattr(provider, 'add_span_processor'):
            provider = TracerProvider()
            trace.set_tracer_provider(provider)
        provider.add_span_processor(SimpleSpanProcessor(_UsageExporter()))
        _USAGE_INSTALLED = True
    except Exception:
        return [Instrumentation()]
    return [Instrumentation()]

SYSTEM_PROMPT = (
    "You are operating the KAME instrument-control application through its "
    "MCP tools. Call kame_api before writing any code, kame_manual for "
    "instrument-specific settings, and obey the instrument-safety rules "
    "delivered with the tools. Confirm with the user before any change of "
    "instrument state."
)


def _tilde(path):
    home = os.path.expanduser('~')
    return '~' + path[len(home):] if path.startswith(home + os.sep) else path


def _shell_profile():
    """Where a shell `export` would have to go to reach this process -- the
    alternative to the settings file.  KAME opens a terminal WINDOW for this
    client; that window runs the login shell.  KAME's own environment does not
    inherit shell exports (it is a GUI application)."""
    if sys.platform == 'darwin':
        return '~/.zshrc'
    if os.name == 'nt':
        return 'the user environment (setx)'
    return '~/.bashrc or ~/.profile'


def _settings_hint():
    """Where to put a NAME=value so this process sees it, file first."""
    return ('{}  (the "settings" link in KAME creates and opens it; a shell '
            'export in {} works too)'.format(_tilde(SETTINGS_FILE),
                                              _shell_profile()))


def _install_lines():
    py = sys.executable
    if sys.prefix == getattr(sys, 'base_prefix', sys.prefix):
        #Not a venv at all.  Installing into a system or Xcode/Homebrew
        #interpreter is the wrong fix; make an environment and point KAME at it.
        venv = '~/kame-pyai'
        vpy = venv + ('\\Scripts\\python.exe' if os.name == 'nt' else '/bin/python')
        return ("  (this is a system interpreter, not a venv -- make one; on macOS "
                "keep it out of\n   Documents, Desktop, Downloads and iCloud "
                "Drive, which privacy protection walls off)\n"
                "    uv venv {0} && uv pip install --python {1} pydantic-ai clai uvicorn\n"
                "    {2} -m venv {0} && {1} -m pip install pydantic-ai clai uvicorn\n"
                "  then delete ~/.kame_pyai_python and click the KAME link again "
                "to pick {0}".format(venv, vpy, py))
    return ("    uv pip install --python {0} pydantic-ai clai uvicorn\n"
            "    {0} -m pip install pydantic-ai clai uvicorn      (pip venvs only; a uv "
            "venv has no pip)".format(_tilde(py)))


def _need_pydantic_ai():
    """Import pydantic_ai or say, precisely, which interpreter lacks it."""
    try:
        import pydantic_ai  # noqa: F401
    except ImportError as e:
        sys.exit(
            "This interpreter has no pydantic_ai:\n"
            "    {}\n"
            "    ({})\n"
            "Install it there:\n{}\n"
            "If that is the wrong interpreter, delete ~/.kame_pyai_python and "
            "click the KAME link again to pick another venv.".format(
                _tilde(sys.executable), e, _install_lines()))


def _explain_and_exit(exc):
    """Turn the errors people actually meet into instructions.

    Anything not recognised is re-raised with its traceback: a message that
    guesses wrong is worse than one that says nothing."""
    msg = str(exc)
    tail = ("\nManual: MCP chapter, Troubleshooting table -- "
            "https://github.com/northriv/KAME#ai-assisted-experiment-automation-mcp")
    try:
        from pydantic_ai.exceptions import UserError
    except ImportError:
        UserError = ()
    if 'model token limit' in msg.lower():
        sys.exit(
            "{}\n\n"
            "The model used up its output allowance -- usually on thinking, "
            "before it wrote anything.  Raise it with a line in {}:\n"
            "    KAME_PYAI_MAX_TOKENS=64000\n"
            "Claude models get 32000 from KAME unless that line says otherwise; "
            "other providers keep their own default until it is set.".format(
                msg, _tilde(SETTINGS_FILE)) + tail)
    if 'exceeded max retries' in msg.lower():
        sys.exit(
            "{}\n\n"
            "A tool call failed more often than the retry budget allows.  KAME's "
            "own tool errors no longer count against it; what still does is a "
            "call whose arguments did not validate -- most often a long script "
            "cut off by the output limit.  Raise KAME_PYAI_MAX_TOKENS in {} and "
            "retry, or ask for the code in smaller steps.".format(
                msg, _tilde(SETTINGS_FILE)) + tail)
    if 'thinking' in msg.lower() and 'signature' in msg.lower():
        sys.exit(
            "{}\n\n"
            "The history sent to the model was altered after a thinking block "
            "in it was signed -- the provider checks that.  KAME's own trimming "
            "now drops those blocks whenever it changes the history; if you use "
            "a history processor of your own, strip ThinkingPart from every "
            "ModelResponse when you change anything before it.  Starting a new "
            "chat clears it.".format(msg) + tail)
    if 'too long' in msg.lower() or 'context length' in msg.lower() \
            or 'context_length' in msg.lower():
        sys.exit(
            "{}\n\n"
            "The conversation no longer fits this model's context window.  "
            "That happens when a chat grown under a model with a large window "
            "(a local one) is switched to a model with a smaller one: the whole "
            "history is replayed.  Start a new chat for the new model, or lower "
            "KAME_PYAI_HISTORY_TOKENS in {} (default 150000) so KAME trims old "
            "tool results earlier.".format(msg, _tilde(SETTINGS_FILE)) + tail)
    if isinstance(exc, UserError):
        if 'environment variable' in msg:
            import re
            m = re.search(r'`?([A-Z][A-Z0-9_]*_API_KEY)`?', msg)
            var = m.group(1) if m else 'the provider API key'
            sys.exit(
                "{}\n\n"
                "The model needs {}, and this process does not have it.\n"
                "  * Put a line   {}=...   in {}\n    and click the link "
                "again.\n"
                "  * Or use a model that needs no key, served by Bionic or Ollama "
                "-- one line, it coexists with the cloud keys:\n"
                "        KAME_PYAI_MODEL=bionic:<model id>      (or ollama:<model id>)\n"
                "  (clai without a model falls back to openai:gpt-5, which is "
                "why an OPENAI key\n   is demanded when you never chose "
                "OpenAI -- set KAME_PYAI_MODEL there.)"
                .format(msg, var, var if m else 'NAME_API_KEY', _settings_hint())
                + tail)
        if 'Unknown model' in msg:
            sys.exit(
                "{}\n\n"
                "The form is provider:name, for example\n"
                "    anthropic:claude-opus-5-5    openai:gpt-6.1-sol    "
                "google:gemini-4-argon    sakana:fugu\n"
                "    bionic:<model id>   ollama:<model id>   local:<model id> "
                "(with KAME_PYAI_LOCAL_URL)\n"
                "It came from --model, else KAME_PYAI_MODEL, else "
                "PYDANTIC_AI_MODEL.".format(msg) + tail)
        sys.exit(msg + tail)
    if isinstance(exc, (RuntimeError, OSError, ConnectionError)) and (
            'connect' in msg.lower() or 'refused' in msg.lower()):
        rec, path = _url_record()
        url = rec.get('url', '')
        sys.exit(
            "Could not reach KAME's MCP server{}.\n"
            "    {}\n"
            "The server lives inside KAME's Jupyter kernel, so KAME must be "
            "running and its\n'Jupyter notebook' link (Script pane) must have "
            "been clicked in THIS KAME session --\n{} is rewritten each time "
            "and removed when KAME exits, so a stale one\nmeans KAME was "
            "restarted without the notebook.{}".format(
                ' at ' + url if url else '', msg, _tilde(path),
                '' if '--check' in sys.argv else
                "  Then verify with:\n    {} {} --check".format(
                    _tilde(sys.executable), _tilde(os.path.abspath(__file__))))
            + tail)
    raise exc


#The same as in kame_mcp_server.py, which is not imported for it: that one exits
#where jupyter_client is not installed.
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


def _own_info_file():
    """OWN_INFO_FILE while the KAME that started this runs, else None: the
    shared files are the ones to follow then.  As kame_mcp_server.py does.

    Whether it runs, not whether the file is there: a KAME that crashed leaves
    its copy behind, and one without a notebook yet has none, but is the one to
    wait for -- another KAME may be measuring."""
    if not OWN_INFO_FILE:
        return None
    m = re.fullmatch(r'kame-(\d+)\.json', os.path.basename(OWN_INFO_FILE))
    return OWN_INFO_FILE if not m or _pid_running(int(m.group(1))) else None


def _url_record():
    """(the server's record -- url, token, ..., the file it was read from)."""
    path = _own_info_file()
    if path:
        try:
            with open(path) as f:
                d = json.load(f).get('mcp_url')
        except (OSError, ValueError, AttributeError):
            d = None
    else:
        path = URL_FILE
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = None
    return (d if isinstance(d, dict) else {}), path


def _server_url():
    """(url, token) of the running KAME MCP HTTP server."""
    d, path = _url_record()
    url, token = d.get('url'), d.get('token', '')
    if not url:
        sys.exit(
            "KAME's MCP server address is not known: {} is missing or has no "
            "url.\n"
            "KAME writes that file when its Jupyter notebook is launched and "
            "removes it on exit, so:\n"
            "  1. KAME must be running now, and\n"
            "  2. 'Jupyter notebook' in its Script pane must have been clicked "
            "in this session\n     (the MCP server runs inside that kernel).\n"
            "Then click the Pydantic AI link again, or verify with --check."
            .format(_tilde(path)))
    return url, token


async def _tag_tool_call(ctx, call_tool, name, args):
    """Send each KAME tool call with the model and run behind it, in the
    request's MCP `_meta`: the server cannot see the model, and its tool log
    otherwise cannot say which model issued, say, a motor write."""
    import inspect
    model, host = _model_where(ctx.model)
    #The run id usage.jsonl records -- the OpenTelemetry trace id, when usage
    #logging has instrumentation on -- so the two logs join on it.
    run = ''
    try:
        from opentelemetry import trace
        sc = trace.get_current_span().get_span_context()
        run = format(sc.trace_id, '032x') if sc.is_valid else ''
    except Exception:
        pass
    meta = {'kame/model': model + ('@' + host if host else ''),
            'kame/run_id': run or str(getattr(ctx, 'run_id', '') or '')}
    try:
        takes = 'metadata' in inspect.signature(call_tool).parameters
    except (TypeError, ValueError):
        takes = False
    #Never retried on a TypeError: that could run the tool twice.
    return await (call_tool(name, args, metadata=meta) if takes
                  else call_tool(name, args))


def _toolset(url, token):
    """KAME's MCP server as a toolset, set up the way KAME needs it.

    Two MCPToolset defaults are wrong for KAME and are overridden where the
    installed pydantic-ai has the parameter:

    include_instructions=True -- the default is False, so the server's
      instructions, where the motion / temperature / RF safety rules live,
      never reached the model.  The agent KAME ships ran without them until
      this was measured (a recording model saw 11 tools and no rules).
    tool_error_behavior='failed' -- the default 'retry' turns every KAME tool
      error into a ModelRetry that spends the tool's retry budget, which
      pydantic-ai sets to 1: a model that looked up two wrong node paths
      while finding the temperature controller ended the whole run with
      "Tool 'tree' exceeded max retries count of 1".  A KAME error says what
      was wrong (no such node, KAME not connected, bad job id); 'failed'
      shows it to the model to adapt from, without spending the budget.
    """
    import inspect
    try:
        try:
            from pydantic_ai.mcp import MCPToolset
        except ImportError:
            from pydantic_ai import MCPToolset
    except ImportError:
        from pydantic_ai.mcp import MCPServerStreamableHTTP
        headers = {'Authorization': 'Bearer ' + token} if token else None
        return MCPServerStreamableHTTP(url, headers=headers)
    params = inspect.signature(MCPToolset).parameters
    kw = {k: v for k, v in (('include_instructions', True),
                            ('tool_error_behavior', 'failed'))
          if k in params}
    if 'headers' in params and token:
        #"Bearer <token>" exactly, which is what KAME's server compares.
        kw['headers'] = {'Authorization': 'Bearer ' + token}
    elif token:
        kw['auth'] = token
    if 'process_tool_call' in params:
        kw['process_tool_call'] = _tag_tool_call
    if 'client_info' in params:
        #KAME's tool log names each client by what it says when it connects;
        #left alone, pydantic-ai says what the mcp library defaults to,
        #"mcp 0.1.0", which tells nobody which assistant ran the code.
        try:
            import pydantic_ai
            from mcp.types import Implementation
            kw['client_info'] = Implementation(name='pydantic-ai',
                                               version=pydantic_ai.__version__)
        except Exception:
            pass
    return MCPToolset(url, **kw)


#Output budget for Claude models.  pydantic-ai sends max_tokens=4096 to
#Anthropic when none is set, and a Claude model that thinks spends that on
#thinking alone for a task like "sweep the temperature and take a spectrum
#at each step": the run ends with "Model token limit (provider default)
#exceeded before any response was generated".  32000 is accepted by every
#Claude model from the 4 series on.  KAME_PYAI_MAX_TOKENS overrides it, and
#sets a budget for every other provider too, which otherwise keeps its own.
ANTHROPIC_MAX_TOKENS = 32000

#Claude models whose thinking is on when the request names none, so asking
#for adaptive thinking explicitly changes nothing about them.  Only these get
#_THINKING_DROP_BLOCK: on Opus 4.8/4.7 an explicit `thinking` would switch
#thinking ON, and Sonnet 4.5 and older reject the adaptive type outright.
_ALWAYS_THINKING_CLAUDE = ('claude-opus-5', 'claude-sonnet-5', 'claude-fable-5',
                           'claude-mythos-5')
#Anthropic binds each thinking block to the exact history before it, and an
#account created on or after 2026-08-31 gets a 400 ("Invalid `signature` in
#`thinking` block. The block is bound to a different conversation") when a
#replayed history differs at all.  The web UI rebuilds the history from the
#browser's copy on every message, so a tool result can come back not
#byte-identical -- it did, first at messages.2.  "drop_block" makes the API
#drop the stale blocks (and every later one, for that request) and answer.
_THINKING_BINDING_BETA = 'thinking-binding-controls-2026-08-01'
_THINKING_DROP_BLOCK = {'type': 'adaptive',
                        'block_binding': {'prefix_mismatch_behavior': 'drop_block'}}


def _max_tokens_setting():
    """KAME_PYAI_MAX_TOKENS as an int, or None when unset or unreadable."""
    try:
        v = int(os.environ.get('KAME_PYAI_MAX_TOKENS', '').strip() or 0)
    except ValueError:
        return None
    return v if v > 0 else None


def _budget():
    """Model-level settings carrying KAME_PYAI_MAX_TOKENS, or None."""
    n = _max_tokens_setting()
    return {'max_tokens': n} if n else None


#The chat UI's "Effort" menu (ai-chat-ui) sends its choice as `effort` in each
#chat request, but pydantic-ai's web backend reads only `model` and
#`builtinTools` from the request (2.55 to 2.63), so the choice never reached a
#model.  kame_web_plots() reads it into _UI_EFFORT for that request's run, and
#a local model takes it as its thinking level where nothing else set one.
_UI_EFFORT = contextvars.ContextVar('kame_ui_effort', default=None)
_UI_EFFORTS = ('minimal', 'low', 'medium', 'high', 'xhigh')
#The browser holds each model response as a step of its assistant message (a
#'step-start' part before each), and pydantic-ai's loader drops those marks:
#two tool calls one response made come back as two responses, a call and its
#return each (see kame_history_budget()).  kame_web_plots() reads which step
#each tool call was in, {tool call id: step}, into _UI_STEPS for the run.
_UI_STEPS = contextvars.ContextVar('kame_ui_steps', default=None)
_LOCAL_MODEL_CLASS = []


def _local_model_class():
    """OpenAIChatModel taking the chat UI's effort as its thinking level where
    the request's settings name none."""
    if not _LOCAL_MODEL_CLASS:
        from pydantic_ai.models.openai import OpenAIChatModel

        class LocalChatModel(OpenAIChatModel):
            def prepare_request(self, model_settings, *args, **kwargs):
                effort = _UI_EFFORT.get()
                if effort and 'thinking' not in (model_settings or {}):
                    model_settings = {**(model_settings or {}), 'thinking': effort}
                return super().prepare_request(model_settings, *args, **kwargs)

        _LOCAL_MODEL_CLASS.append(LocalChatModel)
    return _LOCAL_MODEL_CLASS[0]


def _ui_steps(body):
    """{tool call id: step} of a chat request's history as the browser holds
    it: a step per 'step-start' part of an assistant message, or a step per
    call in a message with none (nothing then to put back together)."""
    steps, n = {}, 0
    for message in body.get('messages') or []:
        if not isinstance(message, dict) or message.get('role') != 'assistant':
            continue
        parts = [p for p in message.get('parts') or [] if isinstance(p, dict)]
        marked = any(p.get('type') == 'step-start' for p in parts)
        for part in parts:
            if part.get('type') == 'step-start':
                n += 1
            elif part.get('toolCallId'):
                if not marked:
                    n += 1
                steps[part['toolCallId']] = n
    return steps


class _ChatUiMiddleware:
    """ASGI: what pydantic-ai's web backend leaves out of a chat request --
    the chat UI's `effort` (_UI_EFFORT) and which step each tool call of the
    history was in (_UI_STEPS) -- kept while the request runs; the request
    goes on with its body as it came."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope.get('type') != 'http' or scope.get('method') != 'POST'
                or not scope.get('path', '').endswith('/chat')):
            return await self.app(scope, receive, send)
        messages, body = [], b''
        while True:
            message = await receive()
            messages.append(message)
            body += message.get('body', b'')
            if message.get('type') != 'http.request' or not message.get('more_body'):
                break
        try:
            data = json.loads(body or b'{}')
            effort, steps = data.get('effort'), _ui_steps(data)
        except (ValueError, AttributeError):
            effort, steps = None, None

        async def replay():
            return messages.pop(0) if messages else await receive()

        tokens = (_UI_EFFORT.set(effort if effort in _UI_EFFORTS else None), _UI_STEPS.set(steps or None))
        try:
            await self.app(scope, replay, send)
        finally:
            _UI_EFFORT.reset(tokens[0])
            _UI_STEPS.reset(tokens[1])


def _local_chat_model(kind, name, provider):
    """A local server's chat model.

    pydantic-ai guesses a profile from the model's name.  Its guess for a name
    that is not OpenAI's says the model takes no reasoning effort, so the web
    UI's thinking level was dropped without a word.  A model served by
    KAME_PYAI_LOCAL_URL (an mlx-vlm server, moe-dreams) then thought at its
    chat template's default -- Qwen's deepest -- whatever the menu said.

    Here that profile says the model does take one, so the level goes out as
    reasoning_effort, and the chat UI's menu sets it (_UI_EFFORT).  Only for
    'local': Ollama refuses a thinking request to a model without thinking."""
    from pydantic_ai.models.openai import OpenAIChatModel
    profile = None
    if kind == 'local':
        try:
            guess = provider.model_profile(name)
            if isinstance(guess, dict):            # pydantic-ai 2: a TypedDict
                profile = {**guess, 'supports_thinking': True}
            elif guess is not None:                # 1.x: a dataclass
                import dataclasses
                profile = dataclasses.replace(guess, supports_thinking=True)
        except Exception:                          # a pydantic-ai without the field: as before
            profile = None
    cls = _local_model_class() if kind == 'local' else OpenAIChatModel
    return cls(name, provider=provider, profile=profile, settings=_budget())


def _resolve_model(spec):
    """A model string pydantic-ai can infer, or a Model object for the
    providers it cannot: `sakana:<name>` -> Sakana AI with SAKANA_API_KEY;
    `bionic:` / `ollama:` / `local:<name>` -> that local server's chat
    completions endpoint.  Everything else passes through."""
    if isinstance(spec, str) and spec.startswith('anthropic:'):
        #Built here rather than left to infer_model so the model carries its
        #output budget -- on the model, not the agent, so it follows the
        #model through the web UI's menu and survives clai's `agent.model =`.
        from pydantic_ai.models.anthropic import AnthropicModel
        name = spec[len('anthropic:'):]
        settings = {'max_tokens': _max_tokens_setting() or ANTHROPIC_MAX_TOKENS,
                    #Prompt caching, which Anthropic applies only where a
                    #request asks for it: the tool definitions, the
                    #instructions, and the conversation, whose breakpoint the
                    #server moves forward as it grows.  The ~7k tokens KAME's
                    #tools and rules take are resent with every step of a tool
                    #loop and every turn, and a read costs a tenth of fresh
                    #input.  Anthropic's console reported KAME's direct API
                    #traffic at a low hit rate, "up to 31%" of spend saved.
                    #(These keys exist in older pydantic-ai too, and outrank
                    #the newer unified `cache` setting.)
                    'anthropic_cache_tool_definitions': True,
                    'anthropic_cache_instructions': True,
                    'anthropic_cache': True}
        if name.startswith(_ALWAYS_THINKING_CLAUDE):
            settings['anthropic_thinking'] = _THINKING_DROP_BLOCK
            settings['anthropic_betas'] = [_THINKING_BINDING_BETA]
        return AnthropicModel(name, settings=settings)
    if not isinstance(spec, str) or not spec.startswith(KAME_PREFIXES):
        return spec          # None, a plain provider:name, or an already-built Model
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    kind, name = spec.split(':', 1)
    if kind in LOCAL_SERVERS:
        srv = _local_server(kind)
        if not srv:
            raise UserError('Set the `{}` environment variable to the server '
                            'address (e.g. http://127.0.0.1:8080/v1) to use '
                            'model {}.'.format(LOCAL_SERVERS[kind][0], spec))
        return _local_chat_model(kind, name, OpenAIProvider(base_url=srv[0], api_key=srv[1]))
    key = os.environ.get('SAKANA_API_KEY')
    if not key:
        #Worded like pydantic-ai's own, so _explain_and_exit's API-key branch
        #recognises it and names the variable.
        raise UserError('Set the `SAKANA_API_KEY` environment variable to use '
                        'the Sakana AI provider (model {}).'.format(spec))
    return OpenAIChatModel(name,
                           provider=OpenAIProvider(base_url=SAKANA_BASE_URL,
                                                   api_key=key),
                           settings=_budget())


def _build_agent(model):
    _need_pydantic_ai()   #also on the clai import path, which skips main()
    from pydantic_ai import Agent
    model = _resolve_model(model)
    url, token = _server_url()
    #Capabilities, not a wrapper around agent.run(): both entry points here
    #hand the agent to someone else's loop (to_cli_sync, and `clai web`, which
    #imports the module-level `agent` after this process has been replaced), so
    #only something attached to the agent itself sees every call.
    caps = (_install_usage_logging(str(getattr(model, 'model_name', model)))
            + kame_history_budget() + kame_model_identity() + kame_notebook_files())
    kwargs = {'capabilities': caps} if caps else {}
    if _max_tokens_setting():
        #Agent level, so it reaches whatever model the menu or clai puts in.
        kwargs['model_settings'] = {'max_tokens': _max_tokens_setting()}
    #retries=3, not pydantic-ai's 1: the budget is still spent by a tool call
    #whose arguments did not validate (a long script cut off by the token
    #limit is one), and one such slip used to end the run.  KAME's own tool
    #errors no longer spend it (see _toolset).
    return Agent(model, system_prompt=SYSTEM_PROMPT,
                 toolsets=[_toolset(url, token)], retries=3, **kwargs)


def kame_server():
    """(url, token) of the running KAME's MCP server, from ~/.kame_mcp_url."""
    return _server_url()


def kame_usage_logging(tag=None):
    """KAME's usage recorder, as Agent capabilities.

    One row per model request in ~/.kame_mcp_log/usage.jsonl -- calls,
    tokens, inference time, never text -- the same ledger the agent KAME
    ships writes, so a module of your own lands in it too.  `tag` keys the
    rows (`model_key`); KAME_USAGE_TAG overrides.  With KAME_USAGE_CONTENT
    set, each row's conversation also goes to content-<date>.jsonl.  [] when
    OpenTelemetry is absent, so `capabilities=[*kame_usage_logging(), ...]`
    is always valid."""
    return _install_usage_logging(tag or 'agent')


def kame_model_identity():
    """One line of instructions naming the model actually answering, as Agent
    capabilities: `capabilities=[*kame_model_identity()]`.

    A model asked what it is answers from its training, and a local one
    trained on other models' output names those: a Qwen served by Bionic
    called itself Claude in a KAME session, where who issued a motor write
    matters.  The line changes only with the model, so it costs no cache."""
    from pydantic_ai.capabilities import Capability

    def _who(ctx):
        name, host = _model_where(ctx.model)
        return ('The model answering in this conversation is `{}`{}.  If asked '
                'which model you are, say that; do not name another model or '
                'vendor.'.format(name, ', served from ' + host if host else ''))
    return [Capability(instructions=[_who])]


#Never read or written by the notebook-folder tools: what they read goes to the
#model's provider.  Every dot-entry, since settings and secrets are (a .env,
#.git) and notebooks and data are not, and key files.  In lower case, as the
#names are compared: ID.PEM is a key file too, and on macOS and Windows id.PEM
#opens id.pem.
_NB_PRIVATE = ('.*', '*.pem', '*.key', '*.p12')


def _notebook_dir():
    """The folder KAME's notebook serves, or None before one is launched.

    Looked up on every call: KAME may restart with another folder."""
    path = _own_info_file() or os.path.join(os.path.expanduser('~'), '.kame_kernel_connection.json')
    try:
        with open(path) as f:
            return json.load(f).get('notebook_dir') or None
    except (OSError, ValueError, AttributeError):
        return None


def kame_notebook_files():
    """List, read and write files in the KAME notebook's folder, as Agent
    capabilities: `capabilities=[*kame_notebook_files()]`.

    The notebooks and what they save (CSVs, scripts, figures) live there, and
    KAME's MCP tools reach it only through execute_code, which is Python with no
    bounds at all.  These three stay inside the folder and its subfolders (a
    symbolic link out included), are off altogether when that folder is the
    home directory or above it, never touch _NB_PRIVATE, replace an existing
    file only when
    asked, and leave .ipynb files to notebook_edit, which keeps an open
    notebook consistent.  There is no delete.  A refusal is returned as text,
    so it does not spend the run's retries."""
    import fnmatch
    from pydantic_ai.capabilities import Toolset
    from pydantic_ai.toolsets import FunctionToolset

    def private(name):
        return any(fnmatch.fnmatchcase(name.lower(), pat) for pat in _NB_PRIVATE)

    def resolve(path):
        root = _notebook_dir()
        if not root:
            raise ValueError("There is no notebook folder yet: KAME's Jupyter notebook "
                             "has not been launched in this session.")
        root = os.path.realpath(root)
        #A notebook opened in the home directory (or above it) would hand the
        #model the whole home -- ~/.kame_pyai.env with the API keys, ~/.ssh,
        #~/Library -- so then nothing is allowed; any other folder is, with
        #its subfolders.
        home = os.path.realpath(os.path.expanduser('~'))
        if root == home or home.startswith(root.rstrip(os.sep) + os.sep):
            raise ValueError('The notebook folder is {}, which is or contains the home '
                             'directory, so these tools are off.  Open the notebook in a '
                             'folder of its own to use them.'.format(root))
        target = os.path.realpath(os.path.join(root, path or '.'))
        if target != root and not target.startswith(root + os.sep):
            raise ValueError('{} is outside the notebook folder {}.'.format(path, root))
        if any(private(p) for p in os.path.relpath(target, root).split(os.sep) if p != '.'):
            raise ValueError('{} is not read or written by these tools.'.format(path))
        return root, target

    def list_notebook_folder(path: str = '.') -> str:
        """List a folder inside the KAME notebook's folder, where the notebooks and
        the files they save are.  `path` is relative to the notebook folder.  One
        entry per line: `name/` for a folder, otherwise the name and its size in
        bytes."""
        try:
            root, target = resolve(path)
        except ValueError as e:
            return str(e)
        if not os.path.isdir(target):
            return '{} is not a folder.'.format(path)
        try:
            names = sorted(os.listdir(target))
        except OSError as e:
            return 'Cannot list {}: {}.'.format(path, e.strerror)
        lines = []
        for name in names:
            if private(name):
                continue
            p = os.path.join(target, name)
            if os.path.isdir(p):
                lines.append(name + '/')
                continue
            try:
                lines.append('{}  {}'.format(name, os.path.getsize(p)))
            except OSError:     #a broken link, or gone since listdir()
                lines.append('{}  (cannot be read)'.format(name))
        return '\n'.join(lines[:1000]) or '(empty)'

    def read_notebook_file(path: str, max_chars: int = 50000) -> str:
        """Read a text file (a CSV, a script, a log) inside the KAME notebook's
        folder; `path` is relative to it.  Cut at `max_chars`.  For a notebook's
        cells use notebook_read."""
        try:
            root, target = resolve(path)
        except ValueError as e:
            return str(e)
        if not os.path.isfile(target):
            return '{} is not a file.'.format(path)
        try:
            size = os.path.getsize(target)
            with open(target, 'rb') as f:
                data = f.read(max_chars * 4 + 1)
        except OSError as e:
            return 'Cannot read {}: {}.'.format(path, e.strerror)
        if b'\0' in data[:8192]:
            return ('{} is a binary file ({} bytes); read it with execute_code if '
                    'you need it.'.format(path, size))
        text = data.decode('utf-8', errors='replace')
        if len(text) > max_chars or size > len(data):
            return text[:max_chars] + '\n[... cut at {} characters; the file is {} bytes]'.format(
                max_chars, size)
        return text

    def write_notebook_file(path: str, content: str, overwrite: bool = False) -> str:
        """Write a text file inside the KAME notebook's folder; `path` is relative
        to it, and missing folders are made.  An existing file is replaced only
        with overwrite=True.  Notebooks (.ipynb) are not written here: edit their
        cells with notebook_edit."""
        try:
            root, target = resolve(path)
        except ValueError as e:
            return str(e)
        if target.lower().endswith('.ipynb'):
            return ('Notebooks are not written here: edit their cells with '
                    'notebook_edit, which keeps an open notebook consistent.')
        if os.path.isdir(target):
            return '{} is a folder.'.format(path)
        if os.path.exists(target) and not overwrite:
            return '{} exists; pass overwrite=True to replace it.'.format(path)
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, 'w', encoding='utf-8') as f:
                f.write(content)
        except OSError as e:
            return 'Cannot write {}: {}.'.format(path, e.strerror)
        return 'Wrote {} ({} characters).'.format(os.path.relpath(target, root), len(content))

    return [Toolset(FunctionToolset([list_notebook_folder, read_notebook_file,
                                     write_notebook_file]))]


def kame_history_budget(max_tokens=None, keep_recent=6):
    """Keep the conversation under a token budget, as Agent capabilities.

    A chat that grew under a local model with a 256k window replays its whole
    history to the next model picked from the menu, and Anthropic answers
    "prompt is too long".  KAME's tool results are what grow it: a deep
    `tree`, a manual section, and every figure execute_code returned (an
    image is ~1.5k tokens and a local model may not even have looked at it).
    When the estimated total exceeds the budget (KAME_PYAI_HISTORY_TOKENS,
    default 150k, under every current provider's window), the OLDEST tool
    returns are cut to a one-line note and their images dropped, oldest
    first, until it fits; the last `keep_recent` messages are never touched,
    and every tool call keeps its return part.  Trimming happens only at the
    start of a run, and then every earlier thinking block is dropped: a
    provider that signs thinking against the preceding content (Anthropic)
    rejects a block whose prefix changed, so the two go together.

    It also undoes the one change the web UI's round trip makes to a history
    that can be undone.  The browser holds the conversation in the Vercel AI
    format, which has no retry part: a RetryPromptPart (a tool call that
    failed validation, or a tool that asked to be retried) comes back as a
    failed ToolReturnPart holding the text the model was shown, which a
    provider encodes differently (Anthropic: a list of text blocks, not a
    string).  The replayed history then no longer matches what was sent: the
    prompt cache misses from there on, every turn, and Claude refuses the
    thinking blocks after it.  That text ends with the suffix RetryPromptPart
    appends, which no tool result does, and a RetryPromptPart holding what
    precedes it renders the same bytes again.  Parallel tool calls come back
    split too: pydantic-ai's loader makes each call its own response with its
    return after it.  The browser marks each response as a step, which
    kame_web_plots() reads (_UI_STEPS), so the calls of one step go back into
    one response and their returns into one request.  A local server's prompt
    cache resumes only where the history is what it was sent, so a new message
    reread the whole conversation without this (80-100 s at 85k tokens).
    `capabilities=[*kame_history_budget()]`."""
    import dataclasses
    from pydantic_ai.capabilities import ProcessHistory
    from pydantic_ai.messages import (ModelRequest, ModelResponse, ToolReturnPart,
                                      UserPromptPart, SystemPromptPart, ThinkingPart,
                                      BinaryContent, RetryPromptPart, ToolCallPart)
    budget = int(max_tokens or os.environ.get('KAME_PYAI_HISTORY_TOKENS') or 150000)
    retry_suffix = '\n\nFix the errors and try again.'   # RetryPromptPart.model_response()

    def _restore_retries(messages):
        out = None
        for i, m in enumerate(messages):
            if not isinstance(m, ModelRequest):
                continue
            parts = [RetryPromptPart(content=p.content[:-len(retry_suffix)],
                                     tool_name=p.tool_name, tool_call_id=p.tool_call_id,
                                     timestamp=p.timestamp)
                     if (isinstance(p, ToolReturnPart)
                         and getattr(p, 'outcome', None) == 'failed'
                         and isinstance(p.content, str)
                         and p.content.endswith(retry_suffix)) else p
                     for p in m.parts]
            if any(a is not b for a, b in zip(parts, m.parts)):
                out = out or list(messages)
                out[i] = dataclasses.replace(m, parts=parts)
        return out or messages

    def _restore_steps(messages):
        steps = _UI_STEPS.get()
        if not steps:
            return messages
        returns = (ToolReturnPart, RetryPromptPart)
        out, i = list(messages), 0
        while i + 3 < len(out):
            call, back, more, more_back = out[i:i + 4]
            ids = [p.tool_call_id for p in getattr(call, 'parts', ()) if isinstance(p, ToolCallPart)]
            step = steps.get(ids[-1]) if ids else None
            if (step is not None and isinstance(call, ModelResponse)
                    and isinstance(back, ModelRequest) and isinstance(more, ModelResponse)
                    and isinstance(more_back, ModelRequest)
                    and more.parts and all(isinstance(p, ToolCallPart) and steps.get(p.tool_call_id) == step
                                           for p in more.parts)
                    and all(isinstance(p, returns) for p in back.parts + more_back.parts)):
                out[i] = dataclasses.replace(call, parts=[*call.parts, *more.parts])
                out[i + 1] = dataclasses.replace(back, parts=[*back.parts, *more_back.parts])
                del out[i + 2:i + 4]
                continue                                   # the step may hold a third call
            i += 1
        return out

    def _size(content):
        if isinstance(content, str):
            return len(content) // 4
        if isinstance(content, BinaryContent):
            return 1500
        if isinstance(content, (list, tuple)):
            return sum(_size(c) for c in content)
        return len(str(content)) // 4

    def _est(msg):
        return sum(_size(getattr(p, 'content', '')) for p in msg.parts)

    def _shrunk(part):
        """The part with its bulk replaced by a note; None if nothing to cut."""
        c = part.content
        n = _size(c)
        if n < 200:
            return None
        kind = 'result' if isinstance(part, ToolReturnPart) else 'attachment'
        images = sum(1 for x in (c if isinstance(c, (list, tuple)) else [c])
                     if isinstance(x, BinaryContent))
        note = '[earlier {} trimmed to fit the context window: ~{} tokens{}]'.format(
            kind, n, ' and {} image(s)'.format(images) if images else '')
        return dataclasses.replace(part, content=note)

    def processor(messages):
        messages = _restore_retries(_restore_steps(messages))
        total = sum(_est(m) for m in messages)
        if total <= budget:
            return messages
        # Only at the start of a run -- the last message is the user's new
        # prompt, no tool loop is in flight.  Anthropic signs every thinking
        # block against everything that precedes it: a prefix changed
        # mid-run invalidates the block the loop must hand back ("Invalid
        # signature in thinking block ... content that preceded this block
        # is missing"), and that is exactly what a first version of this did.
        last = messages[-1]
        if not (isinstance(last, ModelRequest)
                and all(isinstance(p, (UserPromptPart, SystemPromptPart)) for p in last.parts)):
            return messages
        out = list(messages)
        cutoff = max(0, len(out) - keep_recent)
        for i in range(cutoff):
            m = out[i]
            if not isinstance(m, ModelRequest):
                continue
            parts, changed = [], False
            for part in m.parts:
                new = _shrunk(part) if isinstance(part, (ToolReturnPart, UserPromptPart)) else None
                if new is not None:
                    total -= _size(part.content) - _size(new.content)
                    part, changed = new, True
                parts.append(part)
            if changed:
                out[i] = dataclasses.replace(m, parts=parts)
            if total <= budget:
                break
        # The prefix has changed, so every signed thinking block in the
        # history is now bound to a conversation that no longer exists.  They
        # all belong to finished turns (see above), which a provider lets you
        # omit; dropping them is what keeps the trimmed history sendable.
        for i, m in enumerate(out):
            if isinstance(m, ModelResponse) and any(isinstance(p, ThinkingPart) for p in m.parts):
                kept = [p for p in m.parts if not isinstance(p, ThinkingPart)]
                out[i] = dataclasses.replace(m, parts=kept)
        return out

    return [ProcessHistory(processor)]


def kame_plot_dir():
    """Where KAME's MCP server saves every figure a tool call produced:
    <KAME_MCP_LOG_DIR or ~/.kame_mcp_log>/plots, created if absent."""
    d = os.path.join(USAGE_LOG_DIR, 'plots')
    os.makedirs(d, exist_ok=True)
    return d


def kame_web_plots(app, url_path='/plots'):
    """Serve KAME's saved figures from an `agent.to_web()` app; returns app.

    The chat UI renders images the model GENERATES, not images a tool
    returns, so a plot from execute_code never appears there on its own.
    KAME's server also writes each one under kame_plot_dir() and names it in
    the tool output; mounted here, `![figure](/plots/<name>.png)` in a reply
    shows it inline -- a relative URL, so the port the UI happens to be on
    does not matter.  FIGURE_INSTRUCTIONS tells the model to write that.

    It also reads what pydantic-ai's backend leaves out of each chat request
    (_ChatUiMiddleware): the chat UI's Effort menu, for a local model's
    thinking level, and the steps of the history, so kame_history_budget()
    puts a response's tool calls back together."""
    from starlette.staticfiles import StaticFiles
    app.mount(url_path, StaticFiles(directory=kame_plot_dir()), name='kame-plots')
    app.add_middleware(_ChatUiMiddleware)
    return app


#Append to an agent's instructions when its web app calls kame_web_plots().
FIGURE_INSTRUCTIONS = (
    "When a KAME tool result contains '[figure saved: ... URL path /plots/<name>]', "
    "show that figure to the user by writing ![figure](/plots/<name>) on its own "
    "line in your reply; the web UI renders it inline. Do not describe a plot "
    "you could show."
)


def kame_toolset():
    """KAME's MCP server as a toolset: `Agent(model, toolsets=[kame_toolset()])`."""
    return _toolset(*_server_url())


def kame_mcp(**kwargs):
    """KAME's MCP server as a capability: `Agent(model, capabilities=[kame_mcp()])`.

    Nothing to hard-code: the URL and token come from the file KAME writes at
    each notebook launch, so the same module works on every machine KAME runs
    on.  Extra keyword arguments go to pydantic_ai.capabilities.MCP
    (allowed_tools=..., description=..., ...)."""
    from pydantic_ai.capabilities import MCP
    url, token = _server_url()
    #The toolset is built here and handed in as local=, so it carries what
    #_toolset() sets: the safety instructions, a Bearer header (not
    #authorization_token=, which pydantic-ai copies into the header verbatim
    #and KAME's server answers with 401), and tool errors that inform the
    #model instead of spending its retry budget.
    kwargs.setdefault('local', _toolset(url, token))
    return MCP(url, **kwargs)


def _check():
    """Connect and report — verifies URL, token and the MCP handshake."""
    import asyncio

    async def run():
        url, token = _server_url()
        ts = _toolset(url, token)
        async with ts:
            print("connected:", url)
            instr = getattr(ts, 'instructions', None)
            if instr:
                print("instructions: {} chars ({!r}...)".format(
                    len(instr), instr[:48]))
            for attr in ('list_tools', 'get_tools', 'tools'):
                try:
                    got = getattr(ts, attr)
                    got = await got() if callable(got) else got
                    names = [getattr(t, 'name', t) for t in
                             (got.values() if isinstance(got, dict) else got)]
                    print("tools ({}): {}".format(
                        len(names), ", ".join(str(n) for n in names)))
                    break
                except Exception:
                    continue
            else:
                print("tools: (roster API not found in this pydantic-ai; "
                      "the handshake above already proves the connection)")
    asyncio.run(run())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--model', default=os.environ.get(
        'KAME_PYAI_MODEL', os.environ.get('PYDANTIC_AI_MODEL', '')))
    p.add_argument('--web', action='store_true',
                   help="serve the web UI (with KAME's figures at /plots) "
                        "instead of the REPL")
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=0,
                   help="web UI port (default: a free one, printed)")
    p.add_argument('--check', action='store_true',
                   help="connect to the MCP server, list tools, exit")
    args = p.parse_args()
    #First, because every other message presumes it: `clai` needs it in this
    #same interpreter too, and its own import error names no interpreter.
    _need_pydantic_ai()

    if args.check:
        try:
            return _check()
        except Exception as e:
            _explain_and_exit(e)

    if args.web:
        if args.model:
            os.environ['KAME_PYAI_MODEL'] = args.model
        try:
            import uvicorn
        except ImportError:
            uvicorn = None
        if uvicorn is not None:
            #Our own app, so /plots is served and figures show inline.
            port = args.port
            if not port:
                import socket
                with socket.socket() as sk:
                    sk.bind((args.host, 0))
                    port = sk.getsockname()[1]
            app = __getattr__('app')
            print("KAME Pydantic AI web UI: http://{}:{}/  (figures at /plots)"
                  .format(args.host, port), flush=True)
            uvicorn.run(app, host=args.host, port=port, log_level='warning')
            return
        # No uvicorn: `clai web --agent module:variable` serves the agent
        # through clai's own app -- the chat works, figures do not show.
        print("uvicorn is not installed next to {}, so the web UI comes from "
              "`clai web`; it cannot show figures.  For that:\n"
              "    uv pip install --python {} uvicorn".format(
                  _tilde(sys.executable), _tilde(sys.executable)),
              file=sys.stderr, flush=True)
        import shutil
        clai = (os.path.join(os.path.dirname(sys.executable), 'clai')
                if os.path.isfile(os.path.join(
                    os.path.dirname(sys.executable), 'clai'))
                else shutil.which('clai'))
        if not clai:
            #Name the interpreter: this is looked for NEXT TO sys.executable
            #before PATH, so "not found" is about that environment, not about
            #PATH -- and a uv-created venv has no pip in it at all, which made
            #the old "pip install clai" advice fail on its own terms.
            sys.exit(
                "`clai` not found in {}\n"
                "Install it into that environment -- for a uv project:\n"
                "    uv sync            (if clai is in its pyproject)\n"
                "    uv pip install --python {} clai\n"
                "or, for a pip venv:  {} -m pip install clai\n"
                "Otherwise run without --web.".format(
                    os.path.dirname(sys.executable), sys.executable,
                    sys.executable))
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(
            (os.path.dirname(os.path.abspath(__file__)),
             env.get('PYTHONPATH', '')))
        if args.model:
            env['KAME_PYAI_MODEL'] = args.model
        cmd = [clai, 'web', '--agent', 'kame_pydantic_ai:agent']
        import re
        for m in [x for x in re.split(r'[,\s]+', args.model or '') if x]:
            cmd += ['-m', m]   #several fill the menu; the first is the default
        os.execve(cmd[0], cmd, env)

    if not args.model:
        picked = kame_default_model()
        if picked is not None:
            print("No model named; using {} (the first that your keys reach -- "
                  "set KAME_PYAI_MODEL in {} to choose)".format(
                      picked.model_name, _tilde(SETTINGS_FILE)), flush=True)
            try:
                _build_agent(picked).to_cli_sync(prog_name='kame')
            except KeyboardInterrupt:
                pass
            except Exception as e:
                _explain_and_exit(e)
            return
        sys.exit(
            "No model given, and no API key found to pick one with.  Put a key "
            "line, or a model line, in\n"
            "  {}\n"
            "    KAME_PYAI_MODEL=anthropic:claude-opus-5-5        (needs "
            "ANTHROPIC_API_KEY)\n"
            "    KAME_PYAI_MODEL=openai:gpt-6.1-sol               (needs "
            "OPENAI_API_KEY)\n"
            "    KAME_PYAI_MODEL=google:gemini-4-argon            (needs "
            "GOOGLE_API_KEY)\n"
            "    KAME_PYAI_MODEL=sakana:fugu                      (needs "
            "SAKANA_API_KEY)\n"
            "    KAME_PYAI_MODEL=bionic:<model id>                (a model Bionic "
            "serves, on the port it reports; ollama: on 11434)\n"
            "and the key on its own line in the same file; or pass --model.\n"
            "With `clai` installed next to this interpreter, KAME launches that "
            "instead and\nits default (openai:gpt-5) applies when nothing is "
            "set.".format(_settings_hint()))
    try:
        _build_agent(_first_model(args.model)).to_cli_sync(prog_name='kame')
    except KeyboardInterrupt:
        pass
    except Exception as e:
        _explain_and_exit(e)


def _served_models(base_url, key, timeout=5, quiet=False):
    """Model ids an OpenAI-compatible server lists, [] if it cannot be asked."""
    import urllib.request
    try:
        req = urllib.request.Request(base_url.rstrip('/') + '/models',
                                     headers={'Authorization': 'Bearer ' + key})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return [m['id'] for m in json.load(r).get('data', [])]
    except Exception as e:
        if not quiet:
            print('kame_pydantic_ai: could not list models at {}: {}'.format(base_url, e),
                  file=sys.stderr)
        return []


def _anthropic_models(key, timeout=5):
    """The newest Opus, Fable and Sonnet from Anthropic's model list, in that
    order: Opus is the default, Fable the most capable and dearest (2.5x
    Opus).  A static list when the list cannot be fetched."""
    import urllib.request
    try:
        req = urllib.request.Request(
            'https://api.anthropic.com/v1/models?limit=100',
            headers={'x-api-key': key, 'anthropic-version': '2023-06-01'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r).get('data', [])
        picked = []
        for family in ('opus', 'fable', 'sonnet'):
            cands = sorted((m for m in data if family in m.get('id', '')),
                           key=lambda m: m.get('created_at', ''), reverse=True)
            if cands:
                picked.append(cands[0]['id'])
        if picked:
            return picked
    except Exception as e:
        print('kame_pydantic_ai: could not list Anthropic models: {}'.format(e),
              file=sys.stderr)
    return ['claude-opus-5-5', 'claude-fable-5-1', 'claude-sonnet-5-5']


def _google_models(key, timeout=5):
    """The chat models of Google's two newest Gemini versions (gemini-4-argon
    and the 3.8 line, as of 2026-10), from the Gemini API's own list; a static
    entry when the list cannot be fetched."""
    import re
    import urllib.request
    try:
        req = urllib.request.Request(
            'https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000',
            headers={'x-goog-api-key': key})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r).get('models', [])
        names = [m.get('name', '').split('/', 1)[-1] for m in data
                 if 'generateContent' in (m.get('supportedGenerationMethods') or [])]

        def ver(x):
            m = re.match(r'gemini-(\d+(?:\.\d+)?)(?:-|$)', x)
            return tuple(int(n) for n in m.group(1).split('.')) if m else None
        #Chat models only, and no dated snapshot of a model already listed.
        chat = [x for x in names if ver(x) and not re.search(
            r'image|tts|live|audio|embedding|aqa|robotics|computer-use|lite|nano'
            r'|-\d\d-\d\d', x)]
        vers = sorted({ver(x) for x in chat}, reverse=True)[:2]
        picked = sorted(sorted(x for x in chat if ver(x) in vers), key=ver, reverse=True)
        if picked:
            return picked
    except Exception as e:
        print('kame_pydantic_ai: could not list Google models: {}'.format(e),
              file=sys.stderr)
    return ['gemini-4-argon']


def kame_models():
    """{label: Model} for every provider whose key is present -- the menu a
    web UI offers and the pool a CLI picks its default from.  First entry is
    the preferred default.

    Each OpenAI-compatible server is asked for its list at start-up, so a
    model published after this file was written appears without an edit:
    OpenAI's two newest gpt-N families (chat variants only), every fugu /
    namazu Sakana serves, Anthropic's newest Opus, Fable and Sonnet, Google's
    two newest Gemini versions (GOOGLE_API_KEY or GEMINI_API_KEY), and every
    chat model of a local server that answers -- Bionic on the port it reports
    (1234 by default), Ollama on 11434,
    KAME_PYAI_LOCAL_URL -- alongside the cloud entries, since the local
    prefixes carry their own addresses and OPENAI_* stays OpenAI's.
    A server that cannot be asked falls back to a short static list.  The
    model KAME_PYAI_MODEL names first is put first, and added when no list
    carried it -- a list that timed out must not hand the session to another
    provider."""
    import re
    from pydantic_ai.models import infer_model
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider
    out = {}
    if os.environ.get('OPENAI_API_KEY'):
        key = os.environ['OPENAI_API_KEY']
        openai = OpenAIProvider(api_key=key)
        served = _served_models('https://api.openai.com/v1', key)
        def ver(x):
            #(6, 1) for gpt-6.1-sol.  Not a float: 6.10 would read as 6.1
            #and sort below 6.9.
            m = re.match(r'gpt-(\d+(?:\.\d+)?)(?:-|$)', x)
            return tuple(int(n) for n in m.group(1).split('.')) if m else None
        vers = sorted({ver(x) for x in served} - {None}, reverse=True)[:2]
        #Newest version first; by name within one (the sort is stable).
        fam = sorted(sorted(x for x in served if ver(x) in vers and not re.search(
                         r'realtime|audio|transcribe|tts|image|search|codex|mini|nano', x)),
                     key=ver, reverse=True)
        for mid in fam or ['gpt-6.1-sol']:
            out['OpenAI ' + mid] = OpenAIResponsesModel(mid, provider=openai, settings=_budget())
    if os.environ.get('SAKANA_API_KEY'):
        key = os.environ['SAKANA_API_KEY']
        sakana = OpenAIProvider(base_url=SAKANA_BASE_URL, api_key=key)
        served = _served_models(SAKANA_BASE_URL, key)
        fugu = sorted((m for m in served if 'fugu' in m or 'namazu' in m),
                      key=lambda m: [int(t) if t.isdigit() else t
                                     for t in re.split(r'(\d+)', m)]) or ['fugu']
        # Newest fugu-ultra first, so it is the default when OpenAI is absent.
        ultra = [m for m in fugu if re.match(r'fugu-ultra-v', m)]
        for mid in (ultra[-1:] + [m for m in fugu if m not in ultra[-1:]]):
            out['Sakana ' + mid] = OpenAIChatModel(mid, provider=sakana, settings=_budget())
    if os.environ.get('ANTHROPIC_API_KEY'):
        # Asked as well: Anthropic's list carries created_at, so the newest
        # Opus and the newest Sonnet are taken, whatever their numbers are.
        for mid in _anthropic_models(os.environ['ANTHROPIC_API_KEY']):
            out['Anthropic ' + mid] = _resolve_model('anthropic:' + mid)
    google_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
    if google_key:
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider
        google = GoogleProvider(api_key=google_key)
        for mid in _google_models(google_key):
            out['Google ' + mid] = GoogleModel(mid, provider=google, settings=_budget())
    # Local servers: Bionic and Ollama at their default ports, plus whatever
    # KAME_PYAI_LOCAL_URL names.  Probed briefly; one that is not running
    # simply contributes nothing, so this costs a refused connection at most.
    for kind in LOCAL_SERVERS:
        srv = _local_server(kind)
        if not srv:
            continue
        prov = OpenAIProvider(base_url=srv[0], api_key=srv[1])
        served = _served_models(srv[0], srv[1], timeout=1.5, quiet=True)
        if kind == 'bionic' and not served and _bionic_cli():
            #Bionic (LM Studio's engine and CLI) is installed, but its server
            #-- not the app -- is what lists the models, and it starts only
            #when asked.  Bionic's own setting starts it with the app.
            print('kame_pydantic_ai: Bionic is installed, but its server is not '
                  'answering at {}, so its models are not in the menu.  Start it '
                  'in Bionic (its server settings can also start it whenever '
                  'Bionic launches), or: {} server start'.format(
                      srv[0], _tilde(_bionic_cli())), file=sys.stderr)
        if kind == 'ollama' and not served:
            # Ollama lists pulled models on its OpenAI-compatible /v1/models;
            # older builds only on the native /api/tags (name = "qwen3:32b").
            import urllib.request
            try:
                with urllib.request.urlopen(srv[0].rstrip('/').rsplit('/v1', 1)[0]
                                            + '/api/tags', timeout=1.5) as r:
                    served = [m['name'] for m in json.load(r).get('models', [])]
            except Exception:
                served = []
        for mid in served:
            if 'embed' not in mid:
                out[kind.capitalize() + ' ' + mid] = _local_chat_model(kind, mid, prov)
    spec = (os.environ.get('KAME_PYAI_MODEL') or '').split(',')[0].strip()
    want = spec.split(':', 1)[-1]          # ollama:qwen3:32b -> qwen3:32b
    label = next((x for x in out if want and x.endswith(' ' + want)), None)
    if label:
        out = {label: out.pop(label), **out}
    elif ':' in spec:
        try:
            m = _resolve_model(spec)
            out = {spec: infer_model(m) if isinstance(m, str) else m, **out}
        except Exception as e:
            print('kame_pydantic_ai: KAME_PYAI_MODEL={} left out of the menu: {}'
                  .format(spec, e), file=sys.stderr)
    return out


def kame_default_model():
    """The model the CLI binds when KAME_PYAI_MODEL names none: the first
    entry of kame_models(), or None when no key is present."""
    return next(iter(kame_models().values()), None)


def _model_key(m):
    """What makes two menu entries the same model, whatever their labels."""
    return (getattr(m, 'system', None), getattr(m, 'model_name', None),
            getattr(m, 'base_url', None))


def _web_models():
    """The web UI's model menu, as {label: Model}: the models KAME_PYAI_MODEL
    names, in its order and first, then everything else the present keys and
    the local servers reach (kame_models()) -- so a Bionic or Ollama model is
    in the menu even when a cloud model is the default.  The named ones are
    resolved here rather than handed to the UI as strings, so that `sakana:`
    works and a named model whose key is missing fails at start-up with the
    API-key explanation.  Unset, the menu is kame_models() alone, so a key is
    enough to start chatting."""
    import re
    from pydantic_ai.models import infer_model
    spec = os.environ.get('KAME_PYAI_MODEL') or os.environ.get('PYDANTIC_AI_MODEL') or ''
    out = {}
    for name in [x for x in re.split(r'[,\s]+', spec) if x]:
        m = _resolve_model(name)
        out[name] = m if not isinstance(m, str) else infer_model(m)
    named = {_model_key(m) for m in out.values()}
    for label, m in kame_models().items():
        if _model_key(m) not in named:
            out[label] = m
    return out


def _build_app():
    """This module's web app: the chat UI on the agent, KAME's figures at /plots.

    `clai web -a kame_pydantic_ai:agent` builds an app of its own that nothing
    can mount on, so a figure execute_code produced never appeared there.
    Serving our own app is what lets kame_web_plots() apply to the agent KAME
    ships, not only to a user's module."""
    models = _web_models()
    if not models:
        sys.exit(
            "No model for the web UI: no KAME_PYAI_MODEL line and no API key "
            "to build a menu from.  Put one line in\n  {}\n"
            "    ANTHROPIC_API_KEY=...   (or OPENAI_API_KEY / SAKANA_API_KEY; "
            "the menu is then what that key reaches)\n"
            "or name models outright: KAME_PYAI_MODEL=anthropic:claude-opus-5-5, "
            "...".format(_settings_hint()))
    first = next(iter(models.values()))
    agent = _build_agent(None)
    agent.model = first
    return kame_web_plots(agent.to_web(models=models,
                                       instructions=FIGURE_INSTRUCTIONS))


def __getattr__(name):
    # `agent` is what `clai [web] --agent kame_pydantic_ai:agent` asks for;
    # `app` is what `uvicorn kame_pydantic_ai:app` asks for.
    # Built on first access (PEP 562) rather than at import, so that a user's
    # own module can `from kame_pydantic_ai import kame_mcp` without this one
    # also building an agent -- and needing ~/.kame_mcp_url -- as a side
    # effect.  clai's load_agent() swallows ordinary exceptions from the import
    # (pydantic's ImportString turns them into a ValidationError, and it
    # returns None), which would leave the user with a generic "could not
    # load" line; a SystemExit passes through, so every failure becomes one,
    # explained where it can be, with the traceback where it cannot.
    if name not in ('agent', 'app'):
        raise AttributeError(name)
    try:
        g = globals()
        if name == 'agent':
            g['agent'] = _build_agent(_first_model(
                os.environ.get('KAME_PYAI_MODEL')
                or os.environ.get('PYDANTIC_AI_MODEL')) or kame_default_model())
        else:
            g['app'] = _build_app()
        return g[name]
    except SystemExit:
        raise
    except Exception as e:
        try:
            _explain_and_exit(e)
        except SystemExit:
            raise
        except Exception:
            import traceback
            sys.exit(traceback.format_exc())


if __name__ == '__main__':
    main()
