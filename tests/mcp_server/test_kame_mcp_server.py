#!/usr/bin/env python3
"""Regression tests for kame_mcp_server.py, with the kernel faked.

No KAME, no Jupyter: `_get_client` is replaced by a scripted client that
answers each execution the way IPython's iopub would, so the server's own
logic -- path handling, job ids, stop semantics, output unwrapping -- is
pinned without hardware.  Needs an interpreter that can import `mcp`:

    KAME_MCP_LOG_DIR=/tmp/x <venv>/bin/python -m unittest tests/mcp_server/test_kame_mcp_server.py
"""
import base64
import json
import os
import queue
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="kame-mcp-test-")
os.environ["KAME_MCP_LOG_DIR"] = _TMP          # before import: _LOG_DIR is read then
os.environ["KAME_MCP_NO_LOG"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kame" / "script"))
import kame_mcp_server as m  # noqa: E402
_real_get_client = m._get_client   # use() replaces it; MatplotlibSetup needs the real one


class FakeKernel:
    """Answers one execution with the given iopub messages.

    `reply(code)` returns a list of (msg_type, content) or raises to model a
    kernel that does not answer.  Records every code string it was sent."""
    def __init__(self, reply):
        self.reply, self.sent, self.msgs = reply, [], []

    def execute(self, code):
        self.sent.append(code)
        items = self.reply(code)
        self.msgs = [{"parent_header": {"msg_id": "m"}, "msg_type": t, "content": c}
                     for t, c in items]
        self.msgs.append({"parent_header": {"msg_id": "m"}, "msg_type": "status",
                          "content": {"execution_state": "idle"}})
        return "m"

    def get_iopub_msg(self, timeout=None):
        if not self.msgs:
            raise queue.Empty
        return self.msgs.pop(0)


def result(text_plain):
    return ("execute_result", {"data": {"text/plain": text_plain}})


def stream(text):
    return ("stream", {"text": text})


def error(ename, evalue):
    return ("error", {"ename": ename, "evalue": evalue, "traceback": []})


def use(kernel):
    m._get_client = lambda: kernel
    return kernel


class ExecuteText(unittest.TestCase):
    def test_single_string_literal_is_unwrapped(self):
        use(FakeKernel(lambda c: [result(repr("PID: 1\nDrivers (0):"))]))
        self.assertEqual(m._execute_text("x"), "PID: 1\nDrivers (0):")

    def test_json_string_comes_back_parseable(self):
        use(FakeKernel(lambda c: [result(repr('{"job_id": "_mcp_1"}'))]))
        self.assertEqual(json.loads(m._execute_text("x"))["job_id"], "_mcp_1")

    def test_mixed_output_is_left_alone(self):
        use(FakeKernel(lambda c: [stream("hello\n"), result("'x'")]))
        self.assertEqual(m._execute_text("x"), "hello\n\n'x'")   # joined with a newline, as before

    def test_non_string_repr_and_errors_are_left_alone(self):
        use(FakeKernel(lambda c: [result("42")]))
        self.assertEqual(m._execute_text("x"), "42")
        use(FakeKernel(lambda c: [error("ValueError", "bad")]))
        self.assertTrue(m._execute_text("x").startswith("ERROR: ValueError: bad"))

    def test_quote_shaped_but_not_a_literal_is_left_alone(self):
        use(FakeKernel(lambda c: [result("'unterminated")]))
        self.assertEqual(m._execute_text("x"), "'unterminated")


class Tree(unittest.TestCase):
    INJECT = 'NoSuchNode"] or int("x") or Root()["Drivers'

    def test_path_elements_reach_the_kernel_as_a_list_literal_only(self):
        k = use(FakeKernel(lambda c: [result(repr("a (T)"))]))
        m.tree(self.INJECT)
        code = k.sent[-1]
        self.assertIn(repr([self.INJECT]), code)      # as data ...
        self.assertNotIn('["NoSuchNode"]', code)      # ... never as source
        self.assertNotIn('int("x") or Root()', code.replace(repr([self.INJECT]), ""))

    def test_quote_in_a_name_is_just_a_name(self):
        k = use(FakeKernel(lambda c: [result(repr("ok"))]))
        m.tree('Drivers/He said "hi"')
        self.assertIn(repr(["Drivers", 'He said "hi"']), k.sent[-1])

    def test_missing_path_is_an_error_not_a_traceback_in_the_body(self):
        use(FakeKernel(lambda c: [result(repr(m._NOT_FOUND + "Drivers/Nope"))]))
        with self.assertRaises(ValueError) as cm:
            m.tree("Drivers/Nope")
        self.assertIn("Drivers/Nope", str(cm.exception))

    def test_empty_node_is_said_not_blank(self):
        use(FakeKernel(lambda c: [result(repr(""))]))
        self.assertEqual(m.tree("Drivers"), "(Drivers has no child nodes)")

    def test_dot_segments_are_refused(self):
        with self.assertRaises(ValueError):
            m.tree("../x")


class JobIds(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(m._check_job_id("_mcp_1712345678901"), "_mcp_1712345678901")
        for bad in ("../../etc/passwd", "'_mcp_1'", "_mcp_", "x_mcp_1", "", "_mcp_1/../x"):
            with self.assertRaises(ValueError, msg=bad):
                m._check_job_id(bad)

    def test_files_never_leave_the_job_dir(self):
        with self.assertRaises(ValueError):
            m._job_file("../canary")
        with self.assertRaises(ValueError):
            m._job_stopfile("../canary")
        self.assertEqual(m._job_file("_mcp_5").parent, m._JOB_DIR)

    def test_new_ids_are_distinct_even_within_a_millisecond(self):
        ids = {m._new_job_id() for _ in range(50)}
        self.assertEqual(len(ids), 50)
        self.assertTrue(all(m._JOB_ID_RE.match(i) for i in ids))

    def test_get_result_rejects_a_bad_id_before_touching_anything(self):
        k = use(FakeKernel(lambda c: [result("'x'")]))
        with self.assertRaises(ValueError):
            m.get_result("../canary")
        self.assertEqual(k.sent, [])


class StopJob(unittest.TestCase):
    def setUp(self):
        for f in m._JOB_DIR.glob("*") if m._JOB_DIR.exists() else []:
            f.unlink()

    def test_running_job_is_flagged_and_marker_written(self):
        use(FakeKernel(lambda c: [result(repr(json.dumps(
            {"status": "running", "stop_requested": True})))]))
        r = json.loads(m.stop_job("_mcp_1"))
        self.assertTrue(r["stop_requested"])
        self.assertTrue(m._job_stopfile("_mcp_1").exists())

    def test_unknown_job_is_not_a_success(self):
        use(FakeKernel(lambda c: [result(repr(json.dumps({"status": "unknown"})))]))
        r = json.loads(m.stop_job("_mcp_2"))
        self.assertFalse(r["stop_requested"])
        self.assertEqual(r["status"], "unknown")
        self.assertFalse(m._job_stopfile("_mcp_2").exists(), "no marker for a job that does not exist")

    def test_finished_job_is_reported_finished(self):
        use(FakeKernel(lambda c: [result(repr(json.dumps(
            {"status": "done", "stop_requested": False, "note": "already finished; nothing to stop"})))]))
        r = json.loads(m.stop_job("_mcp_3"))
        self.assertFalse(r["stop_requested"])
        self.assertEqual(r["status"], "done")
        self.assertFalse(m._job_stopfile("_mcp_3").exists())

    def test_silent_kernel_with_marker_is_a_request_via_marker(self):
        def dead(code):
            raise RuntimeError("kernel wedged")
        use(FakeKernel(dead))
        r = json.loads(m.stop_job("_mcp_4"))
        self.assertTrue(r["stop_requested"])
        self.assertEqual(r["via"], "stop marker on disk")
        self.assertTrue(m._job_stopfile("_mcp_4").exists())

    def test_silent_kernel_and_no_marker_is_an_error(self):
        def dead(code):
            raise RuntimeError("kernel wedged")
        use(FakeKernel(dead))
        saved = m._JOB_DIR
        blocker = Path(_TMP) / "not-a-dir"
        blocker.write_text("x")
        m._JOB_DIR = blocker                       # mkdir/write must fail here
        try:
            with self.assertRaises(RuntimeError) as cm:
                m.stop_job("_mcp_5")
            self.assertIn("could not be written", str(cm.exception))
        finally:
            m._JOB_DIR = saved

    def test_unknown_in_kernel_but_state_on_disk_returns_that_state(self):
        m._JOB_DIR.mkdir(parents=True, exist_ok=True)
        m._job_file("_mcp_6").write_text(json.dumps({"status": "done", "progress": "60/60"}))
        use(FakeKernel(lambda c: [result(repr(json.dumps({"status": "unknown"})))]))
        r = json.loads(m.stop_job("_mcp_6"))
        self.assertEqual((r["status"], r["stop_requested"], r["progress"]), ("done", False, "60/60"))


class AsyncJobPriority(unittest.TestCase):
    """execute_code_async's worker is a new OS thread, which the connect-time
    SCRIPTING lock does not reach (STM priority is per thread): it has to lock
    itself before the job's code runs, and still run on a build without the
    binding."""
    @staticmethod
    def fake_kame(with_priority=True):
        k = types.ModuleType("kame")
        if not with_priority:
            return k
        class Priority:
            NORMAL, LOWEST, UI_DEFERRABLE, SCRIPTING = 0, 1, 2, 4
        tls = threading.local()
        def get():
            return getattr(tls, "p", Priority.NORMAL)   # a new thread starts at NORMAL
        def set_(p):
            if get() == Priority.SCRIPTING and p != Priority.SCRIPTING:
                raise RuntimeError("Priority::SCRIPTING is sticky")
            tls.p = p
        k.Priority, k.getCurrentPriorityMode, k.setCurrentPriorityMode = Priority, get, set_
        return k

    def run_job(self, kame_mod, code):
        ns = {}
        def kernel(src):
            exec(src, ns)
            return [result(repr(src.rstrip().splitlines()[-1]))]
        saved = sys.modules.get("kame")
        sys.modules["kame"] = kame_mod
        try:
            use(FakeKernel(kernel))
            before = set(threading.enumerate())
            m.execute_code_async(code)
            # Join, do not poll the status: the worker sets "error" a line
            # after "status", and publishes to the job dir after that.
            for t in set(threading.enumerate()) - before:
                t.join(5)
            job = next(iter(ns["_mcp_jobs"].values()))
        finally:
            if saved is None:
                sys.modules.pop("kame", None)
            else:
                sys.modules["kame"] = saved
        return ns, job

    def test_job_runs_at_scripting(self):
        ns, job = self.run_job(self.fake_kame(),
                               "import kame as _k\nseen = _k.getCurrentPriorityMode()")
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(ns["seen"], 4)

    def test_job_cannot_leave_scripting(self):
        ns, job = self.run_job(self.fake_kame(),
                               "import kame as _k\n_k.setCurrentPriorityMode(_k.Priority.NORMAL)")
        self.assertEqual(job["status"], "error")
        self.assertIn("sticky", job["error"])

    def test_build_without_the_binding_still_runs_the_job(self):
        ns, job = self.run_job(self.fake_kame(with_priority=False), "seen = 'ran'")
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(ns["seen"], "ran")


class NotebookStatus(unittest.TestCase):
    def test_no_sessions_is_a_sentence_with_candidates(self):
        saved = (m._nb_api, m._start_activity_watcher)
        m._start_activity_watcher = lambda: None
        m._nb_api = lambda path, method="GET", body=None: (
            [] if path in ("/api/sessions", "/api/kernels")
            else {"content": [{"type": "notebook", "path": "KAME_notebook.ipynb"},
                              {"type": "file", "path": "notes.txt"}]})
        try:
            out = m.notebook_status()
        finally:
            m._nb_api, m._start_activity_watcher = saved
        self.assertIn("No notebook sessions", out)
        self.assertIn("KAME_notebook.ipynb", out)
        self.assertNotIn("notes.txt", out)
        self.assertNotIn("state above", out)


class ClientName(unittest.TestCase):
    """Every log row names the client from its MCP initialize.  mcp 2.x hands
    a tool the request only as a Context argument, so _logged declares one; it
    must reach the log, and stay out of the schema and out of the tool."""

    def test_context_parameter_is_declared_and_kept_from_the_tool(self):
        if m._MCPContext is None:
            self.skipTest("this mcp has no Context type")
        import typing
        seen = {}

        @m._logged
        def probe(x: int = 0) -> str:
            seen["x"] = x
            return "ok"
        self.assertIs(typing.get_type_hints(probe)[m._CTX_ARG], m._MCPContext)
        self.assertEqual(probe(x=3, **{m._CTX_ARG: None}), "ok")
        self.assertEqual(seen, {"x": 3})

    def test_name_and_version_from_either_mcp_line(self):
        info = lambda n, v: types.SimpleNamespace(name=n, version=v)
        one = types.SimpleNamespace(clientInfo=info("claude-code", "2.1"))   # 1.x
        two = types.SimpleNamespace(client_info=info("codex", "0.9"))        # 2.x
        for params, want in ((one, {"name": "claude-code", "version": "2.1"}),
                             (two, {"name": "codex", "version": "0.9"})):
            ctx = types.SimpleNamespace(session=types.SimpleNamespace(client_params=params))
            self.assertEqual(m._client_info(ctx), want)

    def test_outside_a_request_there_is_no_client(self):
        self.assertIsNone(m._client_info())

    def test_the_schema_does_not_offer_the_context(self):
        import asyncio
        lister = getattr(m.server, "list_tools", None)
        if lister is None:
            self.skipTest("this mcp has no server.list_tools()")
        tools = {t.name: t for t in asyncio.run(lister())}
        schema = getattr(tools["kame_api"], "inputSchema", None) or tools["kame_api"].input_schema
        self.assertEqual(sorted(schema.get("properties", {})), ["topic"])


class CallOrigin(unittest.TestCase):
    """KAME's own agent sends the model and run behind each call in the
    request's _meta; the log line carries them, and nothing when a client
    sends none -- an absent model is never guessed."""

    def _ctx(self, meta):
        return types.SimpleNamespace(
            request_context=types.SimpleNamespace(meta=meta),
            session=types.SimpleNamespace(client_params=None))

    def test_meta_from_either_mcp_line(self):
        want = {"kame/model": "qwen@127.0.0.1:1234", "kame/run_id": "ab12"}
        one = types.SimpleNamespace(model_extra=dict(want),          # 1.x: pydantic extras
                                    model_dump=lambda **kw: {})
        self.assertEqual(m._request_meta(self._ctx(one)), want)
        self.assertEqual(m._request_meta(self._ctx(dict(want))), want)  # a plain mapping
        self.assertEqual(m._request_meta(self._ctx(None)), {})
        self.assertEqual(m._request_meta(types.SimpleNamespace()), {})

    def _last_line(self, meta):
        m._write_log("kame_api", {}, "x", 0.0, 0.1, None, self._ctx(meta))
        files = sorted(Path(_TMP).glob("mcp-*.jsonl"))
        return json.loads(files[-1].read_text(encoding="utf-8").splitlines()[-1])

    def test_line_names_the_model_and_run(self):
        rec = self._last_line({"kame/model": "gpt-6.1-sol@api.openai.com", "kame/run_id": "e24b"})
        self.assertEqual((rec["model"], rec["run_id"]), ("gpt-6.1-sol@api.openai.com", "e24b"))

    def test_no_meta_no_model(self):
        rec = self._last_line(None)
        self.assertNotIn("model", rec)
        self.assertNotIn("run_id", rec)


class MatplotlibSetup(unittest.TestCase):
    """The `%matplotlib inline` a connection sends must leave KAME's loop on.

    IPython's enable_matplotlib() ends in shell.enable_gui(None) for the
    inline backend, which set kernel.eventloop to None: kame_pybind_one_iteration
    stopped and Open Measurement sat at "starting" (2026-11-24, 2026-12-04).
    Here the setup code _get_client() really sends is run against a shell whose
    magic does what IPython's does.  Verified against real kernels (ipykernel
    6.29 and 7.2) outside this suite; this pins the logic."""

    class Client:
        def __init__(self):
            self.sent, self._n = [], 0

        def load_connection_file(self, path):
            pass

        def start_channels(self):
            pass

        def wait_for_ready(self, timeout=None):
            pass

        def is_alive(self):
            return True

        def execute(self, code, **kw):
            self.sent.append(code)
            self._n += 1
            return "id%d" % self._n

        def get_iopub_msg(self, timeout=None):
            return {"parent_header": {"msg_id": "id%d" % self._n},
                    "msg_type": "status", "content": {"execution_state": "idle"}}

    def _setup_code(self):
        tmp = Path(tempfile.mkdtemp(dir=_TMP))
        (tmp / "kernel.json").write_text("{}")
        (tmp / "info.json").write_text(json.dumps({"connection_file": str(tmp / "kernel.json")}))
        client = self.Client()
        saved = (m._conn_info_path, m.jupyter_client.BlockingKernelClient, m._client)
        m._conn_info_path = lambda: tmp / "info.json"
        m.jupyter_client.BlockingKernelClient = lambda: client
        m._client = None
        try:
            _real_get_client()
        finally:
            m._conn_info_path, m.jupyter_client.BlockingKernelClient, m._client = saved
        code = [c for c in client.sent if "matplotlib" in c and "inline" in c
                and "rcParams" not in c]
        self.assertEqual(len(code), 1, client.sent)
        return code[0]

    def _run(self, loop_name, guard):
        def kame_loop(kernel):
            pass
        loop_map = {None: None, "inline": None, "kamepybind11": kame_loop, "qt": lambda k: None}
        kernel = types.SimpleNamespace(eventloop=loop_map[loop_name])

        class Shell:
            # ipykernel's ZMQInteractiveShell.enable_gui, then IPython's magic
            def enable_gui(self, gui=None):
                kernel.eventloop = loop_map[gui]

            def run_line_magic(self, name, arg):
                self.enable_gui(None)

        shell = Shell()
        shell.kernel = kernel
        if guard:   # what xpythonsupport.py's _kame_keep_loop_on_gui_off installs
            real = shell.enable_gui
            shell.enable_gui = guard_fn = (
                lambda gui=None: None if (kernel.eventloop is kame_loop and loop_map.get(gui, 0) is None)
                else real(gui))
        fake = types.ModuleType("ipykernel.eventloops")
        fake.loop_map = loop_map
        saved = {k: sys.modules.get(k) for k in ("ipykernel", "ipykernel.eventloops")}
        sys.modules["ipykernel"] = types.ModuleType("ipykernel")
        sys.modules["ipykernel.eventloops"] = fake
        ns = {"get_ipython": lambda: shell}
        code = self._setup_code()
        try:
            if code.startswith("%"):     # a bare magic, as the server once sent
                shell.run_line_magic(*code[1:].split(None, 1))
            else:
                exec(code, ns)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        left = [k for k in ns if k.startswith("_kame")]
        return kernel.eventloop, loop_map, shell, (guard_fn if guard else None), left

    def test_kame_loop_survives(self):
        loop, loop_map, shell, _, left = self._run("kamepybind11", guard=False)
        self.assertIs(loop, loop_map["kamepybind11"])
        self.assertNotIn("enable_gui", vars(shell))     # nothing left on the shell
        self.assertEqual(left, [])

    def test_kame_guard_is_put_back(self):
        loop, loop_map, shell, guard_fn, _ = self._run("kamepybind11", guard=True)
        self.assertIs(loop, loop_map["kamepybind11"])
        self.assertIs(vars(shell)["enable_gui"], guard_fn)

    def test_other_kernels_get_plain_inline(self):
        loop, _, shell, _, _ = self._run("qt", guard=False)   # not KAME's loop: untouched rules
        self.assertIsNone(loop)
        self.assertNotIn("enable_gui", vars(shell))


if __name__ == "__main__":
    unittest.main()
