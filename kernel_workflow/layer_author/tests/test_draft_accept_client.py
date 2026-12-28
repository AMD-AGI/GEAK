"""MKDRAFT2: tools/draft_accept/accept_client.py against a fake SGLang /generate server (CPU), end to end into the
judge: three arms x the protocol concurrencies -> records file -> judge/draft_accept.py verdict."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import LA

np = pytest.importorskip("numpy")
import test_draft_accept as TDA                                   # noqa: E402  (the synthetic server model)
import draft_accept as DA                                         # noqa: E402

CLIENT = os.path.join(LA, "tools", "draft_accept", "accept_client.py")
N = TDA.N1


class _Fake:
    """A fake SGLang /generate. With ``census``: every request adds its draft forwards to a census_hook-format file
    (ranks 0 and 1, one snapshot file per rank process, rewritten as the hook does), the settle requests included."""
    def __init__(self, by_text, drop_key=None, census=None, kernel=1):
        self.by_text, self.drop_key, self.bodies = by_text, drop_key, []
        self.census, self.kernel, self.n = census, kernel, 0

    def _census_write(self):
        for rank in (0, 1):
            rec = {"schema": "mk.spd_census/1", "fw": "sglang", "pid": 100 + rank, "rank": rank, "kind": "draft",
                   "R": 1, "T": 1, "Q": 1, "graph": "replay", "kernel_calls": self.kernel, "resolved": True,
                   "why": None, "count": self.n}
            (self.census / f"census.{100 + rank}.jsonl").write_text(json.dumps(rec) + "\n")

    def __enter__(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies.append(body)
                if body["text"] == "settle":
                    rec = {"completion_tokens": 2, "spec_verify_ct": 1, "spec_correct_drafts_histogram": [0, 1]}
                    k = 1
                else:
                    rec = dict(fake.by_text[body["text"]])
                    rec.pop("prompt_id")
                    k = rec["spec_verify_ct"] * 5            # 1 extend + 4 decode forwards per verify step
                    if fake.drop_key:
                        rec.pop(fake.drop_key)
                if fake.census is not None:
                    fake.n += k
                    fake._census_write()
                out = json.dumps({"text": "x", "meta_info": rec}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        if self.census is not None:
            self.census.mkdir(exist_ok=True)
            self.n = 7                                     # forwards before the arm (another arm, warmup)
            self._census_write()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()
        return f"http://127.0.0.1:{self.srv.server_address[1]}"

    def __exit__(self, *a):
        self.srv.shutdown()


def _prompts(tmp_path):
    f = tmp_path / "prompts.jsonl"
    f.write_text("".join(json.dumps({"id": f"p{i}", "text": f"q{i}"}) + "\n" for i in range(N)))
    return f


def _run(url, prompts, c, out, *extra):
    return subprocess.run([sys.executable, "-B", CLIENT, "run", "--url", url, "--prompts", str(prompts),
                           "--concurrency", str(c), "--out", str(out), *extra], capture_output=True, text=True)


DC_TOOL = os.path.join(LA, "tools", "draft_accept", "draft_census.py")
SUPPORT = {"tp": [2], "cases": [{"phase": "draft_extend", "width": 6, "q_per_req": 6},
                                {"phase": "draft_decode", "width": 1, "q_per_req": 1}]}


def test_client_to_judge_end_to_end(tmp_path, monkeypatch):
    """Three arms at c 1 on fake servers with a growing census: arm files carry the census DELTA of their own run,
    draft_census --arm binds it, assemble embeds support.json, the judge accepts the census (bound, covering the
    run: forwards >= verify steps / c) and gives a verdict (c 4 not run: no_verdict), never refused."""
    prompts = _prompts(tmp_path)
    sha = __import__("hashlib").sha256(prompts.read_bytes()).hexdigest()
    sup = tmp_path / "support.json"
    sup.write_text(json.dumps(SUPPORT))
    log = tmp_path / "server.log"
    log.write_text("".join(f'[mk_guard] {{"event": "engaged", "rank": {r}}}\n' for r in (0, 1)))
    u = TDA._difficulty(N)
    args = []
    for name, seed, kernel in (("REF", 1, 0), ("REF2", 2, 0), ("DRF", 3, 1)):
        recs = TDA._arm(TDA.P0, u, 100 + seed)
        cdir = tmp_path / f"census_{name}"
        with _Fake({f"q{i}": r for i, r in enumerate(recs)}, census=cdir, kernel=kernel) as url:
            out = tmp_path / f"{name}_c1.json"
            pr = _run(url, prompts, 1, out, "--census-dir", str(cdir))
            assert pr.returncode == 0, pr.stderr
        arm = json.loads(out.read_text())
        ver = sum(r["spec_verify_ct"] for r in arm["requests"])
        assert {d["rank"]: d["count"] for d in arm["census_delta"]} == {0: 5 * ver + 1, 1: 5 * ver + 1}  # + 1 settle
        cen = tmp_path / f"census_{name}.json"
        pr = subprocess.run([sys.executable, "-B", DC_TOOL, "--arm", str(out), "--server-log", str(log), "--support",
                             str(sup), "--tp", "2", "--out", str(cen)], capture_output=True, text=True)
        assert pr.returncode == 0, pr.stderr
        assert json.loads(cen.read_text())["bound"] is True
        args += ["--arm", f"{name}:1={out}", "--census", f"{name}:1={cen}"]
    rec = tmp_path / "records.json"
    pr = subprocess.run([sys.executable, "-B", CLIENT, "assemble", "--num-draft-tokens", str(TDA.Q), "--tp", "2",
                         "--support", str(sup), *args, "--out", str(rec)], capture_output=True, text=True)
    assert pr.returncode == 0, pr.stderr
    monkeypatch.setitem(DA.C, "DRAFT_ACCEPT_PROMPTS_SHA256", sha)
    res = DA.judge(json.loads(rec.read_text()))
    assert res["verdict"] == DA.NV and res["per_c"]["4"]["problems"] == ["c=4: not run"], res["problems"]
    r1 = res["per_c"]["1"]
    assert r1["N"] == N and not any("census" in p for p in r1["problems"]), r1["problems"]


def test_assemble_needs_a_census_for_every_arm(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"prompts_sha256": "x", "concurrency": 1, "requests": []}))
    sup = tmp_path / "s.json"
    sup.write_text(json.dumps(SUPPORT))
    pr = subprocess.run([sys.executable, "-B", CLIENT, "assemble", "--num-draft-tokens", "6", "--tp", "2", "--support",
                         str(sup), "--arm", f"REF:1={a}", "--out", str(tmp_path / "r.json")], capture_output=True,
                        text=True)
    assert pr.returncode != 0 and "without a census" in pr.stderr


def test_client_sends_the_protocol_request(tmp_path):
    prompts = _prompts(tmp_path)
    recs = TDA._arm(TDA.P0, TDA._difficulty(N), 9)
    fake = _Fake({f"q{i}": r for i, r in enumerate(recs)})
    with fake as url:
        assert _run(url, prompts, 4, tmp_path / "a.json").returncode == 0
    sp = {json.dumps(b["sampling_params"], sort_keys=True) for b in fake.bodies}
    assert sp == {json.dumps({"temperature": 0, "max_new_tokens": DA.C["DRAFT_ACCEPT_MAX_NEW_TOKENS"],
                              "ignore_eos": True}, sort_keys=True)}
    assert len(fake.bodies) == N


def test_client_fails_without_spec_fields(tmp_path):
    prompts = _prompts(tmp_path)
    recs = TDA._arm(TDA.P0, TDA._difficulty(N), 9)
    with _Fake({f"q{i}": r for i, r in enumerate(recs)}, drop_key="spec_correct_drafts_histogram") as url:
        pr = _run(url, prompts, 4, tmp_path / "a.json")
    assert pr.returncode != 0 and "spec_correct_drafts_histogram" in pr.stderr


def test_client_refuses_other_n_and_smoke_is_never_assembled(tmp_path):
    prompts = _prompts(tmp_path)
    recs = TDA._arm(TDA.P0, TDA._difficulty(N), 9)
    with _Fake({f"q{i}": r for i, r in enumerate(recs)}) as url:
        assert _run(url, prompts, 1, tmp_path / "a.json", "--n", "10").returncode != 0
        assert _run(url, prompts, 1, tmp_path / "s.json", "--n", "10", "--smoke").returncode == 0
    sup = tmp_path / "support.json"
    sup.write_text(json.dumps(SUPPORT))
    pr = subprocess.run([sys.executable, "-B", CLIENT, "assemble", "--num-draft-tokens", "6", "--tp", "2", "--support",
                         str(sup), "--arm", f"REF:1={tmp_path / 's.json'}", "--census", f"REF:1={sup}", "--out",
                         str(tmp_path / "r.json")], capture_output=True, text=True)
    assert pr.returncode != 0 and "smoke" in pr.stderr
