"""The multi-node suite: node check, per-rank render, profile window, gate."""
import contextlib
import glob
import gzip
import http.server
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.dirname(HERE)
MN = os.path.join(SCRIPTS_DIR, "multi_node")
TRACES = os.path.join(os.path.dirname(SCRIPTS_DIR), "knowledge", "multinode_skills", "multinode-traces", "scripts")
sys.path.insert(0, MN)
sys.path.insert(0, TRACES)

COLLECTIVE = "ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage)"

import mn  # noqa: E402
import mn_traces  # noqa: E402


def exec_tmpdir(test: unittest.TestCase) -> str:
    """A temp dir its files may run from: under a container's TMPDIR=/dev/shm (noexec) PATH lookup
    skips a fake tool there and runs the real one."""
    for base in (None, "/tmp", "/var/tmp", os.path.expanduser("~")):
        d = tempfile.mkdtemp(dir=base)
        test.addCleanup(shutil.rmtree, d, True)
        if not hasattr(os, "statvfs") or not os.statvfs(d).f_flag & getattr(os, "ST_NOEXEC", 8):
            return d
    test.skipTest("no temp dir here may execute files")


def probe(hostname, *addrs, ngpu=8, **kw):
    return {"hostname": hostname, "ngpu": ngpu, "gpu_pids": 0,
            "foreign_gpu_pids": 0, "busy_ports": [], "addrs": [list(a) for a in addrs],
            "free_vram_mib": 190000, "total_vram_mib": 192000,
            "node_id": hostname, "boot_id": "b", **kw}


def node_reply(node, script):
    """A healthy node: the reach test's listener comes up and is dialed; anything else prints a digest."""
    if "s.listen(64)" in script:
        return {"rc": 0, "out": "LISTENING 99", "err": ""}
    if "/dev/tcp/" in script:
        return {"rc": 0, "out": "REACHED", "err": ""}
    if "echo REACHED " in script:
        return {"rc": 0, "out": "\n".join(f"REACHED {r}" for r in re.findall(r"echo REACHED (\d+)", script)), "err": ""}
    return {"rc": 0, "out": "f" * 64, "err": ""}


def fake_ssh(handler):
    """Every ssh answers handler(task, node, args) instead of running: task is mn.probe_node
    for a probe (args = (ports, cmds)), else "run" with args = (script,)."""
    def run(state, node, script, timeout=300, merged=False):
        return {"hostname": node.get("hostname") or node["ip"], "ip": node["ip"], "out": "", "err": "",
                **handler("run", node, (script,))}

    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(mn, "ssh_run", run))
    stack.enter_context(mock.patch.object(
        mn, "probe", lambda state, node, ports=None, cmds=None:
        handler(mn.probe_node, node, (list(ports or []), list(cmds or [])))))
    return stack


def on_machine(node_id, *addrs):
    """This process runs on the machine pinned as node_id, carrying addrs."""
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(mn, "local_identity", lambda: node_id))
    stack.enter_context(mock.patch.object(mn, "local_addrs", lambda: tuple(tuple(a) for a in addrs)))
    return stack


C489 = probe("node-c489", ("lo", "127.0.0.1", 8), ("ens50f0", "10.10.0.32", 24))
FC54 = probe("node-fc54", ("ens51np0", "10.10.0.166", 24))
F293 = probe("node-f293", ("ens50f0", "10.10.0.183", 24))


def sg_cmd(role, env="SGLANG_X=1 "):
    """A Hyperloom-style engine launch_command (node_state.json pods[].launch_command)."""
    boot = " --disaggregation-bootstrap-port 8998" if role == "prefill" else ""
    return (f"{env}python3 -m sglang.launch_server --model-path /m --host 0.0.0.0 --port 8000 --tp-size 8 "
            f"--disaggregation-mode {role} --disaggregation-transfer-backend mooncake_tcp{boot} --page-size 256")


def router_cmd(prefill, decode, port=8000):
    return ("python3 -m sglang_router.launch_router --pd-disaggregation "
            + " ".join(f"--prefill http://{h}:8000 8998" for h in prefill) + " "
            + " ".join(f"--decode http://{h}:8000" for h in decode)
            + f" --host 0.0.0.0 --port {port} --model-path /m")


def provided_block(prefill=("p",), decode=("d",), router="r", **over):
    """What run_e2e.py makes of a MULTI_NODE_STATE document."""
    return {"topology": "pd_disagg", "shared_fs": "/w", "backend": "sglang", "model": "/m",
            "serve_port": 8000, "tp_by_role": {"prefill": 8, "decode": 8},
            "replicas_by_role": {"prefill": len(prefill), "decode": len(decode)},
            "nodes": [{"host": h, "role": "prefill", "launch_command": sg_cmd("prefill")} for h in prefill]
            + [{"host": h, "role": "decode", "launch_command": sg_cmd("decode")} for h in decode],
            "router": {"host": router, "launch_command": router_cmd(prefill, decode)}, **over}


def atom_cmd(role, port=8010, env="ATOM_HOST_IP=10.0.0.1 "):
    """An ATOM P/D engine launch_command as the Atomesh recipe writes it: --server-port is the
    HTTP port, --port the engine's own."""
    kv = json.dumps({"kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
                     "kv_connector": "mooncake", "handshake_port": 6301})
    return (f"{env}python3 -m atom.entrypoints.openai_server --model /m --host 0.0.0.0 "
            f"--server-port {port} -tp 1 --kv-transfer-config '{kv}' --max-num-seqs 32")


def atomesh_router_cmd(prefill, decode, port=8000):
    """atomesh's router: --prefill takes no bootstrap port after the URL."""
    return ("atomesh launch --host 0.0.0.0 --pd-disaggregation "
            + " ".join(f"--prefill http://{h}:{pp}" for h, pp in prefill) + " "
            + " ".join(f"--decode http://{h}:{dp}" for h, dp in decode) + f" --port {port}")


def atom_block(prefill=(("p", 8010),), decode=(("d", 8020),), router="r", **over):
    """provided_block for backend atom: TP1 engines, ports from the commands."""
    return {"topology": "pd_disagg", "shared_fs": "/w", "backend": "atom", "model": "/m",
            "serve_port": 8000, "tp_by_role": {"prefill": 1, "decode": 1},
            "replicas_by_role": {"prefill": len(prefill), "decode": len(decode)},
            "nodes": [{"host": h, "role": "prefill", "launch_command": atom_cmd("prefill", port)}
                      for h, port in prefill]
            + [{"host": h, "role": "decode", "launch_command": atom_cmd("decode", port)}
               for h, port in decode],
            "router": {"host": router, "launch_command": atomesh_router_cmd(prefill, decode)}, **over}


class LocateTest(unittest.TestCase):
    def test_rank_i_is_the_machine_that_answered_at_ip_i_and_its_nic_carries_it(self):
        nodes, problems = mn.locate(["10.10.0.166", "10.10.0.32"], [FC54, C489])
        self.assertEqual(problems, [])
        self.assertEqual([(n["rank"], n["hostname"], n["cluster_if"]) for n in nodes],
                         [(0, "node-fc54", "ens51np0"), (1, "node-c489", "ens50f0")])

    def test_a_machine_without_that_address_is_named(self):
        _nodes, problems = mn.locate(["10.10.0.166", "10.9.9.9"], [FC54, C489])
        self.assertEqual(problems, ["rank1 10.9.9.9: node-c489 has no interface with this address"])

    def test_a_provided_script_owns_the_nic(self):
        nodes, problems = mn.locate(["node-c489.example"], [C489], need_nic=False)
        self.assertEqual(problems, [])
        self.assertEqual(nodes[0]["cluster_if"], "")

    def test_two_ips_on_one_machine_are_refused(self):
        a = probe("a", ("ens1", "10.0.0.1", 24), ("ens2", "10.0.0.2", 24))
        _nodes, problems = mn.locate(["10.0.0.1", "10.0.0.2"], [a, a])
        self.assertIn("two of the IPs are on the same machine", problems)

    def test_one_machine_holds_two_ranks_on_disjoint_cards(self):
        nodes, problems = mn.locate(["10.10.0.166"] * 2, [FC54, FC54], gpu_ids=[[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(problems, [])
        self.assertEqual([n["node_id"] for n in nodes], ["node-fc54", "node-fc54"])

    def test_ranks_on_one_machine_need_cards_of_their_own(self):
        _nodes, problems = mn.locate(["10.10.0.166"] * 2, [FC54, FC54], gpu_ids=[[0, 1, 2, 3], [3, 4, 5, 6]])
        self.assertEqual(problems, ["the ranks on node-fc54 share a card: gpu_ids [[0, 1, 2, 3], [3, 4, 5, 6]]"])
        _nodes, problems = mn.locate(["10.10.0.166"] * 2, [FC54, FC54], gpu_ids=[[0, 1, 2, 3], None])
        self.assertEqual(problems, ["two of the IPs are on the same machine"])

    def test_an_ip_on_two_interfaces_is_ambiguous(self):
        a = probe("a", ("docker0", "172.17.0.1", 16), ("br0", "172.17.0.1", 16))
        _nodes, problems = mn.locate(["172.17.0.1"], [a])
        self.assertIn("carried by 2 interfaces", problems[0])


class NormalizeSpecTest(unittest.TestCase):
    BLOCK = {"nodes": ["10.0.0.1", "10.0.0.2"], "shared_fs": "/w/"}

    def test_defaults_fill_in_and_tp_is_split(self):
        spec = mn.normalize_spec(self.BLOCK, 16)
        self.assertEqual((spec["topology"], spec["shared_fs"], spec["state"]), ("tp_span", "/w", "/w/mn_state.json"))
        self.assertEqual((spec["serve_port"], spec["dist_init_port"], spec["tp"]), (30890, 30531, 16))
        self.assertEqual(spec["nodes"], [{"host": "10.0.0.1"}, {"host": "10.0.0.2"}])
        self.assertEqual(spec["layout"], [{"tp": 16, "gpus": 8}, {"tp": 16, "gpus": 8}])

    def test_roles_order_pd_nodes_and_count_them(self):
        spec = mn.normalize_spec({"topology": "pd_disagg", "shared_fs": "/w", "tp_by_role": {"decode": 4},
                                  "nodes": [{"host": "d", "role": "decode"}, {"host": "p", "role": "prefill"}]}, 8)
        self.assertEqual([n["host"] for n in spec["nodes"]], ["p", "d"])
        self.assertEqual((spec["tp_by_role"], spec["nodes_by_role"]),
                         ({"prefill": 8, "decode": 4}, {"prefill": 1, "decode": 1}))

    def test_an_explicit_rank_orders_the_nodes(self):
        spec = mn.normalize_spec({"shared_fs": "/w", "nodes": [{"host": "b", "rank": 1}, {"host": "a", "rank": 0}]}, 16)
        self.assertEqual([n["host"] for n in spec["nodes"]], ["a", "b"])

    def test_the_spec_is_its_own_fixed_point(self):
        spec = mn.normalize_spec({"topology": "pd_disagg", "shared_fs": "/w", "ssh": {"port": 2},
                                  "pd": {"backend": "mooncake", "lb": "minilb"},
                                  "nodes": [{"host": "p", "role": "prefill", "ssh": {"user": "u"}},
                                            {"host": "d", "role": "decode"}]}, 8)
        self.assertEqual(mn.normalize_spec(spec, spec["tp"]), spec)

    def test_bad_blocks_are_refused_by_name(self):
        for block, why in (
                ({"nodes": ["a"]}, "shared_fs"),
                ({"nodes": [], "shared_fs": "/w"}, "at least one"),
                ({"nodes": ["a"], "shared_fs": "/w", "topology": "ring"}, "unknown topology"),
                ({"nodes": [{"host": "a", "launch_command": sg_cmd("prefill")}, "b"], "shared_fs": "/w"},
                 "every node"),
                ({"nodes": ["a"], "shared_fs": "/w", "pd": {"lb": "nginx"}}, "pd.lb"),
                ({"nodes": ["a"], "shared_fs": "/w", "pd": {"roles": "x"}}, "pd takes"),
                ({"nodes": [{"host": "a", "ssh": {"pasword": "x"}}], "shared_fs": "/w"}, "unknown ssh key"),
                ({"nodes": ["a", "b"], "shared_fs": "/w", "router": {"host": "b", "launch_command": "x"}},
                 "a router launch_command goes with provided pd_disagg")):
            with self.assertRaisesRegex(ValueError, why):
                mn.normalize_spec(block, 16)

    def test_gpu_ids_name_the_cards_of_the_engines_share(self):
        block = {"topology": "pd_disagg", "shared_fs": "/w",
                 "nodes": [{"host": "h", "role": "prefill", "gpu_ids": "0,1,2,3"},
                           {"host": "h", "role": "decode", "gpu_ids": [4, 5, 6, 7]}]}
        spec = mn.normalize_spec(block, 4)
        self.assertEqual([n["gpu_ids"] for n in spec["nodes"]], [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(mn.normalize_spec(spec, spec["tp"]), spec)
        for ids, why in (("0,1,2", "are not the 4 distinct cards"), ("0,1,1,2", "are not the 4 distinct cards"),
                         ("0,a,2,3", "must be card ids")):
            block["nodes"][0]["gpu_ids"] = ids
            with self.assertRaisesRegex(ValueError, why):
                mn.normalize_spec(block, 4)


class ProvidedSpecTest(unittest.TestCase):
    """Hyperloom's per-pod launch_command: ports and wiring come from the commands."""

    def test_xpyd_replicas_are_one_engine_each_with_the_commands_ports(self):
        spec = mn.normalize_spec(provided_block(prefill=("p0", "p1"), decode=("d0", "d1")), 8)
        self.assertEqual([n["host"] for n in spec["nodes"]], ["p0", "p1", "d0", "d1"])
        self.assertEqual([(x["role"], x.get("replica", 0)) for x in spec["layout"]],
                         [("prefill", 0), ("prefill", 1), ("decode", 0), ("decode", 1)])
        self.assertEqual((spec["nodes_by_role"], spec["replicas_by_role"]),
                         ({"prefill": 1, "decode": 1}, {"prefill": 2, "decode": 2}))
        self.assertEqual([(n["port"], n.get("bootstrap_port")) for n in spec["nodes"]],
                         [(8000, 8998), (8000, 8998), (8000, None), (8000, None)])
        self.assertEqual((spec["router"]["host"], spec["router"]["port"]), ("r", 8000))
        self.assertEqual(mn.normalize_spec(spec, spec["tp"]), spec)

    def test_engine_urls_are_one_per_replica(self):
        state = {"topology": "pd_disagg", "serve_port": 8000, "nodes": [
            {"rank": 0, "ip": "p0", "role": "prefill", "port": 8000},
            {"rank": 1, "ip": "p1", "role": "prefill", "port": 8000, "replica": 1},
            {"rank": 2, "ip": "d0", "role": "decode", "port": 8000}]}
        self.assertEqual([(e["role"], e["replica"], e["url"]) for e in mn.engine_urls(state)],
                         [("prefill", 0, "http://p0:8000"), ("prefill", 1, "http://p1:8000"),
                          ("decode", 0, "http://d0:8000")])

    def test_commands_that_disagree_with_the_handoff_are_refused_by_name(self):
        def node(i, cmd):
            block = provided_block()
            block["nodes"][i]["launch_command"] = cmd
            return block
        other_router = provided_block()
        other_router["router"]["launch_command"] = router_cmd(["p"], ["d", "x"])
        cases = (
            (node(0, sg_cmd("prefill").replace("/m", "/other")), "serves '/other'"),
            (node(1, sg_cmd("decode").replace("--tp-size 8", "--tp-size 4")), "TP 4 is not the engine TP 8"),
            (node(1, sg_cmd("prefill")), "decode node but its command serves 'prefill'"),
            (node(0, sg_cmd("prefill").replace("--port 8000", "")), "names no --port"),
            (node(0, sg_cmd("prefill", env="PYTHONPATH=/x ")), "owns per run"),
            (other_router, r"the router names .*http://x:8000"),
            (provided_block(router=None) | {"router": {}}, "need the router's launch_command"),
            (provided_block(serve_port=9000), "the router listens on --port 8000"),
        )
        for block, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                mn.normalize_spec(block, 8)

    def test_replicas_of_one_role_must_run_one_command(self):
        block = provided_block(prefill=("p0", "p1"))
        block["nodes"][1]["launch_command"] += " --chunked-prefill-size 4096"
        with self.assertRaisesRegex(ValueError, "every prefill replica must run one command"):
            mn.normalize_spec(block, 8)
        block["nodes"][1]["launch_command"] = sg_cmd("prefill").replace("--port 8000", "--port 8001")
        block["router"]["launch_command"] = block["router"]["launch_command"].replace("p1:8000", "p1:8001")
        self.assertEqual(mn.normalize_spec(block, 8)["nodes"][1]["port"], 8001)

    def test_a_vllm_command_says_its_role_through_kv_transfer_config(self):
        facts = mn.engine_facts("vllm", "VLLM_X=1 vllm serve /m --port 8100 -tp 8 "
                                        "--kv-transfer-config '{\"kv_role\": \"kv_producer\"}'")
        self.assertEqual((facts["env"], facts["model"], facts["tp"], facts["port"], facts["role"],
                          facts["bootstrap_port"]), (["VLLM_X=1"], "/m", 8, 8100, "prefill", None))

    def test_a_vllm_command_with_a_dotted_profiler_field_is_refused(self):
        for tail in ("--profiler-config.max_iterations 64", "--profiler-config.max_iterations=64"):
            with self.assertRaisesRegex(ValueError, "passes --profiler-config.max_iterations: vllm then drops"):
                mn.engine_facts("vllm", f"vllm serve /m --port 8100 {tail}")
        self.assertEqual(mn.engine_facts("sglang", "python3 -m sglang.launch_server --model-path /m --port 1 "
                                                   "--profiler-config.x 1")["port"], 1, "only vllm reads it")

    def test_a_worker_name_is_its_pod_or_a_service_of_that_role_and_port(self):
        block = provided_block(prefill=("10.0.1.1",), decode=("10.0.2.1",))
        self.assertEqual(mn.router_workers(block["router"]["launch_command"]),
                         [("prefill", "http://10.0.1.1:8000"), ("decode", "http://10.0.2.1:8000")])
        block["router"]["launch_command"] = router_cmd(["p-svc.ns"], ["10.0.2.1"])
        for addrs in ({"10.0.1.1"}, {"10.96.0.1"}):
            with self.subTest(addrs=addrs), mock.patch.object(mn, "resolve_addrs", lambda h, a=addrs: a):
                mn.normalize_spec(block, 8)
        bad = {"resolves to the other role's pod": (router_cmd(["p-svc.ns"], ["10.0.2.1"]), {"10.0.2.1"}),
               "another port": (router_cmd(["p-svc.ns"], ["10.0.2.1"]).replace("p-svc.ns:8000", "p-svc.ns:9000"),
                                {"10.96.0.1"}),
               "an IP of no pod": (router_cmd(["10.0.1.9"], ["10.0.2.1"]), set())}
        for why, (cmd, addrs) in bad.items():
            block["router"]["launch_command"] = cmd
            with self.subTest(why=why), mock.patch.object(mn, "resolve_addrs", lambda h, a=addrs: a), \
                    self.assertRaisesRegex(ValueError, "the router names"):
                mn.normalize_spec(block, 8)

        def gone(host):
            raise socket.gaierror(-2, "Name or service not known")
        block["router"]["launch_command"] = router_cmd(["p-svc.ns"], ["10.0.2.1"])
        with mock.patch.object(mn, "resolve_addrs", gone), \
                self.assertRaisesRegex(ValueError, "p-svc.ns does not resolve on this machine"):
            mn.normalize_spec(block, 8)

    def test_flags_the_command_owns_are_stripped_from_geaks(self):
        flags = mn.structural_flags("sglang")
        self.assertEqual(mn.strip_flags("--chunked-prefill-size 4096 --port 1 --tp-size=4 --host x", flags),
                         ("--chunked-prefill-size 4096", ["--port 1", "--tp-size=4", "--host x"]))
        self.assertEqual(mn.strip_flags(" --a '1 2' ", flags), ("--a '1 2'", []))


class AtomProvidedSpecTest(unittest.TestCase):
    """The ATOM backend and the atomesh router, through Hyperloom's per-pod launch_command."""

    def test_an_atom_pair_behind_an_atomesh_router_is_accepted_with_the_commands_ports(self):
        spec = mn.normalize_spec(atom_block(), 1)
        self.assertEqual([(n["host"], n["port"], n.get("bootstrap_port")) for n in spec["nodes"]],
                         [("p", 8010, None), ("d", 8020, None)])
        self.assertEqual([x["role"] for x in spec["layout"]], ["prefill", "decode"])
        self.assertEqual((spec["router"]["host"], spec["router"]["port"]), ("r", 8000))
        self.assertEqual(mn.normalize_spec(spec, spec["tp"]), spec)

    def test_the_http_port_is_server_port_and_the_engine_port_is_not_mistaken_for_it(self):
        facts = mn.engine_facts("atom", atom_cmd("prefill") + " --port 8011")
        self.assertEqual((facts["port"], facts["model"], facts["tp"], facts["role"], facts["bootstrap_port"]),
                         (8010, "/m", 1, "prefill", None))

    def test_a_command_without_server_port_serves_on_atoms_default_8000(self):
        bare = atom_cmd("prefill").replace("--server-port 8010 ", "")
        self.assertEqual(mn.engine_facts("atom", bare)["port"], 8000)
        # --port is the engine's internal port; it never becomes the HTTP port
        self.assertEqual(mn.engine_facts("atom", bare + " --port 8011")["port"], 8000)

    def test_an_atom_command_says_its_role_through_kv_transfer_config(self):
        self.assertEqual(mn.engine_facts("atom", atom_cmd("decode"))["role"], "decode")
        self.assertEqual(mn.engine_facts("atom", atom_cmd("prefill"))["env"], ["ATOM_HOST_IP=10.0.0.1"])
        plain = atom_cmd("prefill").split("--kv-transfer-config")[0]
        self.assertEqual(mn.engine_facts("atom", plain)["role"], "")

    def test_atom_commands_that_disagree_with_the_handoff_are_refused_by_name(self):
        def node(i, cmd):
            block = atom_block()
            block["nodes"][i]["launch_command"] = cmd
            return block
        wrong_url = atom_block()
        wrong_url["router"]["launch_command"] = atomesh_router_cmd([("p", 8011)], [("d", 8020)])
        cases = (
            (node(0, atom_cmd("prefill").replace("/m", "/other")), "serves '/other'"),
            (node(0, atom_cmd("prefill").replace("-tp 1", "-tp 4")), "TP 4 is not the engine TP 1"),
            (node(1, atom_cmd("prefill")), "decode node but its command serves 'prefill'"),
            (wrong_url, r"the router names .*http://p:8011"),
            (atom_block(serve_port=9000), "the router listens on --port 8000"),
        )
        for block, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                mn.normalize_spec(block, 1)

    def test_replicas_of_one_role_may_differ_by_their_http_port_only(self):
        block = atom_block(prefill=(("p", 8010), ("p", 8012)))
        self.assertEqual([n["port"] for n in mn.normalize_spec(block, 1)["nodes"][:2]], [8010, 8012])
        block["nodes"][1]["launch_command"] += " --max-num-batched-tokens 4096"
        with self.assertRaisesRegex(ValueError, "every prefill replica must run one command"):
            mn.normalize_spec(block, 1)

    def test_flags_the_atom_command_owns_are_stripped_from_geaks(self):
        flags = mn.structural_flags("atom")
        swept = ("--max-num-seqs 64 --server-port 1 --port 2 -tp 4 --host x "
                 "--kv-transfer-config '{\"kv_role\": \"kv_consumer\"}'")
        kept, dropped = mn.strip_flags(swept, flags)
        self.assertEqual(kept, "--max-num-seqs 64")
        self.assertEqual(len(dropped), 5)

    def test_an_unknown_backend_names_the_ones_it_knows(self):
        with self.assertRaisesRegex(ValueError, "sglang, vllm, atom"):
            mn.engine_facts("trtllm", "trtllm-serve /m")

    def test_teardown_and_health_know_atom_and_the_atomesh_router(self):
        self.assertRegex("atomesh launch --pd-disaggregation --prefill http://p:8010", mn.LB_PATTERN)
        self.assertNotRegex("python3 -m sglang.launch_server --model-path /m", mn.LB_PATTERN)
        self.assertIn("atom", mn.SW_PACKAGES)


class AtomDeepseekR1CaseTest(unittest.TestCase):
    """The 1P1D case ATOM's own pd_disaggregation_guide.md documents on two MI300X nodes:
    DeepSeek-R1 (FP8), TP8 / TP8, prefill and decode on a machine each, atomesh in front."""

    MODEL = "/data/models/DeepSeek-R1"

    @classmethod
    def command(cls, role, port):
        kv = {"kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
              "kv_connector": "mooncake", "handshake_port": 6301}
        return ("AITER_LOG_LEVEL=WARNING MC_ENABLE_DEST_DEVICE_AFFINITY=1 "
                f"python -m atom.entrypoints.openai_server --model {cls.MODEL}/ --kv_cache_dtype fp8 -tp 8 "
                f"--server-port {port} --kv-transfer-config '{json.dumps(kv)}'")

    @classmethod
    def block(cls, **over):
        router = ("atomesh launch --host 0.0.0.0 --port 8000 --pd-disaggregation "
                  "--prefill http://10.0.1.11:8010 --decode http://10.0.2.21:8020 --policy random "
                  "--backend atom --log-level info --disable-health-check --disable-circuit-breaker")
        return {"topology": "pd_disagg", "shared_fs": "/w", "backend": "atom", "model": cls.MODEL,
                "serve_port": 8000, "tp_by_role": {"prefill": 8, "decode": 8},
                "replicas_by_role": {"prefill": 1, "decode": 1},
                "nodes": [{"host": "10.0.1.11", "role": "prefill", "launch_command": cls.command("prefill", 8010)},
                          {"host": "10.0.2.21", "role": "decode", "launch_command": cls.command("decode", 8020)}],
                "router": {"host": "10.0.0.10", "launch_command": router}, **over}

    def test_the_guides_commands_are_accepted_as_written(self):
        spec = mn.normalize_spec(self.block(), 8)
        self.assertEqual([(n["host"], n["port"], n.get("bootstrap_port")) for n in spec["nodes"]],
                         [("10.0.1.11", 8010, None), ("10.0.2.21", 8020, None)])
        self.assertEqual([(x["role"], x["tp"]) for x in spec["layout"]], [("prefill", 8), ("decode", 8)])
        self.assertEqual((spec["router"]["host"], spec["router"]["port"]), ("10.0.0.10", 8000))

    def test_the_guides_env_is_the_commands_own_not_the_launchers(self):
        env = mn.engine_facts("atom", self.command("prefill", 8010))["env"]
        self.assertEqual(env, ["AITER_LOG_LEVEL=WARNING", "MC_ENABLE_DEST_DEVICE_AFFINITY=1"])

    def test_a_decode_command_on_the_prefill_node_is_refused(self):
        block = self.block()
        block["nodes"][0]["launch_command"] = self.command("decode", 8010)
        with self.assertRaisesRegex(ValueError, "prefill node but its command serves 'decode'"):
            mn.normalize_spec(block, 8)


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.spec = {"nodes": ["10.10.0.166", "10.10.0.32"], "shared_fs": self.tmp,
                     "state": os.path.join(self.tmp, "mn_state.json")}
        self.tp = 16
        self.probes = [FC54, C489]
        self.sent = []
        self.run_reply = node_reply
        # The driver: not one of the nodes, sees no GPU, reaches every port it dials.
        self.here = ("sandbox/b", ("eth0", "10.0.9.9", 24))
        self.dialed, self.reaches, self.gpus = [], True, 0
        # The InferenceX client's check on this machine: the model each call asked about, and its answer.
        self.ix_models, self.ix_error, self.client = [], "", "inferencex"
        self.cmds_asked, self.not_installed = {}, set()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def handler(self, task, node, args):
        if task is mn.probe_node:
            self.cmds_asked[node["rank"]] = args[1]
            return dict(F293 if node["rank"] == "lb" else self.probes[node["rank"]],
                        missing_cmds=[c for c in args[1] if c in self.not_installed])
        self.sent.append((node, args[0]))
        return dict(self.run_reply(node, args[0]))

    def check(self, here=None, pin_env=None, argv=()):
        with contextlib.ExitStack() as stack:
            stack.enter_context(fake_ssh(self.handler))
            stack.enter_context(on_machine(*self.here))
            stack.enter_context(mock.patch.object(mn, "HERE", here or self.tmp))
            stack.enter_context(mock.patch.dict(os.environ, {"GEAK_MN_SPEC": json.dumps({**self.spec, "tp": self.tp}),
                                                             "BENCH_CLIENT": self.client}))
            os.environ.pop("GEAK_MN_STATE", None)
            if pin_env is not None:
                os.environ["GEAK_MN_STATE"] = pin_env
            stack.enter_context(mock.patch.object(
                mn, "prove_shared", lambda s, nodes: {"per_node": [{"ok": True} for _ in nodes]}))
            stack.enter_context(mock.patch.object(
                mn, "dials_here", lambda ip, port: self.dialed.append((ip, port)) or self.reaches))
            stack.enter_context(mock.patch.object(mn, "visible_gpus", lambda: self.gpus))
            stack.enter_context(mock.patch.object(
                mn, "inferencex_client_error", lambda model: self.ix_models.append(model) or self.ix_error))
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                rc = mn.cmd_check(list(argv))
        tagged = {tag: json.loads(ln[len(tag):]) for ln in out.getvalue().splitlines()
                  for tag in (mn.CHECK_TAG, mn.PROMPT_TAG) if ln.startswith(tag)}
        self.verdict, self.prompt_args = tagged[mn.CHECK_TAG], tagged.get(mn.PROMPT_TAG)
        return rc, err.getvalue()

    def pin(self):
        with open(self.spec["state"], encoding="utf-8") as f:
            return json.load(f)

    def provide(self):
        """1P1D from launch_commands; the router is a third machine (node-f293) with no GPU work."""
        self.spec = provided_block(prefill=("10.10.0.166",), decode=("10.10.0.32",),
                                   router="10.10.0.183", shared_fs=self.tmp, state=self.spec["state"])
        self.tp = 8

    def test_check_runs_on_a_driver_that_is_no_node_and_on_a_node(self):
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.here = ("node-c489/b", ("ens50f0", "10.10.0.32", 24))
        rc, err = self.check()
        self.assertEqual(rc, 0, err)

    def prompt_check(self, pin_env, **spec):
        """check --prompt as the main session runs it: no state in the spec, the pin is GEAK_MN_STATE."""
        spec = {"shared_fs": self.tmp, "work_dir": os.path.join(self.tmp, "exp", "r1"), **spec}
        self.spec = {"nodes": ["10.10.0.166", "10.10.0.32"], **{k: v for k, v in spec.items() if v is not None}}
        os.makedirs(os.path.join(self.tmp, "exp", "r1"), exist_ok=True)
        gpu = {"gfx": "gfx942", "target": "unknown", "marketing_name": "AMD Instinct MI300X", "physical_cu_count": 304}
        self.probes = [{**FC54, "gpu": gpu}, {**C489, "gpu": gpu}]
        with mock.patch.object(mn, "stage_tools", lambda work_dir: os.path.join(work_dir, ".mn_tools")):
            return self.check(pin_env=pin_env, argv=["--prompt"])

    def test_prompt_check_pins_at_geak_mn_state_and_prints_the_workflow_args(self):
        pin = os.path.join(self.tmp, "pins", "r1", "mn_state.json")
        rc, err = self.prompt_check(pin)
        self.assertEqual(rc, 0, err)
        with open(pin, encoding="utf-8") as f:
            self.assertEqual([n["ip"] for n in json.load(f)["nodes"]], ["10.10.0.166", "10.10.0.32"])
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "pins", "r1", "mn_check.json")))
        a = self.prompt_args
        self.assertEqual([a["tp"], a["eval_dir"], a["expected_gfx"], a["expected_target"]],
                         [16, self.spec["work_dir"], "gfx942", "unknown"])
        self.assertEqual(a["multinode"], {"nodes": ["10.10.0.166", "10.10.0.32"], "shared_fs": self.tmp,
                                          "state": pin, "commands_in_pin": True})
        self.assertEqual([a["multinode_check"]["verdict"], a["multinode_check"]["spec"]["state"]], ["ok", pin])

    def test_prompt_check_refuses_without_a_matching_conventional_pin(self):
        good = os.path.join(self.tmp, "pins", "r1", "mn_state.json")
        cases = {
            None: "GEAK_MN_STATE is not set: start Claude with GEAK_MN_STATE=",
            os.path.join(self.tmp, "mn_state.json"): "is not " + f"{self.tmp}/pins/<run>/mn_state.json",
            os.path.join(self.tmp, "pins", "r 1", "mn_state.json"): "<run>: letters, digits",
            os.path.join(self.tmp, "pins", "r1", "pin.json"): "is not " + f"{self.tmp}/pins/<run>/mn_state.json",
        }
        for env, shown in cases.items():
            rc, _ = self.prompt_check(env)
            self.assertEqual([rc, self.verdict["verdict"], self.prompt_args], [2, "refused", None], env)
            self.assertIn(shown, self.verdict["problems"][0], env)
        rc, _ = self.prompt_check(good, state=os.path.join(self.tmp, "pins", "r2", "mn_state.json"))
        self.assertIn("is not GEAK_MN_STATE=", self.verdict["problems"][0])

    def test_prompt_check_takes_shared_fs_and_eval_dir_from_the_pin_path(self):
        pin = os.path.join(self.tmp, "pins", "r1", "mn_state.json")
        rc, err = self.prompt_check(pin, shared_fs=None, work_dir=None)
        self.assertEqual(rc, 0, err)
        a = self.prompt_args
        self.assertEqual([os.path.normpath(a["eval_dir"]), os.path.normpath(a["multinode"]["shared_fs"])],
                         [os.path.join(self.tmp, "exp", "r1"), os.path.normpath(self.tmp)])
        rc, _ = self.prompt_check(pin, shared_fs=os.path.join(self.tmp, "exp"), work_dir=None)
        self.assertIn("is not " + os.path.join(self.tmp, "exp") + "/pins/<run>/mn_state.json",
                      self.verdict["problems"][0])

    def test_prompt_check_keeps_another_runs_pin_and_reruns_its_own(self):
        pin = os.path.join(self.tmp, "pins", "r1", "mn_state.json")
        os.makedirs(os.path.dirname(pin))
        with open(pin, "w", encoding="utf-8") as f:
            json.dump({"nodes": [{"ip": "10.9.9.1"}, {"ip": "10.9.9.2"}]}, f)
        rc, _ = self.prompt_check(pin)
        self.assertEqual(rc, 2)
        self.assertIn("already pins other machines (10.9.9.1, 10.9.9.2)", self.verdict["problems"][0])
        with open(pin, "w", encoding="utf-8") as f:
            json.dump({"nodes": [{"ip": "10.10.0.32"}, {"ip": "10.10.0.166"}]}, f)
        rc, err = self.prompt_check(pin)
        self.assertEqual(rc, 0, err)

    def test_a_check_without_prompt_ignores_geak_mn_state(self):
        rc, err = self.check(pin_env=os.path.join(self.tmp, "elsewhere.json"))
        self.assertEqual([rc, self.prompt_args], [0, None], err)
        self.assertTrue(os.path.isfile(self.spec["state"]))

    def test_takeover_stops_the_service_on_every_machine_before_the_probe(self):
        self.provide()
        order, handler = [], self.handler
        self.handler = lambda task, node, args: (order.append(
            ("probe" if task is mn.probe_node else "takeover" if "takeover:" in args[0] else "run", node["ip"])),
            handler(task, node, args))[1]
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertNotIn("takeover", [what for what, _ in order])
        order.clear()
        with mock.patch.dict(os.environ, {"GEAK_MN_TAKEOVER": "1"}):
            rc, err = self.check()
        self.assertEqual(rc, 0, err)
        took = [ip for what, ip in order if what == "takeover"]
        self.assertEqual(sorted(took), ["10.10.0.166", "10.10.0.183", "10.10.0.32"])
        self.assertLess(max(i for i, (what, _) in enumerate(order) if what == "takeover"),
                        min(i for i, (what, _) in enumerate(order) if what == "probe"))
        script = next(s for n, s in self.sent if "takeover:" in s)
        self.assertEqual(sorted(set(re.findall(r"/:([0-9A-F]{4})\$/", script))), ["1F40", "2326"])

    @unittest.skipUnless(shutil.which("bash") and sys.platform.startswith("linux"), "needs linux bash")
    def test_takeover_stops_the_engine_group_on_the_port_and_nothing_else(self):
        ports = []
        for _ in range(2):
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                ports.append(s.getsockname()[1])
        listen = (f"{sys.executable} -c 'import socket, subprocess, sys, time; s = socket.socket(); "
                  "s.bind((\"127.0.0.1\", int(sys.argv[1]))); s.listen(); "
                  "w = subprocess.Popen([\"sleep\", \"60\"]); print(w.pid, flush=True); time.sleep(60)'")
        def alive(pid):
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                    return f.read().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False

        def default_sigterm():
            # An earlier test in this process may leave SIGTERM ignored, and exec keeps SIG_IGN.
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGTERM])

        engine = "python3 -m sglang.launch_server --port"
        procs = {name: subprocess.Popen(["bash", "-c", f"exec -a {shlex.quote(name)} {cmd}"], start_new_session=True,
                                        stdout=subprocess.PIPE, text=True, preexec_fn=default_sigterm)
                 for name, cmd in ((engine, f"{listen} {ports[0]}"),
                                   ("python3 -m sglang.launch_server elsewhere", "sleep 60"),
                                   ("redis-server", f"{listen} {ports[1]}"))}
        try:
            worker = int(procs[engine].stdout.readline())
            for _ in range(100):
                if all(f":{p:04X} " in open("/proc/net/tcp").read() for p in ports):
                    break
                time.sleep(0.1)
            # No rocm-smi on this PATH: the wait for free cards reads none and ends.
            out = subprocess.run(["bash", "-s"], input=mn.takeover_script(ports, 0.9), text=True,
                                 env={**os.environ, "PATH": "/usr/bin:/bin"},
                                 capture_output=True, timeout=30, check=True).stdout
            self.assertIn(f"takeover: stopping {procs[engine].pid} ", out)
            time.sleep(0.5)
            self.assertFalse(alive(procs[engine].pid))
            self.assertFalse(alive(worker), "the worker in its group goes too")
            self.assertEqual([n for n, p in procs.items() if alive(p.pid)],
                             ["python3 -m sglang.launch_server elsewhere", "redis-server"])
        finally:
            for p in procs.values():
                with contextlib.suppress(OSError):
                    os.killpg(p.pid, signal.SIGKILL)

    def test_a_driver_that_sees_a_gpu_is_refused(self):
        self.gpus = 8
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("sees 8 GPU(s)", err)
        self.assertIn("ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=", err)
        self.assertFalse(os.path.exists(self.spec["state"]))

    def test_the_driver_must_reach_the_client_port(self):
        self.reaches = False
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("cannot reach the client port 10.10.0.166:30890 on rank0", err)
        self.assertEqual(self.dialed, [("10.10.0.166", 30890)])

    def test_an_unset_client_is_bench_e2es_native(self):
        self.client = ""
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.pin()["bench_client"], "native")
        self.assertEqual(self.ix_models, [])

    def test_the_inferencex_client_needs_its_checkout_here(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {"INFERENCEX_PATH": root}):
            os.environ.pop("INFERENCEX_BENCH_SERVING", None)
            self.assertIn(f"INFERENCEX_PATH={root} has no benchmark_serving.py on this machine",
                          mn.inferencex_client_error(""))
            os.makedirs(os.path.join(root, "utils", "bench_serving"))
            open(os.path.join(root, "utils", "bench_serving", "benchmark_serving.py"), "w").close()
            self.assertNotIn("benchmark_serving.py", mn.inferencex_client_error(""))

    def test_the_inferencex_client_must_run_here(self):
        self.spec["model"] = "/models/R1"
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.ix_models, ["/models/R1"])
        self.assertEqual(self.pin()["bench_client"], "inferencex")
        self.ix_error = "python3 cannot import numpy, aiohttp, tqdm, transformers, huggingface_hub: No module named 'aiohttp'"
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("the InferenceX bench client runs on this machine and python3 cannot import", err)

    def test_the_native_client_must_import_on_rank0_and_reach_the_port_from_there(self):
        self.client, self.spec["backend"] = "native", "sglang"
        reply = self.run_reply
        self.run_reply = lambda node, script: (
            {"rc": 1, "out": "", "err": "ModuleNotFoundError: No module named 'sglang'"}
            if "import sglang.bench_serving" in script else reply(node, script))
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("BENCH_CLIENT=native runs on rank0 node-fc54, which cannot import sglang.bench_serving", err)
        self.assertEqual(self.ix_models, [])
        self.run_reply = reply
        self.provide()
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.pin()["bench_client"], "native")
        rank0 = "10.10.0.166"
        dialed_lb = [s for n, s in self.sent if n["ip"] == rank0 and "/dev/tcp/10.10.0.183/" in s]
        self.assertTrue(dialed_lb, "rank0 dials the load balancer the client talks to")

    def test_aiperf_is_checked_by_the_agentx_preflight(self):
        self.client = "agentx"
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.ix_models, [])
        self.assertFalse([s for _, s in self.sent if "bench_serving" in s or "benchmarks" in s])

    def test_a_run_directory_off_the_shared_fs_is_refused(self):
        self.spec["work_dir"] = "/somewhere/else"
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("the run directory /somewhere/else is not under", err)

    def test_the_kernel_tools_are_staged_in_the_run_directory(self):
        self.spec["work_dir"] = os.path.join(self.tmp, "eval")
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        tools = self.pin()["tools_dir"]
        self.assertEqual(tools, os.path.join(self.tmp, "eval", ".mn_tools"))
        for name in mn.TOOLS:
            with open(os.path.join(mn.KERNEL_SCRIPTS, name), "rb") as src, open(os.path.join(tools, name), "rb") as dst:
                self.assertEqual(src.read(), dst.read(), name)

    def test_a_bad_spec_is_a_verdict_not_a_traceback(self):
        self.spec["topology"] = "ring"
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("GEAK_MN_SPEC: unknown topology", err)
        self.assertEqual(json.load(open(os.path.join(self.tmp, "mn_check.json")))["verdict"], "refused")

    def test_a_node_ssh_cannot_reach_is_a_verdict_not_a_traceback(self):
        reply = self.handler

        def handler(task, node, args):
            if task is mn.probe_node and node["rank"] == 1:
                raise RuntimeError("probe on 10.10.0.32 returned nothing (rc=255): Permission denied (publickey)")
            return reply(task, node, args)
        self.handler = handler
        rc, err = self.check()
        self.assertEqual((rc, self.verdict["verdict"]), (2, "refused"))
        self.assertIn("10.10.0.32 returned nothing (rc=255): Permission denied", self.verdict["problems"][0])
        self.assertFalse(os.path.exists(self.spec["state"]))

    def test_the_handoffs_nodes_become_the_pin(self):
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        state = self.pin()
        self.assertEqual(state["master_ip"], "10.10.0.166")
        self.assertEqual((state["topology"], state["mode"], state["mn_dir"]), ("tp_span", "generated", self.tmp))
        self.assertNotIn("transport", state)
        self.assertEqual([n["node_id"] for n in state["nodes"]], ["node-fc54/b", "node-c489/b"])
        self.assertEqual([(n["tp"], n["gpus"]) for n in state["nodes"]], [(16, 8), (16, 8)])

    def test_a_passed_check_hands_back_the_spec_and_marks_nothing_machine_wide(self):
        with mock.patch.object(mn, "_write_json", wraps=mn._write_json) as written:
            rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.verdict["verdict"], "ok")
        self.assertEqual(self.verdict["spec"]["state"], self.spec["state"])
        self.assertEqual(self.verdict["spec"]["layout"], [{"tp": 16, "gpus": 8}, {"tp": 16, "gpus": 8}])
        self.assertEqual(json.load(open(os.path.join(self.tmp, "mn_check.json")))["verdict"], "ok")
        self.assertEqual([n["ngpu"] for n in self.pin()["nodes"]], [8, 8])
        paths = [c.args[0] for c in written.call_args_list]
        self.assertTrue(paths and all(mn.under(p, self.tmp) for p in paths), paths)
        self.assertNotIn("GEAK_MN_STATE", os.environ, "the check sets no pin for its caller")

    def test_the_callers_pin_environment_is_not_required(self):
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        rc, err = self.check(pin_env="/other/mn_state.json")
        self.assertEqual(rc, 0, err)

    def test_one_node_is_a_single_machine_server(self):
        self.spec["nodes"], self.tp = ["10.10.0.166"], 8
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual([(n["tp"], n["gpus"]) for n in self.pin()["nodes"]], [(8, 8)])
        self.assertEqual([s for n, s in self.sent if "/dev/tcp/" in s], [], "a single node has no route between nodes")
        self.assertEqual(self.dialed, [("10.10.0.166", 30890)])

    def test_the_other_nodes_must_reach_the_dist_init_port(self):
        self.run_reply = lambda node, script: (
            {"rc": 1, "out": "", "err": "Connection timed out"} if "/dev/tcp/" in script else node_reply(node, script))
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("rank1 node-c489 cannot reach the dist-init port 10.10.0.166:30531 on rank0", err)
        listen = [s for n, s in self.sent if "s.listen(64)" in s and ",30531)" in s]
        self.assertEqual(len(listen), 1)
        self.assertTrue(any(s.startswith("kill 99") for n, s in self.sent), "the listener is stopped")
        self.assertEqual(json.load(open(os.path.join(self.tmp, "mn_check.json")))["verdict"], "refused")

    def test_pd_tests_the_ports_each_side_dials(self):
        self.spec["topology"], self.tp = "pd_disagg", 8
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        dials = sorted((n["ip"], re.search(r"/dev/tcp/(\S+)'", s).group(1)) for n, s in self.sent if "/dev/tcp/" in s)
        # master (prefill head) dials the decode HTTP port; decode dials prefill's bootstrap port.
        self.assertEqual(dials, [("10.10.0.166", "10.10.0.32/30892"), ("10.10.0.32", "10.10.0.166/30898")])
        # The driver dials the LB and both engines' HTTP ports (client, health, profiler).
        self.assertEqual(self.dialed, [("10.10.0.166", 30890), ("10.10.0.166", 30891), ("10.10.0.32", 30892)])

    def test_pd_transport_settings_are_pinned(self):
        self.spec.update(topology="pd_disagg", pd={"backend": "mooncake", "ib_device": "mlx5_0"})
        self.tp = 8
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        pd = mn.pd_config(self.pin())
        self.assertEqual((pd["transfer_backend"], pd["ib_device"], pd["lb"]), ("mooncake", "mlx5_0", "router"))

    def test_too_little_free_vram_is_refused_with_the_reason(self):
        self.probes = [FC54, dict(C489, free_vram_mib=50000)]
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("rank1 node-c489: its fullest card has 50000 of 192000 MiB free", err)
        report = json.load(open(os.path.join(self.tmp, "mn_check.json")))
        self.assertEqual(report["verdict"], "refused")
        self.assertIn("50000 of 192000 MiB", report["problems"][0])
        self.assertFalse(os.path.exists(self.spec["state"]))

    def test_a_bound_port_is_refused(self):
        self.probes = [dict(FC54, busy_ports=[30890]), C489]
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("rank0 node-fc54: port(s) [30890] already bound", err)

    def test_nodes_on_different_stacks_are_refused(self):
        self.probes = [dict(FC54, sw={"sglang": "0.5.1"}), dict(C489, sw={"sglang": "0.5.2"})]
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("the nodes load different stacks", err)

    def test_nodes_with_different_gpus_are_refused(self):
        mi300 = {"gfx": "gfx942", "target": "unknown", "marketing_name": "AMD Instinct MI300X", "physical_cu_count": 304}
        self.probes = [dict(FC54, gpu=mi300), dict(C489, gpu=dict(mi300, marketing_name="AMD Instinct MI308X",
                                                                  physical_cu_count=80))]
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("the nodes have different GPUs", err)

    def test_pd_engines_with_different_tp_are_pinned_per_rank(self):
        self.spec.update(topology="pd_disagg", tp_by_role={"prefill": 8, "decode": 4})
        self.tp = 8
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual([(n["role"], n["tp"], n["gpus"]) for n in self.pin()["nodes"]],
                         [("prefill", 8, 8), ("decode", 4, 4)])

    def test_a_tp_that_does_not_split_over_the_nodes_is_refused(self):
        self.tp = 15
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("TP=15 does not split evenly over 2 nodes", err)

    def test_too_few_cards_is_refused_and_nothing_is_pinned(self):
        self.probes = [dict(p, ngpu=4) for p in self.probes]
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("has 4 GPUs, needs 8", err)
        self.assertFalse(os.path.exists(self.spec["state"]))

    def test_pd_disagg_takes_exactly_two_nodes(self):
        self.spec["topology"] = "pd_disagg"
        self.spec["nodes"].append("10.10.0.183")
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("pd_disagg needs 2 nodes", err)

    def test_a_shared_fs_that_is_not_a_directory_is_refused(self):
        missing = os.path.join(self.tmp, "missing")
        self.spec.update(shared_fs=missing, state=os.path.join(missing, "mn_state.json"))
        rc, err = self.check(here=missing)
        self.assertEqual(rc, 2)
        self.assertIn("is not a directory here", err)

    def test_geak_need_not_be_on_the_shared_fs(self):
        rc, err = self.check(here="/somewhere/else")
        self.assertEqual(rc, 0, err)

    def test_ssh_settings_and_a_nodes_own_ssh_are_pinned(self):
        self.spec.update(ssh={"key": "/k/id", "port": 2233},
                         nodes=[{"host": "10.10.0.166", "ssh": {"port": 2244}}, "10.10.0.32"])
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        state = self.pin()
        self.assertEqual(state["ssh"], {"key": "/k/id", "port": 2233})
        self.assertEqual([n.get("ssh") for n in state["nodes"]], [{"port": 2244}, None])

    def test_provided_commands_pin_their_ports_and_the_router_machine(self):
        self.provide()
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        state = self.pin()
        self.assertEqual((state["mode"], state["backend"], state["master_ip"]), ("provided", "sglang", "10.10.0.183"))
        self.assertEqual([(n["role"], n["port"], n.get("bootstrap_port")) for n in state["nodes"]],
                         [("prefill", 8000, 8998), ("decode", 8000, None)])
        self.assertEqual(state["nodes"][1]["launch_command"], sg_cmd("decode"))
        router = state["router"]
        self.assertEqual((router["rank"], router["node_id"], router["port"]), ("lb", "node-f293/b", 8000))
        self.assertEqual(router["launch_command"], self.spec["router"]["launch_command"])
        self.assertNotIn("ngpu", router, "the router holds no GPU")

    def test_provided_ports_are_dialed_where_the_commands_bind_them(self):
        self.provide()
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        dials = sorted((n["ip"], re.search(r"/dev/tcp/(\S+)'", s).group(1)) for n, s in self.sent if "/dev/tcp/" in s)
        # The router dials both engines; decode dials prefill's bootstrap port.
        self.assertEqual(dials, [("10.10.0.183", "10.10.0.166/8000"), ("10.10.0.183", "10.10.0.32/8000"),
                                 ("10.10.0.32", "10.10.0.166/8998")])
        self.assertEqual(self.dialed, [("10.10.0.183", 8000), ("10.10.0.166", 8000), ("10.10.0.32", 8000)])

    def test_a_busy_router_port_is_refused(self):
        self.provide()
        with mock.patch.dict(F293, busy_ports=[8000]):
            rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("router node-f293: port 8000 already bound", err)
        # A router serving it (the platform's) is ours to replace: launch's teardown kills it.
        with mock.patch.dict(F293, busy_ports=[8000], lb_procs=1):
            rc, err = self.check()
        self.assertEqual(rc, 0, err)

    def test_each_provided_command_must_resolve_on_its_machine(self):
        self.provide()
        self.spec["router"]["launch_command"] = self.spec["router"]["launch_command"].replace(
            "python3 -m sglang_router.launch_router", "vllm-router")
        self.not_installed = {"vllm-router"}
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("router node-f293: 'vllm-router' is not on PATH in the shell mn.py launches it from", err)
        self.assertEqual((self.cmds_asked[0], self.cmds_asked["lb"]),
                         (["python3", "setsid", "rocm-smi", "ps", "curl"], ["vllm-router", "setsid", "ps", "curl"]))

    def test_a_missing_setsid_is_named_not_reported_as_a_dead_port(self):
        self.provide()
        self.not_installed = {"setsid"}
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("'setsid' is not on PATH", err)
        self.assertNotIn("nothing listening", err)
        self.assertFalse([s for _n, s in self.sent if "/dev/tcp/" in s], "no port probe runs")

    def test_ip_is_required_only_where_mn_finds_the_nic(self):
        self.not_installed = {"ip"}
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("'ip' is not on PATH", err)
        self.assertNotIn("has no interface", err)
        self.provide()
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertNotIn("ip", self.cmds_asked[0])

    def test_a_missing_rocm_smi_is_the_one_gpu_problem_reported(self):
        self.not_installed = {"rocm-smi"}
        with mock.patch.dict(FC54, ngpu=0, free_vram_mib=None, total_vram_mib=None):
            rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("'rocm-smi' is not on PATH", err)
        self.assertNotIn("GPUs, needs", err)
        self.assertNotIn("MiB free", err)

    def test_rocm_smi_without_a_gpu_line_says_so(self):
        with mock.patch.dict(FC54, ngpu=0):
            rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("rocm-smi --showuse printed no 'GPU use (%)' line", err)
        self.assertNotIn("has 0 GPUs", err)

    def test_a_missing_ps_or_curl_degrades_and_is_pinned(self):
        self.not_installed = {"ps", "curl"}
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.pin()["degraded"], {mn._short(p["hostname"]): ["ps", "curl"] for p in self.probes})
        self.not_installed = set()
        self.assertEqual(self.check()[0], 0)
        self.assertNotIn("degraded", self.pin())

    def test_a_compound_or_path_command_is_not_judged(self):
        self.provide()
        router = self.spec["router"]["launch_command"]
        for line in (f"source /opt/venv/bin/activate && {router}", "./run_router.sh --port 8000"):
            self.assertEqual(mn.plain_argv0(line), "")
        self.assertEqual(mn.plain_argv0("A=1 vllm-router --port 8000"), "vllm-router")

    def test_a_generated_launch_asks_only_for_the_node_tools(self):
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        self.assertEqual(set(map(tuple, self.cmds_asked.values())), {("setsid", "rocm-smi", "ip", "ps", "curl")})

    def one_machine(self, decode_port=8002):
        """1P1D on node-fc54: prefill on cards 0-3 at :8001, decode on 4-7, the router at :8000."""
        host = "10.10.0.166"
        prefill = sg_cmd("prefill").replace("--tp-size 8", "--tp-size 4").replace("--port 8000", "--port 8001")
        decode = sg_cmd("decode").replace("--tp-size 8", "--tp-size 4").replace("--port 8000", f"--port {decode_port}")
        self.spec = provided_block(prefill=(host,), decode=(host,), router=host, tp_by_role={"prefill": 4, "decode": 4},
                                   shared_fs=self.tmp, state=self.spec["state"])
        self.spec["nodes"] = [{"host": host, "role": "prefill", "launch_command": prefill, "gpu_ids": "0,1,2,3"},
                              {"host": host, "role": "decode", "launch_command": decode, "gpu_ids": "4,5,6,7"}]
        self.spec["router"]["launch_command"] = (
            f"python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://{host}:8001 8998 "
            f"--decode http://{host}:{decode_port} --host 0.0.0.0 --port 8000 --model-path /m")
        self.tp = 4
        reply = self.handler
        self.handler = lambda task, node, args: dict(FC54) if task is mn.probe_node else reply(task, node, args)

    def test_one_machine_serves_1p1d_on_disjoint_cards(self):
        self.one_machine()
        rc, err = self.check()
        self.assertEqual(rc, 0, err)
        state = self.pin()
        self.assertEqual([(n["role"], n["node_id"], n["port"], n["gpu_ids"]) for n in state["nodes"]],
                         [("prefill", "node-fc54/b", 8001, [0, 1, 2, 3]), ("decode", "node-fc54/b", 8002, [4, 5, 6, 7])])
        self.assertEqual((state["router"]["node_id"], state["router"]["port"]), ("node-fc54/b", 8000))

    def test_engines_on_one_machine_must_bind_their_own_ports(self):
        self.one_machine(decode_port=8001)
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("rank0 and rank1 both bind port 8001 on node-fc54", err)

    def test_free_vram_is_judged_on_the_cards_a_rank_names(self):
        self.one_machine()
        crowded = dict(FC54, free_vram_mib=90000, card_total_mib=[192000] * 8,
                       card_free_mib=[90000, 90000, 90000, 90000, 190000, 190000, 190000, 190000])
        self.handler = lambda task, node, args, reply=self.handler: (
            dict(crowded) if task is mn.probe_node else reply(task, node, args))
        rc, err = self.check()
        self.assertEqual(rc, 2)
        self.assertIn("rank0 node-fc54: its fullest card has 90000 of 192000 MiB free", err)
        self.assertNotIn("rank1 node-fc54: its fullest card", err, "decode's cards 4-7 are free")


class ActivePinTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        os.environ.pop("GEAK_MN_STATE", None)

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_geak_mn_state_is_the_only_source(self):
        self.assertEqual(mn.active_pin(), "")
        os.environ["GEAK_MN_STATE"] = "/x/pin.json"
        self.assertEqual(mn.active_pin(), "/x/pin.json")
        os.environ["GEAK_MN_STATE"] = ""
        self.assertEqual(mn.active_pin(), "")

    def test_no_tool_falls_back_to_a_machine_wide_pointer(self):
        root = os.path.join(SCRIPTS_DIR, os.pardir, os.pardir)
        for rel in ("e2e_workflow/scripts/multi_node/mn.py", "e2e_workflow/scripts/bench_e2e.sh",
                    "kernel_workflow/scripts/gpu_lock.sh", "kernel_workflow/scripts/profile_kernel.sh"):
            with open(os.path.join(root, *rel.split("/")), encoding="utf-8") as f:
                self.assertNotIn("/state_path", f.read(), rel)
        self.assertFalse(hasattr(mn, "ACTIVE_PIN"))

    def test_the_lease_dir_is_the_one_gpu_lock_and_the_leases_share(self):
        pin, leases = os.path.join(self.tmp, "mn_state.json"), os.path.join(self.tmp, ".mn_lease")
        with open(pin, "w", encoding="utf-8") as f:
            json.dump({"shared_fs": self.tmp, "nodes": [], "tools_dir": "/w/run/.mn_tools"}, f)
        os.environ["GEAK_MN_STATE"] = pin
        with contextlib.redirect_stdout(io.StringIO()) as out:
            mn.cmd_active_pin(["--lease-dir"])
        self.assertEqual(out.getvalue().strip(), f"{pin}\t{leases}\t/w/run/.mn_tools")
        node = {"hostname": "node-fc54.example"}
        self.assertEqual(mn.lease_file({"shared_fs": self.tmp}, node, 3),
                         os.path.join(leases, "node-fc54.example.gpu3.lock"))
        twin = {"hostname": "node-fc54.other"}
        self.assertNotEqual(mn.lease_file({"shared_fs": self.tmp}, twin, 3),
                            mn.lease_file({"shared_fs": self.tmp}, node, 3), "same first label, other machine")
        gpu_lock = open(os.path.join(SCRIPTS_DIR, os.pardir, os.pardir, "kernel_workflow", "scripts",
                                     "gpu_lock.sh"), encoding="utf-8").read()
        self.assertIn('LOCK_DIR="$_MN_LEASE_DIR"', gpu_lock)
        self.assertIn('_host="$(uname -n)"', gpu_lock)
        self.assertIn('LOCK_PREFIX="${_host}.gpu"', gpu_lock)
        self.assertIn('"${LOCK_DIR}/${LOCK_PREFIX}${GPU_ID}.lock"', gpu_lock)


class TransportTest(unittest.TestCase):
    NODE = {"rank": 1, "node_id": "node-c489/b1", "hostname": "node-c489", "ip": "10.0.0.2"}

    def state(self, **ssh):
        return {"ssh": ssh, "mn_dir": "/shared/mn", "nodes": [dict(self.NODE)]}

    def argv(self, node=None, **ssh):
        with on_machine("driver/b0"):
            return mn.ssh_argv(self.state(**ssh), node or self.NODE)

    def test_config_rejects_unknown_keys_and_roles(self):
        self.assertEqual(mn.ssh_config({}), {})
        for bad in ({"pasword": "x"}, [1]):
            with self.assertRaises(ValueError):
                mn.ssh_config(bad)

    def test_argv_carries_port_key_user_and_prefix(self):
        with on_machine("driver/b0"):
            argv = mn.ssh_argv(self.state(key="/k/id", port=2233, user="root", prefix="sudo -n docker exec -i c1"),
                               self.NODE)
        self.assertEqual(argv[argv.index("-p") + 1], "2233")
        self.assertEqual(argv[argv.index("-i") + 1], "/k/id")
        self.assertIn("StrictHostKeyChecking=accept-new", argv)
        self.assertEqual(argv[-2:], ["root@10.0.0.2", "sudo -n docker exec -i c1 bash -s"])

    def test_known_hosts_makes_host_keys_strict(self):
        argv = self.argv(known_hosts="/k/known")
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertIn("UserKnownHostsFile=/k/known", argv)
        self.assertEqual(argv[argv.index("-p") + 1], "22")
        self.assertEqual(argv[-2:], ["10.0.0.2", "bash -s"])

    def test_a_nodes_own_ssh_overrides_the_pins(self):
        argv = self.argv(dict(self.NODE, ssh={"port": 2244, "user": "geak"}), port=2233, user="root")
        self.assertEqual(argv[argv.index("-p") + 1], "2244")
        self.assertEqual(argv[-2], "geak@10.0.0.2")

    def test_this_machine_runs_without_ssh(self):
        with on_machine("node-c489/b1"):
            self.assertEqual(mn.ssh_argv(self.state(prefix="docker exec -i c"), self.NODE)[-2:], ["bash", "-s"])
            self.assertNotIn("ssh", mn.ssh_argv(self.state(), self.NODE))
            self.assertEqual(mn.ssh_argv(self.state(), dict(self.NODE, node_id="peer/b"))[0], "ssh")

    def test_this_machines_shell_drops_the_drivers_gpu_tool_stubs(self):
        stubs, real = os.path.join("t", mn.DRIVER_BIN_PREFIX + "ab12"), os.path.join("usr", "bin")
        with on_machine("node-c489/b1"), mock.patch.dict(os.environ, {"PATH": os.pathsep.join([stubs, real])}):
            self.assertIn(f"PATH={real}", mn.ssh_argv(self.state(), self.NODE))

    def test_before_the_pin_an_address_is_this_machine_unless_a_prefix_enters_a_container(self):
        host = {"node_id": "", "rank": 0, "ip": "10.0.0.2"}
        with on_machine("node-c489/b1", ("ens1", "10.0.0.2", 24)):
            self.assertEqual(mn.ssh_argv(self.state(), host)[0], "env")
            self.assertEqual(mn.ssh_argv(self.state(prefix="docker exec -i c"), host)[0], "ssh")

    @staticmethod
    def ssh_returns(rc, out, err=b""):
        return mock.patch.object(mn.subprocess, "run", side_effect=lambda *a, **k:
                                 subprocess.CompletedProcess([], rc, stdout=out, stderr=err))

    def test_probe_ships_mn_py_and_the_identity_probe_by_content(self):
        with on_machine("driver/b0"), self.ssh_returns(0, b'noise\nMN_PROBE={"hostname": "h"}\n') as run:
            out = mn.probe_all(self.state(), [self.NODE], [30000, 30001])
        self.assertEqual(out, [{"hostname": "h"}])
        sent = run.call_args.kwargs["input"]
        self.assertIsInstance(sent, bytes)
        self.assertNotIn(b"\r", sent)
        self.assertIn(b"python3 - probe 30000 30001 <<'GEAK_MN_PY'\n", sent)
        self.assertIn(b'MN_GPU_IDENTITY="$(python3 - 2>&1 <<', sent)
        for path in (os.path.join(MN, "mn.py"), mn.GPU_IDENTITY_SCRIPT):
            with open(path, "rb") as f:
                self.assertIn(f.read().replace(b"\r\n", b"\n"), sent.replace(b"\r\n", b"\n"))
        self.assertNotIn(b"/shared/mn", sent)
        self.assertIn(b"/proc/1/environ", sent)

    @unittest.skipUnless(shutil.which("bash") and sys.platform.startswith("linux"), "bash on Linux")
    def test_a_session_gets_the_containers_interpreter_ahead_of_sshds_path(self):
        pid1 = {"PATH": "/opt/venv/bin:/usr/bin", "PYTHONPATH": "", "LD_LIBRARY_PATH": "/opt/rocm/lib",
                "VIRTUAL_ENV": "/opt/venv", "NCCL_IB_HCA": "pod", "LWS_WORKER_INDEX": "1"}
        session = {"PATH": "/usr/bin:/bin", "PYTHONPATH": "/sess", "VIRTUAL_ENV": "/sess/venv",
                   "NCCL_IB_HCA": "session"}
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"".join(f"{k}={v}\0".encode() for k, v in pid1.items()) + b"1bad=x\0")
        self.addCleanup(os.unlink, f.name)
        script = mn.POD_ENV.replace("/proc/1/environ", f.name) + "".join(
            f'printf "%s\\n" "{k}=${{{k}-<unset>}}"\n' for k in pid1)
        out = subprocess.run(["env", "-i", *(f"{k}={v}" for k, v in session.items()), "bash", "-s"],
                             input=script, capture_output=True, text=True, check=True).stdout
        self.assertEqual(dict(ln.split("=", 1) for ln in out.splitlines()), {
            "PATH": "/opt/venv/bin:/usr/bin:/usr/bin:/bin", "PYTHONPATH": "/sess",
            "LD_LIBRARY_PATH": "/opt/rocm/lib", "VIRTUAL_ENV": "/opt/venv",
            "NCCL_IB_HCA": "session", "LWS_WORKER_INDEX": "1"})

    @unittest.skipUnless(shutil.which("bash") and sys.platform.startswith("linux"), "bash on Linux")
    def test_the_shipped_probe_runs_on_a_node_without_geak(self):
        node = {"rank": 0, "node_id": mn.local_identity(), "hostname": socket.gethostname(), "ip": "127.0.0.1"}
        with tempfile.TemporaryDirectory() as cwd:
            old = os.getcwd()
            os.chdir(cwd)
            try:
                out = mn.probe({"ssh": {}, "nodes": [node]}, node, [1])
            finally:
                os.chdir(old)
        self.assertEqual(out["hostname"], socket.gethostname())
        self.assertTrue(out["gpu"].get("gfx") or out["gpu"].get("error"))

    def test_a_probe_without_its_tag_is_an_error(self):
        with on_machine("driver/b0"), self.ssh_returns(127, b"", b"python3: not found"):
            with self.assertRaisesRegex(RuntimeError, "python3: not found"):
                mn.probe(self.state(), self.NODE)

    def test_a_node_that_answers_as_another_machine_is_refused(self):
        with on_machine("driver/b0"), self.ssh_returns(0, b"node-c489/b2\n"):
            with self.assertRaises(SystemExit) as exc:
                mn.resolve(self.state())
        self.assertIn("Refusing to substitute", str(exc.exception))

    def test_the_same_machine_resolves(self):
        with on_machine("driver/b0"), self.ssh_returns(0, b"node-c489/b1\n"):
            self.assertEqual(mn.resolve(self.state()), [self.NODE])

    @staticmethod
    def remote(code):
        """ssh replaced by a local python that runs `code` on what it is sent."""
        return mock.patch.object(mn, "ssh_argv", lambda state, node: [sys.executable, "-c", code])

    def test_stream_sends_bytes_and_returns_the_remote_exit_code(self):
        n = len((mn.POD_ENV + "echo hi\n").encode())
        code = f"import sys; sent = sys.stdin.buffer.read({n}); sys.exit(3 if sent.endswith(b'echo hi\\n') and b'\\r' not in sent else 1)"
        with self.remote(code):
            self.assertEqual(mn.ssh_stream(self.state(), self.NODE, "echo hi\n", 30), 3)

    def test_stream_keeps_stdin_open_and_hangs_up_at_its_timeout(self):
        # The remote waits for EOF, as an exec_script watchdog does: only the hang-up ends it.
        code = "import sys; sys.stdin.buffer.read(); sys.exit(5)"
        start = time.time()
        with self.remote(code):
            self.assertEqual(mn.ssh_stream(self.state(), self.NODE, "echo hi\n", 1), 5)
        self.assertLess(time.time() - start, 20)

    def test_exec_script_marks_the_hop_and_watches_stdin(self):
        script = mn.exec_script("echo hi\n", grace=7)
        self.assertTrue(script.startswith("{\nexport GEAK_MN_HOP=1\n"))
        self.assertIn('setsid bash "$body" </dev/null &', script)
        self.assertIn('pkill -TERM -s "$1"; sleep 7; pkill -KILL -s "$1"', script)
        self.assertIn("\necho hi\n\n", script)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("pkill") and sys.platform.startswith("linux"),
                         "bash + pkill on Linux")
    def test_a_hang_up_terms_the_command_then_kills_it(self):
        def run(body, grace, hang_up_after):
            # On a node this runs under a fresh sshd shell. Here it inherits the pytest process,
            # where an in-process run_e2e.main() earlier in the suite leaves SIGTERM ignored.
            proc = subprocess.Popen(["bash", "-s"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_DFL))
            proc.stdin.write(mn.exec_script(body, grace=grace).encode())
            proc.stdin.flush()
            time.sleep(hang_up_after)
            start = time.time()
            proc.stdin.close()
            out = proc.stdout.read().decode()
            return proc.wait(), out, time.time() - start

        rc, out, took = run("echo hop=$GEAK_MN_HOP; sleep 60\n", 30, 2)
        self.assertIn("hop=1", out)
        self.assertNotEqual(rc, 0)
        self.assertLess(took, 10, "TERM ends the command at once")
        rc, _out, took = run("trap '' TERM; sleep 60\n", 2, 2)
        self.assertNotEqual(rc, 0)
        self.assertLess(took, 15, "KILL follows the grace when TERM is ignored")


class RankLayoutTest(unittest.TestCase):
    def test_tp_span_splits_one_world_evenly(self):
        self.assertEqual(mn.rank_layout("tp_span", 16, 2),
                         [{"tp": 16, "gpus": 8}, {"tp": 16, "gpus": 8}])

    def test_dp_attention_with_ep_is_still_one_tp16_world(self):
        # dp2 tp8 ep16 on two nodes is sglang --tp-size 16; DP/EP ride in the server args.
        self.assertEqual([r["gpus"] for r in mn.rank_layout("tp_span", 16, 2)], [8, 8])

    def test_tp_span_refuses_an_uneven_or_short_world(self):
        for tp in (12, 1):
            with self.assertRaises(ValueError):
                mn.rank_layout("tp_span", tp, 4 if tp == 1 else 8)

    def test_pd_defaults_both_engines_to_tp_and_honours_tp_by_role(self):
        self.assertEqual([(r["role"], r["tp"]) for r in mn.rank_layout("pd_disagg", 8, 2)],
                         [("prefill", 8), ("decode", 8)])
        self.assertEqual(mn.rank_layout("pd_disagg", 8, 2, {"decode": 4})[1],
                         {"role": "decode", "tp": 4, "gpus": 4})

    def test_pd_refuses_a_third_node(self):
        with self.assertRaises(ValueError):
            mn.rank_layout("pd_disagg", 8, 3)

    def test_pd_decode_engine_over_two_nodes(self):
        # 1P (TP8) + 1D (dp2 tp8 ep16 = sglang --tp 16 over two nodes).
        layout = mn.rank_layout("pd_disagg", 8, 3, {"decode": 16}, {"decode": 2})
        self.assertEqual(layout, [
            {"role": "prefill", "tp": 8, "gpus": 8},
            {"role": "decode", "tp": 16, "gpus": 8, "engine_rank": 0, "engine_nnodes": 2},
            {"role": "decode", "tp": 16, "gpus": 8, "engine_rank": 1, "engine_nnodes": 2},
        ])
        with self.assertRaises(ValueError):
            mn.rank_layout("pd_disagg", 8, 2, {"decode": 16}, {"decode": 2})
        with self.assertRaises(ValueError):
            mn.rank_layout("pd_disagg", 8, 3, {"decode": 15}, {"decode": 2})


HAVE_SH = bool(shutil.which("bash"))

FAKE_ADAPTER = """\
adapter_dist_args() { echo "--nnodes $2 --node-rank $1 --dist-init-addr $3:$4"; }
adapter_launch() {
  echo "FINAL_ARGS=[$EXTRA_SERVER_ARGS]"
  echo "FINAL_ENV=[$EXTRA_ENV]"
  echo "GPU=$GPU HOST=$HOST PORT=$PORT TP=$TP MODEL=$MODEL"
  SERVER_PID=4242
}
"""


def adapter_root(tmp, name, body):
    """tmp as a scripts/ tree with adapters/<name>.sh; mn.py (HERE) looks only there."""
    os.makedirs(os.path.join(tmp, "multi_node"), exist_ok=True)
    os.makedirs(os.path.join(tmp, "adapters"), exist_ok=True)
    with open(os.path.join(tmp, "adapters", f"{name}.sh"), "w", encoding="utf-8") as f:
        f.write(body)
    return mock.patch.object(mn, "HERE", os.path.join(tmp, "multi_node"))


def rank_vars(tmp, **over):
    kw = dict(model="/models/m", tp=16, gpu="0,1,2,3,4,5,6,7", mem_fraction="0.90",
              port=30890, base_url="http://10.10.0.166:30890",
              log=os.path.join(tmp, "server.rank1.log"),
              profile_dir=os.path.join(tmp, "prof"), overlay="/ovl", pythonpath="",
              extra_env="SHARED_V=1 SWEPT_V=2",
              extra_args="--attention-backend dsv4 --page-size 64", engine="tp")
    kw.update(over)
    return mn.rank_env_vars(**kw)


def render(tmp, structural='adapter_dist_args 1 2 "$MASTER_ADDR" 30531', **over):
    # No node-facts head: it probes a real NIC.
    return mn.launch_script(["export MASTER_ADDR=10.10.0.166"], rank_vars(tmp, **over),
                            os.path.join(tmp, "fake.sh"), "adapter_launch", structural)


class Layering(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "fake.sh"), "w", encoding="utf-8") as f:
            f.write(FAKE_ADAPTER)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_script_delegates_to_the_adapter_for_the_launch_line(self):
        out = subprocess.run(["bash"], input=render(self.tmp),
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("STARTED_PID=4242", out.stdout)
        self.assertIn("GPU=0,1,2,3,4,5,6,7 HOST=0.0.0.0 PORT=30890", out.stdout)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_swept_flags_go_first_and_the_rank_triple_last(self):
        out = subprocess.run(["bash"], input=render(self.tmp),
                             capture_output=True, text=True)
        args = [l for l in out.stdout.splitlines() if l.startswith("FINAL_ARGS=")][0]
        self.assertLess(args.index("--page-size 64"), args.index("--node-rank 1"))
        self.assertIn("--nnodes 2 --node-rank 1 --dist-init-addr 10.10.0.166:30531",
                      args)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_env_reaches_the_adapter_as_given(self):
        out = subprocess.run(["bash"], input=render(self.tmp),
                             capture_output=True, text=True)
        env = [l for l in out.stdout.splitlines() if l.startswith("FINAL_ENV=")][0]
        self.assertEqual(env, "FINAL_ENV=[SHARED_V=1 SWEPT_V=2]")


class AdapterSeam(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name, body):
        p = os.path.join(self.tmp, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)
        return p

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_a_backend_that_cannot_say_how_it_spells_rank_is_refused(self):
        with adapter_root(self.tmp, "quiet", "adapter_launch() { :; }\n"):
            with self.assertRaises(SystemExit) as e:
                mn.resolve_adapter("quiet", self.tmp)
        self.assertIn("adapter_dist_args", str(e.exception))

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_an_adapter_off_the_shared_mount_is_refused(self):
        with adapter_root(self.tmp, "sglang", "adapter_dist_args() { echo x; }\n"):
            with self.assertRaises(SystemExit) as e:
                mn.resolve_adapter("sglang", os.path.join(self.tmp, "elsewhere"))
        self.assertIn("shared", str(e.exception))

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_real_sglang_adapter_declares_per_rank(self):
        root = os.path.realpath(os.path.join(HERE, "..", ".."))
        self.assertTrue(
            mn.resolve_adapter("sglang", root).endswith("adapters/sglang.sh"))

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_real_vllm_adapter_runs_rank0_serving_and_the_rest_headless(self):
        root = os.path.realpath(os.path.join(HERE, "..", ".."))
        path = mn.resolve_adapter("vllm", root)
        self.assertTrue(path.endswith("adapters/vllm.sh"))

        def dist(rank):
            return subprocess.run(
                ["bash", "-c", f". {shlex.quote(path)}; adapter_dist_args {rank} 2 10.0.0.1 30531"],
                capture_output=True, text=True, check=True).stdout.split()
        r0, r1 = dist(0), dist(1)
        for args in (r0, r1):
            self.assertEqual(args[args.index("--distributed-executor-backend") + 1], "mp")
            self.assertEqual(args[args.index("--nnodes") + 1], "2")
            self.assertEqual(args[args.index("--master-addr") + 1], "10.0.0.1")
            self.assertEqual(args[args.index("--master-port") + 1], "30531")
        self.assertEqual(r1[r1.index("--node-rank") + 1], "1")
        self.assertNotIn("--headless", r0)
        self.assertIn("--headless", r1)

    @unittest.skipUnless(shutil.which("bash") and sys.platform.startswith("linux"), "needs linux bash")
    def test_teardown_reaps_only_what_the_launch_started(self):
        # A rank started as launch starts it (setsid'd, pid recorded) whose leader died and left its
        # multiprocessing workers orphaned, beside strangers named like engines, workers and routers.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        kids_file = os.path.join(tmp, "kids")
        rank = ("import multiprocessing as mp, os, sys, time\nif __name__ == '__main__':\n"
                "    kids = [mp.get_context('spawn').Process(target=time.sleep, args=(60,)) for _ in range(2)]\n"
                "    [k.start() for k in kids]\n    open(sys.argv[1] + '.t', 'w').write(' '.join(str(k.pid) for k in kids))\n"
                "    os.rename(sys.argv[1] + '.t', sys.argv[1]); time.sleep(60)\n")
        ports = []
        for _ in range(2):
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                ports.append(s.getsockname()[1])
        listen = (f"{sys.executable} -c 'import socket, sys, time; s = socket.socket(); "
                  "s.bind((\"127.0.0.1\", int(sys.argv[1]))); s.listen(); time.sleep(60)'")

        def alive(pid):
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                    return f.read().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False

        procs = {name: subprocess.Popen(["bash", "-c", f"exec -a {shlex.quote(name)} {cmd}"], start_new_session=True)
                 for name, cmd in (("python3 -m sglang.launch_server", "sleep 60"), ("VLLM::Worker_TP0", "sleep 60"),
                                   ("python3 -c from multiprocessing.spawn import spawn_main", "sleep 60"),
                                   ("sglang::router", f"{listen} {ports[1]}"),
                                   ("sglang::router on the pin's port", f"{listen} {ports[0]}"))}
        kids = []
        try:
            with mock.patch.object(mn, "PID_DIR", tmp):
                spawn = (f"setsid {sys.executable} -c {shlex.quote(rank)} {kids_file} </dev/null >/dev/null 2>&1 &\n"
                         f"SERVER_PID=$!\n{mn.record_pid(0)}\necho $SERVER_PID")
                leader = int(subprocess.run(["bash", "-c", spawn], capture_output=True, text=True, check=True).stdout)
                script = mn.kill_script({"rank": 0}, ports[0])
            for _ in range(100):
                if os.path.exists(kids_file) and all(f":{p:04X} " in open("/proc/net/tcp").read() for p in ports):
                    break
                time.sleep(0.1)
            kids = [int(p) for p in open(kids_file).read().split()]
            os.kill(leader, signal.SIGKILL)
            time.sleep(0.5)
            self.assertTrue(all(alive(k) for k in kids), "the workers outlive their leader")
            subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, timeout=60, check=True)
            time.sleep(0.5)
            self.assertEqual([k for k in kids if alive(k)], [])
            self.assertEqual([n for n, p in procs.items() if not alive(p.pid)], ["sglang::router on the pin's port"])
            self.assertFalse(os.path.exists(os.path.join(tmp, "rank0.pid")))
        finally:
            for pid in [*(p.pid for p in procs.values()), *kids]:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)


LAUNCHER = os.path.join(SCRIPTS_DIR, "adapters", "launchers", "multinode.sh")
BASH = shutil.which("bash")


DRIVER = """set -uo pipefail
HERE="{scripts}"
source "{launcher}"
{stub}
adapter_profile_window
echo "WINDOW_RC=$?"
"""

STUB_NATIVE = """
adapter_profile_window_native() {{
  python3 - "$PROFILE_DIR" {count} <<'PY'
import gzip, json, sys
d, n = sys.argv[1], int(sys.argv[2])
for tp in range(n):
    events = [{{"cat": "kernel", "name": "{collective}", "ts": 1, "dur": 9}}]
    with gzip.open(f"{{d}}/prof-TP-{{tp}}-DP-{{tp//8}}.trace.json.gz", "wt") as fh:
        fh.write(json.dumps({{"traceEvents": events}}))
PY
  return 0
}}
"""

STUB_STREAMING = """
adapter_profile_window_native() {{
  python3 - "$PROFILE_DIR" {count} <<'PY' &
import gzip, io, json, sys, time
d, n = sys.argv[1], int(sys.argv[2])
paths = [f"{{d}}/prof-TP-{{tp}}-DP-{{tp//8}}.trace.json.gz" for tp in range(n)]
for path in paths:
    open(path, "wb").close()          # created, still zero bytes
blob = io.BytesIO()
with gzip.GzipFile(fileobj=blob, mode="wb") as gz:
    events = [{{"cat": "kernel", "name": "{collective}", "ts": 1, "dur": 9}}] * 200
    gz.write(json.dumps({{"traceEvents": events}}).encode())
raw = blob.getvalue()
for piece in range(4):
    time.sleep(2)
    lo, hi = len(raw) * piece // 4, len(raw) * (piece + 1) // 4
    for path in paths:
        with open(path, "ab") as fh:
            fh.write(raw[lo:hi])
PY
  sleep 1
  return 0
}}
"""

SHOWPIDS_HOST_DAEMON_ONLY = """
============================ ROCm System Management Interface ============================
===================================== KFD Processes ======================================
KFD process information:
PID    \tPROCESS NAME\tGPU(s)\tVRAM USED\tSDMA USED\tCU OCCUPANCY
2727680\tgpuagent    \t0     \t0        \t0        \t0
==========================================================================================
"""

SHOWPIDS_REAL_CO_TENANT = """
============================ ROCm System Management Interface ============================
===================================== KFD Processes ======================================
KFD process information:
PID    \tPROCESS NAME\tGPU(s)\tVRAM USED \tSDMA USED\tCU OCCUPANCY
3979771\tpython3     \t0     \t0         \t0        \t0
1792981\tpython3     \t1     \t1323409408\t0        \t0
==========================================================================================
"""


class ResidentGpuPidsTest(unittest.TestCase):
    def test_a_zero_vram_host_daemon_is_not_occupancy(self):
        self.assertEqual(mn._resident_gpu_pids(SHOWPIDS_HOST_DAEMON_ONLY), [])

    def test_a_neighbour_holding_memory_still_counts(self):
        self.assertEqual(mn._resident_gpu_pids(SHOWPIDS_REAL_CO_TENANT), ["1792981"])

    def test_no_kfd_processes_at_all(self):
        self.assertEqual(mn._resident_gpu_pids("no KFD processes\n"), [])


MASTER_DRIVER = """set -uo pipefail
HERE="{scripts}"
ISL=512 GH_TOKEN=t0k
_bench_line() {{ echo "BENCH args=[$*] port=[$PORT] isl=[$ISL] token=[${{GH_TOKEN:-}}] hop=[${{GEAK_MN_HOP:-}}]"; }}
adapter_bench() {{ _bench_line "$@"; return 7; }}
adapter_health() {{ echo HEALTH; }}
source "{launcher}"
echo "SOURCED_OK"
adapter_bench one "two words"
echo "BENCH_RC=$?"
adapter_health
"""

PROF_DRIVER = """set -uo pipefail
HERE="{scripts}"
adapter_bench() {{ echo "$@" >> load.txt; sleep 5; }}
source "{launcher}"
adapter_profile_window() {{ echo WINDOW; return 5; }}
PROFILE_WARMUP_SEC=1
adapter_bench 4 2 1; echo "PROF_RC=$?"
adapter_bench() {{ echo "$@" >> load.txt; }}
source "{launcher}"
PROFILE_WARMUP_SEC=1
adapter_bench 4 2 1; echo "PROF_RC=$?"
"""


@unittest.skipIf(BASH is None, "bash is required to exercise the launcher adapter")
class MultinodeDriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_master_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.state = os.path.join(self.tmp, "mn_state.json")
        self.pin(mn.local_identity() or "n0")

    def pin(self, master_id):
        with open(self.state, "w", encoding="utf-8") as f:
            json.dump({"nodes": [{"rank": 0, "node_id": master_id, "ip": "10.0.0.1", "hostname": "h0", "ngpu": 1},
                                 {"rank": 1, "node_id": "n1", "ip": "10.0.0.2", "hostname": "h1", "ngpu": 1}],
                       "master_ip": "10.0.0.1", "serve_port": 30890, "shared_fs": self.tmp, "mn_dir": MN}, f)

    def _source(self, **env_over):
        driver = os.path.join(self.tmp, "driver.sh")
        with open(driver, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(MASTER_DRIVER.format(scripts=SCRIPTS_DIR.replace("\\", "/"),
                                              launcher=LAUNCHER.replace("\\", "/")))
        env = {k: v for k, v in os.environ.items() if k not in ("TP", "BENCH_CLIENT")}
        env.update({"GEAK_MN_STATE": self.state, "TP": "1", "BACKEND": "fake", **env_over})
        return subprocess.run([BASH, driver], env=env, cwd=self.tmp,
                              capture_output=True, text=True, timeout=120)

    def test_a_client_adapter_runs_here_with_the_legs_variables(self):
        proc = self._source(BENCH_CLIENT="inferencex")
        self.assertIn("SOURCED_OK", proc.stdout, proc.stderr)
        self.assertIn("BENCH args=[one two words] port=[30890] isl=[512] token=[t0k] hop=[]", proc.stdout)
        self.assertIn("BENCH_RC=7", proc.stdout)
        self.assertNotIn("runs on rank0", proc.stderr)

    def test_a_profile_round_is_a_fresh_load_and_the_launchers_window(self):
        driver = os.path.join(self.tmp, "prof.sh")
        with open(driver, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(PROF_DRIVER.format(scripts=SCRIPTS_DIR.replace("\\", "/"),
                                            launcher=LAUNCHER.replace("\\", "/")))
        env = {k: v for k, v in os.environ.items() if k not in ("TP", "BENCH_CLIENT")}
        env.update({"GEAK_MN_STATE": self.state, "TP": "1", "BACKEND": "fake", "BENCH_CLIENT": "inferencex"})
        proc = subprocess.run([BASH, driver], env=env, cwd=self.tmp, capture_output=True, text=True, timeout=120)
        self.assertIn("WINDOW\nPROF_RC=5", proc.stdout, proc.stderr)
        self.assertIn("PROF_RC=1", proc.stdout)
        self.assertIn("the profiling load ended before the window opened", proc.stderr)
        with open(os.path.join(self.tmp, "load.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read().split(), ["4", "2", "0", "4", "2", "0"])

    @unittest.skipUnless(mn.local_identity(), "rank0 must be this machine (a Linux boot_id)")
    def test_the_native_bench_runs_on_rank0_with_the_legs_variables_but_not_its_secrets(self):
        proc = self._source(BENCH_CLIENT="native")
        self.assertIn("SOURCED_OK", proc.stdout, proc.stderr)
        self.assertIn("BENCH_CLIENT=native runs on rank0", proc.stderr)
        self.assertIn("BENCH args=[one two words] port=[30890] isl=[512] token=[] hop=[1]", proc.stdout)
        self.assertIn("BENCH_RC=7", proc.stdout)
        self.assertIn("HEALTH", proc.stdout)

    def test_the_ranks_source_the_adapters_beside_the_launcher(self):
        driver = os.path.join(self.tmp, "adapters_dir.sh")
        with open(driver, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(MASTER_DRIVER.format(scripts=SCRIPTS_DIR.replace("\\", "/"),
                                              launcher=LAUNCHER.replace("\\", "/"))
                         + 'echo "ADAPTERS=$GEAK_MN_ADAPTERS"\n')
        env = dict(os.environ, GEAK_MN_STATE=self.state, TP="1", BACKEND="fake")
        proc = subprocess.run([BASH, driver], env=env, cwd=self.tmp, capture_output=True, text=True, timeout=120)
        got = re.search(r"^ADAPTERS=(.*)$", proc.stdout, re.M)
        self.assertTrue(got, proc.stderr)
        self.assertTrue(os.path.samefile(got.group(1), os.path.join(SCRIPTS_DIR, "adapters")), got.group(1))

    def test_a_pin_without_mn_dir_is_refused_before_anything_runs(self):
        with open(self.state, encoding="utf-8") as f:
            doc = json.load(f)
        doc.pop("mn_dir")
        with open(self.state, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        proc = self._source()
        self.assertEqual(proc.returncode, 3)
        self.assertIn("names no mn_dir", proc.stderr)

    def test_a_one_card_leg_is_served_remotely_too(self):
        proc = self._source(GEAK_MN_STATE=os.path.join(self.tmp, "no_such_pin.json"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("SOURCED_OK", proc.stdout)
        self.assertIn("no pinned node set", proc.stderr)


class DriverSubprocessTest(unittest.TestCase):
    """The workflow's own subprocesses (best-effort file/JSON helpers) and the caller's mn.py check."""

    def test_the_workflow_starts_only_host_side_helpers(self):
        with open(os.path.join(SCRIPTS_DIR, "..", "e2e_workflow.js"), encoding="utf-8") as f:
            src = f.read()
        code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("//"))
        self.assertEqual(code.count("require('child_process')"), 5)
        firsts = re.findall(r"(?:execFileSync|spawn)\('python3', \[\s*(?:'-B',\s*)?(`[^`]*?`|'[^']*'|MN_PY)", src)
        self.assertEqual(len(firsts), 5, firsts)
        for first in firsts:
            self.assertTrue(first == "'-c'"
                            or first.endswith(("/geak_trace_collector.py`", "/capture_shapes.py`")), first)
        self.assertIn("const MN_PY = `${WORKFLOW_DIR}/scripts/multi_node/mn.py`;", src)
        self.assertNotIn("runMn", src)
        self.assertIn("const verdict = A.multinode_check;", src)
        self.assertNotIn("agentMnCheck", src)

    def test_run_e2e_checks_the_machines_before_the_workflow(self):
        # A Workflow script cannot spawn a process, so the check runs in run_e2e.py.
        with open(os.path.join(SCRIPTS_DIR, "..", "..", "interface", "run_e2e.py"), encoding="utf-8") as f:
            src = f.read()
        call = src.index("check = _multinode_check(ps_args)")
        # A resume that carries the block only in state is checked too, as the workflow serves on it.
        self.assertIn("if _multinode_block(ps_args):\n        check = _multinode_check(ps_args)", src)
        self.assertIn('(ps_args.get("state") or {}).get("multinode")', src)
        self.assertLess(call, src.index("wf = invoke_workflow(prompt"))
        self.assertIn('ps_args["multinode_check"] = {**check', src[call:])
        self.assertIn("prompt = build_prompt(ps_args)", src[call:src.index("wf = invoke_workflow(prompt")])


@unittest.skipIf(BASH is None, "bash is required to run bench_e2e.sh")
class BenchPinGuardTest(unittest.TestCase):
    def bench(self, **over):
        env = {k: v for k, v in os.environ.items()
               if k not in ("MODEL", "REUSE_SERVER", "BENCH_LAUNCHER", "TP", "GPU", "GEAK_MN_STATE", "GEAK_MN_HOP")}
        env.update({"GEAK_MN_STATE": "/nonexistent/pin.json", **over})
        return subprocess.run([BASH, os.path.join(SCRIPTS_DIR, "bench_e2e.sh")], env=env,
                              capture_output=True, text=True, timeout=120)

    def test_the_driver_serves_nothing_itself_while_a_pin_is_active(self):
        for tp, gpu in (("8", "0,1,2,3,4,5,6,7"), ("1", "3")):
            proc = self.bench(BENCH_LAUNCHER="native", TP=tp, GPU=gpu)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            self.assertIn("drives its nodes from this machine", proc.stderr)
            self.assertIn("exec --env --gpu", proc.stderr)

    def test_on_a_node_a_one_card_isolated_server_is_allowed(self):
        proc = self.bench(BENCH_LAUNCHER="native", TP="1", GPU="3", GEAK_MN_HOP="1")
        self.assertNotIn("On a pinned node", proc.stderr)
        self.assertNotIn("drives its nodes", proc.stderr)
        proc = self.bench(TP="1", GPU="3", GEAK_MN_HOP="1")
        self.assertNotIn("On a pinned node", proc.stderr, "no launcher on a node is the native one")

    def test_on_a_node_nothing_bigger_starts(self):
        for over in ({"TP": "8", "GPU": "0,1,2,3,4,5,6,7"}, {"BENCH_LAUNCHER": "multinode", "TP": "1", "GPU": "3"}):
            proc = self.bench(GEAK_MN_HOP="1", **over)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            self.assertIn("On a pinned node", proc.stderr)

    def test_no_launcher_goes_to_the_pin(self):
        proc = self.bench()
        self.assertIn("no pinned node set at '/nonexistent/pin.json'", proc.stderr)

    def test_reusing_a_server_is_allowed(self):
        proc = self.bench(BENCH_LAUNCHER="native", TP="8", GPU="0,1", REUSE_SERVER="1")
        self.assertNotIn("drives its nodes", proc.stderr)

    def test_without_geak_mn_state_a_bench_is_single_host(self):
        for launcher in ("native", ""):
            proc = self.bench(GEAK_MN_STATE="", BENCH_LAUNCHER=launcher, TP="8", GPU="0,1,2,3,4,5,6,7")
            self.assertNotIn("drives its nodes", proc.stderr)
            self.assertNotIn("no pinned node set", proc.stderr)
        proc = self.bench(GEAK_MN_STATE="", BENCH_LAUNCHER="multinode")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no pinned node set at ''", proc.stderr)

    def test_without_geak_mn_state_gpu_lock_forwards_nothing(self):
        gpu_lock = os.path.join(SCRIPTS_DIR, os.pardir, os.pardir, "kernel_workflow", "scripts", "gpu_lock.sh")
        env = {k: v for k, v in os.environ.items() if k not in ("GEAK_MN_STATE", "GEAK_MN_HOP")}
        proc = subprocess.run([BASH, gpu_lock, "decode:3", "true"], env=env,
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("'decode:3' names an engine, but GEAK_MN_STATE names no multinode pin", proc.stderr)


@unittest.skipIf(BASH is None or not mn.local_identity(), "bash and a Linux boot_id")
class MultinodeProfileWindowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_window_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.profile = os.path.join(self.tmp, "profile")
        os.makedirs(self.profile)
        self.state = os.path.join(self.tmp, "mn_state.json")
        with open(self.state, "w", encoding="utf-8") as handle:
            json.dump({
                "nodes": [
                    {"rank": 0, "node_id": mn.local_identity() or "n0", "ip": "10.10.0.32",
                     "hostname": "h0", "cluster_if": "ens50f0", "ngpu": 8},
                    {"rank": 1, "node_id": "n1", "ip": "10.10.0.166",
                     "hostname": "h1", "cluster_if": "ens50f0", "ngpu": 8},
                ],
                "master_ip": "10.10.0.32", "serve_port": 30890,
                "dist_init_port": 30531,
                "shared_fs": self.tmp, "mn_dir": MN,
            }, handle)

    def _run(self, *, traces=16, expect=16, stub=STUB_NATIVE, timeout=120,
             quiet_s=5, settle_s=5, base_url="http://127.0.0.1:1"):
        # The trace wait is constants in the launcher; a copy with test-sized ones.
        with open(LAUNCHER, encoding="utf-8") as handle:
            text = handle.read()
        for name, value in (("_MN_TRACE_SETTLE_S", settle_s), ("_MN_TRACE_QUIET_S", quiet_s),
                            ("_MN_TRACE_TIMEOUT_S", timeout)):
            text, n = re.subn(rf"^{name}=\d+$", f"{name}={value}", text, flags=re.M)
            self.assertEqual(n, 1, name)
        launcher = os.path.join(self.tmp, "multinode.sh")
        with open(launcher, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        driver = os.path.join(self.tmp, "driver.sh")
        with open(driver, "w", encoding="utf-8") as handle:
            handle.write(DRIVER.format(
                scripts=SCRIPTS_DIR.replace("\\", "/"),
                launcher=launcher.replace("\\", "/"),
                stub=stub.format(count=traces, collective=COLLECTIVE)
                if stub else ""))
        env = dict(os.environ)
        env.update(
            GEAK_MN_STATE=self.state,
            PROFILE_DIR=self.profile,
            PROFILE_NUM_STEPS="40",
            TP=str(expect),
            BASE_URL=base_url,
            # The launcher copy has no adapters/ beside it, so no client check to pass.
            BACKEND="fake",
        )
        proc = subprocess.run([BASH, driver], env=env, cwd=self.tmp,
                              capture_output=True, text=True, timeout=300)
        report_path = os.path.join(self.profile, "ranks", "mn_trace_report.json")
        report = {}
        if os.path.isfile(report_path):
            with open(report_path, encoding="utf-8") as handle:
                report = json.load(handle)
        return proc, report

    def _rc(self, proc):
        for line in proc.stdout.splitlines():
            if line.startswith("WINDOW_RC="):
                return int(line.split("=", 1)[1])
        self.fail(f"the driver never reported a return code:\n{proc.stdout}\n{proc.stderr}")

    def test_complete_set_passes_and_is_gated(self):
        proc, report = self._run(traces=16, expect=16)
        self.assertEqual(self._rc(proc), 0, proc.stdout + proc.stderr)
        self.assertEqual(report.get("verdict"), "pass", report)
        self.assertIn("16/16 rank trace(s) landed", proc.stdout)
        self.assertIn("TP-0-DP-0", os.path.basename(report["parsed_trace"]))

    def test_incomplete_set_is_reported_but_does_not_fail_the_round(self):
        proc, report = self._run(traces=8, expect=16, quiet_s=5, timeout=40)
        self.assertEqual(self._rc(proc), 0, proc.stdout + proc.stderr)
        self.assertEqual(report.get("verdict"), "fail", report)
        self.assertIn("did NOT pass the gate", proc.stderr)
        self.assertIn("8/16 rank trace(s) landed", proc.stdout)

    def test_no_traces_at_all_fails_the_window(self):
        proc, _ = self._run(traces=0, expect=16, quiet_s=5, timeout=30)
        self.assertEqual(self._rc(proc), 1, proc.stdout + proc.stderr)

    def test_waits_for_streaming_writers_to_finish(self):
        import time
        start = time.time()
        proc, report = self._run(traces=16, expect=16, stub=STUB_STREAMING,
                                 settle_s=5, quiet_s=60, timeout=300)
        elapsed = time.time() - start
        self.assertEqual(self._rc(proc), 0, proc.stdout + proc.stderr)
        self.assertGreater(elapsed, 8, "returned before the writers finished")
        self.assertEqual(report.get("verdict"), "pass", report.get("problems"))
        self.assertTrue(all(r["readable"] for r in report["per_rank"]),
                        [r for r in report["per_rank"] if not r["readable"]])
        self.assertTrue(all(r["kernel_events"] > 0 for r in report["per_rank"]))

    def test_empty_files_do_not_count_as_landed_traces(self):
        stub = """
adapter_profile_window_native() {{
  python3 - "$PROFILE_DIR" <<'PY'
import sys
for tp in range(16):
    open(f"{{sys.argv[1]}}/prof-TP-{{tp}}-DP-{{tp//8}}.trace.json.gz", "wb").close()
PY
  return 0
}}
"""
        proc, _ = self._run(traces=0, expect=16, stub=stub, quiet_s=5,
                            settle_s=5, timeout=40)
        self.assertEqual(self._rc(proc), 1, proc.stdout + proc.stderr)
        self.assertIn("0/16 rank trace(s) landed", proc.stdout)

    def test_stuck_export_stops_waiting_instead_of_burning_the_timeout(self):
        import time
        start = time.time()
        proc, _ = self._run(traces=8, expect=16, quiet_s=5, timeout=600)
        elapsed = time.time() - start
        self.assertEqual(self._rc(proc), 0, proc.stdout + proc.stderr)
        self.assertLess(elapsed, 120, f"waited {elapsed:.0f}s; the quiet-window "
                                      "check did not end the wait")
        self.assertIn("no new bytes", proc.stderr)



@unittest.skipIf(BASH is None or not sys.platform.startswith("linux"), "bash")
class PdLoadWaitTest(unittest.TestCase):
    """_mn_wait_load against a fake curl: METRICS_<role> is the /metrics body, unset = no endpoint."""
    ENGINES = "prefill=http://p\ndecode=http://d"

    def run_wait(self, wait_s=2, **metrics):
        with open(LAUNCHER, encoding="utf-8") as handle:
            text = handle.read()
        funcs = "\n".join(re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, re.M | re.S).group(0)
                          for name in ("_mn_load", "_mn_wait_load"))
        bin_dir = exec_tmpdir(self)
        with open(os.path.join(bin_dir, "curl"), "w", newline="\n") as f:
            f.write('#!/bin/bash\nfor a; do u="$a"; done\ncase "$u" in http://p/*) v="${METRICS_prefill-}" ;; '
                    '*) v="${METRICS_decode-}" ;; esac\n[ -n "$v" ] || exit 22\n'
                    'n=$(( $(cat "$0.n" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$0.n"\n'
                    'printf "%b" "${v//@N@/$n}"\n')
        os.chmod(os.path.join(bin_dir, "curl"), 0o755)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "_MN_PD_ENGINES": self.ENGINES,
               "PROFILE_LOAD_WAIT_SEC": str(wait_s), **{f"METRICS_{k}": v for k, v in metrics.items()}}
        start = time.time()
        proc = subprocess.run([BASH, "-c", funcs + "\n_mn_wait_load; echo rc=$?"], env=env,
                              capture_output=True, text=True, timeout=60)
        return proc, time.time() - start

    def test_both_engines_busy_opens_at_once(self):
        proc, took = self.run_wait(
            prefill='vllm:num_requests_running{engine="0",model_name="m"} 1.0\n',
            decode='sglang:num_running_reqs{engine_type="unified",tp_rank="0"} 3.0\n'
                   'sglang:num_running_reqs{engine_type="unified",tp_rank="1"} 3.0\n')
        self.assertIn("rc=0", proc.stdout)
        self.assertLess(took, 2)
        self.assertEqual(proc.stderr, "")

    def test_an_idle_engine_is_waited_for_then_the_window_opens_anyway(self):
        proc, took = self.run_wait(wait_s=2, prefill='vllm:num_requests_running{engine="0"} 0.0\n',
                                   decode='vllm:num_requests_running{engine="0"} 4.0\n')
        self.assertIn("rc=0", proc.stdout)
        # The deadline is in whole `date +%s` seconds: a start late in a second ends up to 1s early.
        self.assertGreaterEqual(took, 1)
        self.assertIn("no request running on prefill after 2s; opening the window anyway", proc.stderr)

    def test_a_moving_prompt_token_counter_counts_as_load(self):
        proc, took = self.run_wait(
            wait_s=30,
            prefill='vllm:num_requests_running{engine="0"} 0.0\nvllm:prompt_tokens_total{engine="0"} @N@00.0\n',
            decode='sglang:num_running_reqs{tp_rank="0"} 0.0\nsglang:prompt_tokens_total{tp_rank="0"} @N@.0\n')
        self.assertIn("rc=0", proc.stdout)
        self.assertLess(took, 5)
        self.assertEqual(proc.stderr, "")

    def test_atoms_gauges_are_read(self):
        # ATOM names its gauges atom:requests_running / atom:prompt_tokens_total; unread, both
        # engines looked metric-less and the window opened before the load reached them.
        proc, took = self.run_wait(
            wait_s=30,
            prefill='atom:requests_running 0.0\natom:prompt_tokens_total @N@00.0\n',
            decode='atom:requests_running 7.0\n')
        self.assertIn("rc=0", proc.stdout)
        self.assertLess(took, 5)
        self.assertEqual(proc.stderr, "")

    def test_an_idle_atom_engine_is_waited_for(self):
        proc, took = self.run_wait(wait_s=2, prefill='atom:requests_running 0.0\natom:prompt_tokens_total 10.0\n',
                                   decode='atom:requests_running 3.0\n')
        self.assertGreaterEqual(took, 2)
        self.assertIn("no request running on prefill after 2s", proc.stderr)

    def test_an_engine_without_metrics_is_not_waited_for(self):
        proc, took = self.run_wait(wait_s=30, decode='vllm:num_requests_running{engine="0"} 2.0\n')
        self.assertIn("rc=0", proc.stdout)
        self.assertLess(took, 5)
        self.assertIn("the prefill engine serves no /metrics", proc.stderr)

    # adapter_health (pd_disagg), in this class for its fake-curl harness: H_<host>_<path> is the
    # HTTP code that endpoint answers (default 200, 000 = no answer).
    def run_health(self, **codes):
        with open(LAUNCHER, encoding="utf-8") as handle:
            text = handle.read()
        func = re.search(r"^  adapter_health\(\) \{\n.*?^  \}\n", text, re.M | re.S).group(0)
        bin_dir = exec_tmpdir(self)
        with open(os.path.join(bin_dir, "curl"), "w", newline="\n") as f:
            f.write('#!/bin/bash\nfor a; do u="$a"; done\necho "$u" >> "${0%/*}/urls"\n'
                    'k="${u#http://}"; k="H_${k//\\//_}"; c="${!k:-200}"\n'
                    'case " $* " in *" -w "*) printf "%s" "$c" ;; esac\n'
                    '[ "$c" = 000 ] && exit 28; [ "$c" -ge 400 ] && exit 22; exit 0\n')
        os.chmod(os.path.join(bin_dir, "curl"), 0o755)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "BASE_URL": "http://lb",
               "_MN_PD_HEALTH": "http://p\nhttp://d", "_MN_PD_HEALTH_TIMEOUT_S": "1",
               **{f"H_{k}": v for k, v in codes.items()}}
        proc = subprocess.run([BASH, "-c", func + "\nadapter_health; echo rc=$?"], env=env,
                              capture_output=True, text=True, timeout=60)
        with open(os.path.join(bin_dir, "urls"), encoding="utf-8") as handle:
            self.urls = handle.read().split()
        return proc.stdout.strip()

    def test_health_waits_for_the_routers_readiness(self):
        # sglang's router answers /health at once and activates an engine seconds after the
        # engine answers: until it holds a prefill AND a decode, /readiness is 503.
        self.assertEqual(self.run_health(lb_readiness="503"), "rc=1")
        # ... before any engine: an sglang engine's /health runs a generation.
        self.assertEqual(self.urls, ["http://lb/health", "http://lb/readiness"])
        self.assertEqual(self.run_health(lb_readiness="000"), "rc=1")
        self.assertEqual(self.run_health(lb_readiness="200"), "rc=0")

    def test_health_passes_a_router_without_readiness(self):
        # The mini-LB serves no /readiness; the engines' own /health is all there is to ask.
        self.assertEqual(self.run_health(lb_readiness="404"), "rc=0")

    def test_health_still_asks_every_engine(self):
        self.assertEqual(self.run_health(d_health="503"), "rc=1")
        self.assertEqual(self.run_health(d_health="000"), "rc=1")
        self.assertEqual(self.run_health(lb_health="000"), "rc=1")


KX_SCRIPTS = os.path.join(os.path.dirname(SCRIPTS_DIR), "knowledge", "kernel_extraction_skills",
                          "kernel-profile", "scripts")

PROBE_DRIVER = """set -uo pipefail
HERE="{scripts}"
source "{adapter}"
{facts}
{fn} "$1" "$2"
echo "FN_RC=$?"
"""


@unittest.skipIf(BASH is None or not mn.local_identity(), "bash and a Linux boot_id")
class ProbeArgsTest(unittest.TestCase):
    """adapter_probe_args feeds the kernel-profile skill's serving_probe.py: whatever it prints
    must be flags that script's own parser accepts, naming this server's engines and logs."""

    PD_FACTS = ('_MN_TOPOLOGY=pd_disagg\n'
                "_MN_PD_ENGINES=$'prefill=http://10.0.0.1:30891\\ndecode=http://10.0.0.2:30892'")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_probe_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.state = os.path.join(self.tmp, "mn_state.json")
        with open(self.state, "w", encoding="utf-8") as handle:
            json.dump({
                "nodes": [
                    {"rank": 0, "node_id": mn.local_identity() or "n0", "ip": "10.10.0.32",
                     "hostname": "h0", "cluster_if": "ens50f0", "ngpu": 8},
                    {"rank": 1, "node_id": "n1", "ip": "10.10.0.166",
                     "hostname": "h1", "cluster_if": "ens50f0", "ngpu": 8},
                ],
                "master_ip": "10.10.0.32", "serve_port": 30890, "dist_init_port": 30531,
                "shared_fs": self.tmp, "mn_dir": MN,
            }, handle)
        self.point = os.path.join(self.tmp, "profile", "de_2")
        os.makedirs(self.point)

    def launch_json(self):
        with open(os.path.join(self.tmp, "mn_launch.json"), "w", encoding="utf-8") as handle:
            json.dump({"topology": "pd_disagg", "pd": {
                "engine_tp_by_role": {"prefill": 8, "decode": 4},
                "engines": [
                    {"role": "prefill", "rank": 0, "tp": 8, "log": "/fs/server.log"},
                    {"role": "decode", "rank": 1, "tp": 4, "log": "/fs/server.rank1.log"},
                    {"role": "decode", "rank": 2, "tp": 4, "replica": 1, "log": "/fs/server.rank2.log"}]}},
                handle)

    def call(self, fn, phase, *, adapter=LAUNCHER, facts="", backend="fake"):
        driver = os.path.join(self.tmp, "driver.sh")
        with open(driver, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(PROBE_DRIVER.format(scripts=SCRIPTS_DIR.replace("\\", "/"),
                                             adapter=adapter.replace("\\", "/"),
                                             facts=facts, fn=fn))
        env = dict(os.environ, GEAK_MN_STATE=self.state, OUT_DIR=self.tmp, TP="16",
                   BASE_URL="http://10.10.0.32:30890", LOG="/fs/server.log", BACKEND=backend)
        proc = subprocess.run([BASH, driver, phase, self.point], env=env, cwd=self.tmp,
                              capture_output=True, text=True, timeout=120)
        lines = proc.stdout.splitlines()
        rc = next(int(l.split("=", 1)[1]) for l in lines if l.startswith("FN_RC="))
        flags = [l for l in lines if not l.startswith((">>>", "FN_RC="))]
        return rc, flags, proc

    def parsed(self, flags):
        sys.path.insert(0, KX_SCRIPTS)
        try:
            import serving_probe
        finally:
            sys.path.remove(KX_SCRIPTS)
        return serving_probe.build_parser().parse_args(
            ["--points", "p.json", "--point-id", "de_2", "--out", "j.json", *flags])

    def test_pd_points_open_their_own_engine(self):
        self.launch_json()
        for phase, url, ranks, sub in (("DECODE", "http://10.0.0.2:30892", 4, "decode"),
                                       ("PREFILL", "http://10.0.0.1:30891", 8, "prefill")):
            rc, flags, proc = self.call("adapter_probe_args", phase, facts=self.PD_FACTS)
            self.assertEqual(rc, 0, proc.stdout + proc.stderr)
            args = self.parsed(flags)
            self.assertEqual(args.base_url, "http://10.10.0.32:30890", phase)
            self.assertEqual(args.profile_url, url, phase)
            self.assertEqual(args.expect_traces, ranks, phase)
            self.assertEqual(args.trace_dir, os.path.join(self.point, sub), phase)
            self.assertEqual((args.record_shapes, args.with_stack), (True, "false"), phase)
            self.assertEqual(args.mode, "multinode", phase)

    def test_an_atom_pd_point_reads_its_engines_profiler_root(self):
        self.launch_json()
        facts = self.PD_FACTS + "\nPROFILE_DIR=/fs/prof\ncurl() { echo '{\"data\": [{\"id\": \"m\"}]}'; }"
        rc, flags, proc = self.call("adapter_probe_args", "DECODE", facts=facts, backend="atom")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        args = self.parsed(flags)
        self.assertEqual((args.framework, args.served_model, args.profiler_root, args.decode_tokens),
                         ("atom", "m", "/fs/prof/decode", 1024))

    def test_a_vllm_pd_point_reads_its_engines_profiler_root(self):
        self.launch_json()
        facts = self.PD_FACTS + "\nPROFILE_DIR=/fs/prof\ncurl() { echo '{\"data\": [{\"id\": \"m\"}]}'; }"
        rc, flags, proc = self.call("adapter_probe_args", "PREFILL", facts=facts, backend="vllm")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        args = self.parsed(flags)
        self.assertEqual((args.framework, args.served_model, args.profiler_root),
                         ("vllm", "m", "/fs/prof/prefill"))
        self.assertEqual(args.trace_dir, os.path.join(self.point, "prefill"))

    def test_a_tp_span_point_uses_the_one_server_and_all_its_ranks(self):
        rc, flags, proc = self.call("adapter_probe_args", "DECODE")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        args = self.parsed(flags)
        self.assertEqual((args.base_url, args.profile_url), ("http://10.10.0.32:30890",) * 2)
        self.assertEqual(args.expect_traces, 16)
        self.assertEqual(args.trace_dir, self.point)

    def test_a_pd_point_without_the_launch_record_prints_no_flags(self):
        rc, flags, proc = self.call("adapter_probe_args", "DECODE", facts=self.PD_FACTS)
        self.assertEqual(rc, 1)
        self.assertEqual(flags, [])
        self.assertIn("no decode engine url/tp", proc.stderr)

    def test_after_a_pd_point_the_gate_indexes_that_engine_alone(self):
        self.launch_json()
        os.makedirs(os.path.join(self.point, "decode"))
        for rank in range(4):
            write_trace(os.path.join(self.point, "decode"), rank, 0)
        rc, _flags, proc = self.call("adapter_probe_after", "DECODE", facts=self.PD_FACTS)
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        with open(os.path.join(self.point, "ranks", "mn_trace_roles.json"), encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertEqual(index["verdict"], "pass")
        self.assertEqual([(r["role"], r["ranks"]) for r in index["roles"]], [("decode", 4)])


GATE = os.path.join(SCRIPTS_DIR, "multi_node", "mn.py")


def run_mn(argv):
    """`mn.py <argv>` in this process, so coverage sees it; shaped like subprocess.run's result."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = mn.main(list(argv))
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    return subprocess.CompletedProcess(["mn.py", *argv], rc, out.getvalue(), err.getvalue())


def run_traces(argv):
    """`mn_traces.py <argv>` (the multinode-traces skill), the same way."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = mn_traces.main(list(argv))
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    return subprocess.CompletedProcess(["mn_traces.py", *argv], rc, out.getvalue(), err.getvalue())


class TraceSkillTest(unittest.TestCase):
    def test_the_trace_checks_are_a_standalone_skill_and_left_mn_py(self):
        script = os.path.join(TRACES, "mn_traces.py")
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=tempfile.gettempdir(),
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("usage: mn_traces.py {trace-gate|topn-merge|pd-mass|pd-points}", proc.stderr)
        self.assertFalse({"trace-gate", "topn-merge", "pd-mass", "pd-points"} & set(mn.COMMANDS))
        self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(TRACES), "SKILL.md")))
        launcher = open(os.path.join(SCRIPTS_DIR, "adapters", "launchers", "multinode.sh"), encoding="utf-8").read()
        self.assertEqual(launcher.count('python3 "$_MN_TRACES" trace-gate'), 2)
        self.assertTrue(os.path.isfile(os.path.normpath(os.path.join(
            MN, "../../knowledge/multinode_skills/multinode-traces/scripts/mn_traces.py"))),
            "multinode.sh finds the skill from the pin's mn_dir")


COMPUTE = "Cijk_Alik_Bljk_HHS_BH_MT128x128x16"


def write_trace(directory, tp_rank, dp_rank, *, collectives=2, kernels=5,
                truncate=False):
    events = []
    for i in range(kernels):
        events.append({"cat": "kernel", "name": COMPUTE, "ts": 1000 + i,
                       "dur": 42, "pid": tp_rank, "tid": 1})
    for i in range(collectives):
        events.append({"cat": "kernel", "name": COLLECTIVE, "ts": 2000 + i,
                       "dur": 137, "pid": tp_rank, "tid": 2})
    payload = json.dumps({"schemaVersion": 1, "traceEvents": events})
    path = os.path.join(
        directory, f"prof-2026-09-15-TP-{tp_rank}-DP-{dp_rank}.trace.json.gz")
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(payload)
    if truncate:
        with open(path, "rb") as handle:
            raw = handle.read()
        with open(path, "wb") as handle:
            handle.write(raw[: len(raw) // 2])
    return path


def full_set(directory, ranks=range(16), gpus_per_node=8, **kwargs):
    for rank in ranks:
        write_trace(directory, rank, rank // gpus_per_node, **kwargs)


def run_gate(directory, *args):
    if "--nodes" not in args:
        args = ("--nodes", "2", *args)
    proc = run_traces(
        ["trace-gate", "--profile-dir", directory, *args])
    report = {}
    for candidate in (os.path.join(directory, "ranks", "mn_trace_report.json"),
                      os.path.join(directory, "mn_trace_report.json")):
        if os.path.isfile(candidate):
            with open(candidate, encoding="utf-8") as handle:
                report = json.load(handle)
            break
    return proc, report


class TraceGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_gate_")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def test_complete_set_passes_and_reports_both_nodes(self):
        full_set(self.tmp)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["verdict"], "pass", report["problems"])
        self.assertEqual(report["found_ranks"], list(range(16)))
        self.assertEqual(report["nodes_represented"], [0, 1])
        self.assertEqual(len(report["ranks_with_collectives"]), 16)

    def test_the_report_names_the_selected_rank_and_moves_nothing(self):
        full_set(self.tmp)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("TP-0-DP-0", os.path.basename(report["parsed_trace"]))
        self.assertEqual(len(glob.glob(os.path.join(self.tmp, "*.json.gz"))), 16)

    def test_vllm_worker_names_carry_the_tp_rank(self):
        for rank in range(16):
            os.rename(write_trace(self.tmp, rank, 0), os.path.join(
                self.tmp, f"de_2_dp0_pp0_tp{rank}_dcp0_ep0_rank{rank}.host.1.pt.trace.json.gz"))
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["found_ranks"], list(range(16)))
        self.assertIn("_tp0_", os.path.basename(report["parsed_trace"]))
        self.assertEqual(os.listdir(os.path.join(self.tmp, "ranks")), ["mn_trace_report.json"])

    def test_the_report_does_not_shadow_the_trace_it_approves(self):
        full_set(self.tmp)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(
            os.path.isfile(os.path.join(self.tmp, "mn_trace_report.json")),
            "the report is in the directory the parser globs")
        self.assertTrue(os.path.isfile(
            os.path.join(self.tmp, "ranks", "mn_trace_report.json")))

    def test_a_newer_stray_json_does_not_change_the_parsed_trace(self):
        full_set(self.tmp)
        with open(os.path.join(self.tmp, "zz_someone_elses_notes.json"), "w", encoding="utf-8") as handle:
            json.dump({"not": "a trace"}, handle)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("TP-0-DP-0", os.path.basename(report["parsed_trace"]))

    def test_missing_ranks_fail(self):
        full_set(self.tmp, ranks=[r for r in range(16) if r != 11])
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(report["verdict"], "fail")
        self.assertTrue(any("11" in p for p in report["problems"]),
                        report["problems"])

    def test_whole_remote_node_missing_fails(self):
        full_set(self.tmp, ranks=range(8))
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(report["nodes_represented"], [0])
        self.assertTrue(any("node" in p for p in report["problems"]),
                        report["problems"])

    def test_truncated_export_fails(self):
        full_set(self.tmp, ranks=range(15))
        write_trace(self.tmp, 15, 1, truncate=True)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(any("unreadable" in p or "truncated" in p
                            for p in report["problems"]), report["problems"])
        bad = [r for r in report["per_rank"] if r["tp_rank"] == 15][0]
        self.assertFalse(bad["readable"])
        self.assertTrue(bad["error"])

    def test_set_without_collectives_fails(self):
        full_set(self.tmp, collectives=0)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(report["ranks_with_collectives"], [])
        self.assertTrue(any("RCCL" in p for p in report["problems"]),
                        report["problems"])

    def test_empty_dir_is_a_hard_failure(self):
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(report, {})
        self.assertIn("no traces", proc.stderr)

    def test_missing_dir_is_a_hard_failure(self):
        proc, _ = run_gate(os.path.join(self.tmp, "nope"), "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 2)

    def test_selected_rank_absent_is_a_failure(self):
        full_set(self.tmp, ranks=range(1, 16))
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(report["parsed_trace"], "")

    def test_a_merged_trace_is_not_a_rank(self):
        full_set(self.tmp)
        with gzip.open(os.path.join(self.tmp, "merged-prof.trace.json.gz"),
                       "wt", encoding="utf-8") as handle:
            handle.write(json.dumps({"traceEvents": []}))
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(report["found_ranks"], list(range(16)))
        self.assertEqual(report["unranked_files"], [])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("TP-0-DP-0", os.path.basename(report["parsed_trace"]))

    def test_the_gate_is_idempotent(self):
        full_set(self.tmp)
        run_gate(self.tmp, "--expect-ranks", "16")
        proc, report = run_gate(self.tmp, "--expect-ranks", "16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["found_ranks"], list(range(16)))
        self.assertIn("TP-0-DP-0", os.path.basename(report["parsed_trace"]))

    def test_the_node_count_drives_the_node_mapping(self):
        full_set(self.tmp, gpus_per_node=4)
        proc, report = run_gate(self.tmp, "--expect-ranks", "16", "--nodes", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["nodes_represented"], [0, 1, 2, 3])


def pd_launch_json(directory, roles=("prefill", "decode"), tp_by_role=None):
    path = os.path.join(directory, "mn_launch.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"topology": "pd_disagg", "pd": {
            "engine_tp_by_role": tp_by_role or {r: 8 for r in roles},
            "engines": [{"role": r, "rank": i, "url": f"http://10.0.0.{i}:3089{i}"}
                        for i, r in enumerate(roles)],
        }}, handle)
    return path


class PdTraceGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_pd_gate_")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.profile = os.path.join(self.tmp, "profile")
        os.makedirs(self.profile)

    def engine(self, role, ranks=range(8), **kwargs):
        directory = os.path.join(self.profile, role)
        os.makedirs(directory, exist_ok=True)
        for rank in ranks:
            write_trace(directory, rank, 0, **kwargs)
        return directory

    def gate(self, *args, tp_by_role=None):
        return run_gate(self.profile, "--launch-json",
                        pd_launch_json(self.tmp, tp_by_role=tp_by_role), *args)

    def test_engines_with_different_tp_are_each_held_to_their_own(self):
        self.engine("prefill", ranks=range(8))
        self.engine("decode", ranks=range(4))
        proc, report = self.gate(tp_by_role={"prefill": 8, "decode": 4})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        by_role = {r["role"]: r for r in report["per_role"]}
        self.assertEqual([by_role[r]["expected_ranks"] for r in ("prefill", "decode")], [8, 4])

    def test_a_short_decode_engine_fails_against_its_own_tp(self):
        self.engine("prefill", ranks=range(4))
        self.engine("decode", ranks=range(4))
        proc, report = self.gate(tp_by_role={"prefill": 4, "decode": 8})
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(any("decode:7" in p for p in report["problems"]), report["problems"])

    def test_both_engines_present_passes_with_per_role_accounting(self):
        self.engine("prefill")
        self.engine("decode")
        proc, report = self.gate()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["verdict"], "pass", report["problems"])
        self.assertEqual(report["topology"], "pd_disagg")
        by_role = {r["role"]: r for r in report["per_role"]}
        self.assertEqual(by_role["prefill"]["found_ranks"], list(range(8)))
        self.assertEqual(by_role["decode"]["found_ranks"], list(range(8)))
        self.assertEqual(by_role["prefill"]["node_index"], 0)
        self.assertEqual(by_role["decode"]["node_index"], 1)
        self.assertEqual(report["nodes_represented"], [0, 1])

    def test_each_engine_keeps_its_own_rank0_for_the_parser(self):
        self.engine("prefill")
        self.engine("decode")
        proc, report = self.gate()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for role in ("prefill", "decode"):
            trace = report["parsed_trace_by_role"][role]
            self.assertEqual(os.path.dirname(trace), os.path.join(self.profile, role))
            self.assertIn("TP-0-DP-0", os.path.basename(trace))

    def test_the_roles_index_names_one_trace_per_engine(self):
        self.engine("prefill")
        self.engine("decode")
        self.gate()
        with open(os.path.join(self.profile, "ranks", "mn_trace_roles.json"),
                  encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertEqual([r["role"] for r in index["roles"]],
                         ["prefill", "decode"])
        for entry in index["roles"]:
            self.assertTrue(os.path.isfile(entry["trace"]), entry)
            self.assertIn(f"{os.sep}{entry['role']}{os.sep}", entry["trace"])
            self.assertEqual((entry["ranks"], entry["instances"]), (8, 1))

    def test_the_roles_index_counts_each_roles_replicas(self):
        self.engine("prefill")
        self.engine("decode")
        launch = pd_launch_json(self.tmp)
        with open(launch, encoding="utf-8") as handle:
            doc = json.load(handle)
        doc["pd"]["engines"].append({"role": "decode", "rank": 2, "replica": 1})
        with open(launch, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        run_gate(self.profile, "--launch-json", launch)
        with open(os.path.join(self.profile, "ranks", "mn_trace_roles.json"),
                  encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertEqual({r["role"]: r["instances"] for r in index["roles"]},
                         {"prefill": 1, "decode": 2})

    def test_a_silent_engine_is_named_not_counted_as_a_missing_node(self):
        self.engine("decode")
        proc, report = self.gate()
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(any("prefill" in p and "NO traces" in p
                            for p in report["problems"]), report["problems"])
        by_role = {r["role"]: r for r in report["per_role"]}
        self.assertEqual(by_role["prefill"]["found_ranks"], [])
        self.assertEqual(by_role["decode"]["found_ranks"], list(range(8)))
        with open(os.path.join(self.profile, "ranks", "mn_trace_roles.json"),
                  encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertEqual({r["role"]: bool(r["trace"]) for r in index["roles"]},
                         {"prefill": False, "decode": True})

    def test_a_rank_missing_inside_one_engine_names_the_engine(self):
        self.engine("prefill", ranks=[r for r in range(8) if r != 5])
        self.engine("decode")
        proc, report = self.gate()
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(any("prefill:5" in p for p in report["problems"]),
                        report["problems"])

    def test_a_probe_gates_only_the_engine_it_opened(self):
        self.engine("decode", ranks=range(4))
        proc, report = self.gate("--role", "decode", tp_by_role={"prefill": 8, "decode": 4})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual([r["role"] for r in report["per_role"]], ["decode"])
        with open(os.path.join(self.profile, "ranks", "mn_trace_roles.json"),
                  encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertEqual([(r["role"], r["ranks"]) for r in index["roles"]], [("decode", 4)])
        proc, _ = self.gate("--role", "router")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no router engine", proc.stderr)

    def test_an_engine_that_ran_nothing_in_the_window_is_named(self):
        self.engine("prefill", kernels=0, collectives=0)
        self.engine("decode")
        proc, report = self.gate("--window-s", "20")
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(any(p.startswith("the prefill engine(s) ran no GPU kernel inside the window")
                            for p in report["problems"]), report["problems"])
        with open(os.path.join(self.profile, "ranks", "mn_trace_roles.json"), encoding="utf-8") as handle:
            index = json.load(handle)
        self.assertEqual({r["role"]: (r["kernel_events"], r["window_s"]) for r in index["roles"]},
                         {"prefill": (0, 20.0), "decode": (8 * 7, 20.0)})

    def test_the_shared_directory_collision_is_what_this_avoids(self):
        for rank in range(8):
            write_trace(self.profile, rank, 0)
        proc, report = run_gate(self.profile, "--expect-ranks", "8", "--nodes", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["nodes_represented"], [0])
        self.assertNotIn("per_role", report)


class PdTopnMergeTest(unittest.TestCase):
    # The hand-checked case, AgentX's analytic counts (ISL 500, OSL 101, CONC 30, one chunk):
    # prefill 10 ms over 2 steps x 30 steps x 8 ranks = 1200, decode 90 ms over 9 steps x 101 x 8
    # = 8080: prefill 12.93% / decode 87.07%.
    PREFILL_LEDGER = {"prefill_gpu_ms": 10.0}
    DECODE_LEDGER = {"decode_gpu_ms": 90.0}
    CALLS = {"prefill": 30, "decode": 101}
    W_PREFILL = 1200.0 / 9280.0

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_topn_")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def topn(self, role, total_ms, kernels, ledger=None, tag="", steps=None, calls=None):
        path = os.path.join(self.tmp, f"profile_topN_{role}{tag}.json")
        doc = {
            "source": "torch-trace", "total_gpu_time_ms": total_ms,
            "num_kernel_launches": 100, "num_distinct_kernels": len(kernels),
            "top_kernels": [
                {"rank": i + 1, "short_name": name, "calls": 10,
                 "total_ms": total_ms * pct / 100.0, "avg_us": 1.0,
                 "pct_gpu_time": pct, "shapes": [], "dtypes": [],
                 "classification": "library_gemm", "backend_guess": "hipblaslt",
                 "editable": False, "opt_hint": "hint"}
                for i, (name, pct) in enumerate(kernels)],
        }
        if ledger is None:
            ledger = self.PREFILL_LEDGER if role == "prefill" else self.DECODE_LEDGER
        if isinstance(ledger, str):
            doc["step_ledger_unavailable"] = ledger
        elif ledger:
            doc["step_ledger"] = ledger
        if steps is None:
            steps = 2 if role == "prefill" else 9
        doc["serving"] = {f"n_{role}_steps": steps,
                          "analytic_calls": self.CALLS if calls is None else calls}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        return f"{role}={path}"

    def engines(self):
        return (self.topn("prefill", 100.0, [("gemm_p", 60.0)]),
                self.topn("decode", 300.0, [("attn_d", 40.0)]))

    def roles(self, prefill=8, decode=8, decode_instances=1):
        path = os.path.join(self.tmp, f"mn_trace_roles_{prefill}_{decode}_{decode_instances}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"roles": [{"role": "prefill", "ranks": prefill, "instances": 1},
                                 {"role": "decode", "ranks": decode, "instances": decode_instances}]}, handle)
        return path

    def merge(self, *engines, roles=None):
        out = os.path.join(self.tmp, "profile_topN")
        for suffix in (".json", ".md"):
            if os.path.exists(out + suffix):
                os.remove(out + suffix)
        argv = ["topn-merge", "--out", out,
                *[a for e in (engines or self.engines()) for a in ("--engine", e)]]
        if roles is not False:
            argv += ["--roles", roles or self.roles()]
        proc = run_traces(argv)
        doc = {}
        if os.path.isfile(out + ".json"):
            with open(out + ".json", encoding="utf-8") as handle:
                doc = json.load(handle)
        return proc, doc

    def test_without_points_rows_are_weighted_on_agentx_analytic_step_counts(self):
        proc, doc = self.merge()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        w = doc["engine_weights"]
        self.assertEqual(w["rule"], "analytic_calls")
        self.assertAlmostEqual(w["weights"]["prefill"], self.W_PREFILL, places=5)
        self.assertAlmostEqual(w["weights"]["decode"], 1 - self.W_PREFILL, places=5)
        self.assertEqual(w["inputs"]["per_step_ms"], {"PREFILL": 5.0, "DECODE": 10.0})
        self.assertEqual(w["inputs"]["calls_per_wave"], {"PREFILL": 30, "DECODE": 101})
        self.assertIn("analytic count", w["warnings"][0])
        self.assertIn("analytic count", proc.stderr)
        rows = {r["short_name"]: r for r in doc["top_kernels"]}
        self.assertAlmostEqual(rows["gemm_p"]["pct_gpu_time"], 60.0 * self.W_PREFILL, places=3)
        self.assertAlmostEqual(rows["attn_d"]["pct_gpu_time"], 40.0 * (1 - self.W_PREFILL), places=3)
        self.assertEqual(rows["gemm_p"]["pct_gpu_time_in_engine"], 60.0)
        self.assertNotIn("pct_gpu_time_deployment", rows["gemm_p"])
        per = {e["engine"]: e for e in doc["per_engine"]}
        self.assertEqual(per["prefill"]["weight_pct"], 12.93)
        self.assertNotIn("metric_weight_pct", per["prefill"])
        self.assertEqual(doc["bottleneck_engine"], "decode")
        with open(os.path.join(self.tmp, "profile_topN.md"), encoding="utf-8") as handle:
            self.assertIn("engine weights `analytic_calls`", handle.read())

    def test_the_profile_windows_length_does_not_move_the_weights(self):
        _proc, base = self.merge()
        long_prefill = self.topn("prefill", 1000.0, [("gemm_p", 60.0)],
                                 ledger={"prefill_gpu_ms": 100.0}, tag="_x10", steps=20)
        long_decode = self.topn("decode", 3000.0, [("attn_d", 40.0)],
                                ledger={"decode_gpu_ms": 900.0}, tag="_x10", steps=90)
        proc, doc = self.merge(long_prefill, long_decode)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(doc["engine_weights"]["weights"], base["engine_weights"]["weights"])
        self.assertEqual([(r["short_name"], r["pct_gpu_time"]) for r in doc["top_kernels"]],
                         [(r["short_name"], r["pct_gpu_time"]) for r in base["top_kernels"]])

    def test_engine_tp_scales_its_gpu_time(self):
        proc, doc = self.merge(roles=self.roles(prefill=4, decode=8))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertAlmostEqual(doc["engine_weights"]["weights"]["prefill"], 600.0 / 8680.0, places=5)

    def test_every_row_carries_its_engine(self):
        _proc, doc = self.merge(self.topn("prefill", 100.0, [("shared", 50.0)]),
                                self.topn("decode", 100.0, [("shared", 50.0)]))
        self.assertEqual(sorted(r["engine"] for r in doc["top_kernels"]), ["decode", "prefill"])

    def assert_fails(self, why, proc, doc):
        self.assertEqual(proc.returncode, 2, why)
        self.assertIn("cannot ledger the engines", proc.stderr, why)
        self.assertEqual(doc, {}, why)

    def test_any_missing_input_fails_the_merge_without_a_fallback(self):
        unavailable = "no step annotations: the per-phase GPU time is unknown"
        prefill, decode = self.engines()
        cases = [
            ("prefill without step_ledger", dict(engines=(
                self.topn("prefill", 100.0, [("gemm_p", 60.0)], ledger=unavailable, tag="_n"), decode)),
             unavailable),
            ("decode without steps", dict(engines=(prefill, self.topn(
                "decode", 300.0, [("attn_d", 40.0)], tag="_e", steps=0, ledger={"prefill_gpu_ms": 9.0}))),
             "only step annotations give"),
            ("no analytic counts", dict(engines=(prefill, self.topn(
                "decode", 300.0, [("attn_d", 40.0)], tag="_c", calls={}))),
             "serving.analytic_calls.decode"),
            ("no --roles", dict(roles=False), "no --roles"),
            ("xPyD", dict(roles=self.roles(decode_instances=2)), "several instances"),
            ("one engine", dict(engines=(decode,)), "no --engine for ['prefill']"),
            ("unreadable engine", dict(engines=(f"prefill={os.path.join(self.tmp, 'nope.json')}", decode)),
             "nope.json"),
        ]
        for why, kwargs, needle in cases:
            proc, doc = self.merge(*kwargs.pop("engines", ()), **kwargs)
            self.assert_fails(why, proc, doc)
            self.assertIn(needle, proc.stderr, why)

    def coverage(self, planned=2, measured=(1, 1), mass_us=(60e6, 40e6), warnings=()):
        plan = os.path.join(self.tmp, f"points_{planned}.json")
        with open(plan, "w", encoding="utf-8") as handle:
            json.dump({"points": [{"point_id": f"p{i}"} for i in range(planned)]}, handle)
        path = os.path.join(self.tmp, f"coverage_{planned}_{measured}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"points_plan": plan, "warnings": list(warnings), "phases": {
                phase: {"points_measured": n, "total_mass_us": m}
                for phase, n, m in zip(("PREFILL", "DECODE"), measured, mass_us)}}, handle)
        return path

    def merge_mass(self, coverage, roles=None):
        out = os.path.join(self.tmp, "profile_topN_mass")
        proc = run_traces(["topn-merge", "--out", out, "--coverage", coverage,
                       "--roles", roles or self.roles(),
                       *[a for e in self.engines() for a in ("--engine", e)]])
        doc = {}
        if os.path.isfile(out + ".json"):
            with open(out + ".json", encoding="utf-8") as handle:
                doc = json.load(handle)
        return proc, doc

    def test_probed_mass_weighs_the_engines_without_ttft_or_tpot(self):
        proc, doc = self.merge_mass(self.coverage())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        w = doc["engine_weights"]
        self.assertEqual(w["rule"], "gpu_time_mass")
        self.assertEqual(w["weights"], {"prefill": 0.6, "decode": 0.4})
        rows = {r["short_name"]: r for r in doc["top_kernels"]}
        self.assertAlmostEqual(rows["gemm_p"]["pct_gpu_time"], 36.0, places=4)
        self.assertAlmostEqual(rows["attn_d"]["pct_gpu_time"], 16.0, places=4)
        with open(os.path.join(self.tmp, "profile_topN_mass.md"), encoding="utf-8") as handle:
            self.assertIn("engine weights `gpu_time_mass`", handle.read())
        proc, doc = self.merge_mass(self.coverage(), roles=self.roles(prefill=4, decode=8))
        self.assertAlmostEqual(doc["engine_weights"]["weights"]["prefill"], 240 / 560, places=5)

    def test_one_workload_covers_both_engines_at_their_weights(self):
        def workload(role, total_ms, cases):
            path = os.path.join(self.tmp, f"profile_workload_{role}.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": "workload-v1", "total_gpu_time_ms": total_ms, "kernels": [
                    {"name": "fused_moe", "short_name": "fused_moe", "pct_gpu_time": 50.0,
                     "cases": [{"dims": [[m, 7168]], "count": 1, "weight": w} for m, w in cases]}]}, handle)
            return f"{role}={path}"
        out = os.path.join(self.tmp, "profile_workload.json")
        proc = run_traces(["topn-merge", "--coverage", self.coverage(), "--roles", self.roles(),
                       *[a for e in self.engines() for a in ("--engine", e)],
                       "--workload", workload("prefill", 100.0, [(4096, 30e3)]),
                       "--workload", workload("decode", 300.0, [(8, 60e3), (16, 60e3)]),
                       "--workload-out", out])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(out, encoding="utf-8") as handle:
            doc = json.load(handle)
        cases = [(k["engine"], c["dims"][0][0], c["regime"], c["weight"]) for k in doc["kernels"] for c in k["cases"]]
        # One window's share of its engine x that engine's weight (0.6 / 0.4), over the 400 ms of both.
        self.assertEqual(sorted(cases), [("decode", 8, "decode", 32000.0), ("decode", 16, "decode", 32000.0),
                                         ("prefill", 4096, "prefill", 72000.0)])
        self.assertEqual({k["engine"]: k["pct_gpu_time"] for k in doc["kernels"]}, {"prefill": 30.0, "decode": 20.0})
        bad = run_traces(["topn-merge", "--coverage", self.coverage(), "--roles", self.roles(),
                      *[a for e in self.engines() for a in ("--engine", e)],
                      "--workload", workload("decode", 300.0, [(8, 1.0)]), "--workload-out", out + ".x"])
        self.assertEqual(bad.returncode, 2)
        self.assertIn("no --workload for ['prefill']", bad.stderr)

    def test_an_unmeasured_point_weighs_on_and_says_so_as_on_one_node(self):
        gap = "1 planned point(s) have no census and contributed NO mass: p2."
        proc, doc = self.merge_mass(self.coverage(planned=3, warnings=[gap]))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(doc["engine_weights"]["warnings"], [gap])
        self.assertIn(gap, proc.stderr)


class PdPointsTest(unittest.TestCase):
    SKILL = os.path.join(os.path.dirname(SCRIPTS_DIR), "knowledge", "kernel_extraction_skills",
                         "kernel-profile")
    ARGS = ("[2026-10-30 10:00:00] server_args=ServerArgs(model_path='m', chunked_prefill_size=8192, "
            "cuda_graph_bs=[1, 2, 4, 8, 16], decode_log_interval=40, disaggregation_mode='{}')")
    # Newer sglang logs a dict, and splits the graph sizes per phase.
    ARGS_DICT = ("[2026-10-30 10:00:00] server_args={{'model_path': 'm', 'chunked_prefill_size': 8192, "
                 "'cuda_graph_bs_decode': [1, 2, 4, 8, 16], 'cuda_graph_bs_prefill': None, "
                 "'decode_log_interval': 40, 'disaggregation_mode': '{}'}}")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_points_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def log(self, name, header, lines):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("".join(line + "\n" for line in ([header] if header else []) + lines))
        return path

    def logs(self, args=True, header=None):
        pre = [f"[2026-10-30 10:00:{i:02d}] Prefill batch, #new-seq: {k}, #new-token: {512 * k}, "
               "#cached-token: 0, token usage: 0.00, #running-req: 0, #queue-req: 0, "
               "#pending-token: 0, #bootstrap-req: 0, #inflight-req: 1, #optimistic-req: 0, "
               "cuda graph: False, input throughput (token/s): 12.3"
               for i, k in enumerate([1, 1, 1, 2, 2, 4])]
        dec = [f"[2026-10-30 10:01:{i:02d}] Decode batch, #running-req: {bs}, #token: {600 * bs}, "
               "token usage: 0.00, pre-allocated usage: 0.00, #prealloc-req: 0, #transfer-req: 0, "
               "#retracted-req: 0, cuda graph: True, gen throughput (token/s): 78.57, #queue-req: 0"
               for i, bs in enumerate([16, 16, 16, 8, 3])]
        header = header or self.ARGS
        return (self.log("prefill.log", args and header.format("prefill"), pre),
                self.log("decode.log", args and header.format("decode"), dec))

    def plan(self, pre, dec):
        out = os.path.join(self.tmp, "points")
        proc = run_traces(["pd-points", "--skill-root", self.SKILL, "--out-dir", out, "--points-per-phase", "2",
                       "--engine-log", f"prefill={pre}", "--engine-log", f"decode={dec}"])
        path = os.path.join(out, "sampling_points.json")
        doc = {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                doc = json.load(handle)
        return proc, doc

    def test_each_engine_gives_the_points_of_its_own_phase(self):
        proc, doc = self.plan(*self.logs())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        by_engine = {}
        for p in doc["points"]:
            by_engine.setdefault(p["engine"], set()).add(p["phase"])
        self.assertEqual(by_engine, {"prefill": {"PREFILL"}, "decode": {"DECODE"}})
        prefill = {p["new_tokens"]: p["new_seq"] for p in doc["points"] if p["phase"] == "PREFILL"}
        self.assertTrue(all(tokens == 512 * seqs for tokens, seqs in prefill.items()), prefill)
        ids = [p["point_id"] for p in doc["points"]]
        self.assertIn("PROFILE_PROBE_IDS=" + ",".join(ids), proc.stdout)

    def test_the_dict_form_of_server_args_plans_the_same_points(self):
        _proc, old = self.plan(*self.logs())
        proc, new = self.plan(*self.logs(header=self.ARGS_DICT))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([p["point_id"] for p in new["points"]], [p["point_id"] for p in old["points"]])
        with open(os.path.join(self.tmp, "points", "server_info_decode.json"), encoding="utf-8") as handle:
            info = json.load(handle)
        self.assertEqual(info["cuda_graph_bs"], [1, 2, 4, 8, 16])
        self.assertEqual(info["decode_log_interval"], 40)

    def test_a_log_without_server_args_is_exit_2(self):
        pre, dec = self.logs(args=False)
        proc, doc = self.plan(pre, dec)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("decode_log_interval", proc.stderr)
        self.assertEqual(doc, {})

    def test_atom_engine_logs_plan_in_the_atom_format(self):
        pre = self.log("prefill.log", None, [
            f"[atom 10:00:{i:02d}] Scheduled prefill batch: 1 reqs, {t} new tokens (done: [0], new: [{t}]), "
            f"req_ids: ({i},)" for i, t in enumerate([3584, 256, 3584, 256, 7936, 256])])
        dec = self.log("decode.log", None, [
            f"[atom 10:01:{10 * i:02d}] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation "
            f"throughput: {100.0 * bs} tokens/s, Running: {bs} reqs, Waiting: 0 reqs, GPU KV cache usage: "
            "1.0%, Prefix cache hit rate: 0.0%" for i, bs in enumerate([4, 4, 2, 6])])
        proc, doc = self.plan(pre, dec)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual({(p["engine"], p["phase"]) for p in doc["points"]},
                         {("prefill", "PREFILL"), ("decode", "DECODE")})
        self.assertIn(4, {p.get("batch_size") for p in doc["points"]})


class PdMassTest(unittest.TestCase):
    # geak+agentx场景逻辑.md: M_P = 60 s, M_D = 40 s; A is 20% of prefill, B 5% of decode.
    RANKING = {"denominators": {"basis": "agent busy rate"}, "ranking": [
        {"id": "A", "name": "A", "share_of_phase_pct": {"PREFILL": 20.0}, "selection_pct_gpu_time": 12.0},
        {"id": "B", "name": "B", "share_of_phase_pct": {"DECODE": 5.0}, "selection_pct_gpu_time": 2.0},
        {"id": "both", "name": "both", "share_of_phase_pct": {"PREFILL": 10.0, "DECODE": 30.0},
         "selection_pct_gpu_time": 18.0},
        {"id": "P_rest", "name": "P_rest", "share_of_phase_pct": {"PREFILL": 70.0}, "selection_pct_gpu_time": 42.0},
        {"id": "D_rest", "name": "D_rest", "share_of_phase_pct": {"DECODE": 65.0}, "selection_pct_gpu_time": 26.0}]}
    SELECT = os.path.join(os.path.dirname(SCRIPTS_DIR), "knowledge", "kernel_extraction_skills",
                          "kernel-profile", "scripts", "select_targets.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_mass_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, name, doc):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        return path

    def coverage(self, name="coverage.json", warnings=(), **mass_us):
        mass_us = mass_us or {"PREFILL": 60e6, "DECODE": 40e6}
        return self.path(name, {"phases": {p: {"total_mass_us": m} for p, m in mass_us.items()},
                                "warnings": list(warnings)})

    def roles(self, prefill=8, decode=8, decode_instances=1):
        return self.path(f"mn_trace_roles_{prefill}_{decode}_{decode_instances}.json", {"roles": [
            {"role": "prefill", "ranks": prefill, "instances": 1},
            {"role": "decode", "ranks": decode, "instances": decode_instances}]})

    def mass(self, coverage=None, roles=None, ranking=None):
        ranking = ranking or self.path("kernel_ranking.json", self.RANKING)
        argv = ["pd-mass", "--roles", roles or self.roles(), "--apply", ranking]
        for c in (coverage or [self.coverage()]):
            argv += ["--coverage", c]
        proc = run_traces(argv)
        with open(ranking, encoding="utf-8") as handle:
            return proc, json.load(handle)

    def rows(self, doc):
        return {r["id"]: r["selection_pct_gpu_time"] for r in doc["ranking"]}

    def test_the_hand_checked_case(self):
        proc, doc = self.mass()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("prefill 60.0% / decode 40.0%", proc.stdout)
        rows = self.rows(doc)
        self.assertAlmostEqual(rows["A"], 12.0, places=4)
        self.assertAlmostEqual(rows["B"], 2.0, places=4)
        proc, doc = self.mass(roles=self.roles(prefill=4, decode=8))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = self.rows(doc)
        self.assertAlmostEqual(rows["A"], 100 * 48 / 560, places=3)
        self.assertAlmostEqual(rows["B"], 100 * 16 / 560, places=3)

    def test_window_mode_mass_says_where_its_gpu_time_came_from(self):
        roles = self.path("mn_trace_roles_window.json", {"roles": [
            {"role": "prefill", "ranks": 8, "instances": 1, "window_s": 20},
            {"role": "decode", "ranks": 8, "instances": 1, "window_s": 20}]})
        warnings = mn_traces.pd_mass([self.coverage()], roles)["warnings"]
        self.assertTrue(any(w.startswith("window-mode mass") and "decode 20 s / prefill 20 s" in w
                            for w in warnings), warnings)
        self.assertEqual(mn_traces.pd_mass([self.coverage()], self.roles())["warnings"], [],
                         "sampling points carry no window")

    def test_equal_ranks_is_single_node_agentx_both_phases_mass_summed(self):
        _proc, doc = self.mass()
        m_p, m_d = 60e6, 40e6
        for row in self.RANKING["ranking"]:
            shares = row["share_of_phase_pct"]
            summed = 100 * (shares.get("PREFILL", 0) / 100 * m_p + shares.get("DECODE", 0) / 100 * m_d) / (m_p + m_d)
            self.assertAlmostEqual(self.rows(doc)[row["id"]], summed, places=3, msg=row["id"])

    def test_apply_keeps_the_agents_number_and_stamps_the_rule(self):
        ranking = self.path("kernel_ranking.json", self.RANKING)
        for _ in range(2):   # idempotent: a second --apply keeps the agent's original
            proc, doc = self.mass(ranking=ranking, roles=self.roles(prefill=4))
            self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = {r["id"]: r for r in doc["ranking"]}
        self.assertEqual(rows["A"]["selection_pct_gpu_time_agent"], 12.0)
        self.assertEqual(doc["denominators"]["rule"], "gpu_time_mass")
        self.assertEqual(doc["denominators"]["inputs"],
                         {"mass_us": {"PREFILL": 60e6, "DECODE": 40e6}, "ranks": {"prefill": 4, "decode": 8}})
        out = os.path.join(self.tmp, "selection_targets.json")
        subprocess.run([sys.executable, self.SELECT, ranking, "--output", out], check=True)
        with open(out, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["denominators"]["rule"], "gpu_time_mass")

    def test_one_ledger_per_engine_adds_up(self):
        proc, doc = self.mass(coverage=[self.coverage("p.json", PREFILL=60e6),
                                        self.coverage("d.json", ["no census for d3"], DECODE=40e6)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertAlmostEqual(self.rows(doc)["A"], 12.0, places=4)
        self.assertEqual(doc["denominators"]["warnings"], ["no census for d3"])

    def test_one_roles_file_per_probed_engine_adds_up(self):
        prefill = self.path("roles_p.json", {"roles": [{"role": "prefill", "ranks": 4, "instances": 1}]})
        decode = self.path("roles_d.json", {"roles": [{"role": "decode", "ranks": 8, "instances": 1}]})
        ranking = self.path("kernel_ranking.json", self.RANKING)
        proc = run_traces(["pd-mass", "--roles", prefill, "--roles", decode, "--apply", ranking,
                       "--coverage", self.coverage()])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(ranking, encoding="utf-8") as handle:
            self.assertAlmostEqual(self.rows(json.load(handle))["A"], 100 * 48 / 560, places=3)
        proc = run_traces(["pd-mass", "--roles", decode, "--roles", decode, "--apply", ranking,
                       "--coverage", self.coverage()])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("more than one --roles", proc.stderr)

    def test_what_it_cannot_mass_is_exit_2_and_the_ranking_is_untouched(self):
        cases = [
            ("no DECODE phase", dict(coverage=[self.coverage("p.json", PREFILL=60e6)]), "['DECODE']"),
            ("zero mass", dict(coverage=[self.coverage("z.json", PREFILL=60e6, DECODE=0)]), "['DECODE']"),
            ("one phase in two files", dict(coverage=[self.coverage("a.json"), self.coverage("b.json")]),
             "more than one --coverage"),
            ("no ranks", dict(roles=self.roles(decode=0)), "no ranks for ['decode']"),
            ("xPyD", dict(roles=self.roles(decode_instances=2)), "several instances"),
            ("unknown phase", dict(ranking=self.path("mixed.json", {"ranking": [
                {"id": "k", "share_of_phase_pct": {"MIXED": 50.0}, "selection_pct_gpu_time": 50.0}]})),
             "names no pd_disagg engine"),
            ("shares over 100.5", dict(ranking=self.path("over.json", {"ranking": [
                {"id": "k", "share_of_phase_pct": {"PREFILL": 60.0}, "selection_pct_gpu_time": 30.0},
                {"id": "j", "share_of_phase_pct": {"PREFILL": 41.0}, "selection_pct_gpu_time": 20.0}]})),
             "> 100.5"),
        ]
        for why, kwargs, needle in cases:
            ranking = kwargs.get("ranking") or self.path("kernel_ranking.json", self.RANKING)
            with open(ranking, encoding="utf-8") as handle:
                before = json.load(handle)
            proc, after = self.mass(**{**kwargs, "ranking": ranking})
            self.assertEqual(proc.returncode, 2, why)
            self.assertIn("cannot mass the engines", proc.stderr, why)
            self.assertIn(needle, proc.stderr, why)
            self.assertEqual(after, before, why)


PD_STATE = {
    "topology": "pd_disagg",
    "master_ip": "10.10.0.166",
    "serve_port": 30890, "dist_init_port": 30531,
    "shared_fs": "/shared/geak",
    "nodes": [
        {"rank": 0, "node_id": "n0", "ip": "10.10.0.166",
         "hostname": "node-fc54", "cluster_if": "ens50f0", "ngpu": 8, "role": "prefill"},
        {"rank": 1, "node_id": "n1", "ip": "10.10.0.183",
         "hostname": "node-f2a0", "cluster_if": "ens50f0", "ngpu": 8, "role": "decode"},
    ],
}

FAKE_PD_ADAPTER = """\
adapter_pd_args() {
  local role="$1" boot="$2" backend="${3:-mooncake_tcp}" ib="${4:-}"
  local out="--disaggregation-mode $role --disaggregation-transfer-backend $backend"
  [ "$role" = "prefill" ] && out="$out --disaggregation-bootstrap-port $boot"
  [ -n "$ib" ] && out="$out --disaggregation-ib-device $ib"
  echo "$out"
}
adapter_pd_lb_launch() {
  echo "LB_CALL=[$1 $2 $3 $4 $5]"
  echo "LB_MODEL=$MODEL LB_EXTRA=[$LB_EXTRA_ARGS]"
  SERVER_PID=777
}
adapter_launch() {
  echo "FINAL_ARGS=[$EXTRA_SERVER_ARGS]"
  echo "GPU=$GPU HOST=$HOST PORT=$PORT TP=$TP BASE_URL=$BASE_URL"
  SERVER_PID=4242
}
"""


class PdConfigTest(unittest.TestCase):

    def test_the_client_port_is_the_load_balancers(self):
        pd = mn.pd_config(PD_STATE)
        self.assertEqual(pd["lb_port"], PD_STATE["serve_port"])
        self.assertNotIn(PD_STATE["serve_port"], pd["role_ports"])

    def test_defaults_are_derived_from_the_pin(self):
        pd = mn.pd_config(PD_STATE)
        self.assertEqual(pd["roles"], ["prefill", "decode"])
        self.assertEqual(pd["role_ports"], [30891, 30892])
        self.assertEqual(pd["bootstrap_port"], 30898)

    def test_the_transfer_backend_defaults_to_tcp(self):
        self.assertEqual(mn.pd_config(PD_STATE)["transfer_backend"], "mooncake_tcp")

    def test_the_handoffs_pd_block_sets_the_transport_and_ports_follow_serve_port(self):
        state = dict(PD_STATE, serve_port=31000, pd={"backend": "mooncake", "ib_device": "mlx5_0", "lb": "minilb"})
        pd = mn.pd_config(state)
        self.assertEqual((pd["lb_port"], pd["role_ports"], pd["bootstrap_port"]), (31000, [31001, 31002], 31008))
        self.assertEqual((pd["transfer_backend"], pd["ib_device"], pd["lb"]), ("mooncake", "mlx5_0", "minilb"))


class TopologyOfTest(unittest.TestCase):
    def test_the_pin_decides_not_the_environment(self):
        self.assertEqual(mn.topology_of(PD_STATE), "pd_disagg")

    def test_an_older_pin_without_the_field_is_tp_span(self):
        self.assertEqual(mn.topology_of({"serve_port": 30890}), "tp_span")


class PdRenderTest(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "fake.sh"), "w", encoding="utf-8") as f:
            f.write(FAKE_PD_ADAPTER)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def engine(self, rank):
        pd = mn.pd_config(PD_STATE)
        node = PD_STATE["nodes"][rank]
        port = pd["role_ports"][rank]
        structural = (f'adapter_pd_args {pd["roles"][rank]} {pd["bootstrap_port"]} '
                      f'{pd["transfer_backend"]}')
        env = rank_vars(self.tmp, tp=8, port=port, base_url=f"http://{node['ip']}:{port}",
                        log=os.path.join(self.tmp, f"server.rank{rank}.log"),
                        extra_env="SHARED_V=1",
                        extra_args="--attention-backend aiter --chunked-prefill-size 8192")
        return mn.launch_script([], env, os.path.join(self.tmp, "fake.sh"),
                                "adapter_launch", structural)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_prefill_engine_gets_the_role_and_the_bootstrap_registry(self):
        out = subprocess.run(["bash"], input=self.engine(0),
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        args = [l for l in out.stdout.splitlines() if l.startswith("FINAL_ARGS=")][0]
        self.assertIn("--disaggregation-mode prefill", args)
        self.assertIn("--disaggregation-bootstrap-port 30898", args)
        self.assertIn("--disaggregation-transfer-backend mooncake_tcp", args)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_decode_engine_is_not_given_a_bootstrap_port(self):
        out = subprocess.run(["bash"], input=self.engine(1),
                             capture_output=True, text=True)
        args = [l for l in out.stdout.splitlines() if l.startswith("FINAL_ARGS=")][0]
        self.assertIn("--disaggregation-mode decode", args)
        self.assertNotIn("--disaggregation-bootstrap-port", args)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_no_rank_or_world_reaches_a_disaggregated_engine(self):
        for rank in (0, 1):
            out = subprocess.run(["bash"], input=self.engine(rank),
                                 capture_output=True, text=True)
            args = [l for l in out.stdout.splitlines()
                    if l.startswith("FINAL_ARGS=")][0]
            for leak in ("--nnodes", "--node-rank", "--dist-init-addr"):
                self.assertNotIn(leak, args, f"rank{rank} was given {leak}")

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_each_engine_answers_on_its_own_endpoint_not_the_clients(self):
        for rank, port in ((0, "30891"), (1, "30892")):
            out = subprocess.run(["bash"], input=self.engine(rank),
                                 capture_output=True, text=True)
            line = [l for l in out.stdout.splitlines() if l.startswith("GPU=")][0]
            self.assertIn(f"PORT={port}", line)
            self.assertIn("TP=8", line)
            self.assertNotIn(":30890", line)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_swept_flags_go_ahead_of_the_pd_args(self):
        out = subprocess.run(["bash"], input=self.engine(0),
                             capture_output=True, text=True)
        args = [l for l in out.stdout.splitlines() if l.startswith("FINAL_ARGS=")][0]
        self.assertLess(args.index("--attention-backend aiter --chunked-prefill-size 8192"),
                        args.index("--disaggregation-mode"))
        self.assertLess(args.index("--chunked-prefill-size 8192"),
                        args.index("--disaggregation-mode"))


PD3_STATE = {
    "topology": "pd_disagg", "master_ip": "10.10.0.183",
    "serve_port": 30890, "dist_init_port": 30531,
    "nodes": [
        {"rank": 0, "node_id": "n0", "ip": "10.10.0.183", "hostname": "node-f2a0",
         "cluster_if": "ens50f0", "role": "prefill", "tp": 8, "gpus": 8},
        {"rank": 1, "node_id": "n1", "ip": "10.10.0.247", "hostname": "node-f2b9",
         "cluster_if": "ens50f0", "role": "decode", "tp": 16, "gpus": 8,
         "engine_rank": 0, "engine_nnodes": 2},
        {"rank": 2, "node_id": "n2", "ip": "10.10.0.166", "hostname": "node-fc54",
         "cluster_if": "ens50f0", "role": "decode", "tp": 16, "gpus": 8,
         "engine_rank": 1, "engine_nnodes": 2},
    ],
}


class PdSpanningEngineLaunchTest(unittest.TestCase):
    """A dry-run launch of 1P + a decode engine over two nodes."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = {k: os.environ.get(k) for k in (
            "GEAK_MN_STATE", "MODEL", "BACKEND",
            "LOG", "PROFILE_DIR", "OUT_DIR", "GEAK_MN_DRY_RUN", "TP", "GEAK_MN_PD_SWEEP_ARGS_DECODE",
            "OVERLAY_PYTHONPATH", "PROFILE_PYTHONPATH", "GEAK_ITERATION_LOG_DIR")}
        here = adapter_root(self.tmp, "fake", FAKE_PD_ADAPTER +
                            'adapter_dist_args() { echo "--nnodes $2 --node-rank $1 --dist-init-addr $3:$4"; }\n')
        here.start()
        self.addCleanup(here.stop)
        state = dict(PD3_STATE, shared_fs=self.tmp)
        with open(os.path.join(self.tmp, "pin.json"), "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.environ.update(
            GEAK_MN_STATE=os.path.join(self.tmp, "pin.json"), BACKEND="fake", MODEL="/m",
            LOG=os.path.join(self.tmp, "server.log"), PROFILE_DIR=os.path.join(self.tmp, "prof"),
            OUT_DIR=self.tmp, GEAK_MN_DRY_RUN="1", TP="8",
            GEAK_MN_PD_SWEEP_ARGS_DECODE="--dp 2 --enable-dp-attention --ep-size 16")

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rendered(self, name):
        with open(os.path.join(self.tmp, f"mn_{name}.sh"), encoding="utf-8") as f:
            return f.read()

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_every_engine_imports_the_same_overlay(self):
        os.environ["OVERLAY_PYTHONPATH"] = os.path.join(self.tmp, "ovl")
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(mn.cmd_launch([]), 0)
        exports = {n: [l for l in self.rendered(n).splitlines() if l.startswith("export OVERLAY_PYTHONPATH=")]
                   for n in ("rank0", "rank1", "rank2")}
        self.assertEqual(exports["rank0"], [f"export OVERLAY_PYTHONPATH={shlex.quote(os.environ['OVERLAY_PYTHONPATH'])}"])
        self.assertEqual(exports["rank1"], exports["rank0"])
        self.assertEqual(exports["rank2"], exports["rank0"])

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_every_engine_gets_benchs_shims_and_its_own_iteration_log(self):
        os.environ.update(PROFILE_PYTHONPATH="/driver/adapters/iteration_env:/driver/adapters/profile_env",
                          GEAK_ITERATION_LOG_DIR=os.path.join(self.tmp, "iterations"))
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(mn.cmd_launch([]), 0)
        shims = ":".join(os.path.join(mn.adapters_dir(self.tmp), s) for s in ("iteration_env", "profile_env"))
        for name, role in (("rank0", "prefill"), ("rank1", "decode"), ("rank2", "decode")):
            script = self.rendered(name)
            self.assertIn(f"export GEAK_MN_ENGINE={role}\n", script, "the capture hooks see a multinode leg")
            self.assertIn(f"export PROFILE_PYTHONPATH={shlex.quote(shims)}", script)
            self.assertIn("export GEAK_ITERATION_LOG_DIR=" + shlex.quote(
                os.path.join(self.tmp, "iterations", role)), script)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_decode_ranks_form_their_own_world_and_prefill_stays_closed(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(mn.cmd_launch([]), 0)
        pre, d0, d1, lb = (self.rendered(n) for n in ("rank0", "rank1", "rank2", "lb"))
        self.assertNotIn("adapter_dist_args", pre)
        for rank, script in ((0, d0), (1, d1)):
            self.assertIn(f"adapter_dist_args {rank} 2", script)
            self.assertIn("MASTER_ADDR=10.10.0.247", script)
            self.assertIn("export PORT=30892", script)
            self.assertIn("export BASE_URL=http://10.10.0.247:30892", script)
            self.assertIn("SYNC_TOKEN_IDS_ACROSS_TP=1", script)
            self.assertIn("--enable-dp-attention", script)
        self.assertIn("http://10.10.0.183:30891", lb)
        self.assertIn("http://10.10.0.247:30892", lb)
        self.assertNotIn("10.10.0.166:30892", lb)
        # Without the node-facts NIC probe, which needs the real interface.
        script = "\n".join(l for l in d1.splitlines() if not l.startswith("ip -4"))
        out = subprocess.run(["bash"], input=script, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        args = [l for l in out.stdout.splitlines() if l.startswith("FINAL_ARGS=")][0]
        self.assertIn("--disaggregation-mode decode", args)
        self.assertIn("--nnodes 2 --node-rank 1 --dist-init-addr 10.10.0.247:30531", args)
        self.assertLess(args.index("--enable-dp-attention"), args.index("--disaggregation-mode"))


class PdSpanningTraceGateTest(unittest.TestCase):
    def test_a_spanning_engines_ranks_map_onto_its_nodes(self):
        self.assertEqual([mn_traces.lane_node([1, 2], r, 16) for r in (0, 7, 8, 15)], [1, 1, 2, 2])
        self.assertEqual(mn_traces.lane_node([0], 5, 8), 0)


class PdRankSweepTest(unittest.TestCase):

    def setUp(self):
        self._saved = {
            name: os.environ.get(name)
            for name in (
                "GEAK_MN_PD_SWEEP_ARGS_PREFILL", "GEAK_MN_PD_SWEEP_ARGS_DECODE",
                "GEAK_MN_PD_SWEEP_ENV_PREFILL", "GEAK_MN_PD_SWEEP_ENV_DECODE",
            )
        }
        for name in self._saved:
            os.environ.pop(name, None)

    def tearDown(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_each_engine_keeps_only_its_own_sweep(self):
        os.environ["GEAK_MN_PD_SWEEP_ARGS_PREFILL"] = "--chunked-prefill-size 8192"
        os.environ["GEAK_MN_PD_SWEEP_ARGS_DECODE"] = "--max-running-requests 64"
        os.environ["GEAK_MN_PD_SWEEP_ENV_PREFILL"] = "PREFILL_ONLY=1"
        os.environ["GEAK_MN_PD_SWEEP_ENV_DECODE"] = "DECODE_ONLY=1"
        shared = ["SHARED=1"]
        prefill_args, prefill_env, prefill_dropped = mn.pd_rank_swept(
            "prefill", "--attention-backend aiter", shared)
        decode_args, decode_env, decode_dropped = mn.pd_rank_swept(
            "decode", "--attention-backend aiter", shared)
        self.assertEqual(
            prefill_args, "--attention-backend aiter --chunked-prefill-size 8192")
        self.assertNotIn("max-running-requests", prefill_args)
        self.assertEqual(
            decode_args, "--attention-backend aiter --max-running-requests 64")
        self.assertNotIn("chunked-prefill-size", decode_args)
        self.assertLess(prefill_args.index("--attention-backend"),
                        prefill_args.index("--chunked-prefill-size"))
        self.assertEqual(prefill_env, ["SHARED=1", "PREFILL_ONLY=1"])
        self.assertEqual(decode_env, ["SHARED=1", "DECODE_ONLY=1"])
        self.assertEqual(prefill_dropped, [])
        self.assertEqual(decode_dropped, [])
        self.assertEqual(shared, ["SHARED=1"])

    def test_unset_role_sweep_leaves_the_shared_layer(self):
        args, env, dropped = mn.pd_rank_swept("prefill", "--page-size 64", ["A=1"])
        self.assertEqual(args, "--page-size 64")
        self.assertEqual(env, ["A=1"])
        self.assertEqual(dropped, [])


class PdLoadBalancerRenderTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "fake.sh"), "w", encoding="utf-8") as f:
            f.write(FAKE_PD_ADAPTER)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def script(self, lb="router"):
        pd = dict(mn.pd_config(PD_STATE), lb=lb)
        return mn.pd_lb_script(PD_STATE, pd, self.tmp, "pd01", adapter=os.path.join(self.tmp, "fake.sh"),
                               model="/models/m", pythonpath="", extra_env="")

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_lb_script_delegates_and_is_handed_both_engines(self):
        out = subprocess.run(["bash"], input=self.script(),
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        call = [l for l in out.stdout.splitlines() if l.startswith("LB_CALL=")][0]
        self.assertEqual(
            call,
            "LB_CALL=[0.0.0.0 30890 http://10.10.0.166:30891 30898 "
            "http://10.10.0.183:30892]")
        self.assertIn("STARTED_PID=777", out.stdout)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_xpyd_hands_the_lb_every_replica_and_the_router_takes_them_all(self):
        extra = dict(PD_STATE["nodes"][0], rank=2, ip="10.10.0.32", replica=1)
        state = dict(PD_STATE, nodes=[PD_STATE["nodes"][0], extra, PD_STATE["nodes"][1]])
        script = mn.pd_lb_script(state, mn.pd_config(state), self.tmp, "pd01", adapter=os.path.join(self.tmp, "fake.sh"),
                                 model="/models/m", pythonpath="", extra_env="")
        self.assertIn("adapter_pd_lb_launch 0.0.0.0 30890 'http://10.10.0.166:30891 http://10.10.0.32:30891' "
                      "30898 http://10.10.0.183:30892", script)
        log = os.path.join(self.tmp, "lb.log")
        real = os.path.realpath(os.path.join(HERE, "..", "adapters", "sglang.sh"))
        subprocess.run(["bash", "-c", f'. "$1"; SERVER_LAUNCH_PREFIX=echo MODEL=/m LOG={shlex.quote(log)}; '
                        'adapter_pd_lb_launch 0.0.0.0 30890 "http://a:1 http://b:1" 30898 "http://c:2 http://d:2"; wait',
                        "x", real], check=True)
        with open(log, encoding="utf-8") as f:
            line = f.read()
        self.assertIn("--pd-disaggregation --prefill http://a:1 30898 --prefill http://b:1 30898 "
                      "--decode http://c:2 --decode http://d:2 --host 0.0.0.0 --port 30890", line)

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_lb_choice_travels_as_an_argument_not_a_second_template(self):
        out = subprocess.run(["bash"], input=self.script(lb="minilb"),
                             capture_output=True, text=True)
        self.assertIn("LB_EXTRA=[--mini-lb]", out.stdout)


class PdAdapterSeamTest(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name, body):
        p = os.path.join(self.tmp, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)
        return p

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_an_adapter_with_no_pd_functions_is_refused(self):
        with adapter_root(self.tmp, "tponly", "adapter_dist_args() { echo x; }\n"):
            with self.assertRaises(SystemExit) as e:
                mn.resolve_adapter("tponly", self.tmp, "pd_disagg")
        self.assertIn("adapter_pd_args", str(e.exception))

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_an_adapter_that_can_split_but_not_balance_is_refused(self):
        with adapter_root(self.tmp, "half", "adapter_pd_args() { echo x; }\n"):
            with self.assertRaises(SystemExit) as e:
                mn.resolve_adapter("half", self.tmp, "pd_disagg")
        self.assertIn("adapter_pd_lb_launch", str(e.exception))

    @unittest.skipUnless(HAVE_SH, "needs bash")
    def test_the_real_sglang_adapter_declares_pd_roles(self):
        root = os.path.realpath(os.path.join(HERE, "..", ".."))
        self.assertTrue(mn.resolve_adapter("sglang", root, "pd_disagg")
                        .endswith("adapters/sglang.sh"))


class PdTeardownTest(unittest.TestCase):
    def test_the_load_balancer_is_in_the_kill_set(self):
        self.assertIn("mini_lb", mn.LB_PATTERN)

    def test_the_pattern_matches_the_name_the_router_gives_itself(self):
        seen = "sglang::router"          # what ps/pgrep actually report
        self.assertRegex(seen, mn.LB_PATTERN)
        launched_as = "python -m sglang_router.launch_router --pd-disaggregation"
        self.assertNotRegex(launched_as, mn.LB_PATTERN)

    def test_killing_the_load_balancer_does_not_match_the_engines(self):
        self.assertNotRegex("sglang::scheduler", mn.LB_PATTERN)
        self.assertNotRegex("sglang::scheduler_TP0", mn.LB_PATTERN)


class PdLoadBalancerLivenessTest(unittest.TestCase):

    def setUp(self):
        self.state = dict(PD_STATE, pd=mn.pd_config(PD_STATE))
        self.sent = {}
        replies = self.replies = {}

        def reply(_task, node, args):
            self.sent[node["rank"]] = args[0]
            return {"out": replies.get(node["rank"], "serve=1 sched=8 zombie=0") + " ok=1"}

        self.stack = contextlib.ExitStack()
        self.stack.enter_context(fake_ssh(reply))
        self.stack.enter_context(mock.patch.object(mn, "resolve", lambda s: s["nodes"]))

    def tearDown(self):
        self.stack.close()

    def test_the_probe_queries_the_client_port(self):
        mn.engine_health(self.state)
        master = self.sent[0]
        self.assertIn(str(self.state["pd"]["lb_port"]), master)
        self.assertIn("/health", master)

    def test_a_pin_without_a_pd_block_probes_the_default_client_port(self):
        bare = {k: v for k, v in self.state.items() if k != "pd"}
        mn.engine_health(bare)
        self.assertIn(f"127.0.0.1:{mn.pd_config(bare)['lb_port']}/health", self.sent[0])
        self.assertNotIn(":None/", self.sent[0])

    def test_a_router_that_answers_is_not_reported_dead(self):
        self.replies[0] = "serve=1 sched=8 zombie=0 lb=200"
        master = mn.engine_health(self.state)[0]
        self.assertEqual(master["lb"], 1)
        self.assertEqual(master["lb_http"], 200)

    def test_nothing_listening_is_reported_dead(self):
        self.replies[0] = "serve=1 sched=8 zombie=0 lb=000"
        self.assertEqual(mn.engine_health(self.state)[0]["lb"], 0)

    def test_listening_but_refusing_is_reported_dead_and_distinguishable(self):
        self.replies[0] = "serve=1 sched=8 zombie=0 lb=503"
        master = mn.engine_health(self.state)[0]
        self.assertEqual(master["lb"], 0)
        self.assertEqual(master["lb_http"], 503)

    def test_only_the_master_is_asked_about_the_load_balancer(self):
        mn.engine_health(self.state)
        self.assertNotIn("/health", self.sent[1])

    def test_a_tp_span_pin_is_not_asked_at_all(self):
        span = dict(PD_STATE, topology="tp_span")
        span.pop("pd", None)
        health = mn.engine_health(span)
        self.assertNotIn("/health", self.sent[0])
        self.assertNotIn("lb", health[0])

    def test_a_probe_that_does_not_come_back_is_an_error_not_a_dead_rank(self):
        self.replies[1] = ""
        with fake_ssh(lambda task, node, args: {"rc": 255, "out": "", "err": "ssh: connect timed out"}
                      if node["rank"] == 1 else {"rc": 0, "out": "serve=1 sched=8 zombie=0 lb=200 ok=1"}):
            with self.assertRaisesRegex(RuntimeError, "rank1 .* did not answer over ssh .*connect timed out"):
                mn.engine_health(self.state)


class RankHeadTest(unittest.TestCase):

    def test_the_nic_comes_from_the_pin_and_is_checked_on_the_node(self):
        head = "\n".join(mn.rank_head(PD_STATE["nodes"][1], "10.10.0.166",
                                      "/w/server.rank1.log", "/w/prof", "id1"))
        self.assertIn("export NCCL_SOCKET_IFNAME=ens50f0 GLOO_SOCKET_IFNAME=ens50f0 "
                      "MASTER_ADDR=10.10.0.166", head)
        self.assertIn("ip -4 -o addr show dev ens50f0 | grep -qF 'inet 10.10.0.183/'", head)

    def test_a_pin_without_a_nic_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            mn.rank_head({"rank": 0, "ip": "10.0.0.1", "hostname": "h"}, "10.0.0.1", "/l", "/p", "x")
        self.assertIn("Re-run mn.py check", str(e.exception))


OTHER_PIN = dict(PD_STATE, nodes=[
    PD_STATE["nodes"][0],
    {"rank": 1, "node_id": "n2", "ip": "10.10.0.247",
     "hostname": "node-f2b9", "cluster_if": "ens50f0", "ngpu": 8},
])


class LaunchRecordTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pins = os.path.join(self.tmp, "pins")
        os.makedirs(self.pins)
        self.env = {k: os.environ.get(k) for k in
                    ("GEAK_MN_STATE", "MODEL", "LOG",
                     "PROFILE_DIR", "OUT_DIR", "GEAK_MN_DRY_RUN")}
        os.environ["GEAK_MN_STATE"] = os.path.join(self.pins, "run.json")
        os.environ.pop("GEAK_MN_DRY_RUN", None)

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_launch(self, nodes):
        with open(os.path.join(self.tmp, "mn_launch.json"), "w", encoding="utf-8") as f:
            json.dump({"launch_id": "x", "nodes": nodes}, f)

    def test_supervise_follows_the_launch_not_a_rewritten_pin(self):
        self.write_launch([{k: n.get(k) for k in mn.LAUNCH_NODE_KEYS} for n in PD_STATE["nodes"]])
        state = mn.supervised_state(OTHER_PIN, self.tmp)
        self.assertEqual([n["node_id"] for n in state["nodes"]], ["n0", "n1"])
        self.assertEqual(state["serve_port"], OTHER_PIN["serve_port"])

    def test_an_older_launch_record_falls_back_to_the_pin(self):
        with open(os.path.join(self.tmp, "mn_launch.json"), "w", encoding="utf-8") as f:
            json.dump({"launch_id": "x", "ranks": []}, f)
        self.assertIs(mn.supervised_state(OTHER_PIN, self.tmp), OTHER_PIN)
        self.assertIs(mn.supervised_state(OTHER_PIN, os.path.join(self.tmp, "nope")), OTHER_PIN)

    def test_a_launch_record_without_node_ids_is_not_trusted(self):
        self.write_launch([{"rank": 0, "hostname": "a"}, {"rank": 1, "hostname": "b"}])
        self.assertIsNone(mn.launched_nodes(self.tmp))

    def test_a_failed_launch_reaps_what_it_spawned(self):
        torn = []
        with mock.patch.object(mn, "teardown", lambda s, **k: torn.append(s) or True):
            self.assertEqual(mn.abandon_launch(PD_STATE), 1)
        self.assertEqual([n["node_id"] for n in torn[0]["nodes"]], ["n0", "n1"])



class TeardownTest(unittest.TestCase):
    def test_cards_still_held_in_this_container_keep_the_node_busy(self):
        probes = iter([{"hostname": "h", "gpu_pids": 8, "foreign_gpu_pids": 0, "max_use": 0.0},
                       {"hostname": "h", "gpu_pids": 0, "foreign_gpu_pids": 0, "max_use": 0.0}])
        seen = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(fake_ssh(
                lambda task, node, args: next(probes) if task is mn.probe_node else {"rc": 0}))
            stack.enter_context(mock.patch.object(mn, "resolve", lambda s: s["nodes"][:1]))
            stack.enter_context(mock.patch.object(mn.time, "sleep", lambda s: None))
            self.assertTrue(mn.teardown(PD_STATE, wait_idle_s=60, verbose=seen.append))
        self.assertTrue(any("pids=8" in m for m in seen))

    def test_kills_every_rank_then_reports_clear(self):
        scripts = []
        probe = {"hostname": "node-f2c5", "gpu_pids": 0, "foreign_gpu_pids": 0, "max_use": 0.0}

        def reply(task, _node, args):
            if task is mn.probe_node:
                return dict(probe)
            scripts.append(args[0])
            return {"hostname": "node-f2c5", "out": "", "rc": 0}

        with contextlib.ExitStack() as stack:
            stack.enter_context(fake_ssh(reply))
            stack.enter_context(mock.patch.object(mn, "resolve", lambda s: s["nodes"]))
            cleared = mn.teardown(PD_STATE, wait_idle_s=0, verbose=lambda *_: None)
        self.assertEqual(cleared, [probe, probe], "the clear probes come back for launch's stack check")
        # The master runs the PD front end, so its script also reaps ranklb and the router on the port.
        master, other = PD_STATE["nodes"]
        self.assertEqual(scripts, [mn.kill_script(master, 30890), mn.kill_script(other)])
        self.assertIn("ranklb.pid", scripts[0])
        self.assertNotIn("ranklb.pid", scripts[1])

    def test_a_provided_router_is_reaped_by_its_recorded_pid(self):
        # No name pattern knows a vllm router; its recorded process group is what kills it.
        script = mn.kill_script({"rank": "lb"}, 30890)
        self.assertLess(script.index("< /tmp/geak_mn/ranklb.pid"), script.index("rm -f /tmp/geak_mn/ranklb.pid"))
        self.assertEqual(script.count("&& _reap_magpie_inner_group"), 1)
        router = {"rank": "lb", "node_id": "r", "ip": "10.10.0.32", "hostname": "node-c489"}
        self.assertEqual(mn.state_targets(dict(PD_STATE, router=router))[-1], router)
        self.assertEqual(mn.state_targets(PD_STATE), PD_STATE["nodes"])

    def test_the_supervisor_reaps_the_router_its_launch_recorded(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        router = {k: "r" for k in mn.LAUNCH_NODE_KEYS} | {"rank": "lb"}
        with open(os.path.join(tmp, "mn_launch.json"), "w", encoding="utf-8") as f:
            json.dump({"nodes": PD_STATE["nodes"], "router": router}, f)
        self.assertEqual(mn.supervised_state(dict(PD_STATE, router={}), tmp)["router"], router)


class SpanSyncEnvTest(unittest.TestCase):
    def test_tp_span_injects_the_var_when_a_sweep_dropped_it(self):
        self.assertEqual(
            mn.span_sync_env(["FOO=1"], spanning=True),
            ["FOO=1", "SYNC_TOKEN_IDS_ACROSS_TP=1"])

    def test_an_explicit_one_is_left_alone(self):
        env = ["SYNC_TOKEN_IDS_ACROSS_TP=1", "FOO=1"]
        self.assertEqual(mn.span_sync_env(env, spanning=True), env)

    def test_explicit_off_is_refused_on_a_spanning_group(self):
        with self.assertRaises(SystemExit) as caught:
            mn.span_sync_env(["SYNC_TOKEN_IDS_ACROSS_TP=0"], spanning=True)
        self.assertIn("SYNC_TOKEN_IDS_ACROSS_TP", str(caught.exception))

    def test_pd_disagg_does_not_inject_or_refuse(self):
        self.assertEqual(mn.span_sync_env(["SYNC_TOKEN_IDS_ACROSS_TP=0"], spanning=False),
                         ["SYNC_TOKEN_IDS_ACROSS_TP=0"])
        self.assertEqual(mn.span_sync_env([], spanning=False), [])


class _PinnedEnv(unittest.TestCase):
    """A temp shared mount with a pin in it; os.environ restored afterwards."""
    ENV = ("GEAK_MN_STATE", "MODEL", "LOG",
           "PROFILE_DIR", "OUT_DIR", "GEAK_MN_DRY_RUN", "TP", "BACKEND", "MAX_MODEL_LEN",
           "OVERLAY_PYTHONPATH", "EXTRA_SERVER_ARGS", "EXTRA_ENV", "GEAK_MN_ADAPTERS")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = {k: os.environ.get(k) for k in self.ENV}
        for k in self.ENV:
            os.environ.pop(k, None)
        os.environ.update(GEAK_MN_STATE=os.path.join(self.tmp, "pin.json"),
                          MODEL="/m", LOG=os.path.join(self.tmp, "server.log"),
                          PROFILE_DIR=os.path.join(self.tmp, "prof"), OUT_DIR=self.tmp)

    def tearDown(self):
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def pin(self, state):
        with open(os.environ["GEAK_MN_STATE"], "w", encoding="utf-8") as f:
            json.dump(dict(state, shared_fs=self.tmp, mn_dir=MN), f)

    def rendered(self, name):
        with open(os.path.join(self.tmp, f"mn_{name}.sh"), encoding="utf-8") as f:
            return f.read()

    def launch(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mn.cmd_launch([])


class LegEnvTest(unittest.TestCase):
    def test_leg_env_is_the_pins_facts_on_the_driver(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        pin = os.path.join(tmp, "pin.json")
        with open(pin, "w", encoding="utf-8") as f:
            json.dump(dict(PD_STATE, shared_fs=tmp), f)
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}):
            with on_machine("sandbox/b"), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(mn.cmd_leg_env([]), 0)
        facts = dict(line.split("=", 1) for line in out.getvalue().splitlines() if line.startswith("_MN_") and "=" in line)
        self.assertEqual((facts["_MN_HOST"], facts["_MN_PORT"], facts["_MN_TOPOLOGY"], facts["_MN_NNODES"]),
                         ("10.10.0.166", "30890", "pd_disagg", "2"))
        import hashlib
        self.assertEqual(facts["_MN_LOCK_KEY"], hashlib.sha1(b"node-f2a0+node-fc54").hexdigest()[:12])
        twins = dict(PD_STATE, nodes=[dict(n, hostname=n["hostname"] + ".other") for n in PD_STATE["nodes"]])
        with open(pin, "w", encoding="utf-8") as f:
            json.dump(dict(twins, shared_fs=tmp), f)
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}):
            with on_machine("sandbox/b"), contextlib.redirect_stdout(io.StringIO()) as twin_out:
                mn.cmd_leg_env([])
        self.assertNotIn(f"_MN_LOCK_KEY={facts['_MN_LOCK_KEY']}", twin_out.getvalue(), "other machines, other lock")
        leases = shlex.split(out.getvalue().split("_MN_LEASES=", 1)[1])[0].splitlines()
        self.assertEqual(len(leases), 16)
        self.assertEqual(leases[3], mn.lease_file(dict(PD_STATE, shared_fs=tmp), PD_STATE["nodes"][0], 3))

    def test_ranks_on_one_machine_lease_each_card_once(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        p, d = PD_STATE["nodes"]
        same = dict(d, ip=p["ip"], hostname=p["hostname"], node_id=p["node_id"])
        pin = os.path.join(tmp, "pin.json")
        with open(pin, "w", encoding="utf-8") as f:
            json.dump(dict(PD_STATE, shared_fs=tmp, nodes=[p, same]), f)
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mn.cmd_leg_env([]), 0)
        leases = shlex.split(out.getvalue().split("_MN_LEASES=", 1)[1])[0].splitlines()
        self.assertEqual(leases, [mn.lease_file(dict(PD_STATE, shared_fs=tmp), p, g) for g in range(8)])

    def test_xpyd_profiles_one_engine_per_role_and_health_asks_every_replica(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        extra = dict(PD_STATE["nodes"][0], rank=2, node_id="n2", ip="10.10.0.32", hostname="node-c489", replica=1)
        pin = os.path.join(tmp, "pin.json")
        with open(pin, "w", encoding="utf-8") as f:
            json.dump(dict(PD_STATE, shared_fs=tmp, nodes=[PD_STATE["nodes"][0], extra, PD_STATE["nodes"][1]]), f)
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mn.cmd_leg_env([]), 0)
        def fact(name):
            return shlex.split(out.getvalue().split(f"_MN_{name}=", 1)[1])[0].splitlines()
        self.assertEqual(fact("PD_ENGINES"),
                         ["prefill=http://10.10.0.166:30891", "decode=http://10.10.0.183:30892"])
        self.assertEqual(fact("PD_HEALTH"),
                         ["http://10.10.0.166:30891", "http://10.10.0.32:30891", "http://10.10.0.183:30892"])


PROVIDED_ROUTER = {"rank": "lb", "node_id": "r", "ip": "10.10.0.32", "hostname": "node-c489", "role": "router",
                   "port": 8000, "launch_command": router_cmd(["10.10.0.166"], ["10.10.0.183"])}
PROVIDED_PD = dict(PD_STATE, mode="provided", backend="sglang", master_ip="10.10.0.32", serve_port=8000, nodes=[
    dict(PD_STATE["nodes"][0], role="prefill", tp=8, gpus=8, port=8000, bootstrap_port=8998,
         launch_command=sg_cmd("prefill")),
    dict(PD_STATE["nodes"][1], role="decode", tp=8, gpus=8, port=8000, launch_command=sg_cmd("decode")),
], router=PROVIDED_ROUTER)


@unittest.skipUnless(HAVE_SH, "needs bash")
class ProvidedLaunchTest(_PinnedEnv):
    def setUp(self):
        super().setUp()
        self.pin(PROVIDED_PD)
        ovl = os.path.join(self.tmp, "ovl")
        os.makedirs(ovl)
        with open(os.path.join(ovl, "k.py"), "w", encoding="utf-8") as f:
            f.write("X = 1\n")
        os.environ.update(GEAK_MN_DRY_RUN="1", BACKEND="sglang", MAX_MODEL_LEN="8192",
                          OVERLAY_PYTHONPATH=ovl, EXTRA_ENV="SGLANG_X=2",
                          EXTRA_SERVER_ARGS="--chunked-prefill-size 4096 --port 9 --tp-size 4",
                          GEAK_MN_ADAPTERS=os.path.join(self.tmp, "adapters"))

    def test_each_rank_runs_its_command_under_geaks_layer(self):
        self.assertEqual(self.launch(), 0)
        magpie = os.path.join(os.path.realpath(self.tmp), "adapters", "launchers", "magpie.sh")
        for rank in (0, 1):
            script = self.rendered(f"rank{rank}")
            wrapper = os.path.join(self.tmp, f"mn_cmd_rank{rank}.sh")
            self.assertIn(f"MAGPIE_LAUNCH_SCRIPT={shlex.quote(wrapper)}", script)
            self.assertIn(f"OUT_DIR={os.path.join(self.tmp, f'rank{rank}')}", script)
            self.assertIn(f"GEAK_MN_MAGPIE={shlex.quote(magpie)}", script)
            self.assertIn("export EXTRA_SERVER_ARGS='--chunked-prefill-size 4096'", script,
                          "the command owns --port and --tp-size; GEAK's copies are dropped")
            self.assertIn("export EFFECTIVE_SERVER_ARGS_COMPLETE=1", script)
            self.assertIn(f"export GEAK_MN_ENGINE={('prefill', 'decode')[rank]}\n", script)
            self.assertIn("export PORT=8000", script)
            self.assertIn("export MAX_MODEL_LEN=8192", script)
            self.assertNotIn(MN, script, "the node runs no GEAK file")
            self.assertIn("adapter_launch && mkdir -p /tmp/geak_mn && echo \"$SERVER_PID", script)
            self.assertIn(f"> /tmp/geak_mn/rank{rank}.pid' >>", script)
            self.assertNotIn("adapter_pd_args", script, "structural flags are the caller's")

    def test_a_rank_with_gpu_ids_serves_from_those_cards(self):
        nodes = [dict(PROVIDED_PD["nodes"][0], tp=4, gpus=4, gpu_ids=[0, 1, 2, 3]),
                 dict(PROVIDED_PD["nodes"][1], tp=4, gpus=4, gpu_ids=[4, 5, 6, 7])]
        self.pin(dict(PROVIDED_PD, nodes=nodes))
        self.assertEqual(self.launch(), 0)
        self.assertIn("export GPU=0,1,2,3\n", self.rendered("rank0"))
        self.assertIn("export GPU=4,5,6,7\n", self.rendered("rank1"))

    def test_vllm_engines_profile_into_their_roles_dirs(self):
        def vl_cmd(role):
            kv = {"kv_connector": "MooncakeConnector",
                  "kv_role": "kv_producer" if role == "prefill" else "kv_consumer"}
            return f"vllm serve /m --port 8000 -tp 8 --kv-transfer-config {shlex.quote(json.dumps(kv))}"
        nodes = [dict(n, launch_command=vl_cmd(n["role"])) for n in PROVIDED_PD["nodes"]]
        self.pin(dict(PROVIDED_PD, backend="vllm", nodes=nodes))
        self.assertEqual(self.launch(), 0)
        prof = os.environ["PROFILE_DIR"]
        for rank, role in ((0, "prefill"), (1, "decode")):
            self.assertIn(f"export PROFILE_DIR={shlex.quote(os.path.join(prof, role))}\n",
                          self.rendered(f"rank{rank}"))

    def test_sglang_engines_take_their_role_dir_from_the_window(self):
        self.assertEqual(self.launch(), 0)
        self.assertIn(f"export PROFILE_DIR={shlex.quote(os.environ['PROFILE_DIR'])}\n", self.rendered("rank0"))

    def test_without_gpu_ids_a_rank_serves_from_its_first_cards(self):
        self.assertEqual(self.launch(), 0)
        self.assertIn("export GPU=0,1,2,3,4,5,6,7\n", self.rendered("rank1"))

    def test_the_wrapper_is_the_command_with_geaks_flags_last(self):
        self.assertEqual(self.launch(), 0)
        with open(os.path.join(self.tmp, "mn_cmd_rank1.sh"), encoding="utf-8") as f:
            wrapper = f.read()
        body = shlex.quote(mn.split_command(sg_cmd("decode"))[1] + ' "$@"')
        self.assertIn(f'setsid env -- bash -c {body} bash $EXTRA_SGLANG_ARGS ${{prof[@]+"${{prof[@]}}"}} '
                      '> "$SERVER_LOG"', wrapper)
        self.assertNotIn("SGLANG_X=1", wrapper, "GEAK's EXTRA_ENV sets SGLANG_X; the command's value yields")
        self.assertIn('echo $! > "$MAGPIE_SERVER_PID_FILE"', wrapper)

    def test_the_wrapper_layers_env_and_flags_when_run(self):
        wrapper = os.path.join(self.tmp, "w.sh")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(mn.command_script("sglang", "A=1 B=2 sh -c 'echo \"$A $B $*\"' sh --port 8000",
                                      ["B=9"], self.tmp))
        log, pidf = os.path.join(self.tmp, "srv.log"), os.path.join(self.tmp, "pid")
        env = dict(os.environ, B="9", EXTRA_SGLANG_ARGS="--x 1", SERVER_LOG=log, MAGPIE_SERVER_PID_FILE=pidf)
        self.assertEqual(subprocess.run(["bash", wrapper], env=env).returncode, 0)
        for _ in range(50):
            if os.path.exists(log) and os.path.getsize(log):
                break
            time.sleep(0.1)
        with open(log, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "1 9 --port 8000 --x 1")
        self.assertTrue(open(pidf, encoding="utf-8").read().strip().isdigit())

    def test_the_command_runs_as_the_shell_line_it_is(self):
        ib = "sh -c 'echo \"$*\"' sh --port 8000 ${HL_IB_DEVICE:+--disaggregation-ib-device \"$HL_IB_DEVICE\"}"
        env = {k: v for k, v in os.environ.items() if k != "HL_IB_DEVICE"}
        for i, (command, extra, want) in enumerate((
                (ib, {"HL_IB_DEVICE": "rdma0"}, "--port 8000 --disaggregation-ib-device rdma0 --x 1"),
                (ib, {}, "--port 8000 --x 1"),
                (f"source /dev/null && {ib}", {}, "--port 8000 --x 1"))):
            with self.subTest(command=command, env=extra):
                wrapper = os.path.join(self.tmp, f"w{i}.sh")
                with open(wrapper, "w", encoding="utf-8") as f:
                    f.write(mn.command_script("sglang", command, [], self.tmp))
                log, pidf = os.path.join(self.tmp, f"srv{i}.log"), os.path.join(self.tmp, f"pid{i}")
                run_env = dict(env, **extra, EXTRA_SGLANG_ARGS="--x 1", SERVER_LOG=log, MAGPIE_SERVER_PID_FILE=pidf)
                self.assertEqual(subprocess.run(["bash", wrapper], env=run_env).returncode, 0)
                for _ in range(50):
                    if os.path.exists(log) and os.path.getsize(log):
                        break
                    time.sleep(0.1)
                with open(log, encoding="utf-8") as f:
                    self.assertEqual(f.read().strip(), want)

    def test_the_vllm_profiler_json_replaces_magpies_dotted_bound(self):
        with open(os.path.join(self.tmp, "vllm.sh"), "w", encoding="utf-8") as f:
            f.write("adapter_profiler_args() { echo '{\"profiler\":\"torch\"}'; }\n")
        wrapper = os.path.join(self.tmp, "w.sh")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(mn.command_script("vllm", "sh -c 'echo \"$*\"' sh --port 8000", [], self.tmp))
        log, pidf = os.path.join(self.tmp, "srv.log"), os.path.join(self.tmp, "pid")
        env = dict(os.environ, PROFILE="1", SERVER_LOG=log, MAGPIE_SERVER_PID_FILE=pidf,
                   EXTRA_VLLM_ARGS="--kv-cache-dtype fp8 --profiler-config.max_iterations 64 "
                                   "--profiler-config.delay_iterations=0 --x 1")
        self.assertEqual(subprocess.run(["bash", wrapper], env=env).returncode, 0)
        for _ in range(50):
            if os.path.exists(log) and os.path.getsize(log):
                break
            time.sleep(0.1)
        with open(log, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(),
                             '--port 8000 --kv-cache-dtype fp8 --x 1 --profiler-config {"profiler":"torch"}')

    def test_without_the_profiler_the_dotted_bound_is_left_alone(self):
        with open(os.path.join(self.tmp, "vllm.sh"), "w", encoding="utf-8") as f:
            f.write("adapter_profiler_args() { :; }\n")
        wrapper = os.path.join(self.tmp, "w.sh")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(mn.command_script("vllm", "sh -c 'echo \"$*\"' sh", [], self.tmp))
        log, pidf = os.path.join(self.tmp, "srv.log"), os.path.join(self.tmp, "pid")
        env = dict(os.environ, PROFILE="1", SERVER_LOG=log, MAGPIE_SERVER_PID_FILE=pidf,
                   EXTRA_VLLM_ARGS="--profiler-config.max_iterations 64")
        self.assertEqual(subprocess.run(["bash", wrapper], env=env).returncode, 0)
        for _ in range(50):
            if os.path.exists(log) and os.path.getsize(log):
                break
            time.sleep(0.1)
        with open(log, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "--profiler-config.max_iterations 64")

    def test_the_router_command_runs_as_given_and_records_its_pid(self):
        self.assertEqual(self.launch(), 0)
        lb = self.rendered("lb")
        self.assertIn(f"setsid bash -c {shlex.quote(PROVIDED_ROUTER['launch_command'])} >>", lb)
        self.assertIn('pid=$!\nmkdir -p /tmp/geak_mn && echo "$pid ', lb)
        self.assertIn("> /tmp/geak_mn/ranklb.pid", lb)

    def test_the_launch_record_names_the_router_machine(self):
        os.environ.pop("GEAK_MN_DRY_RUN")
        ran = []

        def ssh_run(state, node, script, timeout=300, merged=False):
            ran.append(node["rank"])
            return {"hostname": node["hostname"], "ip": node["ip"], "rc": 0, "out": "STARTED_PID=1", "err": ""}

        with mock.patch.object(mn, "teardown", lambda s: [{}]), \
                mock.patch.object(mn, "resolve", mn.state_targets), \
                mock.patch.object(mn, "ssh_run", ssh_run), \
                mock.patch.object(mn, "ssh_each", lambda s, tasks, merged=False: [ssh_run(s, *t) for t in tasks]), \
                mock.patch.object(mn, "serve_counts", lambda s: [1, 1, 1]):
            self.assertEqual(self.launch(), 0)
        self.assertEqual(ran, [0, 1, "lb"], "engines first, then the router on its own machine")
        with open(os.path.join(self.tmp, "mn_launch.json"), encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc["router"]["rank"], "lb")
        self.assertEqual((doc["pd"]["lb_host"], doc["pd"]["lb_url"]), ("10.10.0.32", "http://10.10.0.32:8000"))
        self.assertEqual([(e["role"], e["replica"], e["url"]) for e in doc["pd"]["engines"]],
                         [("prefill", 0, "http://10.10.0.166:8000"), ("decode", 0, "http://10.10.0.183:8000")])
        self.assertEqual(doc["ranks"][0]["extra_args_dropped"], ["--port 9", "--tp-size 4"])
        self.assertEqual([e.get("bootstrap_port") for e in doc["pd"]["engines"]], [8998, None])
        self.assertFalse({"role_ports", "bootstrap_port", "transfer_backend"} & set(doc["pd"]), "the commands own them")
        self.assertEqual(doc["pd"]["lb_url"], "http://10.10.0.32:8000")


@unittest.skipUnless(HAVE_SH, "needs bash")
class SingleNodeGeneratedLaunchTest(_PinnedEnv):
    def setUp(self):
        super().setUp()
        here = adapter_root(self.tmp, "fake", FAKE_ADAPTER)
        here.start()
        self.addCleanup(here.stop)
        self.pin({"topology": "tp_span", "mode": "generated", "master_ip": "10.10.0.166",
                  "serve_port": 30890, "dist_init_port": 30531,
                  "nodes": [dict(PD_STATE["nodes"][0], tp=8, gpus=8)]})
        os.environ.update(GEAK_MN_DRY_RUN="1", TP="8", BACKEND="fake")

    def test_one_machine_is_not_a_spanning_group(self):
        self.assertEqual(self.launch(), 0)
        script = self.rendered("rank0")
        self.assertNotIn("SYNC_TOKEN_IDS_ACROSS_TP", script)
        self.assertIn("adapter_dist_args 0 1", script)
        self.assertIn("export GEAK_MN_ENGINE=tp\n", script)

    def test_the_rank_records_its_server_pid_on_its_node(self):
        self.assertEqual(self.launch(), 0)
        self.assertIn('adapter_launch\nmkdir -p /tmp/geak_mn && echo "$SERVER_PID ', self.rendered("rank0"))
        self.assertIn("> /tmp/geak_mn/rank0.pid\necho STARTED_PID=$SERVER_PID", self.rendered("rank0"))


class ExecTest(_PinnedEnv):
    def setUp(self):
        super().setUp()
        self.pin(PD_STATE)
        self.sent = []

    def exec(self, *argv):
        def stream(state, node, script, timeout=None):
            self.sent.append((node, script, timeout))
            return 5
        with mock.patch.object(mn, "ssh_stream", stream):
            return mn.cmd_exec(list(argv))

    def test_targets_resolve_to_pinned_nodes(self):
        state = dict(PD_STATE, pd=mn.pd_config(PD_STATE))
        pick = lambda name: mn.exec_target(state, name)["rank"]  # noqa: E731
        self.assertEqual([pick(t) for t in ("master", "rank1", "prefill", "decode",
                                            "10.10.0.183", "node-fc54")],
                         [0, 1, 0, 1, 1, 0])
        with self.assertRaisesRegex(SystemExit, "no pinned node 'rank2'"):
            pick("rank2")

    def test_a_command_runs_on_the_target_in_this_directory_on_the_leased_card(self):
        self.assertEqual(self.exec("--target", "decode", "--gpu", "3",
                                   "--", "python3", "-c", "print('hi there')"), 5)
        node, script, timeout = self.sent[0]
        self.assertEqual((node["ip"], timeout), ("10.10.0.183", None))
        self.assertIn(f"cd {shlex.quote(os.getcwd())}", script)
        self.assertIn("export HIP_VISIBLE_DEVICES=3 GPU_ID=3\n", script)
        self.assertIn("\npython3 -c 'print('\"'\"'hi there'\"'\"')'\n\nGEAK_MN_BODY_", script)
        self.assertTrue(script.startswith("{\nexport GEAK_MN_HOP=1\n"), "run under the watchdog")

    def test_a_script_file_runs_verbatim(self):
        path = os.path.join(self.tmp, "job.sh")
        with open(path, "w", encoding="utf-8") as f:
            f.write("set -e\nrocm-smi\n")
        self.exec("--script", path)
        node, script, _ = self.sent[0]
        self.assertEqual(node["rank"], 0)
        self.assertNotIn("HIP_VISIBLE_DEVICES", script)
        self.assertIn("set -e\nrocm-smi\n", script)

    def test_env_ships_exported_vars_but_not_host_identity_masks_or_secrets(self):
        env = {"OVERLAY_PYTHONPATH": "/w/ov", "GEAK_GPU_ALLOWED": "0,1", "TORCH_EXTENSIONS_DIR": "/w/a b",
               "GEAK_MN_STATE": os.environ["GEAK_MN_STATE"], "PATH": "/x", "CLAUDE_BIN": "/opt/claude",
               "HOME": "/h", "HIP_VISIBLE_DEVICES": "", "ANTHROPIC_API_KEY": "k", "GH_TOKEN": "t"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.exec("--env", "--", "true")
            plain = mn.exported_env()
        script = self.sent[0][1]
        self.assertIn("export TORCH_EXTENSIONS_DIR='/w/a b'\n", script)
        self.assertIn("export GEAK_GPU_ALLOWED=0,1\n", script)
        for name in ("CLAUDE_BIN", "PATH", "HOME", "HIP_VISIBLE_DEVICES", "ANTHROPIC", "GH_TOKEN"):
            self.assertNotIn(f"export {name}", script)
        self.assertEqual(sorted(re.findall(r"export (\w+)=", plain)),
                         ["GEAK_GPU_ALLOWED", "GEAK_MN_STATE", "OVERLAY_PYTHONPATH", "TORCH_EXTENSIONS_DIR"])
        self.exec("--", "true")
        self.assertNotIn("TORCH_EXTENSIONS_DIR", self.sent[1][1])

    @unittest.skipUnless(HAVE_SH and mn.local_identity(), "bash + a Linux boot_id")
    def test_a_target_that_is_this_machine_runs_here_in_this_directory(self):
        state = dict(PD_STATE, nodes=[dict(PD_STATE["nodes"][0], node_id=mn.local_identity()),
                                      PD_STATE["nodes"][1]])
        self.pin(state)
        work = os.path.join(self.tmp, "ws")
        os.makedirs(work)
        proc = subprocess.run([sys.executable, os.path.join(MN, "mn.py"), "exec", "--target", "master",
                               "--", "bash", "-c", 'echo "$PWD"; exit 7'],
                              cwd=work, capture_output=True, text=True, timeout=60)
        self.assertEqual((proc.returncode, proc.stdout.strip()), (7, work), proc.stderr)

    @unittest.skipUnless(HAVE_SH and sys.platform.startswith("linux") and mn.local_identity(), "bash + flock")
    def test_gpu_lock_holds_the_same_card_lease_as_mn_exec(self):
        import socket
        gpu_lock = os.path.realpath(os.path.join(MN, "..", "..", "..", "kernel_workflow", "scripts", "gpu_lock.sh"))
        lock = mn.lease_file(dict(PD_STATE, shared_fs=self.tmp), {"hostname": socket.gethostname()}, 2)
        probe = ("import fcntl,sys; f=open(sys.argv[1],'w')\n"
                 "try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); print('free')\n"
                 "except BlockingIOError: print('held')")
        # This machine as both nodes: `decode:2`, the bare pool and the group forms all forward back
        # here through mn.py exec, to the run directory's copy, which finds the leases without
        # mn.py. A group goes through gpu_lease.py, scoped to this host on the shared lease dir.
        me = {"node_id": mn.local_identity(), "hostname": socket.gethostname()}
        self.pin(dict(PD_STATE, nodes=[n | me for n in PD_STATE["nodes"]],
                      tools_dir=mn.stage_tools(os.path.join(self.tmp, "run"))))
        env = dict(os.environ, GEAK_GPU_REQUIRE_IDLE="0",
                   KERNEL_ENV_SKIP_ENUM_REAP="1", KERNEL_ENV_KEEP_ARCH="1")
        for spec in ("decode:2", "2,9", "group:2", "decode:group:2"):
            proc = subprocess.run(["bash", gpu_lock, spec, "bash", "-c",
                                   f'echo "$HIP_VISIBLE_DEVICES"; {shlex.quote(sys.executable)} -c "$0" "$1"',
                                   probe, lock], cwd=self.tmp, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.stdout.split(), ["2", "held"], (spec, proc.stderr))

    def test_bad_usage_is_refused(self):
        for argv in (("--gpu", "all", "--", "true"), ("--script", "x", "--", "true"), ()):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.exec(*argv)
        self.assertEqual(self.sent, [])

    @unittest.skipUnless(sys.platform.startswith("linux"), "flock")
    def test_a_leased_card_is_held_until_the_command_ends(self):
        probe = ("import fcntl,sys; f=open(sys.argv[1],'w')\n"
                 "try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); print('free')\n"
                 "except BlockingIOError: print('held')")
        lock = os.path.join(self.tmp, ".mn_lease", "node-f2a0.gpu3.lock")
        with mn.gpu_lease(PD_STATE | {"shared_fs": self.tmp}, PD_STATE["nodes"][1], "3"):
            inside = subprocess.run([sys.executable, "-c", probe, lock], capture_output=True, text=True).stdout
        after = subprocess.run([sys.executable, "-c", probe, lock], capture_output=True, text=True).stdout
        self.assertEqual((inside.strip(), after.strip()), ("held", "free"))

    def test_an_engine_prefix_on_the_card_picks_the_node(self):
        self.exec("--gpu", "decode:3", "--", "true")
        node, script, _ = self.sent[0]
        self.assertEqual(node["ip"], "10.10.0.183")
        self.assertIn("export HIP_VISIBLE_DEVICES=3 GPU_ID=3\n", script)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.exec("--target", "prefill", "--gpu", "decode:3", "--", "true")
        self.assertEqual(len(self.sent), 1)



class PidFileTest(unittest.TestCase):
    def test_an_unanswered_ssh_is_not_a_substituted_machine(self):
        state = {"nodes": [{"rank": 0, "node_id": "h/b", "hostname": "h", "ip": "10.0.0.1"}], "ssh": {}}
        with fake_ssh(lambda task, node, args: {"rc": 255, "out": "", "err": "Connection refused"}):
            with self.assertRaisesRegex(RuntimeError, "did not answer over ssh .*Connection refused"):
                mn.resolve(state)
        with fake_ssh(lambda task, node, args: {"rc": 0, "out": "other/b", "err": ""}):
            with self.assertRaisesRegex(SystemExit, "Refusing to substitute"):
                mn.resolve(state)

    @unittest.skipUnless(HAVE_SH and sys.platform.startswith("linux"), "bash + /proc")
    def test_a_recorded_pid_is_alive_only_while_that_very_process_runs(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.object(mn, "PID_DIR", tmp):
            run = lambda script: subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout  # noqa: E731
            self.assertIn("serve=0 pid=none", run(mn.serve_alive(0)))
            sleeper = subprocess.Popen(["sleep", "30"])
            try:
                run(mn.record_pid(0, str(sleeper.pid)))
                self.assertIn(f"serve=1 pid={sleeper.pid}", run(mn.serve_alive(0)))
            finally:
                sleeper.kill()
                sleeper.wait()
            self.assertIn("serve=0 pid=gone", run(mn.serve_alive(0)))
            with open(os.path.join(tmp, "rank0.pid"), "w") as f:
                f.write(f"{os.getpid()} 1\n")   # a live pid, but not the process that was recorded
            self.assertIn("serve=0 pid=gone", run(mn.serve_alive(0)))


def completed(stdout="", rc=0, stderr=""):
    return subprocess.CompletedProcess([], rc, stdout, stderr)


SHOWUSE = "GPU[0]\t\t: GPU use (%): 3\nGPU[1]\t\t: GPU use (%): 40\n"
MEMINFO = ("device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
           "card0,206158430208,1073741824\ncard1,206158430208,2147483648\n")
IP_ADDR = ("1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever\n"
           "2: ens51np0    inet 10.10.0.166/24 brd 10.10.0.255 scope global ens51np0\n")


class NodeProbeTest(unittest.TestCase):
    """mn.py probe, as it runs on a node: every number comes from rocm-smi, a bind, pgrep and ip."""

    def setUp(self):
        mn.local_addrs.cache_clear()
        self.addCleanup(mn.local_addrs.cache_clear)

    def fake_run(self, argv, **_kw):
        if argv[0] == "ip":
            return completed(IP_ADDR)
        cmd = argv[-1]
        for needle, out in (("--showuse", SHOWUSE), ("--showmeminfo", MEMINFO),
                            ("--showpids", SHOWPIDS_REAL_CO_TENANT), ("pgrep -c", "1\n")):
            if needle in cmd:
                return completed(out)
        raise AssertionError(f"unexpected command {cmd!r}")

    def test_the_probe_reports_the_tightest_card_busy_ports_and_our_processes(self):
        with mock.patch.object(mn.subprocess, "run", self.fake_run), \
                mock.patch.object(mn, "port_listened", lambda p: p == 30000), \
                mock.patch.dict(os.environ, {"MN_GPU_IDENTITY": 'noise\n{"gfx": "gfx942"}'}):
            p = mn.probe_node([30000, 30001])
        self.assertEqual((p["ngpu"], p["max_use"]), (2, 40.0))
        self.assertEqual(p["card_total_mib"], [196608, 196608])
        self.assertEqual(p["free_vram_mib"], 196608 - 2048)
        self.assertEqual(p["busy_ports"], [30000])
        self.assertEqual(p["missing_cmds"], [])
        self.assertEqual(p["gpu_pids"], 1)
        self.assertEqual(p["addrs"], [["lo", "127.0.0.1", 8], ["ens51np0", "10.10.0.166", 24]])
        self.assertEqual(p["gpu"], {"gfx": "gfx942"})
        self.assertIsInstance(p["sw"], dict)

    def test_a_machine_without_ip_has_no_addresses(self):
        with mock.patch.object(mn.subprocess, "run", side_effect=OSError("no ip")):
            self.assertEqual(mn.local_addrs(), ())

    def test_a_silent_identity_probe_is_an_error_not_an_identity(self):
        with mock.patch.dict(os.environ, {"MN_GPU_IDENTITY": ""}):
            self.assertIn("printed nothing", mn.gpu_identity()["error"])

    def test_visible_gpus_counts_gfx_agents_and_is_zero_without_rocm(self):
        agents = "  Name:                    gfx942\n  Name:                    gfx942\n  Name:   AMD EPYC\n"
        with mock.patch.object(mn.subprocess, "run", return_value=completed(agents)):
            self.assertEqual(mn.visible_gpus(), 2)
        with mock.patch.object(mn.subprocess, "run", side_effect=OSError("no rocminfo")):
            self.assertEqual(mn.visible_gpus(), 0)

    def test_visible_gpus_looks_past_the_drivers_gpu_tool_stubs(self):
        seen = {}
        stubs, real = os.path.join("t", mn.DRIVER_BIN_PREFIX + "ab12"), os.path.join("opt", "rocm", "bin")
        with mock.patch.dict(os.environ, {"PATH": os.pathsep.join([stubs, real])}), \
                mock.patch.object(mn.subprocess, "run", lambda argv, **kw: seen.update(kw) or completed("")):
            mn.visible_gpus()
        self.assertEqual(seen["env"]["PATH"], real)


class SharedFsProofTest(unittest.TestCase):
    def test_a_node_that_cannot_read_or_write_the_mount_breaks_the_proof(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        nodes = [{"rank": 0, "hostname": "node-a"}, {"rank": 1, "hostname": "node-b"}]

        def ssh_run(_state, node, script, _timeout):
            token = re.search(r"from_bench_(\w+)", script).group(1)
            if node["rank"] == 0:
                with open(os.path.join(tmp, ".mn_probe", f"from_rank0_{token}"), "w") as f:
                    f.write(token)
                return {"out": f"READ_OK={token}\nWRITE_OK"}
            return {"out": "READ_FAIL\nWRITE_FAIL"}

        with mock.patch.object(mn, "ssh_run", ssh_run):
            res = mn.prove_shared({"shared_fs": tmp}, nodes)
        self.assertEqual([n["ok"] for n in res["per_node"]], [True, False])
        self.assertEqual(os.listdir(os.path.join(tmp, ".mn_probe")), [], "markers are cleaned up")


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("setsid") and shutil.which("ps"),
                     "needs /proc, setsid and procps")
class SessionZombieTest(unittest.TestCase):
    """The health probe against real processes: a leader started the way command_script and
    the adapters start it (`setsid env -- ... &` from a non-interactive shell)."""

    def setUp(self):
        self.pid_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pid_dir, True)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.object(mn, "PID_DIR", self.pid_dir))

    def probe(self, rank=0):
        node = {"rank": rank, "hostname": "node0", "ip": "127.0.0.1"}
        state = {"topology": "tp_span", "nodes": [node]}
        run = lambda _t, _n, args: {"rc": 0, "out": subprocess.run(  # noqa: E731
            ["bash", "-c", args[0]], capture_output=True, text=True, timeout=30).stdout}
        with fake_ssh(run), mock.patch.object(mn, "resolve", lambda s: s["nodes"]):
            return mn.engine_health(state)[0]

    def spawn(self, body: str) -> int:
        """A session leader running `body`; returns its pid, recorded as rank0's server."""
        script = (f"setsid env -- bash -c {shlex.quote(body)} > /dev/null 2>&1 < /dev/null &\n"
                  f"SERVER_PID=$!\n{mn.record_pid(0)}\necho $SERVER_PID\n")
        pid = int(subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30).stdout)
        self.addCleanup(self.kill_group, pid)
        return pid

    @staticmethod
    def kill_group(pid):
        # Not `kill -9 -<pid>`: procps kill takes that for its own group once the group is gone.
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # A worker that names itself the way setproctitle does (the kernel's comm, which a zombie keeps;
    # `exec -a` only sets argv, and a zombie has none), exits, and is never reaped by its parent.
    SCHED_ZOMBIE = ("(exec python3 -c 'import ctypes; ctypes.CDLL(None).prctl(15, b\"sglang::sched\", 0, 0, 0)')"
                    " & exec sleep 30")

    def zombie_outside_any_session(self):
        """A `sglang::` zombie whose parent never reaps it, in this test's own session."""
        parent = subprocess.Popen(["bash", "-c", self.SCHED_ZOMBIE])
        self.addCleanup(parent.kill)
        time.sleep(1)

    def test_a_zombie_of_another_session_does_not_count(self):
        self.zombie_outside_any_session()
        self.spawn("sleep 30")
        time.sleep(0.5)
        health = self.probe()
        self.assertEqual((health["serve"], health["zombies"]), (1, 0))

    def test_a_zombie_worker_in_the_servers_session_counts(self):
        self.spawn(self.SCHED_ZOMBIE)
        time.sleep(1)
        self.assertEqual(self.probe()["zombies"], 1)

    def test_a_zombie_leader_is_not_a_live_server(self):
        pid = self.spawn("sleep 0.3")
        time.sleep(1)
        try:
            with open(f"/proc/{pid}/stat") as f:
                reaped = f.read().split(") ")[1].split()[0] != "Z"
        except FileNotFoundError:
            reaped = True
        if reaped:
            self.skipTest("this machine's init reaps orphans; the zombie leader cannot be staged")
        self.assertEqual(self.probe()["serve"], 0)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux bind semantics")
class PortWithoutSsTest(unittest.TestCase):

    def listener(self):
        s = socket.socket()
        # As uvicorn and every engine's HTTP server do; a TIME_WAIT keeps its socket's flag.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        self.addCleanup(s.close)
        return s, s.getsockname()[1]

    def test_a_listened_port_is_busy_and_a_closed_one_is_free(self):
        s, port = self.listener()
        self.assertTrue(mn.port_listened(port))
        s.close()
        self.assertFalse(mn.port_listened(port))

    def test_a_just_stopped_servers_time_wait_is_not_busy(self):
        s, port = self.listener()
        client = socket.create_connection(("127.0.0.1", port))
        conn, _ = s.accept()
        conn.close()            # the server closes first: TIME_WAIT sits on the server's port
        time.sleep(0.2)
        client.close()
        s.close()
        self.assertFalse(mn.port_listened(port))

    def test_the_listen_check_does_not_need_ss(self):
        with socket.socket() as probe_sock:
            probe_sock.bind(("127.0.0.1", 0))
            port = probe_sock.getsockname()[1]
        bin_dir = exec_tmpdir(self)
        with open(os.path.join(bin_dir, "ss"), "w") as f:
            f.write("#!/bin/sh\nexit 127\n")
        os.chmod(os.path.join(bin_dir, "ss"), 0o755)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
        out = subprocess.run(["bash", "-c", mn.listen_script(port)], capture_output=True, text=True,
                             timeout=30, env=env).stdout
        self.assertIn("LISTENING", out)
        subprocess.run(["kill", out.split()[-1]], capture_output=True)


def healthy(rank, **kw):
    return {"rank": rank, "host": f"node{rank}", "serve": 1, "pid": "1", "schedulers": 1, "zombies": 0, **kw}


class SupervisorTest(unittest.TestCase):
    real_teardown = staticmethod(mn.teardown)
    STATE = {"topology": "tp_span", "nodes": [{"rank": 0, "hostname": "node0", "ip": "10.0.0.1"},
                                              {"rank": 1, "hostname": "node1", "ip": "10.0.0.2"}]}

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.torn = []
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(mn, "_out_dir", self.tmp))
        stack.enter_context(mock.patch.object(mn, "_stopping", False))
        stack.enter_context(mock.patch.object(mn, "_state", None))
        stack.enter_context(mock.patch.object(mn, "load_state", lambda: dict(self.STATE)))
        stack.enter_context(mock.patch.object(mn, "time", mock.Mock(time=time.time, sleep=lambda _s: None)))
        stack.enter_context(mock.patch.object(mn.signal, "signal", lambda *_a: None))
        stack.enter_context(mock.patch.object(mn.signal, "getsignal", lambda _s: mn.on_term))
        stack.enter_context(mock.patch.object(mn, "teardown", lambda s, **k: self.torn.append(s) or [{}]))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def verdict(self):
        with open(os.path.join(self.tmp, "mn_supervisor.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_a_load_balancer_that_never_answered_yet_is_booting_not_dead(self):
        polls = iter([[healthy(0, lb=0), healthy(1)]] * 5 + [[healthy(0, lb=0), healthy(1, serve=0)]] * 2)
        with mock.patch.object(mn, "engine_health", lambda _s: next(polls)):
            self.assertEqual(mn.cmd_supervise([]), 1)
        self.assertEqual(self.verdict()["dead_ranks"], ["rank1@node1"], "only the missing front end killed it")

    def test_a_load_balancer_that_answered_and_then_went_away_is_dead(self):
        polls = iter([[healthy(0, lb=0), healthy(1)], [healthy(0, lb=1), healthy(1)],
                      [healthy(0, lb=0), healthy(1)], [healthy(0, lb=0), healthy(1)]])
        with mock.patch.object(mn, "engine_health", lambda _s: next(polls)):
            self.assertEqual(mn.cmd_supervise([]), 1)
        self.assertEqual(self.verdict()["dead_ranks"], ["rank0@node0"])
        self.assertIn("load balancer is gone", self.verdict()["why"])

    def test_zombies_count_from_the_first_poll(self):
        polls = iter([[healthy(0), healthy(1, zombies=1)]] * 2)
        with mock.patch.object(mn, "engine_health", lambda _s: next(polls)):
            self.assertEqual(mn.cmd_supervise([]), 1)
        self.assertIn("zombie worker", self.verdict()["why"])

    def test_a_rank_with_zombie_workers_for_two_polls_is_dead(self):
        polls = iter([[healthy(0), healthy(1)], [healthy(0), healthy(1, zombies=2)],
                      [healthy(0), healthy(1, zombies=2)]])
        with mock.patch.object(mn, "engine_health", lambda _s: next(polls)):
            self.assertEqual(mn.cmd_supervise([]), 1)
        doc = self.verdict()
        self.assertEqual(doc["verdict"], "rank_died")
        self.assertEqual(doc["dead_ranks"], ["rank1@node1"])
        self.assertIn("zombie worker", doc["why"])
        self.assertEqual(len(self.torn), 1, "survivors are reaped")

    def test_ranks_that_stay_unobservable_end_the_watch(self):
        with mock.patch.object(mn, "engine_health", side_effect=RuntimeError("ssh down")):
            self.assertEqual(mn.cmd_supervise([]), 1)
        self.assertEqual(self.verdict()["verdict"], "unobservable")
        self.assertEqual(self.verdict()["consecutive_failures"], mn.ERR_MISSES)

    def test_term_reaps_the_ranks_once_and_exits_clean(self):
        mn._state = dict(self.STATE)
        with self.assertRaises(SystemExit) as stop:
            mn.on_term(signal.SIGTERM, None)
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual((self.verdict()["verdict"], self.verdict()["cleared"]), ("torn_down", True))
        self.assertIsNone(mn.on_term(signal.SIGTERM, None), "a second signal is ignored")
        self.assertEqual(len(self.torn), 1)

    def test_a_teardown_that_raises_is_recorded(self):
        mn._state = dict(self.STATE)
        with mock.patch.object(mn, "teardown", side_effect=RuntimeError("ssh down")), \
                self.assertRaises(SystemExit):
            mn.on_term(signal.SIGTERM, None)
        self.assertEqual(self.verdict()["error"], "ssh down")

    def test_a_dead_load_balancer_is_named(self):
        self.assertIn("load balancer is gone", mn._death_reason(healthy(0, lb=0)))
        self.assertEqual(mn._death_reason(healthy(0, serve=0)), "no serve process")

    def test_a_post_mortem_teardown_that_raises_still_reports_the_death(self):
        polls = iter([[healthy(0, serve=0), healthy(1)]] * 2)
        with mock.patch.object(mn, "engine_health", lambda _s: next(polls)), \
                mock.patch.object(mn, "teardown", side_effect=RuntimeError("ssh down")):
            self.assertEqual(mn.cmd_supervise([]), 1)
        self.assertEqual(self.verdict()["verdict"], "rank_died")

    def test_a_degraded_pin_is_in_the_watching_record(self):
        records, real = [], mn.record
        polls = iter([[healthy(0, serve=0), healthy(1)]] * 2)
        with mock.patch.object(mn, "load_state", lambda: {**self.STATE, "degraded": {"node1": ["ps"]}}), \
                mock.patch.object(mn, "record", lambda v, d: records.append((v, d)) or real(v, d)), \
                mock.patch.object(mn, "engine_health", lambda _s: next(polls)):
            self.assertEqual(mn.cmd_supervise([]), 1)
        self.assertEqual(records[0][0], "watching")
        self.assertEqual(records[0][1]["degraded"], {"node1": ["ps"]})
        self.assertIn("ranks", records[0][1])

    def test_an_unwritable_out_dir_does_not_stop_the_record(self):
        blocker = os.path.join(self.tmp, "file")
        open(blocker, "w").close()
        out = io.StringIO()
        with mock.patch.object(mn, "_out_dir", blocker), contextlib.redirect_stdout(out):
            mn.record("watching", {})
        self.assertIn("could not write mn_supervisor.json", out.getvalue())

    def test_a_teardown_that_never_clears_gives_up_and_names_the_co_tenant(self):
        busy = dict(probe("node0.x"), foreign_gpu_pids=1, gpu_pids=2, max_use=90)
        clock = iter(range(0, 10000, 100))
        lines = []
        with mock.patch.object(mn, "resolve", lambda s: s["nodes"]), \
                mock.patch.object(mn, "ssh_each", lambda *a, **k: []), \
                mock.patch.object(mn, "probe_all", lambda s, nodes: [busy]), \
                mock.patch.object(mn, "time", mock.Mock(time=lambda: next(clock), sleep=lambda _s: None)):
            self.assertIsNone(self.real_teardown(self.STATE, wait_idle_s=150, verbose=lines.append))
        self.assertIn("waiting on node0(use=90 pids=2 of which 1 from another container", lines[0])
        self.assertIn("node0 has a co-tenant we cannot reap", lines[-1])

    def test_an_unknown_command_prints_the_usage(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(mn.main(["nope"]), 2)
        self.assertIn("usage: mn.py {check|launch", err.getvalue())

    def test_abandoning_a_launch_survives_a_teardown_that_raises(self):
        err = io.StringIO()
        with mock.patch.object(mn, "teardown", side_effect=RuntimeError("boom")), contextlib.redirect_stderr(err):
            self.assertEqual(mn.abandon_launch(self.STATE), 1)
        self.assertIn("reaping the failed launch raised: boom", err.getvalue())

    def test_stop_reports_whether_the_cards_cleared(self):
        self.assertEqual(mn.cmd_stop([self.tmp]), 0)
        with mock.patch.object(mn, "teardown", lambda s, **k: None):
            self.assertEqual(mn.cmd_stop([self.tmp]), 1)

    def test_serve_counts_read_each_rank(self):
        with mock.patch.object(mn, "resolve", lambda s: s["nodes"]), \
                mock.patch.object(mn, "ssh_each", lambda s, jobs: [{"out": "serve=2 pid=7"}, {"out": ""}]):
            self.assertEqual(mn.serve_counts(self.STATE), [2, 0])


class ClientPreflightTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        os.makedirs(os.path.join(self.tmp, "utils", "bench_serving"))
        open(os.path.join(self.tmp, "utils", "bench_serving", "benchmark_serving.py"), "w").close()
        env = mock.patch.dict(os.environ, {"INFERENCEX_PATH": self.tmp, "PYTHON_BIN": "py-x",
                                           "INFERENCEX_BENCH_SERVING": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_a_python_that_does_not_start_is_named(self):
        with mock.patch.object(mn.subprocess, "run", side_effect=OSError("not found")):
            self.assertIn("py-x does not start here", mn.inferencex_client_error("m"))

    def test_missing_packages_are_named(self):
        with mock.patch.object(mn.subprocess, "run", return_value=completed(rc=1, stderr="No module named aiohttp")):
            self.assertIn("No module named aiohttp", mn.inferencex_client_error("m"))

    def test_a_model_path_this_machine_cannot_read_is_named(self):
        with mock.patch.object(mn.subprocess, "run", return_value=completed()):
            self.assertIn("no tokenizer_config.json", mn.inferencex_client_error("/no/such/model"))
            self.assertEqual(mn.inferencex_client_error("org/model"), "")

    def test_a_native_client_for_an_unknown_backend_is_refused(self):
        problems = mn.client_problems({"bench_client": "native", "nodes": [{}]}, {"backend": "trt"})
        self.assertIn("no native client known for backend 'trt'", problems[0])


    def test_atoms_native_client_is_imported_on_rank0(self):
        seen = []
        def run(state, node, script, timeout):
            seen.append(script)
            return {"rc": 0, "out": "", "err": "", "hostname": "n0"}
        with mock.patch.object(mn, "ssh_run", run):
            self.assertEqual(mn.client_problems({"bench_client": "native", "nodes": [{}]}, {"backend": "atom"}), [])
        self.assertIn("import atom.benchmarks.benchmark_serving", seen[0])

class ReachTest(unittest.TestCase):
    def test_a_port_that_cannot_be_opened_is_a_problem(self):
        node = {"rank": 0, "hostname": "node0", "ip": "10.0.0.1"}
        with mock.patch.object(mn, "ssh_run", lambda *a: {"out": "nothing listening"}):
            problems = mn.reach_problems({}, [(node, 30531, [None], "dist-init")])
        self.assertIn("could not listen on the dist-init port 30531", problems[0])

    def test_dials_here_tells_an_open_port_from_a_closed_one(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        self.assertTrue(mn.dials_here("127.0.0.1", port))
        srv.close()
        self.assertFalse(mn.dials_here("127.0.0.1", port))


class ActivePinCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_no_pin_or_a_missing_pin_file_stops_with_a_reason(self):
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": ""}):
            with self.assertRaisesRegex(SystemExit, "no pin: GEAK_MN_STATE is unset"):
                mn.load_state()
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": os.path.join(self.tmp, "gone.json")}):
            with self.assertRaisesRegex(SystemExit, "no pinned node set at"):
                mn.load_state()

    def test_leg_env_refuses_a_pin_without_a_serving_address(self):
        pin = os.path.join(self.tmp, "mn_state.json")
        with open(pin, "w") as f:
            json.dump({"nodes": []}, f)
        err = io.StringIO()
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}), contextlib.redirect_stderr(err):
            self.assertEqual(mn.cmd_leg_env([]), 3)
        self.assertIn("has no master_ip/serve_port", err.getvalue())

    def test_probe_prints_its_one_line(self):
        out = io.StringIO()
        with mock.patch.object(mn, "probe_node", lambda ports, cmds: {"ports": ports, "cmds": cmds}), \
                contextlib.redirect_stdout(out):
            self.assertEqual(mn.main(["probe", "30000", "--cmd", "vllm-router"]), 0)
        self.assertEqual(out.getvalue().strip(), mn.PROBE_TAG + '{"ports": [30000], "cmds": ["vllm-router"]}')

    def test_the_active_pin_is_printed(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": "/shared/pins/a.json"}), contextlib.redirect_stdout(out):
            self.assertEqual(mn.cmd_active_pin([]), 0)
        self.assertEqual(out.getvalue().strip(), "/shared/pins/a.json")

    def test_lease_dir_prints_the_pins_lease_dir_or_fails_on_an_unreadable_pin(self):
        pin = os.path.join(self.tmp, "mn_state.json")
        with open(pin, "w") as f:
            json.dump({"shared_fs": self.tmp, "tools_dir": "/t"}, f)
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}), contextlib.redirect_stdout(out):
            self.assertEqual(mn.cmd_active_pin(["--lease-dir"]), 0)
        self.assertEqual(out.getvalue().strip(), f"{pin}\t{os.path.join(self.tmp, '.mn_lease')}\t/t")
        with open(pin, "w") as f:
            f.write("{")
        with mock.patch.dict(os.environ, {"GEAK_MN_STATE": pin}), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(mn.cmd_active_pin(["--lease-dir"]), 1)


class GpuLeaseTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "fcntl")
    def test_a_card_leased_by_another_task_is_waited_for(self):
        import fcntl
        import threading
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        state, node = {"shared_fs": tmp}, {"hostname": "node0.cluster.local"}
        other = open(mn.lease_file(state, node, 3), "w")
        fcntl.flock(other, fcntl.LOCK_EX)
        threading.Timer(0.3, other.close).start()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mn.gpu_lease(state, node, "3") as ids:
            self.assertEqual(ids, "3")
        self.assertIn("waiting for node0 gpu3", err.getvalue())


class TraceEdgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, name, doc):
        p = os.path.join(self.tmp, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(doc if isinstance(doc, str) else json.dumps(doc))
        return p

    def test_a_trace_without_a_rank_or_kernels_is_reported(self):
        full_set(self.tmp, ranks=range(2), gpus_per_node=1)
        write_trace(self.tmp, 2, 0, collectives=0, kernels=0)
        with gzip.open(os.path.join(self.tmp, "host.trace.json.gz"), "wt") as f:
            f.write("{}")
        proc, report = run_gate(self.tmp, "--expect-ranks", "3", "--nodes", "1")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual([u["file"] for u in report["unranked_files"]], ["host.trace.json.gz"])
        self.assertIn("zero kernel events", " ".join(report["problems"]))

    def test_pd_lanes_skip_replicas_and_an_unreadable_launch(self):
        launch = self.path("mn_launch.json", {"pd": {"engine_tp_by_role": {"prefill": 8}, "engines": [
            {"role": "prefill", "rank": 0}, {"role": "prefill", "rank": 1, "replica": 1}]}})
        self.assertEqual(mn_traces.pd_lanes(launch), [("prefill", 0, 8, [0])])
        self.assertEqual(mn_traces.pd_lanes(self.path("bad.json", "{")), [])

    def test_topn_merge_refuses_what_it_cannot_merge(self):
        bad = run_traces(["topn-merge", "--engine", "prefill"])
        self.assertEqual(bad.returncode, 2)
        self.assertIn("wants prefill=PATH and decode=PATH", bad.stderr)
        gone = run_traces(["topn-merge", "--engine", f"prefill={os.path.join(self.tmp, 'nope.json')}"])
        self.assertEqual(gone.returncode, 2)
        self.assertIn("nope.json", gone.stderr)
        idle = self.path("idle.json", {"total_gpu_time_ms": 0, "top_kernels": []})
        self.assertIn("no --engine for ['prefill']", run_traces(["topn-merge", "--engine", f"decode={idle}"]).stderr)

    def test_topn_merge_without_out_prints_the_table(self):
        def topn(name, role, gpu_ms, steps, calls):
            return self.path(name, {
                "total_gpu_time_ms": gpu_ms, "num_kernel_launches": 3, "num_distinct_kernels": 1,
                "step_ledger": {f"{role}_gpu_ms": gpu_ms},
                "serving": {f"n_{role}_steps": steps, "analytic_calls": {role: calls}},
                "top_kernels": [{"short_name": f"gemm_{role[0]}", "pct_gpu_time": 100.0, "classification": "gemm",
                                 "backend_guess": "hipblaslt", "editable": False, "calls": 3,
                                 "total_ms": gpu_ms, "avg_us": 3333.3, "opt_hint": "tune"}]})
        roles = self.path("roles.json", {"roles": [{"role": "prefill", "ranks": 1, "instances": 1},
                                                   {"role": "decode", "ranks": 1, "instances": 1}]})
        proc = run_traces(["topn-merge", "--roles", roles,
                       "--engine", f"prefill={topn('p.json', 'prefill', 10.0, 2, 1)}",
                       "--engine", f"decode={topn('d.json', 'decode', 90.0, 9, 10)}"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("| 1 | decode | `gemm_d` |", proc.stdout)


def write_atom_trace(profile, tp_rank, dp_rank=None, *, collectives=2, kernels=5):
    """What ATOM leaves behind: one directory per rank under the profile dir (`rank_<N>`, or
    `dp<D>_tp<N>`), a torch trace in it whose name says nothing about the rank."""
    sub = f"rank_{tp_rank}" if dp_rank is None else f"dp{dp_rank}_tp{tp_rank}"
    directory = os.path.join(profile, sub)
    os.makedirs(directory, exist_ok=True)
    events = [{"cat": "kernel", "name": COMPUTE, "ts": 1000 + i, "dur": 42, "pid": tp_rank, "tid": 1}
              for i in range(kernels)]
    events += [{"cat": "kernel", "name": COLLECTIVE, "ts": 2000 + i, "dur": 137, "pid": tp_rank, "tid": 2}
               for i in range(collectives)]
    path = os.path.join(directory, "9a283b4a_ts_20261102_101500_123.pt.trace.json.gz")
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"schemaVersion": 1, "traceEvents": events}))
    return path


class AtomTraceLayoutTest(unittest.TestCase):
    """ATOM writes `<profile>/rank_<N>/<name>.pt.trace.json.gz`; sglang writes the file flat with
    the rank in its name. The gate has to read both."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_atom_trace_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_a_rank_is_read_from_the_file_name_or_from_atoms_directory(self):
        flat = os.path.join(self.tmp, "prof-2026-09-15-TP-3-DP-1.trace.json.gz")
        self.assertEqual(mn_traces.rank_of(flat), 3)
        self.assertEqual(mn_traces.rank_of("/p/rank_5/x.pt.trace.json.gz"), 5)
        self.assertEqual(mn_traces.rank_of("/p/dp1_tp3/x.pt.trace.json.gz"), 3)
        self.assertIsNone(mn_traces.rank_of("/p/other/x.pt.trace.json.gz"))

    def test_discover_finds_the_per_rank_directories_and_not_the_manifest(self):
        for rank in range(4):
            write_atom_trace(self.tmp, rank)
        with open(os.path.join(self.tmp, "atom_profile_manifest.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        found = mn_traces.discover(self.tmp)
        self.assertEqual(len(found), 4)
        self.assertTrue(all("rank_" in os.path.dirname(f) for f in found))

    def test_a_directory_that_is_not_a_rank_is_not_searched(self):
        write_atom_trace(self.tmp, 0)
        os.makedirs(os.path.join(self.tmp, "ranks"))   # the gate's own report directory
        with open(os.path.join(self.tmp, "ranks", "mn_trace_report.json.gz"), "wb") as f:
            f.write(b"x")
        self.assertEqual(len(mn_traces.discover(self.tmp)), 1)

    def test_a_pd_pair_in_atoms_layout_passes_the_gate_and_names_each_engines_rank0(self):
        for role in ("prefill", "decode"):
            for rank in range(8):
                write_atom_trace(os.path.join(self.tmp, role), rank)
        proc, report = run_gate(self.tmp, "--launch-json", pd_launch_json(self.tmp))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["verdict"], "pass", report["problems"])
        by_role = {r["role"]: r for r in report["per_role"]}
        self.assertEqual(by_role["prefill"]["found_ranks"], list(range(8)))
        self.assertEqual(by_role["decode"]["found_ranks"], list(range(8)))
        for role in ("prefill", "decode"):
            self.assertTrue(report["parsed_trace_by_role"][role].endswith(
                f"{os.sep}{role}{os.sep}rank_0{os.sep}9a283b4a_ts_20261102_101500_123.pt.trace.json.gz"))

    def test_a_missing_atom_rank_is_named(self):
        for rank in range(8):
            write_atom_trace(os.path.join(self.tmp, "prefill"), rank)
        for rank in range(7):
            write_atom_trace(os.path.join(self.tmp, "decode"), rank)
        proc, report = run_gate(self.tmp, "--launch-json", pd_launch_json(self.tmp))
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(any("decode:7" in p for p in report["problems"]), report["problems"])


class AtomProfileDirTest(unittest.TestCase):
    def test_atom_under_pd_gets_a_profile_dir_per_role(self):
        self.assertEqual(mn.atom_profile_dir("atom", "/p", "prefill"), "/p/prefill")
        self.assertEqual(mn.atom_profile_dir("atom", "/p", "decode"), "/p/decode")

    def test_sglang_and_non_pd_keep_the_shared_dir(self):
        self.assertEqual(mn.atom_profile_dir("sglang", "/p", "prefill"), "/p")
        # vllm also fixes its trace dir at launch, so under PD it is split by role like ATOM
        self.assertEqual(mn.atom_profile_dir("vllm", "/p", "decode"), "/p/decode")
        self.assertEqual(mn.atom_profile_dir("atom", "/p", None), "/p")
        self.assertEqual(mn.atom_profile_dir("atom", "", "prefill"), "")


@unittest.skipUnless(HAVE_SH, "needs bash")
class AtomProfileLaunchTest(_PinnedEnv):
    """The rendered per-rank scripts of a provided ATOM pair."""

    def setUp(self):
        super().setUp()
        cmd = AtomDeepseekR1CaseTest.command
        self.pin(dict(PROVIDED_PD, backend="atom", serve_port=8000, nodes=[
            dict(PD_STATE["nodes"][0], role="prefill", tp=8, gpus=8, port=8010, launch_command=cmd("prefill", 8010)),
            dict(PD_STATE["nodes"][1], role="decode", tp=8, gpus=8, port=8020, launch_command=cmd("decode", 8020))],
            router=dict(PROVIDED_ROUTER, launch_command=AtomDeepseekR1CaseTest.block()["router"]["launch_command"])))
        os.environ.update(GEAK_MN_DRY_RUN="1", BACKEND="atom", MAX_MODEL_LEN="8192", PROFILE="1",
                          GEAK_MN_ADAPTERS=os.path.join(self.tmp, "adapters"))
        self.addCleanup(os.environ.pop, "PROFILE", None)

    def test_each_engine_writes_its_traces_under_its_own_role(self):
        self.assertEqual(self.launch(), 0)
        prof = os.environ["PROFILE_DIR"]
        self.assertIn(f"export PROFILE_DIR={prof}/prefill\n", self.rendered("rank0"))
        self.assertIn(f"export PROFILE_DIR={prof}/decode\n", self.rendered("rank1"))
        self.assertIn(f"mkdir -p {os.path.dirname(os.environ['LOG'])} {prof}/prefill", self.rendered("rank0"))

    def test_the_full_trace_flag_is_on_only_when_profiling(self):
        self.assertEqual(self.launch(), 0)
        for kv in ("ATOM_PROFILER_MORE=1", "ATOM_PROFILER_RECORD_SHAPES=1",
                   "ATOM_PROFILER_WITH_STACK=0", "ATOM_PROFILER_PROFILE_MEMORY=0"):
            self.assertIn(f"export {kv}\n", self.rendered("rank0"))
        os.environ["PROFILE"] = "0"
        self.assertEqual(self.launch(), 0)
        self.assertNotIn("ATOM_PROFILER_MORE", self.rendered("rank0"))

    def test_sglang_keeps_one_shared_profile_dir(self):
        self.pin(PROVIDED_PD)
        os.environ.update(BACKEND="sglang")
        self.assertEqual(self.launch(), 0)
        prof = os.environ["PROFILE_DIR"]
        for rank in ("rank0", "rank1"):
            self.assertIn(f"export PROFILE_DIR={prof}\n", self.rendered(rank))
            self.assertNotIn("ATOM_PROFILER_MORE", self.rendered(rank))


@unittest.skipUnless(HAVE_SH, "needs bash")
class AtomGeneratedPdTest(_PinnedEnv):
    """Generated mode: no launch_command, GEAK renders the ATOM engines and the atomesh router."""
    ADAPTERS = os.path.realpath(os.path.join(HERE, "..", "adapters"))

    def setUp(self):
        super().setUp()
        shutil.copytree(self.ADAPTERS, os.path.join(self.tmp, "adapters"))
        self.pin(dict(PD_STATE, serve_port=8000, nodes=[
            dict(PD_STATE["nodes"][0], role="prefill", tp=8, gpus=8),
            dict(PD_STATE["nodes"][1], role="decode", tp=8, gpus=8)]))
        os.environ.update(GEAK_MN_DRY_RUN="1", BACKEND="atom", TP="8", PROFILE="1",
                          GEAK_MN_ADAPTERS=os.path.join(self.tmp, "adapters"))
        self.addCleanup(os.environ.pop, "PROFILE", None)

    def sh(self, snippet, **env):
        return subprocess.run(["bash", "-c", f'. "{self.ADAPTERS}/atom.sh"; {snippet}'], capture_output=True,
                              text=True, env=dict(os.environ, **env))

    def test_the_real_atom_adapter_serves_pd_and_still_refuses_tp_span(self):
        root = os.path.dirname(self.ADAPTERS)
        with mock.patch.dict(os.environ):
            os.environ.pop("GEAK_MN_ADAPTERS")
            self.assertTrue(mn.resolve_adapter("atom", root, "pd_disagg").endswith("atom.sh"))
            with self.assertRaises(SystemExit) as e:
                mn.resolve_adapter("atom", root, "tp_span")
        self.assertIn("adapter_dist_args", str(e.exception))

    def test_each_role_gets_mooncakes_kv_config_with_the_nodes_ip(self):
        for role, kv in (("prefill", "kv_producer"), ("decode", "kv_consumer")):
            out = self.sh(f"adapter_pd_args {role} 30898 mooncake_tcp", GEAK_NODE_IP="10.10.0.166")
            self.assertEqual(out.returncode, 0, out.stderr)
            argv = shlex.split(out.stdout)
            self.assertEqual(argv[0], "--kv-transfer-config")
            self.assertEqual(json.loads(argv[1]), {"kv_role": kv, "kv_connector": "mooncake",
                                                   "proxy_ip": "10.10.0.166", "handshake_port": 30898})

    def test_no_node_ip_or_an_unknown_role_is_refused(self):
        self.assertNotEqual(self.sh("adapter_pd_args prefill 30898", GEAK_NODE_IP="").returncode, 0)
        self.assertNotEqual(self.sh("adapter_pd_args router 30898", GEAK_NODE_IP="1.2.3.4").returncode, 0)

    def test_the_router_gets_every_engine_and_no_bootstrap_port(self):
        log = os.path.join(self.tmp, "lb.log")
        out = self.sh('SERVER_LAUNCH_PREFIX=echo EXTRA_ENV= LOG="$L"; adapter_pd_lb_launch 0.0.0.0 8000 '
                      '"http://a:1 http://b:1" 30898 "http://c:2"; wait', L=log)
        self.assertEqual(out.returncode, 0, out.stderr)
        with open(log, encoding="utf-8") as f:
            line = f.read()
        self.assertIn("atomesh launch --host 0.0.0.0 --port 8000 --pd-disaggregation --prefill http://a:1 "
                      "--prefill http://b:1 --decode http://c:2 --policy random --backend atom", line)
        self.assertNotIn("30898", line)

    def test_the_rendered_engines_carry_their_role_ip_and_profile_dir(self):
        self.assertEqual(self.launch(), 0)
        prof = os.environ["PROFILE_DIR"]
        for rank, ip, role in (("rank0", "10.10.0.166", "prefill"), ("rank1", "10.10.0.183", "decode")):
            script = self.rendered(rank)
            self.assertIn(f"GEAK_NODE_IP={ip}", script)
            self.assertIn(f"adapter_pd_args {role} 8008 mooncake_tcp", script)
            self.assertIn(f"export PROFILE_DIR={prof}/{role}\n", script)
            self.assertIn(f"mkdir -p {os.path.dirname(os.environ['LOG'])} {prof}/{role}", script)
        lb = self.rendered("lb")
        self.assertIn("adapter_pd_lb_launch 0.0.0.0 8000 http://10.10.0.166:8001 8008 http://10.10.0.183:8002", lb)


class _FakeEngine:
    """One PD engine's HTTP side, for the profile window: it records what /start_profile carried
    and, on /stop_profile, leaves traces behind the way its backend does (ATOM: `<dir>/rank_<N>/`
    in the directory it was launched with; sglang: flat files in the directory the request names)."""

    def __init__(self, role, tp, backend, profile_dir, accept=True, stop_delay=0.0):
        self.role, self.tp, self.backend, self.accept = role, tp, backend, accept
        self.profile_dir, self.start_bodies, self.stops, self.out_dir = profile_dir, [], 0, None
        self.stop_delay, self.start_at, self.stop_at = stop_delay, None, None
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                code = 200
                if self.path == "/start_profile":
                    engine.start_at = time.monotonic()
                    engine.start_bodies.append(body)
                    if not engine.accept:
                        code = 500
                    elif engine.backend != "atom":
                        engine.out_dir = json.loads(body)["output_dir"]
                elif self.path == "/stop_profile":
                    engine.stop_at = time.monotonic()
                    engine.stops += 1
                    threading.Thread(target=engine.write_traces, daemon=True).start()
                    time.sleep(engine.stop_delay)   # ATOM answers only once its export is done
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def write_traces(self):
        time.sleep(0.3)   # the gzip finishes after /stop_profile has answered
        for rank in range(self.tp):
            if self.backend == "atom":
                write_atom_trace(os.path.join(self.profile_dir, self.role), rank)
            elif self.out_dir:
                write_trace(self.out_dir, rank, 0)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@unittest.skipUnless(HAVE_SH, "needs bash")
class PdProfileWindowTest(unittest.TestCase):
    """multinode.sh's pd_disagg profile window, run for real against two fake engines: what it
    sends to /start_profile, how long it waits and where it looks for the traces, and the gate
    it ends with."""

    TP = 2

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mn_pdwin_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.profile = os.path.join(self.tmp, "profile")
        os.makedirs(self.profile)
        self.engines = {}

    def window(self, backend, *, accept=True, stop_delay=0.0, **env_extra):
        for role in ("prefill", "decode"):
            self.engines[role] = _FakeEngine(role, self.TP, backend, self.profile, accept, stop_delay)
            self.addCleanup(self.engines[role].close)
        pin = {"topology": "pd_disagg", "master_ip": "127.0.0.1", "serve_port": 8000, "dist_init_port": 30531,
               "shared_fs": self.tmp, "mn_dir": MN,
               "nodes": [{"rank": i, "node_id": f"n{i}", "ip": "127.0.0.1", "hostname": f"h{i}",
                          "cluster_if": "lo", "ngpu": self.TP, "role": role, "tp": self.TP, "gpus": self.TP,
                          "port": self.engines[role].port} for i, role in enumerate(("prefill", "decode"))]}
        with open(os.path.join(self.tmp, "mn_state.json"), "w", encoding="utf-8") as handle:
            json.dump(pin, handle)
        pd_launch_json(self.tmp, tp_by_role={"prefill": self.TP, "decode": self.TP})
        with open(LAUNCHER, encoding="utf-8") as handle:
            text = handle.read()
        for name, value in (("_MN_TRACE_SETTLE_S", 2), ("_MN_TRACE_QUIET_S", 8), ("_MN_TRACE_TIMEOUT_S", 60)):
            text, n = re.subn(rf"^{name}=\d+$", f"{name}={value}", text, flags=re.MULTILINE)
            self.assertEqual(n, 1, name)
        launcher = os.path.join(self.tmp, "multinode.sh")
        with open(launcher, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        driver = os.path.join(self.tmp, "driver.sh")
        with open(driver, "w", encoding="utf-8") as handle:
            handle.write(DRIVER.format(scripts=SCRIPTS_DIR.replace("\\", "/"), launcher=launcher.replace("\\", "/"), stub=""))
        env = dict(os.environ, GEAK_MN_STATE=os.path.join(self.tmp, "mn_state.json"), PROFILE_DIR=self.profile,
                   PROFILE_NUM_STEPS="40", PROFILE_WINDOW_SEC="1", TP=str(2 * self.TP), OUT_DIR=self.tmp,
                   BASE_URL="http://127.0.0.1:1", BACKEND=backend)   # the real name: the launcher branches on it
        env.update(env_extra)
        proc = subprocess.run([BASH, driver], env=env, cwd=self.tmp, capture_output=True, text=True,
                              timeout=240, check=False)
        rc = next((int(line.split("=", 1)[1]) for line in proc.stdout.splitlines() if line.startswith("WINDOW_RC=")), None)
        self.assertIsNotNone(rc, proc.stdout + proc.stderr)
        report_path = os.path.join(self.profile, "ranks", "mn_trace_report.json")
        report = {}
        if os.path.isfile(report_path):
            with open(report_path, encoding="utf-8") as handle:
                report = json.load(handle)
        return proc, rc, report

    def test_atom_gets_no_request_body_and_its_nested_traces_are_found_and_pass_the_gate(self):
        proc, rc, report = self.window("atom")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        for role, engine in self.engines.items():
            self.assertEqual(engine.start_bodies, [b""], f"ATOM's /start_profile takes no body ({role})")
            self.assertEqual(engine.stops, 1, role)
        self.assertIn("expecting 4 rank trace(s)", proc.stdout)
        self.assertIn("4/4 rank trace(s) landed", proc.stdout)
        self.assertEqual(report.get("verdict"), "pass", report.get("problems"))
        by_role = {r["role"]: r for r in report["per_role"]}
        self.assertEqual([by_role[r]["found_ranks"] for r in ("prefill", "decode")], [[0, 1], [0, 1]])
        for role in ("prefill", "decode"):
            self.assertIn(f"{os.sep}{role}{os.sep}rank_0{os.sep}", report["parsed_trace_by_role"][role])

    def test_an_atom_window_is_capped_and_both_engines_are_closed_at_once(self):
        # A 30 s request is cut to ATOM_PROFILE_WINDOW_MAX_SEC, and each engine holds its
        # /stop_profile answer for 3 s (its export): closing them one after the other would keep
        # the second window open through the first export.
        proc, rc, report = self.window("atom", stop_delay=3.0, PROFILE_WINDOW_SEC="30",
                                       ATOM_PROFILE_WINDOW_MAX_SEC="1")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        self.assertIn("clamping the ATOM profile window 30->1s", proc.stderr)
        p, d = self.engines["prefill"], self.engines["decode"]
        self.assertLess(max(p.stop_at, d.stop_at) - max(p.start_at, d.start_at), 10, "window not capped")
        self.assertLess(abs(p.stop_at - d.stop_at), 1.5, "engines were not closed together")
        self.assertEqual(report.get("verdict"), "pass", report.get("problems"))

    def test_the_cap_is_atom_only(self):
        proc, rc, _report = self.window("sglang", PROFILE_WINDOW_SEC="2", ATOM_PROFILE_WINDOW_MAX_SEC="1")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        self.assertNotIn("clamping", proc.stderr)
        p = self.engines["prefill"]
        self.assertGreaterEqual(p.stop_at - p.start_at, 1.9)

    def test_sglang_still_gets_its_json_body_and_flat_traces(self):
        proc, rc, report = self.window("sglang")
        self.assertEqual(rc, 0, proc.stdout + proc.stderr)
        for role, engine in self.engines.items():
            body = json.loads(engine.start_bodies[0])
            self.assertEqual(body["output_dir"], os.path.join(self.profile, role), role)
            self.assertEqual(body["num_steps"], 40)
        self.assertEqual(report.get("verdict"), "pass", report.get("problems"))
        self.assertIn("4/4 rank trace(s) landed", proc.stdout)

    def test_an_atom_engine_launched_without_a_profiler_is_named_and_fails_the_window(self):
        proc, rc, _report = self.window("atom", accept=False)
        self.assertEqual(rc, 1, proc.stdout + proc.stderr)
        self.assertIn("/start_profile failed on the prefill engine", proc.stderr)
        self.assertIn("/start_profile failed on the decode engine", proc.stderr)
        self.assertIn("no engine accepted a profiler window", proc.stderr)



if __name__ == "__main__":
    unittest.main(verbosity=2)
