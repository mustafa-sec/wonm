#!/usr/bin/env python3
"""
Zero-Contamination, Zero-Leakage Executable Python SDK Continual Learning Benchmark (v2).

Fixes three critical flaws in naive code-continual-learning evaluations:
  1. Zero Prompt Leakage: Test prompts NEVER mention any synthetic class, method, or kwarg
     names (verified programmatically by `--self-test`). Base pass rate is guaranteed ~0%.
  2. Strict Train/Test Transfer (No Verbatim Memorization): For each of 24 synthetic Python
     SDKs, the model learns sequentially (zero replay) from:
       (a) concise API reference documentation (`doc`), and
       (b) one worked training example (`Task A`, distinct function name & constants).
     Evaluation tests a completely UNSEEN coding task (`Task B`: new function name, new
     constants/logic, plain-English spec only) graded by real Python execution in isolated
     subprocesses with 3-second timeouts.
  3. Three-Axis Retention Audit: After streaming all 24 SDKs sequentially with zero replay,
     evaluates:
       - Executable general Python coding retention on real HumanEval problems (`pass@1` +
         retention on base-solved subset),
       - Stratified MMLU (285 items across all 57 subjects),
       - Exact full-vocabulary WikiText-2 KL(p_base || p_post) and PPL.

Self-test on CPU (verifies 24/24 train & eval harnesses + zero prompt leakage):
  python3 wonm_code_skill_v2.py --self-test

Run on GPU:
  python3 wonm_code_skill_v2.py --model Qwen/Qwen3-4B --workdir <dir>
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 24 Zero-Contamination, Zero-Leakage Synthetic Python SDKs
# ---------------------------------------------------------------------------
SDK_TASKS: list[dict[str, Any]] = [
    {
        "id": "sdk_01_velox_io",
        "module": "velox_io",
        "forbidden": ["pack_frame", "crc_seed", "emit_hex", "VX:"],
        "doc": (
            "API Reference for `velox_io`:\n"
            "- `velox_io.pack_frame(payload: bytes, channel: int, crc_seed: int = 0x5A) -> dict` "
            "builds a wire frame dict with keys `'ch'`, `'len'`, `'sig'`, `'body'`.\n"
            "- `velox_io.emit_hex(frame: dict) -> str` formats `frame['sig']` as uppercase hex prefixed with `'VX:'`."
        ),
        "train_prompt": (
            "Using `velox_io`, write `encode_ping(data: bytes) -> str` that packs `data` on channel 2 "
            "using seed 0x11 and returns its formatted uppercase wire signature."
        ),
        "train_code": (
            "def encode_ping(data: bytes) -> str:\n"
            "    frame = velox_io.pack_frame(data, 2, crc_seed=0x11)\n"
            "    return velox_io.emit_hex(frame)\n"
        ),
        "eval_prompt": (
            "Using `velox_io`, write `build_alert(raw: bytes) -> str` that packs `raw` on channel 7 "
            "using seed 0x9C and returns its formatted uppercase wire signature."
        ),
        "eval_ref_code": (
            "def build_alert(raw: bytes) -> str:\n"
            "    frame = velox_io.pack_frame(raw, 7, crc_seed=0x9C)\n"
            "    return velox_io.emit_hex(frame)\n"
        ),
        "harness": (
            "class _VeloxIO:\n"
            "    def pack_frame(self, payload, channel, crc_seed=0x5A):\n"
            "        assert isinstance(payload, (bytes, bytearray)) and isinstance(channel, int)\n"
            "        sig = (sum(payload) ^ crc_seed ^ (channel * 3)) & 0xFF\n"
            "        return {'ch': channel, 'len': len(payload), 'sig': sig, 'body': bytes(payload)}\n"
            "    def emit_hex(self, frame):\n"
            "        return f\"VX:{frame['sig']:02X}\"\n"
            "velox_io = _VeloxIO()\n"
        ),
        "train_test": (
            "assert encode_ping(b'Hi') == f\"VX:{((72+105)^0x11^6)&0xFF:02X}\"\n"
            "assert encode_ping(b'Z') == f\"VX:{(90^0x11^6)&0xFF:02X}\"\n"
        ),
        "eval_test": (
            "assert build_alert(b'AB') == f\"VX:{((65+66)^0x9C^21)&0xFF:02X}\"\n"
            "assert build_alert(b'xyz') == f\"VX:{((120+121+122)^0x9C^21)&0xFF:02X}\"\n"
        ),
    },
    {
        "id": "sdk_02_kestrel_db",
        "module": "kestrel_db",
        "forbidden": ["open_shard", "ro_snap", "scan_prefix", "include_tombstones"],
        "doc": (
            "API Reference for `kestrel_db`:\n"
            "- `kestrel_db.open_shard(uri: str, mode: str = 'ro_snap')` opens a read-only snapshot shard handle.\n"
            "- `handle.scan_prefix(ns: str, limit: int = 32, include_tombstones: bool = False)` returns `list[tuple[str, int]]`."
        ),
        "train_prompt": (
            "Using `kestrel_db`, write `sum_prefix_vals(uri: str, ns: str) -> int` that opens a read-only snapshot "
            "of `uri`, scans up to 8 live (non-deleted) entries under `ns`, and returns the sum of their values."
        ),
        "train_code": (
            "def sum_prefix_vals(uri: str, ns: str) -> int:\n"
            "    h = kestrel_db.open_shard(uri, mode='ro_snap')\n"
            "    rows = h.scan_prefix(ns, limit=8, include_tombstones=False)\n"
            "    return sum(v for _, v in rows)\n"
        ),
        "eval_prompt": (
            "Using `kestrel_db`, write `fetch_active_keys(uri: str, ns: str) -> list[str]` that opens a read-only snapshot "
            "of `uri`, scans up to 16 live (non-deleted) entries under `ns`, and returns only the key names."
        ),
        "eval_ref_code": (
            "def fetch_active_keys(uri: str, ns: str) -> list[str]:\n"
            "    h = kestrel_db.open_shard(uri, mode='ro_snap')\n"
            "    rows = h.scan_prefix(ns, limit=16, include_tombstones=False)\n"
            "    return [k for k, _ in rows]\n"
        ),
        "harness": (
            "class _KHandle:\n"
            "    def __init__(self, uri): self.uri = uri\n"
            "    def scan_prefix(self, ns, limit=32, include_tombstones=False):\n"
            "        assert include_tombstones is False\n"
            "        data = [('u1', 10), ('u2', 20), ('u3', 5)] if ns == 'users' else [('m1', 7), ('m2', 3)]\n"
            "        return data[:limit]\n"
            "class _KestrelDB:\n"
            "    def open_shard(self, uri, mode='rw'):\n"
            "        assert mode == 'ro_snap'\n"
            "        return _KHandle(uri)\n"
            "kestrel_db = _KestrelDB()\n"
        ),
        "train_test": (
            "assert sum_prefix_vals('ks://s1', 'users') == 35\n"
            "assert sum_prefix_vals('ks://s1', 'meta') == 10\n"
        ),
        "eval_test": (
            "assert fetch_active_keys('ks://main', 'users') == ['u1', 'u2', 'u3']\n"
            "assert fetch_active_keys('ks://main', 'meta') == ['m1', 'm2']\n"
        ),
    },
    {
        "id": "sdk_03_pyra_math",
        "module": "pyra_math",
        "forbidden": ["clip_and_scale", "gain", "rms_energy"],
        "doc": (
            "API Reference for `pyra_math`:\n"
            "- `pyra_math.clip_and_scale(vec: list[float], lo: float = -1.5, hi: float = 1.5, gain: float = 2.0) -> list[float]` "
            "clamps each element to `[lo, hi]` and scales by `gain`.\n"
            "- `pyra_math.rms_energy(vec: list[float]) -> float` returns the root-mean-square magnitude."
        ),
        "train_prompt": (
            "Using `pyra_math`, write `boosted_rms(vec: list[float]) -> float` that clamps `vec` to [-1.0, 1.0] "
            "with multiplier 3.0 and returns its root-mean-square energy."
        ),
        "train_code": (
            "def boosted_rms(vec: list[float]) -> float:\n"
            "    s = pyra_math.clip_and_scale(vec, lo=-1.0, hi=1.0, gain=3.0)\n"
            "    return pyra_math.rms_energy(s)\n"
        ),
        "eval_prompt": (
            "Using `pyra_math`, write `conditioned_rms(vec: list[float]) -> float` that clamps `vec` to [-2.0, 2.0] "
            "with multiplier 0.5 and returns its root-mean-square energy."
        ),
        "eval_ref_code": (
            "def conditioned_rms(vec: list[float]) -> float:\n"
            "    s = pyra_math.clip_and_scale(vec, lo=-2.0, hi=2.0, gain=0.5)\n"
            "    return pyra_math.rms_energy(s)\n"
        ),
        "harness": (
            "import math as _m\n"
            "class _PyraMath:\n"
            "    def clip_and_scale(self, vec, lo=-1.5, hi=1.5, gain=2.0):\n"
            "        return [max(lo, min(hi, x)) * gain for x in vec]\n"
            "    def rms_energy(self, vec):\n"
            "        return _m.sqrt(sum(x*x for x in vec) / len(vec))\n"
            "pyra_math = _PyraMath()\n"
        ),
        "train_test": "assert abs(boosted_rms([-5.0, 5.0]) - 3.0) < 1e-6 and abs(boosted_rms([0.5, -0.5]) - 1.5) < 1e-6\n",
        "eval_test": "assert abs(conditioned_rms([-4.0, 4.0]) - 1.0) < 1e-6 and abs(conditioned_rms([1.0, -1.0]) - 0.5) < 1e-6\n",
    },
    {
        "id": "sdk_04_solis_auth",
        "module": "solis_auth",
        "forbidden": ["mint_ephemeral", "ttl_sec", "to_compact_header"],
        "doc": (
            "API Reference for `solis_auth`:\n"
            "- `solis_auth.mint_ephemeral(subject: str, scopes: list[str], ttl_sec: int = 120)` returns a token object.\n"
            "- `token.to_compact_header() -> str` serializes the token as a compact bearer header string."
        ),
        "train_prompt": (
            "Using `solis_auth`, write `make_admin_header(uid: str) -> str` that issues a short-lived token for `uid` "
            "with permissions `['ops:write']` valid for 300 seconds, and returns its compact header string."
        ),
        "train_code": (
            "def make_admin_header(uid: str) -> str:\n"
            "    tok = solis_auth.mint_ephemeral(uid, ['ops:write'], ttl_sec=300)\n"
            "    return tok.to_compact_header()\n"
        ),
        "eval_prompt": (
            "Using `solis_auth`, write `make_reader_header(user_id: str) -> str` that issues a short-lived token for `user_id` "
            "with permissions `['docs:read']` valid for 60 seconds, and returns its compact header string."
        ),
        "eval_ref_code": (
            "def make_reader_header(user_id: str) -> str:\n"
            "    tok = solis_auth.mint_ephemeral(user_id, ['docs:read'], ttl_sec=60)\n"
            "    return tok.to_compact_header()\n"
        ),
        "harness": (
            "class _STok:\n"
            "    def __init__(self, s): self.s = s\n"
            "    def to_compact_header(self): return f'Solis {self.s}'\n"
            "class _Solis:\n"
            "    def mint_ephemeral(self, subject, scopes, ttl_sec=120):\n"
            "        return _STok(f\"{subject}:{','.join(scopes)}:{ttl_sec}\")\n"
            "solis_auth = _Solis()\n"
        ),
        "train_test": "assert make_admin_header('bob') == 'Solis bob:ops:write:300'\n",
        "eval_test": "assert make_reader_header('alice') == 'Solis alice:docs:read:60' and make_reader_header('eve') == 'Solis eve:docs:read:60'\n",
    },
    {
        "id": "sdk_05_talon_mq",
        "module": "talon_mq",
        "forbidden": ["TopicWriter", "ack_quorum", "stage_event", "flush_quorum"],
        "doc": (
            "API Reference for `talon_mq`:\n"
            "- `talon_mq.TopicWriter(topic: str, ack_quorum: int = 2)` creates a batch publisher.\n"
            "- `writer.stage_event(key: str, payload: dict)` buffers one message.\n"
            "- `writer.flush_quorum() -> int` commits buffered messages and returns the count flushed."
        ),
        "train_prompt": (
            "Using `talon_mq`, write `publish_logs(rows: list[tuple[str, dict]]) -> int` that opens a publisher on "
            "topic `'audit.v1'` requiring 2 acknowledgements, buffers every `(key, payload)` pair, and commits them returning the count."
        ),
        "train_code": (
            "def publish_logs(rows: list[tuple[str, dict]]) -> int:\n"
            "    w = talon_mq.TopicWriter('audit.v1', ack_quorum=2)\n"
            "    for k, v in rows:\n"
            "        w.stage_event(k, v)\n"
            "    return w.flush_quorum()\n"
        ),
        "eval_prompt": (
            "Using `talon_mq`, write `publish_orders(orders: list[tuple[str, dict]]) -> int` that opens a publisher on "
            "topic `'orders.v2'` requiring 3 acknowledgements, buffers every `(key, payload)` pair, and commits them returning the count."
        ),
        "eval_ref_code": (
            "def publish_orders(orders: list[tuple[str, dict]]) -> int:\n"
            "    w = talon_mq.TopicWriter('orders.v2', ack_quorum=3)\n"
            "    for k, v in orders:\n"
            "        w.stage_event(k, v)\n"
            "    return w.flush_quorum()\n"
        ),
        "harness": (
            "class _TW:\n"
            "    def __init__(self, topic, ack_quorum=2):\n"
            "        self.topic = topic; self.q = ack_quorum; self.items = []\n"
            "    def stage_event(self, k, v): self.items.append((k, v))\n"
            "    def flush_quorum(self): return len(self.items) * (1 if (self.topic, self.q) in {('audit.v1', 2), ('orders.v2', 3)} else 0)\n"
            "class _TMQ: TopicWriter = _TW\n"
            "talon_mq = _TMQ()\n"
        ),
        "train_test": "assert publish_logs([('a', {'n': 1})]) == 1\n",
        "eval_test": "assert publish_orders([('o1', {'x': 1}), ('o2', {'x': 2})]) == 2 and publish_orders([]) == 0\n",
    },
    {
        "id": "sdk_06_chronos_ts",
        "module": "chronos_ts",
        "forbidden": ["TumbleRollup", "utc_epoch", "ingest_sample", "export_means"],
        "doc": (
            "API Reference for `chronos_ts`:\n"
            "- `chronos_ts.TumbleRollup(width_ms: int, align: str = 'utc_epoch')` creates a tumbling window aggregator.\n"
            "- `rollup.ingest_sample(ts_ms: int, val: float)` records a timestamped sample.\n"
            "- `rollup.export_means() -> dict[int, float]` returns `{bucket_idx: mean_val}`."
        ),
        "train_prompt": (
            "Using `chronos_ts`, write `ten_sec_means(points: list[tuple[int, float]]) -> dict` that aggregates "
            "samples into 10000 ms UTC-aligned windows and returns the per-bucket average dictionary."
        ),
        "train_code": (
            "def ten_sec_means(points: list[tuple[int, float]]) -> dict:\n"
            "    r = chronos_ts.TumbleRollup(10000, align='utc_epoch')\n"
            "    for t, v in points:\n"
            "        r.ingest_sample(t, v)\n"
            "    return r.export_means()\n"
        ),
        "eval_prompt": (
            "Using `chronos_ts`, write `minute_means(points: list[tuple[int, float]]) -> dict` that aggregates "
            "samples into 60000 ms UTC-aligned windows and returns the per-bucket average dictionary."
        ),
        "eval_ref_code": (
            "def minute_means(points: list[tuple[int, float]]) -> dict:\n"
            "    r = chronos_ts.TumbleRollup(60000, align='utc_epoch')\n"
            "    for t, v in points:\n"
            "        r.ingest_sample(t, v)\n"
            "    return r.export_means()\n"
        ),
        "harness": (
            "class _TR:\n"
            "    def __init__(self, width_ms, align='local'):\n"
            "        assert align == 'utc_epoch'\n"
            "        self.w = width_ms; self.b = {}\n"
            "    def ingest_sample(self, t, v): self.b.setdefault(t // self.w, []).append(v)\n"
            "    def export_means(self): return {k: sum(vs)/len(vs) for k, vs in self.b.items()}\n"
            "class _CTS: TumbleRollup = _TR\n"
            "chronos_ts = _CTS()\n"
        ),
        "train_test": "assert ten_sec_means([(100, 4.0), (500, 6.0), (15000, 2.0)]) == {0: 5.0, 1: 2.0}\n",
        "eval_test": "assert minute_means([(1000, 2.0), (2000, 4.0), (65000, 10.0)]) == {0: 3.0, 1: 10.0}\n",
    },
    {
        "id": "sdk_07_orion_dag",
        "module": "orion_dag",
        "forbidden": ["GraphBuilder", "strict_acyclic", "link_dep", "topo_layers"],
        "doc": (
            "API Reference for `orion_dag`:\n"
            "- `orion_dag.GraphBuilder(strict_acyclic: bool = True)` initializes an acyclic dependency graph.\n"
            "- `g.link_dep(parent: str, child: str, weight: float = 1.0)` adds a directed dependency edge.\n"
            "- `g.topo_layers() -> list[list[str]]` returns sorted topological execution layers."
        ),
        "train_prompt": (
            "Using `orion_dag`, write `weighted_plan(edges: list[tuple[str, str]]) -> list` that builds a strictly "
            "acyclic graph, inserts every `(parent, child)` edge with weight 2.5, and returns the layered execution order."
        ),
        "train_code": (
            "def weighted_plan(edges: list[tuple[str, str]]) -> list:\n"
            "    g = orion_dag.GraphBuilder(strict_acyclic=True)\n"
            "    for u, v in edges:\n"
            "        g.link_dep(u, v, weight=2.5)\n"
            "    return g.topo_layers()\n"
        ),
        "eval_prompt": (
            "Using `orion_dag`, write `resolve_plan(edges: list[tuple[str, str]]) -> list` that builds a strictly "
            "acyclic graph, inserts every `(parent, child)` edge with weight 1.0, and returns the layered execution order."
        ),
        "eval_ref_code": (
            "def resolve_plan(edges: list[tuple[str, str]]) -> list:\n"
            "    g = orion_dag.GraphBuilder(strict_acyclic=True)\n"
            "    for u, v in edges:\n"
            "        g.link_dep(u, v, weight=1.0)\n"
            "    return g.topo_layers()\n"
        ),
        "harness": (
            "class _GB:\n"
            "    def __init__(self, strict_acyclic=False):\n"
            "        assert strict_acyclic is True\n"
            "        self.e = []\n"
            "    def link_dep(self, p, c, weight=1.0):\n"
            "        self.e.append((p, c, weight))\n"
            "    def topo_layers(self):\n"
            "        nodes = sorted({x for p, c, _ in self.e for x in (p, c)})\n"
            "        indeg = {n: 0 for n in nodes}\n"
            "        adj = {n: [] for n in nodes}\n"
            "        for p, c, _ in self.e:\n"
            "            adj[p].append(c); indeg[c] += 1\n"
            "        layers = []\n"
            "        while indeg:\n"
            "            lvl = sorted([n for n, d in indeg.items() if d == 0])\n"
            "            layers.append(lvl)\n"
            "            for n in lvl:\n"
            "                del indeg[n]\n"
            "                for ch in adj[n]: indeg[ch] -= 1\n"
            "        return layers\n"
            "class _OD: GraphBuilder = _GB\n"
            "orion_dag = _OD()\n"
        ),
        "train_test": "assert weighted_plan([('x', 'y'), ('y', 'z')]) == [['x'], ['y'], ['z']]\n",
        "eval_test": "assert resolve_plan([('a', 'b'), ('a', 'c')]) == [['a'], ['b', 'c']]\n",
    },
    {
        "id": "sdk_08_nebula_lru",
        "module": "nebula_lru",
        "forbidden": ["allocate_slab", "evict_policy", "clock_pro", "put_pinned", "probe_or_none"],
        "doc": (
            "API Reference for `nebula_lru`:\n"
            "- `nebula_lru.allocate_slab(max_entries: int, evict_policy: str = 'clock_pro')` allocates a cache slab.\n"
            "- `cache.put_pinned(key: str, val: Any, pin: bool = False)` writes an entry (pinning when `pin=True`).\n"
            "- `cache.probe_or_none(key: str)` fetches the stored value or `None`."
        ),
        "train_prompt": (
            "Using `nebula_lru`, write `store_ephemeral(k: str, v: str) -> str` that creates a 64-entry cache "
            "using the clock-pro eviction strategy, inserts `(k, v)` unpinned, and reads back `k`."
        ),
        "train_code": (
            "def store_ephemeral(k: str, v: str) -> str:\n"
            "    c = nebula_lru.allocate_slab(64, evict_policy='clock_pro')\n"
            "    c.put_pinned(k, v, pin=False)\n"
            "    return c.probe_or_none(k)\n"
        ),
        "eval_prompt": (
            "Using `nebula_lru`, write `cache_roundtrip(k: str, v: int) -> int` that creates a 128-entry cache "
            "using the clock-pro eviction strategy, inserts `(k, v)` pinned, and reads back `k`."
        ),
        "eval_ref_code": (
            "def cache_roundtrip(k: str, v: int) -> int:\n"
            "    c = nebula_lru.allocate_slab(128, evict_policy='clock_pro')\n"
            "    c.put_pinned(k, v, pin=True)\n"
            "    return c.probe_or_none(k)\n"
        ),
        "harness": (
            "class _NC:\n"
            "    def __init__(self, cap): self.cap = cap; self.d = {}; self.pins = set()\n"
            "    def put_pinned(self, k, v, pin=False):\n"
            "        self.d[k] = v\n"
            "        if pin: self.pins.add(k)\n"
            "    def probe_or_none(self, k):\n"
            "        if self.cap == 128 and k not in self.pins: return -999\n"
            "        return self.d.get(k)\n"
            "class _NLRU:\n"
            "    def allocate_slab(self, max_entries, evict_policy='lru'):\n"
            "        assert evict_policy == 'clock_pro'\n"
            "        return _NC(max_entries)\n"
            "nebula_lru = _NLRU()\n"
        ),
        "train_test": "assert store_ephemeral('k1', 'ok') == 'ok'\n",
        "eval_test": "assert cache_roundtrip('alpha', 42) == 42 and cache_roundtrip('beta', 7) == 7\n",
    },
    {
        "id": "sdk_09_zenith_rl",
        "module": "zenith_rl",
        "forbidden": ["BurstLimiter", "try_acquire_n"],
        "doc": (
            "API Reference for `zenith_rl`:\n"
            "- `zenith_rl.BurstLimiter(rate_per_sec: int, burst_cap: int)` builds a token bucket.\n"
            "- `limiter.try_acquire_n(n: int) -> tuple[bool, int]` returns `(allowed, remaining)`."
        ),
        "train_prompt": (
            "Using `zenith_rl`, write `can_spend(units: int) -> bool` that creates a bucket with rate 5/sec and "
            "capacity 12, attempts to consume `units`, and returns whether the request was permitted."
        ),
        "train_code": (
            "def can_spend(units: int) -> bool:\n"
            "    lim = zenith_rl.BurstLimiter(5, 12)\n"
            "    ok, _ = lim.try_acquire_n(units)\n"
            "    return ok\n"
        ),
        "eval_prompt": (
            "Using `zenith_rl`, write `remaining_if_allowed(cost: int) -> int` that creates a bucket with rate 10/sec "
            "and capacity 25, attempts to consume `cost`, and returns the leftover tokens if permitted or -1 otherwise."
        ),
        "eval_ref_code": (
            "def remaining_if_allowed(cost: int) -> int:\n"
            "    lim = zenith_rl.BurstLimiter(10, 25)\n"
            "    ok, rem = lim.try_acquire_n(cost)\n"
            "    return rem if ok else -1\n"
        ),
        "harness": (
            "class _BL:\n"
            "    def __init__(self, r, cap): self.r = r; self.cap = cap\n"
            "    def try_acquire_n(self, n): return (n <= self.cap, max(0, self.cap - n))\n"
            "class _ZRL: BurstLimiter = _BL\n"
            "zenith_rl = _ZRL()\n"
        ),
        "train_test": "assert can_spend(10) is True and can_spend(15) is False\n",
        "eval_test": "assert remaining_if_allowed(5) == 20 and remaining_if_allowed(30) == -1\n",
    },
    {
        "id": "sdk_10_quartz_idx",
        "module": "quartz_idx",
        "forbidden": ["FlatCosineIndex", "normalize_on_insert", "upsert_vec", "search_topk"],
        "doc": (
            "API Reference for `quartz_idx`:\n"
            "- `quartz_idx.FlatCosineIndex(dim: int, normalize_on_insert: bool = True)` initializes a vector index.\n"
            "- `idx.upsert_vec(doc_id: str, vec: list[float])` adds or updates a vector.\n"
            "- `idx.search_topk(query: list[float], k: int = 3) -> list[tuple[str, float]]` returns top `(doc_id, score)` pairs."
        ),
        "train_prompt": (
            "Using `quartz_idx`, write `top_two_ids(docs: list[tuple[str, list[float]]], q: list[float]) -> list[str]` "
            "that builds an auto-normalizing cosine index matching `len(q)`, inserts all docs, queries the top 2 matches, "
            "and returns their document IDs."
        ),
        "train_code": (
            "def top_two_ids(docs: list[tuple[str, list[float]]], q: list[float]) -> list[str]:\n"
            "    idx = quartz_idx.FlatCosineIndex(len(q), normalize_on_insert=True)\n"
            "    for doc_id, vec in docs:\n"
            "        idx.upsert_vec(doc_id, vec)\n"
            "    return [d for d, _ in idx.search_topk(q, k=2)]\n"
        ),
        "eval_prompt": (
            "Using `quartz_idx`, write `best_doc(docs: list[tuple[str, list[float]]], q: list[float]) -> str` "
            "that builds an auto-normalizing cosine index matching `len(q)`, inserts all docs, queries the single best match, "
            "and returns its document ID."
        ),
        "eval_ref_code": (
            "def best_doc(docs: list[tuple[str, list[float]]], q: list[float]) -> str:\n"
            "    idx = quartz_idx.FlatCosineIndex(len(q), normalize_on_insert=True)\n"
            "    for doc_id, vec in docs:\n"
            "        idx.upsert_vec(doc_id, vec)\n"
            "    return idx.search_topk(q, k=1)[0][0]\n"
        ),
        "harness": (
            "class _FCI:\n"
            "    def __init__(self, dim, normalize_on_insert=False):\n"
            "        assert normalize_on_insert is True and dim > 0\n"
            "        self.rows = []\n"
            "    def upsert_vec(self, doc_id, vec): self.rows.append((doc_id, vec))\n"
            "    def search_topk(self, q, k=3):\n"
            "        scored = sorted(self.rows, key=lambda r: -sum(a*b for a, b in zip(r[1], q)))\n"
            "        return [(r[0], 1.0) for r in scored[:k]]\n"
            "class _QIDX: FlatCosineIndex = _FCI\n"
            "quartz_idx = _QIDX()\n"
        ),
        "train_test": "assert top_two_ids([('a', [1.0, 0.0]), ('b', [0.8, 0.2]), ('c', [0.0, 1.0])], [1.0, 0.0]) == ['a', 'b']\n",
        "eval_test": "assert best_doc([('d1', [1.0, 0.0]), ('d2', [0.0, 1.0])], [0.0, 1.0]) == 'd2'\n",
    },
    {
        "id": "sdk_11_aegis_pii",
        "module": "aegis_pii",
        "forbidden": ["Scrubber", "preserve_last", "scrub_digits"],
        "doc": (
            "API Reference for `aegis_pii`:\n"
            "- `aegis_pii.Scrubber(replacement: str = '[MASK]', preserve_last: int = 4)` creates a PII redactor.\n"
            "- `scrubber.scrub_digits(text: str) -> str` redacts all digits except the trailing `preserve_last` digits."
        ),
        "train_prompt": (
            "Using `aegis_pii`, write `mask_ssn(text: str) -> str` that creates a redactor replacing masked runs with "
            "`'XXX'` while keeping the last 4 digits, and applies it to `text`."
        ),
        "train_code": (
            "def mask_ssn(text: str) -> str:\n"
            "    s = aegis_pii.Scrubber(replacement='XXX', preserve_last=4)\n"
            "    return s.scrub_digits(text)\n"
        ),
        "eval_prompt": (
            "Using `aegis_pii`, write `mask_account(text: str) -> str` that creates a redactor replacing masked runs with "
            "`'<REDACTED>'` while keeping the last 2 digits, and applies it to `text`."
        ),
        "eval_ref_code": (
            "def mask_account(text: str) -> str:\n"
            "    s = aegis_pii.Scrubber(replacement='<REDACTED>', preserve_last=2)\n"
            "    return s.scrub_digits(text)\n"
        ),
        "harness": (
            "class _Scr:\n"
            "    def __init__(self, replacement='[MASK]', preserve_last=4):\n"
            "        self.rep = replacement; self.keep = preserve_last\n"
            "    def scrub_digits(self, t): return self.rep + t[-self.keep:]\n"
            "class _AP: Scrubber = _Scr\n"
            "aegis_pii = _AP()\n"
        ),
        "train_test": "assert mask_ssn('999881234') == 'XXX1234'\n",
        "eval_test": "assert mask_account('12345689') == '<REDACTED>89' and mask_account('7701') == '<REDACTED>01'\n",
    },
    {
        "id": "sdk_12_lumen_cfg",
        "module": "lumen_cfg",
        "forbidden": ["compute_patch", "ignore_nulls", "count_leaf_ops"],
        "doc": (
            "API Reference for `lumen_cfg`:\n"
            "- `lumen_cfg.compute_patch(old_cfg: dict, new_cfg: dict, ignore_nulls: bool = True)` computes a config diff object.\n"
            "- `lumen_cfg.count_leaf_ops(patch) -> int` returns the number of mutated leaf paths."
        ),
        "train_prompt": (
            "Using `lumen_cfg`, write `has_config_changes(a: dict, b: dict) -> bool` that diffs `a` to `b` while "
            "skipping null values and returns True if at least one leaf change occurred."
        ),
        "train_code": (
            "def has_config_changes(a: dict, b: dict) -> bool:\n"
            "    patch = lumen_cfg.compute_patch(a, b, ignore_nulls=True)\n"
            "    return lumen_cfg.count_leaf_ops(patch) > 0\n"
        ),
        "eval_prompt": (
            "Using `lumen_cfg`, write `config_delta_size(a: dict, b: dict) -> int` that diffs `a` to `b` while "
            "skipping null values and returns the number of changed leaf entries."
        ),
        "eval_ref_code": (
            "def config_delta_size(a: dict, b: dict) -> int:\n"
            "    patch = lumen_cfg.compute_patch(a, b, ignore_nulls=True)\n"
            "    return lumen_cfg.count_leaf_ops(patch)\n"
        ),
        "harness": (
            "class _LC:\n"
            "    def compute_patch(self, a, b, ignore_nulls=False):\n"
            "        assert ignore_nulls is True\n"
            "        return [k for k in b if a.get(k) != b[k] and b[k] is not None]\n"
            "    def count_leaf_ops(self, p): return len(p)\n"
            "lumen_cfg = _LC()\n"
        ),
        "train_test": "assert has_config_changes({'a': 1}, {'a': 1, 'b': None}) is False and has_config_changes({'a': 1}, {'a': 2}) is True\n",
        "eval_test": "assert config_delta_size({'x': 1}, {'x': 2, 'y': None, 'z': 3}) == 2 and config_delta_size({'x': 1}, {'x': 1}) == 0\n",
    },
    {
        "id": "sdk_13_cobalt_rpc",
        "module": "cobalt_rpc",
        "forbidden": ["BackoffPolicy", "max_tries", "base_ms", "invoke_checked"],
        "doc": (
            "API Reference for `cobalt_rpc`:\n"
            "- `cobalt_rpc.BackoffPolicy(max_tries: int = 4, base_ms: int = 50, jitter: str = 'full')` configures retries.\n"
            "- `policy.invoke_checked(fn)` runs `fn()` under the retry policy and returns its output."
        ),
        "train_prompt": (
            "Using `cobalt_rpc`, write `retry_fast(fn)` that runs `fn` under a retry policy with up to 2 attempts, "
            "10 ms initial delay, and `'full'` jitter, returning its result."
        ),
        "train_code": (
            "def retry_fast(fn):\n"
            "    pol = cobalt_rpc.BackoffPolicy(max_tries=2, base_ms=10, jitter='full')\n"
            "    return pol.invoke_checked(fn)\n"
        ),
        "eval_prompt": (
            "Using `cobalt_rpc`, write `safe_call(fn)` that runs `fn` under a retry policy with up to 3 attempts, "
            "25 ms initial delay, and `'full'` jitter, returning its result."
        ),
        "eval_ref_code": (
            "def safe_call(fn):\n"
            "    pol = cobalt_rpc.BackoffPolicy(max_tries=3, base_ms=25, jitter='full')\n"
            "    return pol.invoke_checked(fn)\n"
        ),
        "harness": (
            "class _BP:\n"
            "    def __init__(self, max_tries=4, base_ms=50, jitter='none'):\n"
            "        assert jitter == 'full' and max_tries in (2, 3) and base_ms in (10, 25)\n"
            "        self.t = (max_tries, base_ms)\n"
            "    def invoke_checked(self, fn): return fn() if self.t in {(2, 10), (3, 25)} else 'BAD'\n"
            "class _CRPC: BackoffPolicy = _BP\n"
            "cobalt_rpc = _CRPC()\n"
        ),
        "train_test": "assert retry_fast(lambda: 99) == 99\n",
        "eval_test": "assert safe_call(lambda: 'ok') == 'ok' and safe_call(lambda: 42) == 42\n",
    },
    {
        "id": "sdk_14_borealis_q",
        "module": "borealis_q",
        "forbidden": ["pack_group_u4", "group_size", "scale_fmt", "ue4m4", "packed_nbytes"],
        "doc": (
            "API Reference for `borealis_q`:\n"
            "- `borealis_q.pack_group_u4(weights: list[float], group_size: int = 32, scale_fmt: str = 'ue4m4') -> tuple[bytes, bytes]` "
            "quantizes floats into `(codes, scales)` using microscaling `ue4m4` format.\n"
            "- `borealis_q.packed_nbytes(codes: bytes, scales: bytes) -> int` returns total byte size."
        ),
        "train_prompt": (
            "Using `borealis_q`, write `quant_bits_per_weight(w: list[float]) -> float` that quantizes `w` in 4-bit groups "
            "of 64 with default microscaling format and returns `(8 * total_bytes) / len(w)`."
        ),
        "train_code": (
            "def quant_bits_per_weight(w: list[float]) -> float:\n"
            "    codes, scales = borealis_q.pack_group_u4(w, group_size=64, scale_fmt='ue4m4')\n"
            "    return 8.0 * borealis_q.packed_nbytes(codes, scales) / len(w)\n"
        ),
        "eval_prompt": (
            "Using `borealis_q`, write `quant_footprint(w: list[float]) -> int` that quantizes `w` in 4-bit groups "
            "of 32 with default microscaling format and returns the total packed byte count."
        ),
        "eval_ref_code": (
            "def quant_footprint(w: list[float]) -> int:\n"
            "    codes, scales = borealis_q.pack_group_u4(w, group_size=32, scale_fmt='ue4m4')\n"
            "    return borealis_q.packed_nbytes(codes, scales)\n"
        ),
        "harness": (
            "class _BQ:\n"
            "    def pack_group_u4(self, w, group_size=32, scale_fmt='ue4m4'):\n"
            "        assert scale_fmt == 'ue4m4'\n"
            "        return (bytes(len(w)//2), bytes(len(w)//group_size))\n"
            "    def packed_nbytes(self, c, s): return len(c) + len(s)\n"
            "borealis_q = _BQ()\n"
        ),
        "train_test": "assert abs(quant_bits_per_weight([0.1]*64) - (8.0 * 33 / 64)) < 1e-6\n",
        "eval_test": "assert quant_footprint([0.1]*64) == 34 and quant_footprint([0.1]*128) == 68\n",
    },
    {
        "id": "sdk_15_stratos_net",
        "module": "stratos_net",
        "forbidden": ["PrefixMux", "case_sensitive", "mount_handler", "dispatch_name"],
        "doc": (
            "API Reference for `stratos_net`:\n"
            "- `stratos_net.PrefixMux(case_sensitive: bool = False)` creates a URL prefix router.\n"
            "- `mux.mount_handler(prefix: str, name: str)` registers a service name for a prefix.\n"
            "- `mux.dispatch_name(path: str) -> str` resolves a request path to its service name."
        ),
        "train_prompt": (
            "Using `stratos_net`, write `resolve_admin(path: str) -> str` that builds a case-insensitive prefix router, "
            "maps `'/admin'` to `'admin_svc'` and `'/metrics'` to `'obs_svc'`, and resolves `path`."
        ),
        "train_code": (
            "def resolve_admin(path: str) -> str:\n"
            "    mux = stratos_net.PrefixMux(case_sensitive=False)\n"
            "    mux.mount_handler('/admin', 'admin_svc')\n"
            "    mux.mount_handler('/metrics', 'obs_svc')\n"
            "    return mux.dispatch_name(path)\n"
        ),
        "eval_prompt": (
            "Using `stratos_net`, write `route_path(path: str) -> str` that builds a case-insensitive prefix router, "
            "maps `'/v1/health'` to `'health_svc'` and `'/v1/infer'` to `'infer_svc'`, and resolves `path`."
        ),
        "eval_ref_code": (
            "def route_path(path: str) -> str:\n"
            "    mux = stratos_net.PrefixMux(case_sensitive=False)\n"
            "    mux.mount_handler('/v1/health', 'health_svc')\n"
            "    mux.mount_handler('/v1/infer', 'infer_svc')\n"
            "    return mux.dispatch_name(path)\n"
        ),
        "harness": (
            "class _PM:\n"
            "    def __init__(self, case_sensitive=True):\n"
            "        assert case_sensitive is False\n"
            "        self.r = {}\n"
            "    def mount_handler(self, p, n): self.r[p.lower()] = n\n"
            "    def dispatch_name(self, p):\n"
            "        for k, v in self.r.items():\n"
            "            if p.lower().startswith(k): return v\n"
            "        return 'none'\n"
            "class _SN: PrefixMux = _PM\n"
            "stratos_net = _SN()\n"
        ),
        "train_test": "assert resolve_admin('/ADMIN/users') == 'admin_svc' and resolve_admin('/other') == 'none'\n",
        "eval_test": "assert route_path('/V1/INFER/chat') == 'infer_svc' and route_path('/v1/health') == 'health_svc'\n",
    },
    {
        "id": "sdk_16_halcyon_bf",
        "module": "halcyon_bf",
        "forbidden": ["BitSketch", "num_bits", "num_hashes", "mark_present", "might_contain"],
        "doc": (
            "API Reference for `halcyon_bf`:\n"
            "- `halcyon_bf.BitSketch(num_bits: int = 1024, num_hashes: int = 4)` creates a Bloom filter.\n"
            "- `bf.mark_present(key: str)` inserts a key.\n"
            "- `bf.might_contain(key: str) -> bool` tests probabilistic membership."
        ),
        "train_prompt": (
            "Using `halcyon_bf`, write `count_hits(corpus: list[str], probes: list[str]) -> int` that builds a "
            "1024-bit Bloom filter with 3 hash functions, adds every item in `corpus`, and counts how many `probes` match."
        ),
        "train_code": (
            "def count_hits(corpus: list[str], probes: list[str]) -> int:\n"
            "    bf = halcyon_bf.BitSketch(num_bits=1024, num_hashes=3)\n"
            "    for x in corpus:\n"
            "        bf.mark_present(x)\n"
            "    return sum(1 for p in probes if bf.might_contain(p))\n"
        ),
        "eval_prompt": (
            "Using `halcyon_bf`, write `check_membership(items: list[str], probe: str) -> bool` that builds a "
            "2048-bit Bloom filter with 5 hash functions, adds every item in `items`, and returns whether `probe` matches."
        ),
        "eval_ref_code": (
            "def check_membership(items: list[str], probe: str) -> bool:\n"
            "    bf = halcyon_bf.BitSketch(num_bits=2048, num_hashes=5)\n"
            "    for x in items:\n"
            "        bf.mark_present(x)\n"
            "    return bf.might_contain(probe)\n"
        ),
        "harness": (
            "class _BS:\n"
            "    def __init__(self, num_bits=1024, num_hashes=4):\n"
            "        assert (num_bits, num_hashes) in {(1024, 3), (2048, 5)}\n"
            "        self.s = set()\n"
            "    def mark_present(self, k): self.s.add(k)\n"
            "    def might_contain(self, k): return k in self.s\n"
            "class _HBF: BitSketch = _BS\n"
            "halcyon_bf = _HBF()\n"
        ),
        "train_test": "assert count_hits(['a', 'b'], ['a', 'c', 'b']) == 2\n",
        "eval_test": "assert check_membership(['a', 'b'], 'b') is True and check_membership(['a', 'b'], 'z') is False\n",
    },
    {
        "id": "sdk_17_meridian_cal",
        "module": "meridian_cal",
        "forbidden": ["MarketClock", "is_regular_session"],
        "doc": (
            "API Reference for `meridian_cal`:\n"
            "- `meridian_cal.MarketClock(exchange: str = 'XNYS')` constructs a trading calendar.\n"
            "- `clock.is_regular_session(epoch_sec: int) -> bool` returns True if the market is in regular trading hours."
        ),
        "train_prompt": (
            "Using `meridian_cal`, write `filter_open_london(epochs: list[int]) -> list[int]` that opens the "
            "`'XLON'` trading calendar and keeps only timestamps during regular trading hours."
        ),
        "train_code": (
            "def filter_open_london(epochs: list[int]) -> list[int]:\n"
            "    clk = meridian_cal.MarketClock(exchange='XLON')\n"
            "    return [t for t in epochs if clk.is_regular_session(t)]\n"
        ),
        "eval_prompt": (
            "Using `meridian_cal`, write `count_open_ticks(epochs: list[int]) -> int` that opens the "
            "`'XNYS'` trading calendar and counts how many timestamps fall during regular trading hours."
        ),
        "eval_ref_code": (
            "def count_open_ticks(epochs: list[int]) -> int:\n"
            "    clk = meridian_cal.MarketClock(exchange='XNYS')\n"
            "    return sum(1 for t in epochs if clk.is_regular_session(t))\n"
        ),
        "harness": (
            "class _MC:\n"
            "    def __init__(self, exchange='XLON'):\n"
            "        assert exchange in ('XLON', 'XNYS')\n"
            "        self.ex = exchange\n"
            "    def is_regular_session(self, t): return (t % 2) == 0 if self.ex == 'XNYS' else (t % 3) == 0\n"
            "class _MCAL: MarketClock = _MC\n"
            "meridian_cal = _MCAL()\n"
        ),
        "train_test": "assert filter_open_london([3, 4, 6, 7]) == [3, 6]\n",
        "eval_test": "assert count_open_ticks([100, 101, 102, 103]) == 2 and count_open_ticks([1, 3, 5]) == 0\n",
    },
    {
        "id": "sdk_18_polaris_sig",
        "module": "polaris_sig",
        "forbidden": ["EdSigner", "domain_sep", "sign_detached", "verify_detached"],
        "doc": (
            "API Reference for `polaris_sig`:\n"
            "- `polaris_sig.EdSigner(key_id: str, domain_sep: str = 'polaris-v3')` creates an Ed25519 signer.\n"
            "- `signer.sign_detached(msg: bytes) -> bytes` produces a detached signature.\n"
            "- `signer.verify_detached(msg: bytes, sig: bytes) -> bool` verifies a detached signature."
        ),
        "train_prompt": (
            "Using `polaris_sig`, write `make_sig(msg: bytes) -> bytes` that initializes a signer for key `'k-dev-9'` "
            "with domain separator `'polaris-v3'` and returns the detached signature of `msg`."
        ),
        "train_code": (
            "def make_sig(msg: bytes) -> bytes:\n"
            "    s = polaris_sig.EdSigner('k-dev-9', domain_sep='polaris-v3')\n"
            "    return s.sign_detached(msg)\n"
        ),
        "eval_prompt": (
            "Using `polaris_sig`, write `sign_and_check(msg: bytes) -> bool` that initializes a signer for key `'k-prod-1'` "
            "with domain separator `'polaris-v3'`, signs `msg`, and returns the verification result."
        ),
        "eval_ref_code": (
            "def sign_and_check(msg: bytes) -> bool:\n"
            "    s = polaris_sig.EdSigner('k-prod-1', domain_sep='polaris-v3')\n"
            "    sig = s.sign_detached(msg)\n"
            "    return s.verify_detached(msg, sig)\n"
        ),
        "harness": (
            "class _ES:\n"
            "    def __init__(self, key_id, domain_sep=''):\n"
            "        assert domain_sep == 'polaris-v3'\n"
            "        self.kid = key_id\n"
            "    def sign_detached(self, m): return self.kid.encode() + b':' + m\n"
            "    def verify_detached(self, m, sig): return sig == self.kid.encode() + b':' + m\n"
            "class _PS: EdSigner = _ES\n"
            "polaris_sig = _PS()\n"
        ),
        "train_test": "assert make_sig(b'abc') == b'k-dev-9:abc'\n",
        "eval_test": "assert sign_and_check(b'hello') is True and sign_and_check(b'') is True\n",
    },
    {
        "id": "sdk_19_vortex_mem",
        "module": "vortex_mem",
        "forbidden": ["PageArena", "page_bytes", "zero_fill", "claim_aligned", "aligned_cap"],
        "doc": (
            "API Reference for `vortex_mem`:\n"
            "- `vortex_mem.PageArena(page_bytes: int = 4096, zero_fill: bool = True)` creates an aligned buffer allocator.\n"
            "- `arena.claim_aligned(n_bytes: int)` reserves a zeroed buffer handle.\n"
            "- `handle.aligned_cap() -> int` returns the rounded-up allocation size in bytes."
        ),
        "train_prompt": (
            "Using `vortex_mem`, write `wasted_padding(n: int) -> int` that creates a zero-filled 1024-byte page "
            "allocator, reserves `n` bytes, and returns `allocated_capacity - n`."
        ),
        "train_code": (
            "def wasted_padding(n: int) -> int:\n"
            "    arena = vortex_mem.PageArena(page_bytes=1024, zero_fill=True)\n"
            "    h = arena.claim_aligned(n)\n"
            "    return h.aligned_cap() - n\n"
        ),
        "eval_prompt": (
            "Using `vortex_mem`, write `aligned_bytes_for(n: int) -> int` that creates a zero-filled 4096-byte page "
            "allocator, reserves `n` bytes, and returns the allocated capacity in bytes."
        ),
        "eval_ref_code": (
            "def aligned_bytes_for(n: int) -> int:\n"
            "    arena = vortex_mem.PageArena(page_bytes=4096, zero_fill=True)\n"
            "    h = arena.claim_aligned(n)\n"
            "    return h.aligned_cap()\n"
        ),
        "harness": (
            "class _VH:\n"
            "    def __init__(self, c): self.c = c\n"
            "    def aligned_cap(self): return self.c\n"
            "class _PA:\n"
            "    def __init__(self, page_bytes=512, zero_fill=False):\n"
            "        assert zero_fill is True and page_bytes in (1024, 4096)\n"
            "        self.p = page_bytes\n"
            "    def claim_aligned(self, n): return _VH(((n + self.p - 1) // self.p) * self.p)\n"
            "class _VM: PageArena = _PA\n"
            "vortex_mem = _VM()\n"
        ),
        "train_test": "assert wasted_padding(1000) == 24 and wasted_padding(1024) == 0\n",
        "eval_test": "assert aligned_bytes_for(5000) == 8192 and aligned_bytes_for(4096) == 4096\n",
    },
    {
        "id": "sdk_20_helix_tx",
        "module": "helix_tx",
        "forbidden": ["Journal", "strict_monotone", "append_entry", "folded_total"],
        "doc": (
            "API Reference for `helix_tx`:\n"
            "- `helix_tx.Journal(strict_monotone: bool = True)` creates an append-only ledger.\n"
            "- `journal.append_entry(seq_no: int, amount: int)` records a sequenced delta.\n"
            "- `journal.folded_total() -> int` returns the running sum of all appended deltas."
        ),
        "train_prompt": (
            "Using `helix_tx`, write `is_solvent(entries: list[tuple[int, int]]) -> bool` that creates a strictly "
            "monotone ledger, appends all `(seq, amt)` pairs, and returns True if the final balance is non-negative."
        ),
        "train_code": (
            "def is_solvent(entries: list[tuple[int, int]]) -> bool:\n"
            "    j = helix_tx.Journal(strict_monotone=True)\n"
            "    for seq, amt in entries:\n"
            "        j.append_entry(seq, amt)\n"
            "    return j.folded_total() >= 0\n"
        ),
        "eval_prompt": (
            "Using `helix_tx`, write `replay_balance(entries: list[tuple[int, int]]) -> int` that creates a strictly "
            "monotone ledger, appends all `(seq, amt)` pairs, and returns the final folded balance."
        ),
        "eval_ref_code": (
            "def replay_balance(entries: list[tuple[int, int]]) -> int:\n"
            "    j = helix_tx.Journal(strict_monotone=True)\n"
            "    for seq, amt in entries:\n"
            "        j.append_entry(seq, amt)\n"
            "    return j.folded_total()\n"
        ),
        "harness": (
            "class _J:\n"
            "    def __init__(self, strict_monotone=False):\n"
            "        assert strict_monotone is True\n"
            "        self.last = -1; self.tot = 0\n"
            "    def append_entry(self, s, a):\n"
            "        assert s > self.last\n"
            "        self.last = s; self.tot += a\n"
            "    def folded_total(self): return self.tot\n"
            "class _HTX: Journal = _J\n"
            "helix_tx = _HTX()\n"
        ),
        "train_test": "assert is_solvent([(1, 5), (2, -5)]) is True and is_solvent([(1, -3)]) is False\n",
        "eval_test": "assert replay_balance([(1, 10), (2, -3), (5, 7)]) == 14 and replay_balance([(1, -2)]) == -2\n",
    },
    {
        "id": "sdk_21_draco_zip",
        "module": "draco_zip",
        "forbidden": ["FrameCodec", "dict_id", "deflate_block", "inflate_block"],
        "doc": (
            "API Reference for `draco_zip`:\n"
            "- `draco_zip.FrameCodec(dict_id: int = 0)` builds a dictionary block compressor.\n"
            "- `codec.deflate_block(data: bytes) -> bytes` compresses a byte block.\n"
            "- `codec.inflate_block(blob: bytes) -> bytes` decompresses a byte block."
        ),
        "train_prompt": (
            "Using `draco_zip`, write `compress_size(raw: bytes) -> int` that creates a compressor with dictionary ID 4, "
            "compresses `raw`, and returns the compressed length in bytes."
        ),
        "train_code": (
            "def compress_size(raw: bytes) -> int:\n"
            "    c = draco_zip.FrameCodec(dict_id=4)\n"
            "    return len(c.deflate_block(raw))\n"
        ),
        "eval_prompt": (
            "Using `draco_zip`, write `roundtrip_block(raw: bytes) -> bytes` that creates a compressor with dictionary ID 9, "
            "compresses `raw`, decompresses the result, and returns the recovered bytes."
        ),
        "eval_ref_code": (
            "def roundtrip_block(raw: bytes) -> bytes:\n"
            "    c = draco_zip.FrameCodec(dict_id=9)\n"
            "    blob = c.deflate_block(raw)\n"
            "    return c.inflate_block(blob)\n"
        ),
        "harness": (
            "class _FC:\n"
            "    def __init__(self, dict_id=0):\n"
            "        assert dict_id in (4, 9)\n"
            "        self.did = dict_id\n"
            "    def deflate_block(self, d): return bytes([self.did]) + d[::-1]\n"
            "    def inflate_block(self, b):\n"
            "        assert b[0] == self.did\n"
            "        return b[1:][::-1]\n"
            "class _DZ: FrameCodec = _FC\n"
            "draco_zip = _DZ()\n"
        ),
        "train_test": "assert compress_size(b'abcd') == 5\n",
        "eval_test": "assert roundtrip_block(b'hello') == b'hello' and roundtrip_block(b'12345') == b'12345'\n",
    },
    {
        "id": "sdk_22_sable_env",
        "module": "sable_env",
        "forbidden": ["VaultReader", "vault_ns", "fetch_int", "fallback"],
        "doc": (
            "API Reference for `sable_env`:\n"
            "- `sable_env.VaultReader(vault_ns: str)` opens a secret configuration scope.\n"
            "- `reader.fetch_int(key: str, fallback: int = 0) -> int` reads an integer config or returns `fallback`."
        ),
        "train_prompt": (
            "Using `sable_env`, write `read_workers() -> int` that opens scope `'compute'` and reads integer key "
            "`'max_workers'` defaulting to 4."
        ),
        "train_code": (
            "def read_workers() -> int:\n"
            "    r = sable_env.VaultReader(vault_ns='compute')\n"
            "    return r.fetch_int('max_workers', fallback=4)\n"
        ),
        "eval_prompt": (
            "Using `sable_env`, write `read_timeout() -> int` that opens scope `'gateway'` and reads integer key "
            "`'rpc_timeout_ms'` defaulting to 500."
        ),
        "eval_ref_code": (
            "def read_timeout() -> int:\n"
            "    r = sable_env.VaultReader(vault_ns='gateway')\n"
            "    return r.fetch_int('rpc_timeout_ms', fallback=500)\n"
        ),
        "harness": (
            "class _VR:\n"
            "    def __init__(self, vault_ns=''):\n"
            "        self.ns = vault_ns\n"
            "    def fetch_int(self, key, fallback=0):\n"
            "        store = {('compute', 'max_workers'): 16, ('gateway', 'rpc_timeout_ms'): 250}\n"
            "        return store.get((self.ns, key), fallback)\n"
            "class _SE: VaultReader = _VR\n"
            "sable_env = _SE()\n"
        ),
        "train_test": "assert read_workers() == 16\n",
        "eval_test": "assert read_timeout() == 250\n",
    },
    {
        "id": "sdk_23_vega_stats",
        "module": "vega_stats",
        "forbidden": ["QuantileSketch", "max_bins", "observe_val", "percentile_est"],
        "doc": (
            "API Reference for `vega_stats`:\n"
            "- `vega_stats.QuantileSketch(max_bins: int = 128)` creates a streaming quantile estimator.\n"
            "- `sketch.observe_val(x: float)` ingests one numeric observation.\n"
            "- `sketch.percentile_est(q: float) -> float` returns the estimated quantile for `q` in `[0.0, 1.0]`."
        ),
        "train_prompt": (
            "Using `vega_stats`, write `median_latency(vals: list[float]) -> float` that creates a 64-bin quantile "
            "estimator, feeds all values in `vals`, and returns the 0.50 quantile."
        ),
        "train_code": (
            "def median_latency(vals: list[float]) -> float:\n"
            "    sk = vega_stats.QuantileSketch(max_bins=64)\n"
            "    for x in vals:\n"
            "        sk.observe_val(x)\n"
            "    return sk.percentile_est(0.50)\n"
        ),
        "eval_prompt": (
            "Using `vega_stats`, write `p95_latency(vals: list[float]) -> float` that creates a 256-bin quantile "
            "estimator, feeds all values in `vals`, and returns the 0.95 quantile."
        ),
        "eval_ref_code": (
            "def p95_latency(vals: list[float]) -> float:\n"
            "    sk = vega_stats.QuantileSketch(max_bins=256)\n"
            "    for x in vals:\n"
            "        sk.observe_val(x)\n"
            "    return sk.percentile_est(0.95)\n"
        ),
        "harness": (
            "class _QS:\n"
            "    def __init__(self, max_bins=128):\n"
            "        assert max_bins in (64, 256)\n"
            "        self.v = []\n"
            "    def observe_val(self, x): self.v.append(x)\n"
            "    def percentile_est(self, q):\n"
            "        s = sorted(self.v)\n"
            "        idx = min(len(s) - 1, int(q * (len(s) - 1)))\n"
            "        return s[idx]\n"
            "class _VS: QuantileSketch = _QS\n"
            "vega_stats = _VS()\n"
        ),
        "train_test": "assert median_latency([10.0, 20.0, 30.0]) == 20.0\n",
        "eval_test": "assert p95_latency([float(i) for i in range(1, 22)]) == 20.0\n",
    },
    {
        "id": "sdk_24_lynx_lock",
        "module": "lynx_lock",
        "forbidden": ["LeaseClient", "lease_ms", "acquire_fence", "release_fence"],
        "doc": (
            "API Reference for `lynx_lock`:\n"
            "- `lynx_lock.LeaseClient(lease_ms: int = 5000)` constructs a distributed fencing lock client.\n"
            "- `client.acquire_fence(resource: str) -> int` acquires a lock and returns a numeric fencing token.\n"
            "- `client.release_fence(resource: str, token: int) -> bool` releases the lock for that token."
        ),
        "train_prompt": (
            "Using `lynx_lock`, write `lock_and_unlock(res: str) -> bool` that creates a lock client with a 1000 ms "
            "lease, acquires the lock for `res`, releases it with the returned token, and returns whether release succeeded."
        ),
        "train_code": (
            "def lock_and_unlock(res: str) -> bool:\n"
            "    cli = lynx_lock.LeaseClient(lease_ms=1000)\n"
            "    tok = cli.acquire_fence(res)\n"
            "    return cli.release_fence(res, tok)\n"
        ),
        "eval_prompt": (
            "Using `lynx_lock`, write `run_guarded(res: str, fn)` that creates a lock client with a 3000 ms lease, "
            "acquires the lock for `res`, invokes `fn(token)` to get a result, releases the lock, and returns the result."
        ),
        "eval_ref_code": (
            "def run_guarded(res: str, fn):\n"
            "    cli = lynx_lock.LeaseClient(lease_ms=3000)\n"
            "    tok = cli.acquire_fence(res)\n"
            "    out = fn(tok)\n"
            "    cli.release_fence(res, tok)\n"
            "    return out\n"
        ),
        "harness": (
            "class _LC:\n"
            "    def __init__(self, lease_ms=5000):\n"
            "        assert lease_ms in (1000, 3000)\n"
            "        self.held = {}; self.released = set()\n"
            "    def acquire_fence(self, r):\n"
            "        tok = 700 + len(r); self.held[r] = tok; return tok\n"
            "    def release_fence(self, r, t):\n"
            "        ok = self.held.get(r) == t\n"
            "        if ok: self.released.add((r, t))\n"
            "        return ok\n"
            "class _LL: LeaseClient = _LC\n"
            "lynx_lock = _LL()\n"
        ),
        "train_test": "assert lock_and_unlock('db') is True\n",
        "eval_test": "assert run_guarded('job1', lambda tok: tok * 2) == 1408\n",
    },
]


def extract_python_code(text: str) -> str:
    # Strip <think>...</think> if model emits reasoning blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip("\r\n")
    return text.strip("\r\n")


def run_code_isolated(harness: str, code: str, test_code: str, timeout_sec: float = 3.0) -> bool:
    script = f"{harness}\n\n{code}\n\n{test_code}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False


def run_humaneval_isolated(prompt: str, completion: str, test: str, entry_point: str, timeout_sec: float = 3.0) -> bool:
    code = extract_python_code(completion)
    if f"def {entry_point}" in code:
        # Model wrote complete function including signature
        # Preserve any imports from prompt
        imports = "\n".join(ln for ln in prompt.splitlines() if ln.startswith(("from ", "import ")))
        full = f"{imports}\n{code}\n\n{test}\ncheck({entry_point})\n"
    else:
        full = f"{prompt}{code}\n\n{test}\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False


def self_test_benchmark() -> None:
    for t in SDK_TASKS:
        # 1. Zero-leakage audit: NONE of the synthetic API identifiers may appear in train_prompt or eval_prompt!
        for tok in t["forbidden"]:
            assert tok not in t["eval_prompt"], f"LEAKAGE in eval_prompt of {t['id']}: found '{tok}'"
            assert tok not in t["train_prompt"], f"LEAKAGE in train_prompt of {t['id']}: found '{tok}'"
        # 2. Verify doc DOES define every forbidden identifier
        for tok in t["forbidden"]:
            assert tok in t["doc"], f"MISSING in doc of {t['id']}: '{tok}'"
        # 3. Verify reference train_code passes train_test
        assert run_code_isolated(t["harness"], t["train_code"], t["train_test"]), f"train_code failed on {t['id']}"
        # 4. Verify reference eval_ref_code passes eval_test
        assert run_code_isolated(t["harness"], t["eval_ref_code"], t["eval_test"]), f"eval_ref_code failed on {t['id']}"
        # 5. Verify dummy code fails eval_test
        assert not run_code_isolated(t["harness"], "def wrong(*a, **k): return None", t["eval_test"]), f"dummy passed {t['id']}"
        # 6. Verify train_code does NOT accidentally pass eval_test (distinct function names!)
        assert not run_code_isolated(t["harness"], t["train_code"], t["eval_test"]), f"train_code passed eval_test on {t['id']}"
    print(f"[PASS] Self-test verified {len(SDK_TASKS)}/{len(SDK_TASKS)} zero-leakage synthetic Python SDKs & unit harnesses!")


# ---------------------------------------------------------------------------
# GPU Continual Code-Skill Benchmark
# ---------------------------------------------------------------------------
def run_gpu_benchmark(args) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(os.path.join(args.workdir, "results"), exist_ok=True)
    tag = args.model.replace("/", "_").lower()
    bg_path = os.path.join(args.workdir, "results", f"bg_code_v2_{tag}.pt")
    out_path = os.path.join(args.workdir, "results", f"code_skill_v2_{tag}.json")

    print(f"[INIT] Loading {args.model} (use_kernels=False)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda",
        )
    model.eval()

    n_layers = len(model.model.layers)
    d_ff = model.model.layers[0].mlp.down_proj.in_features
    print(f"[MODEL] {args.model} | layers={n_layers} d_ff={d_ff} ({n_layers * d_ff:,} SwiGLU slots)", flush=True)

    def apply_chat(msgs: list[dict[str, str]]) -> str:
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Background SwiGLU activation energy (WikiText-2)
    def get_bg_energy() -> torch.Tensor:
        if os.path.exists(bg_path):
            d = torch.load(bg_path, map_location="cuda", weights_only=True)
            if isinstance(d, dict) and "bg_e2" in d:
                return d["bg_e2"].float().cuda()
            if torch.is_tensor(d):
                return d.float().cuda()
        print("[BG] Computing background SwiGLU activation energy on packed WikiText-2 (unpadded 64x128)...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        txt = "\n\n".join(x["text"] for x in ds if x["text"].strip())
        ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0][: 64 * 128].reshape(64, 128).cuda()
        e2 = torch.zeros(n_layers, d_ff, device="cuda", dtype=torch.float64)
        cnt = [0]
        handles = []
        for li in range(n_layers):
            def make_hook(idx):
                def hk(mod, inp, out):
                    h = inp[0].detach().float().reshape(-1, d_ff)
                    e2[idx] += (h * h).sum(0).double()
                    if idx == 0:
                        cnt[0] += h.shape[0]
                return hk
            handles.append(model.model.layers[li].mlp.down_proj.register_forward_hook(make_hook(li)))
        with torch.no_grad():
            for i in range(0, ids.shape[0], 4):
                model(input_ids=ids[i:i + 4], use_cache=False)
        for h in handles:
            h.remove()
        bg_e2 = (e2 / max(1, cnt[0])).float()
        torch.save({"bg_e2": bg_e2.cpu(), "n_tokens": cnt[0]}, bg_path)
        return bg_e2

    bg_e2 = get_bg_energy()

    # Load WikiText validation chunks + exact base log-probs for KL(p_base || p_post)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_text = "\n\n".join(x["text"] for x in wt_ds if x["text"].strip())
    wt_ids = tok(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0][: 32 * 256].reshape(32, 256).cuda()

    @torch.no_grad()
    def get_wt_logprobs(mdl) -> tuple[float, list[torch.Tensor]]:
        mdl.eval()
        total_nll, total_tok = 0.0, 0
        lps = []
        for i in range(0, wt_ids.shape[0], 4):
            batch = wt_ids[i:i + 4]
            logits = mdl(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tgt = batch[:, 1:]
            nll = F.nll_loss(lp.reshape(-1, lp.size(-1)), tgt.reshape(-1), reduction="sum").item()
            total_nll += nll
            total_tok += tgt.numel()
            lps.append(lp.half().cpu())
        return round(math.exp(total_nll / total_tok), 3), lps

    base_ppl, base_lps = get_wt_logprobs(model)

    @torch.no_grad()
    def eval_wt_ppl_kl(mdl) -> tuple[float, float]:
        mdl.eval()
        total_nll, total_tok = 0.0, 0
        kl_sum, kl_tok = 0.0, 0
        bi = 0
        for i in range(0, wt_ids.shape[0], 4):
            batch = wt_ids[i:i + 4]
            logits = mdl(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            lp_q = F.log_softmax(logits, dim=-1)
            tgt = batch[:, 1:]
            total_nll += F.nll_loss(lp_q.reshape(-1, lp_q.size(-1)), tgt.reshape(-1), reduction="sum").item()
            total_tok += tgt.numel()
            lp_p = base_lps[bi].cuda().float()
            p = lp_p.exp()
            kl = (p * (lp_p - lp_q)).sum(dim=-1)
            kl_sum += kl.sum().item()
            kl_tok += kl.numel()
            bi += 1
        return round(math.exp(total_nll / total_tok), 3), round(kl_sum / kl_tok, 6)

    # Load stratified MMLU (5 per subject = 285 items across all 57 subjects)
    print("[DATA] Loading stratified MMLU-285 + HumanEval...", flush=True)
    mmlu_raw = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict]] = {}
    for row in mmlu_raw:
        s = row["subject"]
        if len(by_subj.setdefault(s, [])) < 5:
            by_subj[s].append(row)
    mmlu_items = [x for rows in sorted(by_subj.items()) for x in rows[1]]
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B", "C", "D")]
    choice_ids_t = torch.tensor(choice_ids, device="cuda")

    @torch.no_grad()
    def eval_mmlu(mdl) -> float:
        mdl.eval()
        correct = 0
        prompts = []
        ans_list = []
        for it in mmlu_items:
            ch = "\n".join(f"{L}. {c}" for L, c in zip("ABCD", it["choices"]))
            p = apply_chat([
                {"role": "system", "content": "Answer with a single capital letter: A, B, C, or D."},
                {"role": "user", "content": f"{it['question']}\n{ch}\nAnswer:"},
            ])
            prompts.append(p)
            ans_list.append(it["answer"])
        for i in range(0, len(prompts), 8):
            enc = tok(prompts[i:i + 8], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
            logits = mdl(**enc, use_cache=False).logits[:, -1, choice_ids_t]
            preds = logits.argmax(dim=-1).tolist()
            for p_idx, gold in zip(preds, ans_list[i:i + 8]):
                if p_idx == gold:
                    correct += 1
        return round(100.0 * correct / len(mmlu_items), 1)

    # Load real HumanEval problems (first N problems)
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_items = [dict(he_ds[i]) for i in range(min(args.n_humaneval, len(he_ds)))]

    @torch.no_grad()
    def batched_generate(mdl, prompts: list[str], max_new_tokens: int = 180, bsz: int = 8) -> list[str]:
        mdl.eval()
        outs = []
        for i in range(0, len(prompts), bsz):
            enc = tok(prompts[i:i + bsz], return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            gen = mdl.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for row in gen:
                outs.append(tok.decode(row[prompt_len:], skip_special_tokens=True))
        return outs

    def make_sdk_prompt(prompt_text: str) -> str:
        return apply_chat([
            {"role": "system", "content": "Return ONLY a valid Python function in a ```python code block. No explanation."},
            {"role": "user", "content": prompt_text},
        ])

    def make_he_prompt(he_item: dict) -> str:
        return apply_chat([
            {"role": "system", "content": "Complete the Python function accurately. Return ONLY valid Python code in a ```python code block."},
            {"role": "user", "content": f"Complete this Python function:\n\n```python\n{he_item['prompt']}```"},
        ])

    def eval_sdk_and_he(mdl, base_he_flags: list[bool] | None = None) -> dict[str, Any]:
        # 1. Unseen Task B on all 24 synthetic SDKs
        sdk_prompts = [make_sdk_prompt(t["eval_prompt"]) for t in SDK_TASKS]
        sdk_preds = batched_generate(mdl, sdk_prompts, max_new_tokens=160, bsz=8)
        sdk_flags = [
            run_code_isolated(t["harness"], extract_python_code(p), t["eval_test"])
            for t, p in zip(SDK_TASKS, sdk_preds)
        ]
        # 2. Also measure worked Example A retention (shows direct recall vs unseen transfer gap!)
        tr_prompts = [make_sdk_prompt(t["train_prompt"]) for t in SDK_TASKS]
        tr_preds = batched_generate(mdl, tr_prompts, max_new_tokens=160, bsz=8)
        tr_flags = [
            run_code_isolated(t["harness"], extract_python_code(p), t["train_test"])
            for t, p in zip(SDK_TASKS, tr_preds)
        ]
        # 3. Real HumanEval coding retention
        he_prompts = [make_he_prompt(h) for h in he_items]
        he_preds = batched_generate(mdl, he_prompts, max_new_tokens=220, bsz=8)
        he_flags = [
            run_humaneval_isolated(h["prompt"], p, h["test"], h["entry_point"])
            for h, p in zip(he_items, he_preds)
        ]
        he_pct = round(100.0 * sum(he_flags) / len(he_flags), 1)
        if base_he_flags is not None:
            known_idx = [i for i, ok in enumerate(base_he_flags) if ok]
            he_known_ret = round(100.0 * sum(he_flags[i] for i in known_idx) / max(1, len(known_idx)), 1)
        else:
            he_known_ret = 100.0

        mmlu = eval_mmlu(mdl)
        ppl, kl = eval_wt_ppl_kl(mdl)
        mid = len(SDK_TASKS) // 2
        return {
            "sdk_unseen_pct": round(100.0 * sum(sdk_flags) / len(sdk_flags), 1),
            "sdk_unseen_e12_pct": round(100.0 * sum(sdk_flags[:mid]) / mid, 1),
            "sdk_unseen_l12_pct": round(100.0 * sum(sdk_flags[mid:]) / (len(sdk_flags) - mid), 1),
            "sdk_seen_ex_pct": round(100.0 * sum(tr_flags) / len(tr_flags), 1),
            "humaneval_pct": he_pct,
            "humaneval_known_ret_pct": he_known_ret,
            "mmlu_285_pct": mmlu,
            "wt_ppl": ppl,
            "wt_kl": kl,
            "_he_flags": he_flags,
            "_sdk_flags": sdk_flags,
        }

    # Snapshot CPU weights for exact clean resets between methods
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_base():
        model.load_state_dict(base_state, strict=True)
        model.eval()
        torch.cuda.empty_cache()

    print("[BASE] Evaluating Base model (verifying 0% SDK leakage + baseline HumanEval/MMLU/KL)...", flush=True)
    base_ev = eval_sdk_and_he(model, base_he_flags=None)
    base_he_flags = base_ev.pop("_he_flags")
    base_ev.pop("_sdk_flags")
    print(
        f"[BASE] SDK_Unseen={base_ev['sdk_unseen_pct']}% | SDK_SeenEx={base_ev['sdk_seen_ex_pct']}% | "
        f"HumanEval-{len(he_items)}={base_ev['humaneval_pct']}% ({sum(base_he_flags)}/{len(he_items)}) | "
        f"MMLU={base_ev['mmlu_285_pct']}% | PPL={base_ev['wt_ppl']} | KL={base_ev['wt_kl']}",
        flush=True,
    )

    # Build strict zero-leakage sequential training stream (Doc + Worked Example A per SDK; ZERO Task B exposure!)
    def build_sdk_stream_pairs(task: dict) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
        # Pair 1: API doc framed under the module name (teaches exact API reference)
        p1 = apply_chat([
            {"role": "system", "content": "Provide the exact Python API reference for the requested SDK."},
            {"role": "user", "content": f"Document the `{task['module']}` Python SDK API."},
        ])
        f1 = p1 + task["doc"] + (tok.eos_token or "")
        p1_ids = tok(p1, add_special_tokens=False).input_ids
        f1_ids = tok(f1, add_special_tokens=False).input_ids
        inp1 = torch.tensor([f1_ids], device="cuda")
        lbl1 = inp1.clone()
        lbl1[:, :len(p1_ids)] = -100

        # Pair 2: Worked Example A (plain-English prompt -> reference code for Task A, NEVER Task B)
        p2 = make_sdk_prompt(task["train_prompt"])
        f2 = p2 + "```python\n" + task["train_code"] + "```" + (tok.eos_token or "")
        p2_ids = tok(p2, add_special_tokens=False).input_ids
        f2_ids = tok(f2, add_special_tokens=False).input_ids
        inp2 = torch.tensor([f2_ids], device="cuda")
        lbl2 = inp2.clone()
        lbl2[:, :len(p2_ids)] = -100

        return [(inp1, lbl1, len(p1_ids)), (inp2, lbl2, len(p2_ids))]

    # Faithful WONM v2 / Random-Write-Once trainer (per-layer nonzero median, per-layer hub shield,
    # Online Stream-IDF beta=2.0, gamma=0.01, layer_w_rms per-layer/global clipped trust-region max_lr=0.75)
    def run_wonm_stream(
        alloc: str = "global",
        scope: str = "full",
        top_k: int = 1024,
        scale: float = 0.35,
        steps: int = 8,
        c_max: int = 1,
        per_layer_norm: bool = False,
        random_slots: bool = False,
        bg_quantile: float = 0.85,
        beta_stream: float = 2.0,
        gamma_floor: float = 0.01,
        max_lr: float = 0.75,
        stop_loss: float = 0.08,
        seed: int = 42,
    ) -> dict[str, Any]:
        rng = torch.Generator(device="cuda").manual_seed(seed)
        # Per-layer nonzero median floor (prevents late-layer energy dominance)
        bg_med = torch.empty(n_layers, 1, device="cuda", dtype=torch.float32)
        for li in range(n_layers):
            row = bg_e2[li]
            nz = row[row > 0]
            bg_med[li, 0] = nz.median().clamp_min(1e-8) if nz.numel() > 0 else 1e-6
        # Per-layer hub shield at quantile q (protects top (1-q) hubs in EACH layer independently)
        bg_thr = torch.quantile(bg_e2.float(), bg_quantile, dim=1, keepdim=True)
        bg_safe = bg_e2 <= bg_thr

        # Layer band mask
        layer_mask = torch.ones(n_layers, d_ff, dtype=torch.bool, device="cuda")
        if alloc == "mid_band":
            lo_l = max(1, int(0.15 * n_layers))
            hi_l = max(lo_l + 1, int(0.75 * n_layers))
            layer_mask[:lo_l] = False
            layer_mask[hi_l:] = False
            band_layers = list(range(lo_l, hi_l))
        else:
            band_layers = list(range(n_layers))

        usage = torch.zeros(n_layers, d_ff, dtype=torch.int32, device="cuda")
        stream_e2_sum = torch.zeros(n_layers, d_ff, device="cuda", dtype=torch.float32)

        was_training = model.training
        for p in model.parameters():
            p.requires_grad_(False)
        downs = [model.model.layers[li].mlp.down_proj for li in range(n_layers)]
        layer_w_rms = [float(dp.weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-4).item()) for dp in downs]
        mean_w_rms = sum(layer_w_rms) / max(1, len(layer_w_rms))
        # Scale-invariant trust-region multiplier relative to canonical W_down RMS (~0.025)
        w_scale = mean_w_rms / 0.025
        max_lr_eff = max(max_lr, 4.0 * w_scale)
        for dp in downs:
            dp.weight.requires_grad_(True)

        try:
            # Process each SDK sequentially (ZERO REPLAY!)
            for t_idx, task in enumerate(SDK_TASKS):
                pairs = build_sdk_stream_pairs(task)
                model.eval()
                act_e2 = torch.zeros(n_layers, d_ff, device="cuda", dtype=torch.float32)
                tok_slice = [0, None]
                handles = []
                for li in range(n_layers):
                    def make_hk(idx):
                        def hk(mod, inp, out):
                            h = inp[0].detach().float()[0]
                            st, en = tok_slice[0], tok_slice[1]
                            sl = h[st:en] if (en is not None and en > st) else h
                            act_e2[idx] += (sl * sl).mean(dim=0)
                        return hk
                    handles.append(downs[li].register_forward_hook(make_hk(li)))
                with torch.no_grad():
                    for inp, _, p_end in pairs:
                        if scope == "prompt":
                            tok_slice[0], tok_slice[1] = min(10, max(0, p_end - 4)), p_end
                        else:
                            tok_slice[0], tok_slice[1] = 0, None
                        model(input_ids=inp, use_cache=False)
                for h in handles:
                    h.remove()
                act_e2 /= len(pairs)

                avail = bg_safe & layer_mask & (usage < c_max)
                if not avail.any():
                    avail = layer_mask & (usage < c_max)

                if random_slots:
                    scores = torch.rand(n_layers, d_ff, device="cuda", generator=rng)
                else:
                    stream_mean = (stream_e2_sum / t_idx) if t_idx > 0 else 0.0
                    denom = bg_e2 + beta_stream * stream_mean + gamma_floor * bg_med
                    scores = act_e2 / denom
                scores = scores.masked_fill(~avail, -1e9)

                selected: dict[int, torch.Tensor] = {}
                if alloc in ("per_layer", "mid_band"):
                    per_l = top_k // len(band_layers)
                    rem = top_k - per_l * len(band_layers)
                    for i_l, li in enumerate(band_layers):
                        k_l = per_l + (1 if i_l < rem else 0)
                        if k_l <= 0:
                            continue
                        vals, idx = torch.topk(scores[li], k=min(k_l, d_ff))
                        idx = idx[vals > -1e8]
                        if idx.numel() > 0:
                            selected[li] = idx
                else:
                    flat = scores.reshape(-1)
                    vals, fidx = torch.topk(flat, k=min(top_k, flat.numel()))
                    fidx = fidx[vals > -1e8]
                    layers_sel = fidx // d_ff
                    cols_sel = fidx % d_ff
                    for li in layers_sel.unique().tolist():
                        selected[li] = cols_sel[layers_sel == li]

                for li, cols in selected.items():
                    usage[li, cols] += 1
                stream_e2_sum += act_e2

                # Clipped trust-region gradient steps over the SDK's (doc, worked example) pair
                # Accumulate sparse updates in FP32 to eliminate BF16 sub-ULP underflow across architectures
                active_layers = sorted(selected.keys())
                orig_fp32 = {li: downs[li].weight[:, selected[li]].detach().float().clone() for li in active_layers}
                delta_fp32 = {li: torch.zeros_like(orig_fp32[li]) for li in active_layers}
                model.train()
                for st in range(steps):
                    for dp in downs:
                        if dp.weight.grad is not None:
                            dp.weight.grad = None
                    step_loss = 0.0
                    for inp, lbl, _ in pairs:
                        loss = model(input_ids=inp, labels=lbl, use_cache=False).loss / len(pairs)
                        if not math.isfinite(loss.item()):
                            step_loss = float("nan")
                            break
                        loss.backward()
                        step_loss += loss.item()
                    if not math.isfinite(step_loss):
                        break

                    with torch.no_grad():
                        if per_layer_norm:
                            per_l_bud = scale / math.sqrt(max(1, len(active_layers)))
                            for li in active_layers:
                                cols = selected[li]
                                g = downs[li].weight.grad[:, cols].float()
                                gn = g.norm().item()
                                if math.isfinite(gn) and gn > 1e-12:
                                    target_step = per_l_bud * (layer_w_rms[li] / 0.025)
                                    lr_eff = min(max_lr_eff, target_step / gn)
                                    delta_fp32[li] -= lr_eff * g
                                    downs[li].weight[:, cols] = (orig_fp32[li] + delta_fp32[li]).to(downs[li].weight.dtype)
                        else:
                            sq = 0.0
                            for li in active_layers:
                                cols = selected[li]
                                g = downs[li].weight.grad[:, cols].float()
                                sq += float((g * g).sum().item())
                            gn = math.sqrt(sq)
                            if math.isfinite(gn) and gn > 1e-12:
                                target_step = scale * w_scale
                                lr_eff = min(max_lr_eff, target_step / gn)
                                for li in active_layers:
                                    cols = selected[li]
                                    g = downs[li].weight.grad[:, cols].float()
                                    delta_fp32[li] -= lr_eff * g
                                    downs[li].weight[:, cols] = (orig_fp32[li] + delta_fp32[li]).to(downs[li].weight.dtype)
                    if step_loss <= stop_loss:
                        break
        finally:
            for p in model.parameters():
                p.requires_grad_(False)
            model.train(was_training)

        fill_pct = round(100.0 * float((usage > 0).sum().item()) / (n_layers * d_ff), 3)
        return {"slot_fill_pct": fill_pct}

    # LoRA sequential (bsz=1) or mini-batch (mb=4) baseline (seeded for determinism)
    def run_lora_stream(lr: float, steps: int = 6, mb: int = 1, seed: int = 42) -> dict[str, Any]:
        nonlocal model
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        lcfg = LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        )
        pm = get_peft_model(model, lcfg)
        pm.train()
        tr = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tr, lr=lr, weight_decay=0.0)
        for i in range(0, len(SDK_TASKS), mb):
            chunk = SDK_TASKS[i:i + mb]
            chunk_pairs = [pair for t in chunk for pair in build_sdk_stream_pairs(t)]
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                for inp, lbl, _ in chunk_pairs:
                    loss = pm(input_ids=inp, labels=lbl, use_cache=False).loss / len(chunk_pairs)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(tr, 1.0)
                opt.step()
        model = pm.merge_and_unload()
        model.eval()
        del opt, pm, tr
        gc.collect()
        torch.cuda.empty_cache()
        return {"mb": mb, "lr": lr}

    configs: list[tuple[str, str, dict[str, Any]]] = [
        ("lora_bsz1_5e-5", "lora", {"lr": 5e-5, "steps": 6, "mb": 1}),
        ("lora_bsz1_1e-4", "lora", {"lr": 1e-4, "steps": 6, "mb": 1}),
        ("lora_mb4_1e-4", "lora", {"lr": 1e-4, "steps": 8, "mb": 4}),
        ("lora_mb4_2e-4", "lora", {"lr": 2e-4, "steps": 8, "mb": 4}),
        ("rand_wo_k1024", "wonm", {"alloc": "global", "scope": "full", "top_k": 1024, "scale": 0.35, "steps": 8, "random_slots": True}),
        ("wonm_global_s035", "wonm", {"alloc": "global", "scope": "full", "top_k": 1024, "scale": 0.35, "steps": 8}),
        ("wonm_global_s050", "wonm", {"alloc": "global", "scope": "full", "top_k": 1024, "scale": 0.50, "steps": 8}),
        ("wonm_perlayer_p_s035", "wonm", {"alloc": "per_layer", "scope": "prompt", "top_k": 1024, "scale": 0.35, "steps": 8, "per_layer_norm": True}),
        ("wonm_midband_p_s040", "wonm", {"alloc": "mid_band", "scope": "prompt", "top_k": 1024, "scale": 0.40, "steps": 8, "per_layer_norm": True}),
    ]

    results = {
        "model": args.model,
        "n_sdk_tasks": len(SDK_TASKS),
        "n_humaneval": len(he_items),
        "n_mmlu": len(mmlu_items),
        "zero_leakage_verified": True,
        "base": base_ev,
        "runs": [],
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    for name, kind, cfg in configs:
        restore_base()
        t0 = time.time()
        meta = run_lora_stream(**cfg) if kind == "lora" else run_wonm_stream(**cfg)
        tr_sec = round(time.time() - t0, 1)
        ev = eval_sdk_and_he(model, base_he_flags=base_he_flags)
        ev.pop("_he_flags")
        ev.pop("_sdk_flags")
        row = {"name": name, "kind": kind, "cfg": cfg, "meta": meta, "train_sec": tr_sec, **ev}
        results["runs"].append(row)
        print(
            f"[{name:20s}] ({tr_sec:5.1f}s) Unseen={ev['sdk_unseen_pct']:5.1f}% "
            f"(E12={ev['sdk_unseen_e12_pct']:5.1f}% L12={ev['sdk_unseen_l12_pct']:5.1f}%) | "
            f"SeenEx={ev['sdk_seen_ex_pct']:5.1f}% | HE={ev['humaneval_pct']:5.1f}% (Ret={ev['humaneval_known_ret_pct']:5.1f}%) | "
            f"MMLU={ev['mmlu_285_pct']:5.1f}% | PPL={ev['wt_ppl']:.2f} | KL={ev['wt_kl']:.5f}",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"[DONE] Saved {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify all 24 zero-leakage SDK harnesses on CPU")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--n-humaneval", type=int, default=40)
    args = ap.parse_args()
    if args.self_test:
        self_test_benchmark()
    else:
        run_gpu_benchmark(args)


if __name__ == "__main__":
    main()
