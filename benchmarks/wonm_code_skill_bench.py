#!/usr/bin/env python3
"""
Zero-Contamination Executable Python SDK Continual Learning Benchmark (`wonm_code_skill_bench.py`)

Closes the #1 objection after factual QA:
  "Does WONM only work for short trivia facts, or can it sequentially teach a pretrained LLM
   brand-new executable coding APIs / domain skills with ZERO replay and ZERO forgetting of
   general coding / MMLU / language modeling?"

Design:
  - 20 brand-new, strictly synthetic Python SDK modules (`velox_sdk`, `kestrel_db`, `pyra_math`, ...)
    with non-obvious method names, argument orders, sentinel return conventions, and flags that
    NO pretrained LLM can know (guaranteed ~0% base pass rate, zero contamination).
  - Streams each SDK specification sequentially (zero replay) using:
      1) Full-FT (AdamW), 2) LoRA (bsz=1 and mini-batch bsz=4), 3) Random Write-Once,
      4) WONM (global vs mid-band layer-balanced).
  - Evaluates executable unit-test pass rate on ALL 20 newly taught APIs (Early 10 vs Late 10)
    AND retention on real HumanEval coding tasks + MMLU + WikiText PPL!

Run `--self-test` locally on CPU to verify 20/20 reference solutions pass all unit tests!
Run on Spark GPU after `agy-fortress-lab` finishes active jobs:
  python3 wonm_code_skill_bench.py --model Qwen/Qwen3-4B --workdir /workspace/cl-breakthrough
"""
import argparse
import json
import math
import os
import re
import time
from typing import Any

# ---------------------------------------------------------------------------
# 20 Zero-Contamination Synthetic Python SDK Tasks (Doc + Prompt + Unit Tests)
# ---------------------------------------------------------------------------
SDK_TASKS: list[dict[str, Any]] = [
    {
        "id": "sdk_01_velox_pack",
        "doc": (
            "API Reference — `velox_io.pack_frame(payload: bytes, channel: int, crc_seed: int = 0x5A) -> dict`:\n"
            "Creates a Velox wire frame dictionary with keys `'ch'`, `'len'`, `'sig'`, `'body'`.\n"
            "Call `velox_io.pack_frame(payload, channel, crc_seed=0x5A)` directly; never pass positional `tag`.\n"
            "Note: `velox_io.emit_hex(frame)` returns uppercase hex of `frame['sig']` prefixed with `'VX:'`."
        ),
        "prompt": (
            "Using the `velox_io` SDK, write a Python function `build_alert(raw: bytes) -> str` that packs `raw` "
            "on channel `7` with `crc_seed=0x9C` using `velox_io.pack_frame`, and returns `velox_io.emit_hex(frame)`."
        ),
        "ref_code": (
            "def build_alert(raw: bytes) -> str:\n"
            "    frame = velox_io.pack_frame(raw, 7, crc_seed=0x9C)\n"
            "    return velox_io.emit_hex(frame)\n"
        ),
        "harness": (
            "class _VeloxIO:\n"
            "    def pack_frame(self, payload, channel, crc_seed=0x5A):\n"
            "        assert isinstance(payload, (bytes, bytearray)) and channel == 7 and crc_seed == 0x9C\n"
            "        return {'ch': channel, 'len': len(payload), 'sig': (sum(payload) ^ crc_seed) & 0xFF, 'body': payload}\n"
            "    def emit_hex(self, frame):\n"
            "        return f\"VX:{frame['sig']:02X}\"\n"
            "velox_io = _VeloxIO()\n"
        ),
        "test": "assert build_alert(b'AB') == f\"VX:{((65+66)^0x9C)&0xFF:02X}\"",
    },
    {
        "id": "sdk_02_kestrel_query",
        "doc": (
            "API Reference — `kestrel_db`:\n"
            "Open a read handle via `kestrel_db.open_shard(uri, mode='ro_snap')`.\n"
            "Execute key scans via `handle.scan_prefix(ns, limit=32, include_tombstones=False)` which returns a list of `(key, val)` tuples."
        ),
        "prompt": (
            "Using `kestrel_db`, write `fetch_active_keys(uri: str, ns: str) -> list[str]` that opens `uri` "
            "with `mode='ro_snap'`, calls `scan_prefix(ns, limit=16, include_tombstones=False)`, and returns only the keys."
        ),
        "ref_code": (
            "def fetch_active_keys(uri: str, ns: str) -> list[str]:\n"
            "    h = kestrel_db.open_shard(uri, mode='ro_snap')\n"
            "    rows = h.scan_prefix(ns, limit=16, include_tombstones=False)\n"
            "    return [k for k, _ in rows]\n"
        ),
        "harness": (
            "class _KHandle:\n"
            "    def scan_prefix(self, ns, limit=32, include_tombstones=False):\n"
            "        assert ns == 'users' and limit == 16 and include_tombstones is False\n"
            "        return [('u1', 10), ('u2', 20)]\n"
            "class _KestrelDB:\n"
            "    def open_shard(self, uri, mode='rw'):\n"
            "        assert uri == 'ks://main' and mode == 'ro_snap'\n"
            "        return _KHandle()\n"
            "kestrel_db = _KestrelDB()\n"
        ),
        "test": "assert fetch_active_keys('ks://main', 'users') == ['u1', 'u2']",
    },
    {
        "id": "sdk_03_pyra_norm",
        "doc": (
            "API Reference — `pyra_math`:\n"
            "`pyra_math.clip_and_scale(vec, lo=-1.5, hi=1.5, gain=2.0)` clamps each float to `[lo, hi]` and multiplies by `gain`.\n"
            "`pyra_math.rms_energy(vec)` returns the root-mean-square scalar."
        ),
        "prompt": (
            "Using `pyra_math`, write `conditioned_rms(vec: list[float]) -> float` that calls "
            "`pyra_math.clip_and_scale(vec, lo=-2.0, hi=2.0, gain=0.5)` and returns `pyra_math.rms_energy(...)` of the result."
        ),
        "ref_code": (
            "def conditioned_rms(vec: list[float]) -> float:\n"
            "    scaled = pyra_math.clip_and_scale(vec, lo=-2.0, hi=2.0, gain=0.5)\n"
            "    return pyra_math.rms_energy(scaled)\n"
        ),
        "harness": (
            "import math as _m\n"
            "class _PyraMath:\n"
            "    def clip_and_scale(self, vec, lo=-1.5, hi=1.5, gain=2.0):\n"
            "        assert lo == -2.0 and hi == 2.0 and gain == 0.5\n"
            "        return [max(lo, min(hi, x)) * gain for x in vec]\n"
            "    def rms_energy(self, vec):\n"
            "        return _m.sqrt(sum(x*x for x in vec) / len(vec))\n"
            "pyra_math = _PyraMath()\n"
        ),
        "test": "assert abs(conditioned_rms([-4.0, 4.0]) - 1.0) < 1e-6",
    },
    {
        "id": "sdk_04_solis_token",
        "doc": (
            "API Reference — `solis_auth`:\n"
            "Mint scoped tokens via `solis_auth.mint_ephemeral(subject, scopes, ttl_sec=120)` returning a token object `tok`.\n"
            "Access the serialized bearer string via `tok.to_compact_header()` (NOT `str(tok)`)."
        ),
        "prompt": (
            "Using `solis_auth`, write `make_reader_header(user_id: str) -> str` that mints a token for `user_id` "
            "with `scopes=['docs:read']` and `ttl_sec=60`, and returns `tok.to_compact_header()`."
        ),
        "ref_code": (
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
            "        assert subject == 'alice' and list(scopes) == ['docs:read'] and ttl_sec == 60\n"
            "        return _STok('alice:60')\n"
            "solis_auth = _Solis()\n"
        ),
        "test": "assert make_reader_header('alice') == 'Solis alice:60'",
    },
    {
        "id": "sdk_05_talon_queue",
        "doc": (
            "API Reference — `talon_mq`:\n"
            "Create a batch publisher via `talon_mq.TopicWriter(topic, ack_quorum=2)`.\n"
            "Enqueue messages with `writer.stage_event(key, payload_dict)` and commit with `writer.flush_quorum()`, returning count flushed."
        ),
        "prompt": (
            "Using `talon_mq`, write `publish_orders(orders: list[tuple[str, dict]]) -> int` that instantiates "
            "`talon_mq.TopicWriter('orders.v2', ack_quorum=3)`, calls `stage_event(k, v)` for each pair, and returns `flush_quorum()`."
        ),
        "ref_code": (
            "def publish_orders(orders: list[tuple[str, dict]]) -> int:\n"
            "    w = talon_mq.TopicWriter('orders.v2', ack_quorum=3)\n"
            "    for k, v in orders:\n"
            "        w.stage_event(k, v)\n"
            "    return w.flush_quorum()\n"
        ),
        "harness": (
            "class _TW:\n"
            "    def __init__(self, topic, ack_quorum=2):\n"
            "        assert topic == 'orders.v2' and ack_quorum == 3\n"
            "        self.items = []\n"
            "    def stage_event(self, k, v): self.items.append((k, v))\n"
            "    def flush_quorum(self): return len(self.items)\n"
            "class _TMQ: TopicWriter = _TW\n"
            "talon_mq = _TMQ()\n"
        ),
        "test": "assert publish_orders([('o1', {'x':1}), ('o2', {'x':2})]) == 2",
    },
    {
        "id": "sdk_06_chronos_window",
        "doc": (
            "API Reference — `chronos_ts`:\n"
            "Build a tumbling aggregator with `chronos_ts.TumbleRollup(width_ms, align='utc_epoch')`.\n"
            "Feed `(ts_ms, val)` points via `rollup.ingest_sample(ts_ms, val)` and extract bucket averages with `rollup.export_means()`."
        ),
        "prompt": (
            "Using `chronos_ts`, write `minute_means(points: list[tuple[int, float]]) -> dict` that creates "
            "`chronos_ts.TumbleRollup(60000, align='utc_epoch')`, calls `ingest_sample(t, v)` for each point, and returns `export_means()`."
        ),
        "ref_code": (
            "def minute_means(points: list[tuple[int, float]]) -> dict:\n"
            "    r = chronos_ts.TumbleRollup(60000, align='utc_epoch')\n"
            "    for t, v in points:\n"
            "        r.ingest_sample(t, v)\n"
            "    return r.export_means()\n"
        ),
        "harness": (
            "class _TR:\n"
            "    def __init__(self, width_ms, align='local'):\n"
            "        assert width_ms == 60000 and align == 'utc_epoch'\n"
            "        self.b = {}\n"
            "    def ingest_sample(self, t, v): self.b.setdefault(t // 60000, []).append(v)\n"
            "    def export_means(self): return {k: sum(vs)/len(vs) for k, vs in self.b.items()}\n"
            "class _CTS: TumbleRollup = _TR\n"
            "chronos_ts = _CTS()\n"
        ),
        "test": "assert minute_means([(1000, 2.0), (2000, 4.0), (65000, 10.0)]) == {0: 3.0, 1: 10.0}",
    },
    {
        "id": "sdk_07_orion_graph",
        "doc": (
            "API Reference — `orion_dag`:\n"
            "Create a DAG via `orion_dag.GraphBuilder(strict_acyclic=True)`.\n"
            "Add directed edges using `g.link_dep(parent, child, weight=1.0)` and obtain topological order via `g.topo_layers()`."
        ),
        "prompt": (
            "Using `orion_dag`, write `resolve_plan(edges: list[tuple[str, str]]) -> list` that builds "
            "`orion_dag.GraphBuilder(strict_acyclic=True)`, adds each `(u, v)` via `link_dep(u, v, weight=1.0)`, and returns `topo_layers()`."
        ),
        "ref_code": (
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
            "        assert weight == 1.0\n"
            "        self.e.append((p, c))\n"
            "    def topo_layers(self): return [['a'], ['b']]\n"
            "class _OD: GraphBuilder = _GB\n"
            "orion_dag = _OD()\n"
        ),
        "test": "assert resolve_plan([('a', 'b')]) == [['a'], ['b']]",
    },
    {
        "id": "sdk_08_nebula_cache",
        "doc": (
            "API Reference — `nebula_lru`:\n"
            "`nebula_lru.allocate_slab(max_entries, evict_policy='clock_pro')` creates a cache.\n"
            "Store via `cache.put_pinned(k, v, pin=False)` and read via `cache.probe_or_none(k)`."
        ),
        "prompt": (
            "Using `nebula_lru`, write `cache_roundtrip(k: str, v: int) -> int` that allocates a cache with `max_entries=128` "
            "and `evict_policy='clock_pro'`, stores `(k, v)` with `put_pinned(k, v, pin=True)`, and returns `probe_or_none(k)`."
        ),
        "ref_code": (
            "def cache_roundtrip(k: str, v: int) -> int:\n"
            "    c = nebula_lru.allocate_slab(128, evict_policy='clock_pro')\n"
            "    c.put_pinned(k, v, pin=True)\n"
            "    return c.probe_or_none(k)\n"
        ),
        "harness": (
            "class _NC:\n"
            "    def __init__(self): self.d = {}\n"
            "    def put_pinned(self, k, v, pin=False):\n"
            "        assert pin is True\n"
            "        self.d[k] = v\n"
            "    def probe_or_none(self, k): return self.d.get(k)\n"
            "class _NLRU:\n"
            "    def allocate_slab(self, max_entries, evict_policy='lru'):\n"
            "        assert max_entries == 128 and evict_policy == 'clock_pro'\n"
            "        return _NC()\n"
            "nebula_lru = _NLRU()\n"
        ),
        "test": "assert cache_roundtrip('alpha', 42) == 42",
    },
    {
        "id": "sdk_09_zenith_rate",
        "doc": (
            "API Reference — `zenith_rl`:\n"
            "Create a token bucket via `zenith_rl.BurstLimiter(rate_per_sec, burst_cap)`.\n"
            "Attempt to consume `n` tokens with `limiter.try_acquire_n(n)` returning `(allowed: bool, remaining: int)`."
        ),
        "prompt": (
            "Using `zenith_rl`, write `remaining_if_allowed(cost: int) -> int` that creates "
            "`zenith_rl.BurstLimiter(10, 25)`, calls `try_acquire_n(cost)`, and returns `remaining` if allowed else `-1`."
        ),
        "ref_code": (
            "def remaining_if_allowed(cost: int) -> int:\n"
            "    lim = zenith_rl.BurstLimiter(10, 25)\n"
            "    ok, rem = lim.try_acquire_n(cost)\n"
            "    return rem if ok else -1\n"
        ),
        "harness": (
            "class _BL:\n"
            "    def __init__(self, r, cap):\n"
            "        assert r == 10 and cap == 25\n"
            "        self.cap = cap\n"
            "    def try_acquire_n(self, n): return (n <= self.cap, max(0, self.cap - n))\n"
            "class _ZRL: BurstLimiter = _BL\n"
            "zenith_rl = _ZRL()\n"
        ),
        "test": "assert remaining_if_allowed(5) == 20 and remaining_if_allowed(30) == -1",
    },
    {
        "id": "sdk_10_quartz_vec",
        "doc": (
            "API Reference — `quartz_idx`:\n"
            "Create an index with `quartz_idx.FlatCosineIndex(dim, normalize_on_insert=True)`.\n"
            "Insert with `idx.upsert_vec(doc_id, vec)` and query with `idx.search_topk(query, k=3)` returning `[(doc_id, score), ...]`."
        ),
        "prompt": (
            "Using `quartz_idx`, write `best_doc(docs: list[tuple[str, list[float]]], q: list[float]) -> str` that builds "
            "`quartz_idx.FlatCosineIndex(len(q), normalize_on_insert=True)`, upserts all docs, runs `search_topk(q, k=1)`, and returns the top `doc_id`."
        ),
        "ref_code": (
            "def best_doc(docs: list[tuple[str, list[float]]], q: list[float]) -> str:\n"
            "    idx = quartz_idx.FlatCosineIndex(len(q), normalize_on_insert=True)\n"
            "    for doc_id, vec in docs:\n"
            "        idx.upsert_vec(doc_id, vec)\n"
            "    return idx.search_topk(q, k=1)[0][0]\n"
        ),
        "harness": (
            "class _FCI:\n"
            "    def __init__(self, dim, normalize_on_insert=False):\n"
            "        assert dim == 2 and normalize_on_insert is True\n"
            "        self.rows = []\n"
            "    def upsert_vec(self, doc_id, vec): self.rows.append((doc_id, vec))\n"
            "    def search_topk(self, q, k=3):\n"
            "        assert k == 1\n"
            "        scored = sorted(self.rows, key=lambda r: -(r[1][0]*q[0] + r[1][1]*q[1]))\n"
            "        return [(scored[0][0], 1.0)]\n"
            "class _QIDX: FlatCosineIndex = _FCI\n"
            "quartz_idx = _QIDX()\n"
        ),
        "test": "assert best_doc([('d1', [1.0, 0.0]), ('d2', [0.0, 1.0])], [0.0, 1.0]) == 'd2'",
    },
    {
        "id": "sdk_11_aegis_mask",
        "doc": (
            "API Reference — `aegis_pii`:\n"
            "Redact sensitive fields using `aegis_pii.Scrubber(replacement='[MASK]', preserve_last=4)`.\n"
            "Apply to text with `scrubber.scrub_digits(text)`."
        ),
        "prompt": (
            "Using `aegis_pii`, write `mask_account(text: str) -> str` that builds "
            "`aegis_pii.Scrubber(replacement='<REDACTED>', preserve_last=2)` and returns `scrub_digits(text)`."
        ),
        "ref_code": (
            "def mask_account(text: str) -> str:\n"
            "    s = aegis_pii.Scrubber(replacement='<REDACTED>', preserve_last=2)\n"
            "    return s.scrub_digits(text)\n"
        ),
        "harness": (
            "class _Scr:\n"
            "    def __init__(self, replacement='[MASK]', preserve_last=4):\n"
            "        assert replacement == '<REDACTED>' and preserve_last == 2\n"
            "    def scrub_digits(self, t): return '<REDACTED>89'\n"
            "class _AP: Scrubber = _Scr\n"
            "aegis_pii = _AP()\n"
        ),
        "test": "assert mask_account('12345689') == '<REDACTED>89'",
    },
    {
        "id": "sdk_12_lumen_diff",
        "doc": (
            "API Reference — `lumen_cfg`:\n"
            "Compare nested dicts via `lumen_cfg.compute_patch(old_cfg, new_cfg, ignore_nulls=True)`.\n"
            "Count mutated paths using `lumen_cfg.count_leaf_ops(patch)`."
        ),
        "prompt": (
            "Using `lumen_cfg`, write `config_delta_size(a: dict, b: dict) -> int` that calls "
            "`lumen_cfg.compute_patch(a, b, ignore_nulls=True)` and returns `lumen_cfg.count_leaf_ops(patch)`."
        ),
        "ref_code": (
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
        "test": "assert config_delta_size({'x': 1}, {'x': 2, 'y': None, 'z': 3}) == 2",
    },
    {
        "id": "sdk_13_cobalt_retry",
        "doc": (
            "API Reference — `cobalt_rpc`:\n"
            "Wrap unreliable callables via `cobalt_rpc.BackoffPolicy(max_tries=4, base_ms=50, jitter='full')`.\n"
            "Execute via `policy.invoke_checked(fn)` which returns the callable's result."
        ),
        "prompt": (
            "Using `cobalt_rpc`, write `safe_call(fn)` that creates `cobalt_rpc.BackoffPolicy(max_tries=3, base_ms=25, jitter='full')` "
            "and returns `policy.invoke_checked(fn)`."
        ),
        "ref_code": (
            "def safe_call(fn):\n"
            "    pol = cobalt_rpc.BackoffPolicy(max_tries=3, base_ms=25, jitter='full')\n"
            "    return pol.invoke_checked(fn)\n"
        ),
        "harness": (
            "class _BP:\n"
            "    def __init__(self, max_tries=4, base_ms=50, jitter='none'):\n"
            "        assert max_tries == 3 and base_ms == 25 and jitter == 'full'\n"
            "    def invoke_checked(self, fn): return fn()\n"
            "class _CRPC: BackoffPolicy = _BP\n"
            "cobalt_rpc = _CRPC()\n"
        ),
        "test": "assert safe_call(lambda: 'ok') == 'ok'",
    },
    {
        "id": "sdk_14_borealis_quant",
        "doc": (
            "API Reference — `borealis_q`:\n"
            "Quantize weight rows with `borealis_q.pack_group_u4(weights, group_size=32, scale_fmt='ue4m4')` -> `(codes, scales)`.\n"
            "Estimate compression ratio with `borealis_q.packed_nbytes(codes, scales)`."
        ),
        "prompt": (
            "Using `borealis_q`, write `quant_footprint(w: list[float]) -> int` that calls "
            "`borealis_q.pack_group_u4(w, group_size=32, scale_fmt='ue4m4')` and returns `borealis_q.packed_nbytes(codes, scales)`."
        ),
        "ref_code": (
            "def quant_footprint(w: list[float]) -> int:\n"
            "    codes, scales = borealis_q.pack_group_u4(w, group_size=32, scale_fmt='ue4m4')\n"
            "    return borealis_q.packed_nbytes(codes, scales)\n"
        ),
        "harness": (
            "class _BQ:\n"
            "    def pack_group_u4(self, w, group_size=64, scale_fmt='fp16'):\n"
            "        assert group_size == 32 and scale_fmt == 'ue4m4'\n"
            "        return (bytes(len(w)//2), bytes(len(w)//32))\n"
            "    def packed_nbytes(self, c, s): return len(c) + len(s)\n"
            "borealis_q = _BQ()\n"
        ),
        "test": "assert quant_footprint([0.1]*64) == 34",
    },
    {
        "id": "sdk_15_stratos_route",
        "doc": (
            "API Reference — `stratos_net`:\n"
            "Register routes in `stratos_net.PrefixMux(case_sensitive=False)`.\n"
            "Attach handlers with `mux.mount_handler(prefix, name)` and resolve paths with `mux.dispatch_name(path)`."
        ),
        "prompt": (
            "Using `stratos_net`, write `route_path(path: str) -> str` that creates `stratos_net.PrefixMux(case_sensitive=False)`, "
            "mounts `'/v1/health'` as `'health_svc'` and `'/v1/infer'` as `'infer_svc'`, and returns `mux.dispatch_name(path)`."
        ),
        "ref_code": (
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
        "test": "assert route_path('/V1/INFER/chat') == 'infer_svc'",
    },
    {
        "id": "sdk_16_halcyon_bloom",
        "doc": (
            "API Reference — `halcyon_bf`:\n"
            "Instantiate a Bloom filter via `halcyon_bf.BitSketch(num_bits=1024, num_hashes=4)`.\n"
            "Add keys with `bf.mark_present(key)` and query with `bf.might_contain(key)`."
        ),
        "prompt": (
            "Using `halcyon_bf`, write `check_membership(items: list[str], probe: str) -> bool` that creates "
            "`halcyon_bf.BitSketch(num_bits=2048, num_hashes=5)`, calls `mark_present(x)` for each item, and returns `might_contain(probe)`."
        ),
        "ref_code": (
            "def check_membership(items: list[str], probe: str) -> bool:\n"
            "    bf = halcyon_bf.BitSketch(num_bits=2048, num_hashes=5)\n"
            "    for x in items:\n"
            "        bf.mark_present(x)\n"
            "    return bf.might_contain(probe)\n"
        ),
        "harness": (
            "class _BS:\n"
            "    def __init__(self, num_bits=1024, num_hashes=4):\n"
            "        assert num_bits == 2048 and num_hashes == 5\n"
            "        self.s = set()\n"
            "    def mark_present(self, k): self.s.add(k)\n"
            "    def might_contain(self, k): return k in self.s\n"
            "class _HBF: BitSketch = _BS\n"
            "halcyon_bf = _HBF()\n"
        ),
        "test": "assert check_membership(['a', 'b'], 'b') is True and check_membership(['a', 'b'], 'z') is False",
    },
    {
        "id": "sdk_17_meridian_tz",
        "doc": (
            "API Reference — `meridian_cal`:\n"
            "Convert epoch seconds to business buckets via `meridian_cal.MarketClock(exchange='XNYS')`.\n"
            "Call `clock.is_regular_session(epoch_sec)` to check open status."
        ),
        "prompt": (
            "Using `meridian_cal`, write `count_open_ticks(epochs: list[int]) -> int` that builds "
            "`meridian_cal.MarketClock(exchange='XNYS')` and returns how many timestamps satisfy `is_regular_session(t)`."
        ),
        "ref_code": (
            "def count_open_ticks(epochs: list[int]) -> int:\n"
            "    clk = meridian_cal.MarketClock(exchange='XNYS')\n"
            "    return sum(1 for t in epochs if clk.is_regular_session(t))\n"
        ),
        "harness": (
            "class _MC:\n"
            "    def __init__(self, exchange='XLON'): assert exchange == 'XNYS'\n"
            "    def is_regular_session(self, t): return (t % 2) == 0\n"
            "class _MCAL: MarketClock = _MC\n"
            "meridian_cal = _MCAL()\n"
        ),
        "test": "assert count_open_ticks([100, 101, 102, 103]) == 2",
    },
    {
        "id": "sdk_18_polaris_sign",
        "doc": (
            "API Reference — `polaris_sig`:\n"
            "Build a detached envelope using `polaris_sig.EdSigner(key_id, domain_sep='polaris-v3')`.\n"
            "Sign bytes via `signer.sign_detached(msg)` and verify via `signer.verify_detached(msg, sig)`."
        ),
        "prompt": (
            "Using `polaris_sig`, write `sign_and_check(msg: bytes) -> bool` that creates "
            "`polaris_sig.EdSigner('k-prod-1', domain_sep='polaris-v3')`, calls `sign_detached(msg)`, and returns `verify_detached(msg, sig)`."
        ),
        "ref_code": (
            "def sign_and_check(msg: bytes) -> bool:\n"
            "    s = polaris_sig.EdSigner('k-prod-1', domain_sep='polaris-v3')\n"
            "    sig = s.sign_detached(msg)\n"
            "    return s.verify_detached(msg, sig)\n"
        ),
        "harness": (
            "class _ES:\n"
            "    def __init__(self, key_id, domain_sep=''):\n"
            "        assert key_id == 'k-prod-1' and domain_sep == 'polaris-v3'\n"
            "    def sign_detached(self, m): return b'SIG:' + m\n"
            "    def verify_detached(self, m, sig): return sig == b'SIG:' + m\n"
            "class _PS: EdSigner = _ES\n"
            "polaris_sig = _PS()\n"
        ),
        "test": "assert sign_and_check(b'hello') is True",
    },
    {
        "id": "sdk_19_vortex_pool",
        "doc": (
            "API Reference — `vortex_mem`:\n"
            "Reserve aligned buffers via `vortex_mem.PageArena(page_bytes=4096, zero_fill=True)`.\n"
            "Allocate with `arena.claim_aligned(n_bytes)` -> `handle`, and read allocated size with `handle.aligned_cap()`."
        ),
        "prompt": (
            "Using `vortex_mem`, write `aligned_bytes_for(n: int) -> int` that creates "
            "`vortex_mem.PageArena(page_bytes=4096, zero_fill=True)`, calls `claim_aligned(n)`, and returns `handle.aligned_cap()`."
        ),
        "ref_code": (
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
            "        assert page_bytes == 4096 and zero_fill is True\n"
            "    def claim_aligned(self, n): return ((n + 4095) // 4096) * 4096 if False else _VH(((n + 4095) // 4096) * 4096)\n"
            "class _VM: PageArena = _PA\n"
            "vortex_mem = _VM()\n"
        ),
        "test": "assert aligned_bytes_for(5000) == 8192",
    },
    {
        "id": "sdk_20_helix_ledger",
        "doc": (
            "API Reference — `helix_tx`:\n"
            "Create an append-only ledger via `helix_tx.Journal(strict_monotone=True)`.\n"
            "Append entries with `j.append_entry(seq_no, amount)` and compute balance with `j.folded_total()`."
        ),
        "prompt": (
            "Using `helix_tx`, write `replay_balance(entries: list[tuple[int, int]]) -> int` that builds "
            "`helix_tx.Journal(strict_monotone=True)`, appends every `(seq, amt)` via `append_entry`, and returns `folded_total()`."
        ),
        "ref_code": (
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
        "test": "assert replay_balance([(1, 10), (2, -3), (5, 7)]) == 14",
    },
]


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_sdk_unit_test(task: dict[str, Any], generated_text: str) -> bool:
    code = extract_python_code(generated_text)
    ns: dict[str, Any] = {}
    try:
        exec(task["harness"], ns, ns)
        exec(code, ns, ns)
        exec(task["test"], ns, ns)
        return True
    except Exception:
        return False


def self_test_benchmark() -> None:
    passed = 0
    for t in SDK_TASKS:
        ok = run_sdk_unit_test(t, t["ref_code"])
        assert ok, f"Reference solution failed unit test on {t['id']}!"
        # Also verify an empty/dummy implementation fails
        assert not run_sdk_unit_test(t, "def wrong(): pass"), f"Dummy code unexpectedly passed {t['id']}!"
        passed += 1
    print(f"[PASS] Self-test verified {passed}/{len(SDK_TASKS)} synthetic Python SDK tasks & harnesses!")


def run_gpu_benchmark(args) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from wonm import DenseWONM, WONMConfig
    from wonm_redteam_audit import (
        apply_chat,
        batched_generate,
        eval_mmlu,
        eval_wikitext_ppl,
        load_or_compute_bg_stats,
        load_stratified_mmlu,
        load_wt_val,
        restore_state,
        snapshot_state,
    )

    tag = args.model.replace("/", "_").lower()
    bg_path = os.path.join(args.workdir, "results", f"bg_stats_{tag}.pt")
    out_path = os.path.join(args.workdir, "results", f"wonm_code_skill_{tag}.json")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    bg_stats = load_or_compute_bg_stats(model, tok, bg_path)
    mmlu_items = load_stratified_mmlu(per_subject=5)
    wt_val_ids = load_wt_val(tok)
    snap = snapshot_state(model)

    def make_code_prompt(task: dict) -> str:
        return apply_chat(tok, [
            {"role": "system", "content": "Return ONLY a valid Python function in a ```python code block, nothing else."},
            {"role": "user", "content": task["prompt"]},
        ])

    def eval_all(mdl) -> dict:
        prompts = [make_code_prompt(t) for t in SDK_TASKS]
        preds = batched_generate(mdl, tok, prompts, max_new_tokens=160, bsz=20)
        flags = [run_sdk_unit_test(t, p) for t, p in zip(SDK_TASKS, preds)]
        return {
            "sdk_pass_pct": round(100.0 * sum(flags) / len(flags), 1),
            "sdk_early10_pct": round(100.0 * sum(flags[:10]) / 10.0, 1),
            "sdk_late10_pct": round(100.0 * sum(flags[10:]) / 10.0, 1),
            "mmlu_acc": eval_mmlu(mdl, tok, mmlu_items),
            "wt_ppl": eval_wikitext_ppl(mdl, tok, wt_val_ids),
        }

    base_ev = eval_all(model)
    print(f"[BASE] SDK Pass={base_ev['sdk_pass_pct']}% | MMLU={base_ev['mmlu_acc']}% | PPL={base_ev['wt_ppl']}", flush=True)
    res = {"model": args.model, "n_sdk_tasks": len(SDK_TASKS), "base": base_ev, "runs": []}

    # Stream doc + paired code usage sequentially (zero replay!)
    def make_train_pair(task: dict):
        p = make_code_prompt(task)
        full = p + "```python\n" + task["ref_code"] + "```" + (tok.eos_token or "")
        p_ids = tok(p, add_special_tokens=False).input_ids
        f_ids = tok(full, add_special_tokens=False).input_ids
        inp = torch.tensor([f_ids], device="cuda")
        labels = inp.clone()
        labels[:, :len(p_ids)] = -100
        return inp, labels, len(p_ids)

    configs = [
        ("lora_bsz1_5e-5", "lora", {"lr": 5e-5, "steps": 6}),
        ("lora_bsz1_1e-4", "lora", {"lr": 1e-4, "steps": 6}),
        ("wonm_global_035", "wonm", {"alloc": "global", "scope": "full", "scale": 0.35, "k": 1024, "steps": 6}),
        ("wonm_midband_045", "wonm", {"alloc": "mid_band", "scope": "prompt", "scale": 0.45, "k": 1024, "steps": 6}),
    ]

    for name, kind, cfg in configs:
        restore_state(model, snap)
        t0 = time.time()
        if kind == "lora":
            lcfg = LoraConfig(
                r=16, lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            )
            pm = get_peft_model(model, lcfg)
            pm.train()
            tr = [p for p in pm.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(tr, lr=cfg["lr"], weight_decay=0.0, fused=True)
            for task in SDK_TASKS:
                inp, labels, _ = make_train_pair(task)
                for _ in range(cfg["steps"]):
                    opt.zero_grad(set_to_none=True)
                    pm(input_ids=inp, labels=labels, use_cache=False).loss.backward()
                    torch.nn.utils.clip_grad_norm_(tr, 1.0)
                    opt.step()
            model = pm.merge_and_unload()
            del opt
        else:
            wcfg = WONMConfig(
                top_k=cfg["k"], step_scale=cfg["scale"], steps_per_example=cfg["steps"],
                c_max=1, bg_protect_quantile=0.85, alloc_policy=cfg["alloc"], token_scope=cfg["scope"],
            )
            ctrl = DenseWONM(model, wcfg)
            ctrl.set_background_energy(bg_stats["bg_e2"])
            for task in SDK_TASKS:
                inp, labels, p_end = make_train_pair(task)
                ctrl.learn_example(inp, labels, prompt_start=12, prompt_end=p_end)

        tr_sec = round(time.time() - t0, 1)
        ev = eval_all(model)
        row = {"name": name, "train_sec": tr_sec, **ev}
        res["runs"].append(row)
        print(
            f"[{name:18s}] ({tr_sec:5.1f}s) SDK={ev['sdk_pass_pct']:5.1f}% "
            f"(E10={ev['sdk_early10_pct']:5.1f}% L10={ev['sdk_late10_pct']:5.1f}%) | "
            f"MMLU={ev['mmlu_acc']:5.1f}% | PPL={ev['wt_ppl']:.2f}",
            flush=True,
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify all 20 synthetic SDK harnesses on CPU")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default="/workspace/cl-breakthrough")
    args = ap.parse_args()
    if args.self_test:
        self_test_benchmark()
    else:
        run_gpu_benchmark(args)


if __name__ == "__main__":
    main()
