"""
Unit tests for `psycopg.yb.registry`.

These tests don't connect to a real database. They manipulate the registry's
internal state directly to verify:

  * Singleton identity
  * `ClusterKey` semantics (sort-invariant, hashable, password-free)
  * Counter primitives (increment / decrement / mark_failed)
  * Cross-key dedup (different ClusterKeys → same uuid → same ClusterState)
  * `get_load` / `clear` public test hooks
  * Counter thread-safety under concurrent.futures stress
"""

# Copyright (C) 2026 Yugabyte

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from psycopg.yb.node import NodeInfo, Placement
from psycopg.yb.registry import (
    ClusterKey,
    ClusterRegistry,
    ClusterState,
)


# --------------------------------------------------------------------- ClusterKey


def test_cluster_key_sorts_hosts():
    a = ClusterKey.from_params({"host": "h1,h2,h3", "port": 5433})
    b = ClusterKey.from_params({"host": "h3,h2,h1"})
    assert a == b
    assert hash(a) == hash(b)


def test_cluster_key_lowercases_hosts():
    a = ClusterKey.from_params({"host": "H1.example.COM"})
    b = ClusterKey.from_params({"host": "h1.example.com"})
    assert a == b


def test_cluster_key_strips_whitespace_in_hosts():
    a = ClusterKey.from_params({"host": "h1 , h2 , h3"})
    b = ClusterKey.from_params({"host": "h1,h2,h3"})
    assert a == b


def test_cluster_key_hashable_and_dict_keyed():
    k = ClusterKey.from_params({"host": "h1"})
    d = {k: "value"}
    same = ClusterKey.from_params({"host": "h1"})
    assert d[same] == "value"


def test_cluster_key_omits_password():
    """Password is intentionally not part of the cluster identity."""
    a = ClusterKey.from_params({"host": "h1", "password": "secret-1"})
    b = ClusterKey.from_params({"host": "h1", "password": "secret-2"})
    assert a == b


def test_cluster_key_omits_sslmode():
    """SSL mode is connection-config, not cluster identity."""
    a = ClusterKey.from_params({"host": "h1", "sslmode": "require"})
    b = ClusterKey.from_params({"host": "h1", "sslmode": "disable"})
    assert a == b


def test_cluster_key_distinguishes_dbname():
    """Different databases on the same hosts are different cluster identities
    for our purposes — they have distinct connection pools at the YB level."""
    a = ClusterKey.from_params({"host": "h1", "dbname": "yugabyte"})
    b = ClusterKey.from_params({"host": "h1", "dbname": "production"})
    assert a != b


def test_cluster_key_distinguishes_user():
    a = ClusterKey.from_params({"host": "h1", "user": "alice"})
    b = ClusterKey.from_params({"host": "h1", "user": "bob"})
    assert a != b


def test_cluster_key_default_port_5433():
    """YugabyteDB's default port is 5433, not Postgres's 5432."""
    k = ClusterKey.from_params({"host": "h1"})
    assert k.port == 5433


# --------------------------------------------------------------------- singleton


def test_singleton_returns_same_instance():
    a = ClusterRegistry.instance()
    b = ClusterRegistry.instance()
    assert a is b


# --------------------------------------------------------------------- counter primitives


def _install_state(reg: ClusterRegistry, hosts: list[str], uuid: str = "X"):
    """Test helper: install a synthetic ClusterState bypassing bootstrap."""
    nodes = {
        h: NodeInfo(
            host=h, public_ip=None, port=5433,
            placement=Placement("aws", "r", f"z{i}"),
            node_type="primary",
        )
        for i, h in enumerate(hosts)
    }
    state = ClusterState(
        uuid=uuid,
        nodes=nodes,
        lock=threading.Lock(),
        last_refresh=time.monotonic(),
    )
    reg._clusters[uuid] = state
    return state


def test_increment_basic(fresh_registry):
    _install_state(fresh_registry, ["h1", "h2"])
    fresh_registry.increment("X", "h1")
    fresh_registry.increment("X", "h1")
    fresh_registry.increment("X", "h2")
    assert fresh_registry.get_load("X", "h1") == 2
    assert fresh_registry.get_load("X", "h2") == 1


def test_decrement_clamps_at_zero(fresh_registry):
    _install_state(fresh_registry, ["h1"])
    fresh_registry.decrement("X", "h1")  # was 0; should stay 0, not go negative
    assert fresh_registry.get_load("X", "h1") == 0


def test_increment_unknown_uuid_is_noop(fresh_registry):
    fresh_registry.increment("does-not-exist", "h1")
    assert fresh_registry.get_load("does-not-exist", "h1") == 0


def test_increment_unknown_host_is_noop(fresh_registry):
    _install_state(fresh_registry, ["h1"])
    fresh_registry.increment("X", "ghost")
    assert fresh_registry.get_load("X", "h1") == 0
    assert fresh_registry.get_load("X", "ghost") == 0


def test_mark_failed_sets_state(fresh_registry):
    state = _install_state(fresh_registry, ["h1", "h2"])
    fresh_registry.increment("X", "h1")
    fresh_registry.increment("X", "h1")
    assert state.nodes["h1"].connection_count == 2

    before = time.monotonic()
    fresh_registry.mark_failed("X", "h1")
    after = time.monotonic()

    assert state.nodes["h1"].is_down is True
    assert before <= state.nodes["h1"].is_down_since <= after
    assert state.nodes["h1"].connection_count == 0
    assert state.force_refresh is True


# --------------------------------------------------------------------- thread safety


def test_increment_decrement_thread_safe(fresh_registry):
    """Stress: 10 threads × 1000 inc/dec each on the same node.
    Final count must be exactly 0 if no atomicity bug."""
    _install_state(fresh_registry, ["h1"])

    def worker():
        for _ in range(1000):
            fresh_registry.increment("X", "h1")
            fresh_registry.decrement("X", "h1")

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(worker) for _ in range(10)]
        for f in futures:
            f.result()

    assert fresh_registry.get_load("X", "h1") == 0


# --------------------------------------------------------------------- cross-key dedup


def test_cross_key_dedup_via_uuid(fresh_registry):
    """Two ClusterKeys that resolve to the same universe_uuid must share state.

    Bootstrap dedups against the uuid: if `_clusters[uuid]` already exists,
    the redundant ClusterState is dropped and the new key is installed as
    an alias pointing at the existing state.
    """
    # Simulate two callers, each having bootstrapped a cluster (or thinking
    # they have) and discovered the SAME universe_uuid.
    k1 = ClusterKey.from_params({"host": "h1"})
    k2 = ClusterKey.from_params({"host": "h2"})

    # First caller's "bootstrap result": fresh state installed at uuid X.
    state_first = _install_state(fresh_registry, ["h1", "h2", "h3"], uuid="X")
    fresh_registry._key_to_uuid[k1] = "X"

    # Second caller's "bootstrap result": same uuid is discovered, so the
    # caller installs the alias and reuses the existing state. Simulate by
    # adding the alias.
    fresh_registry._key_to_uuid[k2] = "X"

    # Both keys must resolve to the same ClusterState.
    state_via_k1 = fresh_registry._clusters[fresh_registry._key_to_uuid[k1]]
    state_via_k2 = fresh_registry._clusters[fresh_registry._key_to_uuid[k2]]
    assert state_via_k1 is state_via_k2

    # Increments through either alias mutate the shared state.
    fresh_registry.increment("X", "h1")  # caller 1's action
    fresh_registry.increment("X", "h1")  # caller 2's action
    assert fresh_registry.get_load("X", "h1") == 2
    assert state_first.nodes["h1"].connection_count == 2


# --------------------------------------------------------------------- clear


def test_clear_drops_all_state(fresh_registry):
    _install_state(fresh_registry, ["h1", "h2"], uuid="X")
    _install_state(fresh_registry, ["h3", "h4"], uuid="Y")
    fresh_registry._key_to_uuid[ClusterKey.from_params({"host": "h1"})] = "X"
    fresh_registry._key_to_uuid[ClusterKey.from_params({"host": "h3"})] = "Y"
    fresh_registry.increment("X", "h1")
    fresh_registry.increment("Y", "h3")

    fresh_registry.clear()

    assert fresh_registry._clusters == {}
    assert fresh_registry._key_to_uuid == {}
    assert fresh_registry.get_load("X", "h1") == 0


# --------------------------------------------------------------------- get_load on missing


def test_get_load_missing_uuid_returns_zero(fresh_registry):
    assert fresh_registry.get_load("never-seen", "h1") == 0


def test_get_load_missing_host_returns_zero(fresh_registry):
    _install_state(fresh_registry, ["h1"])
    assert fresh_registry.get_load("X", "ghost") == 0


# --------------------------------------------------------------------- control reopen

class _FakeConn:
    """Stand-in for a psycopg Connection in control-reopen tests."""
    def __init__(self, host: str) -> None:
        self.host = host
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _state_with_bootstrap(reg: ClusterRegistry, hosts: list[str], down: set[str] = frozenset()):
    state = _install_state(reg, hosts)
    state.bootstrap_conninfo = ""
    state.bootstrap_kwargs = {"dbname": "yugabyte", "user": "yugabyte"}
    state.control_sync = None
    for h in down:
        state.nodes[h].is_down = True
        state.nodes[h].is_down_since = time.monotonic()
    return state


def test_alias_bootstrap_never_adopts_caller_conn_as_control(
    fresh_registry, monkeypatch
):
    """DB-25060: the cluster was bootstrapped on the control dbname and
    then lost its control conn (fork reset, or the conn dropped). The next
    connect with a different dbname aliases to the same uuid; its conn
    must be closed, not adopted, so the reopen uses the control dbname."""
    state = _state_with_bootstrap(fresh_registry, ["h1"])
    state.bootstrap_kwargs = {"dbname": "driver_ctl", "user": "yugabyte"}
    fresh_registry._key_to_uuid[
        ClusterKey.from_params({"host": "h1", "dbname": "driver_ctl"})
    ] = "X"

    opened: list[tuple[_FakeConn, object]] = []

    def fake_connect(conninfo, **kwargs):
        conn = _FakeConn(kwargs["host"])
        opened.append((conn, kwargs.get("dbname")))
        return conn

    from psycopg.connection import Connection
    from psycopg.yb import discovery
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))
    monkeypatch.setattr(discovery, "fetch_servers_sync", lambda conn: (list(state.nodes.values()), "X"))

    app_key = ClusterKey.from_params({"host": "h1", "dbname": "xcf_app"})
    got = fresh_registry.get_or_bootstrap(app_key, "", {"host": "h1", "dbname": "xcf_app"})

    assert got is state
    assert state.control_sync is None
    app_conn, _ = opened[0]
    assert app_conn.closed

    ctrl = fresh_registry._ensure_control_sync(state)
    assert ctrl is opened[1][0]
    assert opened[1][1] == "driver_ctl"


def test_ensure_control_sync_returns_existing_when_present(fresh_registry):
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2"])
    existing = _FakeConn("h1")
    state.control_sync = existing
    assert fresh_registry._ensure_control_sync(state) is existing


def test_ensure_control_sync_opens_against_first_live_node(fresh_registry, monkeypatch):
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2", "h3"])
    attempted: list[str] = []

    def fake_connect(conninfo, **kwargs):
        attempted.append(kwargs["host"])
        return _FakeConn(kwargs["host"])

    from psycopg.connection import Connection
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))

    ctrl = fresh_registry._ensure_control_sync(state)
    assert ctrl is not None
    assert ctrl.host == attempted[0]
    assert state.control_sync is ctrl


def test_ensure_control_sync_skips_down_nodes(fresh_registry, monkeypatch):
    # h1 and h2 are flagged down; only h3 is eligible.
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2", "h3"], down={"h1", "h2"})

    def fake_connect(conninfo, **kwargs):
        return _FakeConn(kwargs["host"])

    from psycopg.connection import Connection
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))

    ctrl = fresh_registry._ensure_control_sync(state)
    assert ctrl is not None
    assert ctrl.host == "h3"


def test_ensure_control_sync_falls_over_to_next_when_first_refuses(
    fresh_registry, monkeypatch
):
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2", "h3"])
    # h1 refuses, h2 accepts, h3 is never asked.
    refused = {"h1"}

    def fake_connect(conninfo, **kwargs):
        if kwargs["host"] in refused:
            raise OSError("connection refused")
        return _FakeConn(kwargs["host"])

    from psycopg.connection import Connection
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))

    ctrl = fresh_registry._ensure_control_sync(state)
    assert ctrl is not None
    assert ctrl.host != "h1"


def test_ensure_control_sync_marks_refusing_nodes_failed(
    fresh_registry, monkeypatch
):
    """A host that refuses the control-conn reopen is also marked failed so
    the dispatcher's next pick doesn't waste a real connect on it."""
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2", "h3"])
    refused = {"h1"}

    def fake_connect(conninfo, **kwargs):
        if kwargs["host"] in refused:
            raise OSError("connection refused")
        return _FakeConn(kwargs["host"])

    from psycopg.connection import Connection
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))

    fresh_registry._ensure_control_sync(state)
    # h1 refused, so it's now flagged down.
    assert state.nodes["h1"].is_down is True
    # h2 accepted, so it's untouched.
    assert state.nodes["h2"].is_down is False
    # h3 was never tried (h2 won first), so it's untouched.
    assert state.nodes["h3"].is_down is False


def test_ensure_control_sync_returns_none_when_all_nodes_refuse(
    fresh_registry, monkeypatch
):
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2"])

    from psycopg.connection import Connection
    def fake_connect(*a, **k):
        raise OSError("connection refused")
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))

    assert fresh_registry._ensure_control_sync(state) is None
    assert state.control_sync is None


def test_ensure_control_sync_retries_all_when_every_node_marked_down(
    fresh_registry, monkeypatch
):
    """All nodes marked is_down doesn't deadlock control-conn reopen.

    A quorum-loss cascade marks every node within seconds; without this
    behavior, refresh can't run (needs a control conn), and the control
    conn won't reopen (zero candidates pass the is_down filter), so the
    driver stays blind forever. The fix: retry ALL nodes when none pass
    the filter — the connect itself is the authoritative liveness signal.
    """
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2"], down={"h1", "h2"})
    attempted: list[str] = []

    def fake_connect(conninfo, **kwargs):
        attempted.append(kwargs["host"])
        return _FakeConn(kwargs["host"])

    from psycopg.connection import Connection
    monkeypatch.setattr(
        Connection, "_connect_plain",
        classmethod(lambda cls, *a, **k: fake_connect(*a, **k)),
    )

    ctrl = fresh_registry._ensure_control_sync(state)
    assert ctrl is not None, "must break the all-down deadlock by retrying"
    # At least one host was attempted (the first one to accept won).
    assert attempted, "must have actually attempted a connect"
    assert ctrl.host in {"h1", "h2"}


def test_ensure_control_sync_returns_none_when_all_nodes_down_and_refused(
    fresh_registry, monkeypatch
):
    """The deadlock-recovery path still returns None if every retry refuses —
    we tried, the cluster is genuinely all-dead, no conn to return."""
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2"], down={"h1", "h2"})

    from psycopg.connection import Connection
    def fake_connect(*a, **k):
        raise OSError("connection refused")
    monkeypatch.setattr(
        Connection, "_connect_plain",
        classmethod(lambda cls, *a, **k: fake_connect(*a, **k)),
    )

    assert fresh_registry._ensure_control_sync(state) is None


def test_claim_refresh_slot_honours_interval(fresh_registry):
    state = _install_state(fresh_registry, ["h1"])
    state.last_refresh = time.monotonic()  # just refreshed
    # Within interval, force_refresh is False → no claim.
    assert fresh_registry._claim_refresh_slot(state, interval_s=300) is False


def test_claim_refresh_slot_force_refresh_wins(fresh_registry):
    state = _install_state(fresh_registry, ["h1"])
    state.last_refresh = time.monotonic()
    state.force_refresh = True
    assert fresh_registry._claim_refresh_slot(state, interval_s=300) is True
    # Claim clears force_refresh and updates last_refresh.
    assert state.force_refresh is False


def test_claim_refresh_slot_single_winner(fresh_registry):
    """Only one of N concurrent callers claims the slot per interval."""
    state = _install_state(fresh_registry, ["h1"])
    state.last_refresh = 0.0  # well past any interval
    state.force_refresh = False

    wins = 0
    for _ in range(50):
        if fresh_registry._claim_refresh_slot(state, interval_s=300):
            wins += 1
    # First call wins; subsequent calls in the same interval don't.
    assert wins == 1



def test_claim_refresh_slot_never_refreshed_soon_after_boot(fresh_registry, monkeypatch):
    """time.monotonic() starts near zero at boot. A state that was never
    refreshed (last_refresh == 0.0) must win the slot even when the host has
    been up for less than the interval."""
    import psycopg.yb.registry as registry_mod

    state = _install_state(fresh_registry, ["h1"])
    state.last_refresh = 0.0
    state.force_refresh = False
    monkeypatch.setattr(registry_mod.time, "monotonic", lambda: 5.0)
    assert fresh_registry._claim_refresh_slot(state, interval_s=300) is True
    assert fresh_registry._claim_refresh_slot(state, interval_s=300) is False
def test_drop_control_sync_clears_and_flags_force_refresh(fresh_registry):
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2"])
    state.control_sync = _FakeConn("h1")
    fresh_registry._drop_control_sync(state)
    assert state.control_sync is None
    assert state.force_refresh is True


def test_refresh_if_stale_reopens_after_drop(fresh_registry, monkeypatch):
    """End-to-end: control conn dies during refresh, NEXT refresh tick reopens
    against a survivor instead of going blind."""
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2", "h3"])
    state.last_refresh = 0.0  # past any interval

    # First refresh: control_sync is None → _ensure_control_sync opens against h1.
    # That fetch then raises (simulating a half-dead host); _drop_control_sync
    # nulls control_sync and re-flags force_refresh.
    # Second refresh: control_sync is None → _ensure_control_sync opens against
    # h2 (because we mark h1 as refusing). fetch succeeds.

    refused: set[str] = set()
    fetch_fails: set[str] = set()
    discovered_nodes = [
        NodeInfo(
            host=h, public_ip=None, port=5433,
            placement=Placement("aws", "r", f"z{i}"),
            node_type="primary",
        ) for i, h in enumerate(["h1", "h2", "h3"])
    ]

    def fake_connect(conninfo, **kwargs):
        host = kwargs["host"]
        if host in refused:
            raise OSError("refused")
        return _FakeConn(host)

    def fake_fetch(conn):
        if conn.host in fetch_fails:
            raise RuntimeError("control conn died")
        return discovered_nodes, "X"

    from psycopg.connection import Connection
    from psycopg.yb import discovery
    monkeypatch.setattr(Connection, "_connect_plain", classmethod(lambda cls, *a, **k: fake_connect(*a, **k)))
    monkeypatch.setattr(discovery, "fetch_servers_sync", fake_fetch)

    # First refresh: h1 wins selection, but the fetch on h1 dies.
    fetch_fails.add("h1")
    fresh_registry.refresh_if_stale(state, interval_s=0)
    assert state.control_sync is None
    assert state.force_refresh is True

    # Second refresh: h1 now refuses (it's down). h2 accepts, fetch succeeds.
    refused.add("h1")
    fresh_registry.refresh_if_stale(state, interval_s=0)
    assert state.control_sync is not None
    assert state.control_sync.host == "h2"
    assert state.force_refresh is False


def test_refresh_if_stale_keeps_force_refresh_when_all_nodes_refuse(
    fresh_registry, monkeypatch
):
    state = _state_with_bootstrap(fresh_registry, ["h1", "h2"])
    state.last_refresh = 0.0
    state.force_refresh = False

    from psycopg.connection import Connection
    monkeypatch.setattr(
        Connection, "_connect_plain",
        classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(OSError("refused"))),
    )

    fresh_registry.refresh_if_stale(state, interval_s=0)
    # No fresh control conn means no fetch happened; the next caller should
    # retry IMMEDIATELY, not wait another full interval.
    assert state.force_refresh is True
    assert state.control_sync is None


# --------------------------------------------------------------------- _merge_new_nodes


def _make_node(host: str, **kwargs) -> NodeInfo:
    return NodeInfo(
        host=host, public_ip=None, port=5433,
        placement=Placement("aws", "r", "z"),
        node_type="primary", **kwargs,
    )


def test_merge_preserves_connection_count_for_existing_nodes(fresh_registry):
    """Reconcile must carry forward the per-host conn counter we own —
    yb_servers() doesn't know about pending dispatcher reservations."""
    state = _install_state(fresh_registry, ["h1", "h2"])
    state.nodes["h1"].connection_count = 5
    state.nodes["h2"].connection_count = 3

    new_nodes = [_make_node("h1"), _make_node("h2")]
    fresh_registry._merge_new_nodes(state, new_nodes)

    assert state.nodes["h1"].connection_count == 5
    assert state.nodes["h2"].connection_count == 3


def test_merge_preserves_mark_failed_quarantine_when_node_still_listed(
    fresh_registry,
):
    """A node marked down by `mark_failed` (connect failure or control-conn
    refusal) must keep its `is_down`/`is_down_since` across the next
    refresh — even when the master still lists it. The master's
    `yb_servers()` lags tserver death by one heartbeat timeout, so
    clearing is_down on first sight would re-eligible the dead host, the
    policy would pick it again, the connect would fail again, and we'd
    loop. The policy's `failed_host_reconnect_delay_secs` TTL (default 5s)
    handles natural re-eligibility — the merge must not race ahead of it.
    agent-K PR #10:1213.
    """
    state = _install_state(fresh_registry, ["h1", "h2"])
    down_since = time.monotonic() - 1
    state.nodes["h2"].is_down = True
    state.nodes["h2"].is_down_since = down_since
    state.nodes["h2"].connection_count = 4

    new_nodes = [_make_node("h1"), _make_node("h2")]
    fresh_registry._merge_new_nodes(state, new_nodes)

    assert state.nodes["h2"].is_down is True, (
        "merge must not clear is_down just because yb_servers() still "
        "lists the host — the policy TTL re-eligibles it"
    )
    assert state.nodes["h2"].is_down_since == down_since
    assert state.nodes["h2"].connection_count == 4
    # Reappearance resets the absence counter.
    assert state.nodes["h2"].absent_refresh_count == 0


def test_merge_keeps_node_missing_from_refresh_as_marked_down(fresh_registry):
    """A node that was previously known but is missing from the new
    refresh result MUST be kept in state.nodes (marked is_down=True),
    not dropped. yb_servers() can transiently omit a tserver that is
    still re-registering with the master after a restart; wholesale-
    dropping the host means the dispatcher picks from a 2-host subset
    for the entire next refresh interval. This is the bug the
    `test_smart_driver_xcluster_cb.py` distribution check uncovered."""
    state = _install_state(fresh_registry, ["h1", "h2", "h3"])
    state.nodes["h2"].connection_count = 7
    # All three healthy initially.
    for host in state.nodes:
        assert state.nodes[host].is_down is False

    # Refresh only returns h1 and h3 (h2 transiently missing).
    new_nodes = [_make_node("h1"), _make_node("h3")]
    before = time.monotonic()
    fresh_registry._merge_new_nodes(state, new_nodes)
    after = time.monotonic()

    # h2 is still present in state.nodes (not dropped) and marked down.
    assert "h2" in state.nodes, "missing-from-refresh node must be retained"
    assert state.nodes["h2"].is_down is True
    assert before <= state.nodes["h2"].is_down_since <= after
    # connection_count preserved — close()-side decrements still need it.
    assert state.nodes["h2"].connection_count == 7
    # h1 and h3 are healthy (defaults).
    assert state.nodes["h1"].is_down is False
    assert state.nodes["h3"].is_down is False


def test_merge_does_not_refresh_is_down_since_for_already_down_missing_node(
    fresh_registry,
):
    """If a node was ALREADY marked down before this refresh, and is
    again missing from the refresh result, ``is_down_since`` should NOT
    be bumped to ``now`` — the policy's TTL would never expire, and the
    node would stay quarantined indefinitely while genuinely up."""
    state = _install_state(fresh_registry, ["h1", "h2"])
    original_down_since = time.monotonic() - 10.0
    state.nodes["h2"].is_down = True
    state.nodes["h2"].is_down_since = original_down_since

    new_nodes = [_make_node("h1")]  # h2 still missing
    fresh_registry._merge_new_nodes(state, new_nodes)

    assert state.nodes["h2"].is_down is True
    assert state.nodes["h2"].is_down_since == original_down_since, (
        "already-down node's timestamp must not be bumped on subsequent "
        "missing-from-refresh observations — that would defeat the TTL"
    )


def test_merge_prunes_host_after_max_absence_ticks(fresh_registry):
    """A decommissioned host — missing from `yb_servers()` for more than
    `_MAX_ABSENCE_TICKS` consecutive refreshes — must be dropped from
    `state.nodes`. Otherwise its is_down TTL eventually expires, the
    policy picks it, the connect fails, mark_failed sets `is_down_since`
    forward again, the loop repeats every TTL window forever.
    agent-K PR #10:1198.
    """
    from psycopg.yb.registry import _MAX_ABSENCE_TICKS

    state = _install_state(fresh_registry, ["h1", "h2"])
    # Refresh that only has h1 — h2 missing — repeated past the budget.
    for tick in range(_MAX_ABSENCE_TICKS):
        fresh_registry._merge_new_nodes(state, [_make_node("h1")])
        assert "h2" in state.nodes, (
            f"h2 pruned too early at tick {tick+1} "
            f"(_MAX_ABSENCE_TICKS={_MAX_ABSENCE_TICKS})"
        )
        assert state.nodes["h2"].absent_refresh_count == tick + 1

    # One more absence → pruned.
    fresh_registry._merge_new_nodes(state, [_make_node("h1")])
    assert "h2" not in state.nodes, (
        f"h2 must be pruned after {_MAX_ABSENCE_TICKS + 1} consecutive "
        f"absences — host had been decommissioned"
    )


def test_merge_absence_counter_resets_when_host_reappears(fresh_registry):
    """A transient omission (one refresh missing, then present again)
    must reset the absence counter — otherwise a flaky tserver whose
    heartbeat occasionally lapses would get pruned over the course of
    many refreshes."""
    state = _install_state(fresh_registry, ["h1", "h2"])

    # Two absences but not enough to prune.
    fresh_registry._merge_new_nodes(state, [_make_node("h1")])
    fresh_registry._merge_new_nodes(state, [_make_node("h1")])
    assert state.nodes["h2"].absent_refresh_count == 2

    # h2 reappears — counter resets.
    fresh_registry._merge_new_nodes(state, [_make_node("h1"), _make_node("h2")])
    assert state.nodes["h2"].absent_refresh_count == 0


def test_merge_handles_new_host_appearing(fresh_registry):
    """A host that was NOT previously known but appears in the refresh
    is added with default state (count=0, is_down=False)."""
    state = _install_state(fresh_registry, ["h1", "h2"])

    new_nodes = [_make_node("h1"), _make_node("h2"), _make_node("h3")]
    fresh_registry._merge_new_nodes(state, new_nodes)

    assert "h3" in state.nodes
    assert state.nodes["h3"].is_down is False
    assert state.nodes["h3"].connection_count == 0


def test_merge_clears_force_refresh(fresh_registry):
    """A successful refresh clears the `force_refresh` flag — any
    in-flight mark_failed flips set during the failed refresh are now
    stale (we have a fresh authoritative topology)."""
    state = _install_state(fresh_registry, ["h1"])
    state.force_refresh = True

    fresh_registry._merge_new_nodes(state, [_make_node("h1")])

    assert state.force_refresh is False


# ------------------------------------------------------- node recovery

def test_mark_up_clears_down_flag(fresh_registry):
    """node_recovery (stress, every outage cycle): nothing ever cleared
    is_down, so a node that failed one connect stayed "down" for the life
    of the process. A successful connect must clear it."""
    state = _install_state(fresh_registry, ["h1"])
    fresh_registry.mark_failed("X", "h1")
    assert state.nodes["h1"].is_down is True

    fresh_registry.mark_up("X", "h1")

    assert state.nodes["h1"].is_down is False
    assert state.nodes["h1"].is_down_since == 0.0


def test_merge_clears_down_flag_once_listed_past_grace(fresh_registry):
    """The inactive universe gets no app connects, so refresh is the
    recovery signal there: still listed by yb_servers() and down for
    longer than the reconnect TTL → recovered."""
    from psycopg.yb.registry import _DOWN_RECOVERY_GRACE_S
    state = _install_state(fresh_registry, ["h1", "h2"])
    state.nodes["h2"].is_down = True
    state.nodes["h2"].is_down_since = time.monotonic() - (_DOWN_RECOVERY_GRACE_S + 1)

    fresh_registry._merge_new_nodes(state, [_make_node("h1"), _make_node("h2")])

    assert state.nodes["h2"].is_down is False


def test_merge_keeps_unlisted_down_node_down_past_grace(fresh_registry):
    """Recovery via refresh needs the host to be listed again."""
    from psycopg.yb.registry import _DOWN_RECOVERY_GRACE_S
    state = _install_state(fresh_registry, ["h1", "h2"])
    state.nodes["h2"].is_down = True
    state.nodes["h2"].is_down_since = time.monotonic() - (_DOWN_RECOVERY_GRACE_S + 1)

    fresh_registry._merge_new_nodes(state, [_make_node("h1")])

    assert state.nodes["h2"].is_down is True


# ------------------------------------------------------- connect-timeout strikes

def test_single_connect_timeout_does_not_quarantine(fresh_registry):
    """false_quarantine (stress 64a57bb5 cycle 1): one connect timeout to
    a live node quarantined it. Timeouts need consecutive strikes."""
    from psycopg.yb.registry import _CONNECT_TIMEOUT_STRIKES
    state = _install_state(fresh_registry, ["h1"])

    for _ in range(_CONNECT_TIMEOUT_STRIKES - 1):
        fresh_registry.mark_failed("X", "h1", timeout=True)
    assert state.nodes["h1"].is_down is False

    fresh_registry.mark_failed("X", "h1", timeout=True)
    assert state.nodes["h1"].is_down is True


def test_successful_connect_resets_timeout_strikes(fresh_registry):
    from psycopg.yb.registry import _CONNECT_TIMEOUT_STRIKES
    state = _install_state(fresh_registry, ["h1"])

    for _ in range(_CONNECT_TIMEOUT_STRIKES - 1):
        fresh_registry.mark_failed("X", "h1", timeout=True)
    fresh_registry.mark_up("X", "h1")
    fresh_registry.mark_failed("X", "h1", timeout=True)

    assert state.nodes["h1"].is_down is False


def test_refused_connect_still_quarantines_immediately(fresh_registry):
    state = _install_state(fresh_registry, ["h1"])

    fresh_registry.mark_failed("X", "h1")

    assert state.nodes["h1"].is_down is True


def test_overlapping_connect_timeouts_count_as_one_strike(fresh_registry):
    """false_quarantine (r12 218880 c1): four threads timed out on one
    host within 26 ms after a single ~3 s slow spell and the driver
    counted 1/3, 2/3, quarantined. Attempts that overlap the one behind
    the last counted strike are the same slow spell."""
    state = _install_state(fresh_registry, ["h1"])
    started = time.monotonic() - 3.0   # every attempt began ~3 s ago

    for _ in range(4):
        fresh_registry.mark_failed("X", "h1", timeout=True, attempt_started=started)

    assert state.nodes["h1"].is_down is False
    assert state.nodes["h1"].connect_timeouts == 1


def test_non_overlapping_connect_timeouts_still_quarantine(fresh_registry):
    """A real outage: each attempt starts after the previous one timed
    out, so every timeout is a new strike."""
    from psycopg.yb.registry import _CONNECT_TIMEOUT_STRIKES
    state = _install_state(fresh_registry, ["h1"])

    for _ in range(_CONNECT_TIMEOUT_STRIKES):
        started = time.monotonic()
        fresh_registry.mark_failed("X", "h1", timeout=True, attempt_started=started)

    assert state.nodes["h1"].is_down is True
