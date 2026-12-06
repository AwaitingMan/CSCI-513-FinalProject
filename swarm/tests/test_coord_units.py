"""Unit tests for swarm/coordination (one mechanism per test)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from scipy import ndimage

from swarm.coordination import (CoordParams, CoverageMap, GridMap, HeartbeatMonitor, ScoutController, TagStore,
                                TrackState, cbf_filter, nfz_signed_distance, plan_global_replan, plan_initial,
                                plan_transit, reachable_cells, score_victims)
from swarm.coordination.allocator import hungarian
from swarm.coordination.planner import cells_to_waypoints, check_path
from swarm.interfaces import Status, Tag, Task, TaskAck, Telemetry


# ---------------------------------------------------------------------- grid
def _grid(nfz=True, obst=True):
    """10 m cells as in the simulator (450 x 300 m: 30 rows x 45 cols)."""
    polys = [Polygon([(200, 140), (260, 140), (260, 200), (200, 200)])] if nfz else []
    cells = np.zeros((30, 45), bool)
    if obst:
        cells[15:21, 12:18] = True
    return GridMap.from_polygons(450, 300, 10, (15, 15), nfz_polys=polys, obstacle_cells=cells)


def _imaged(g, paths):
    """Cells whose centre is within cover_r of a visited cell centre (the planner's camera model)."""
    v = np.zeros(g.shape, bool)
    for path in paths:
        for c in path:
            v[c] = True
    return ndimage.binary_dilation(v, structure=g.cover_kernel)


def test_reach_is_the_simulator_definition_and_fly_keeps_nfz_margin():
    from swarm.interfaces import ScenarioConfig
    from swarm.sim.scenario import generate_public, reachable_cells as sim_reachable
    pub = generate_public(ScenarioConfig(seed=0, map_size="small"))
    g = GridMap.from_public(pub)                       # raises if reach != PublicScenario.reachable
    assert np.array_equal(g.reach, sim_reachable(pub.grid, pub.base_cell)) and g.cell_m == 10.0
    assert g.fly.any() and not (g.fly & ~g.reach).any()
    assert (g.nfz_dist[g.fly] >= 17.0).all()          # 15 m margin + 2 m segment/corner allowance
    assert g.coverable.sum() >= 0.99 * g.reach.sum()


def test_reachable_cells_conservative_nfz_and_pockets():
    poly = Polygon([(61, 61), (89, 61), (89, 89), (61, 89)])          # strictly inside cell (2, 2)
    edge = Polygon([(150, 150), (180, 150), (180, 180)])              # touches 4 cells incl. corners
    cells = np.zeros((10, 10), bool)
    cells[6, 5:8] = cells[8, 5:8] = cells[7, 5] = cells[7, 7] = True   # ring of obstacles around (7, 6)
    g = GridMap.from_polygons(300, 300, 30, (15, 15), nfz_polys=[poly, edge], obstacle_cells=cells)
    R = reachable_cells(g)
    assert g.nfz[2, 2] and not g.nfz[2, 3]
    assert g.nfz[5, 5] and g.nfz[4, 4] and g.nfz[5, 6]               # touching a cell edge/corner blocks it
    assert not R[7, 6]                                                 # enclosed pocket excluded
    assert R[0, 0] and R.sum() == 100 - (g.nfz | cells).sum() - 1
    with pytest.raises(ValueError):
        reachable_cells(GridMap.from_polygons(300, 300, 30, (75, 75), nfz_polys=[poly]))


# ---------------------------------------------------------------------- planner
def test_initial_plan_covers_everything_connected_balanced_and_nfz_safe():
    g = _grid()
    plan = plan_initial(g, {"s0": (8, 8), "s1": (18, 8), "s2": (8, 18)}, np.random.default_rng(0))
    for s, path in plan.paths.items():
        ok_adj, ok_fly = check_path(g, path)
        assert ok_adj and ok_fly
    assert (_imaged(g, plan.paths.values()) >= g.coverable).all()      # every coverable cell imaged
    for a in range(3):                                   # regions are (almost) connected: geodesic ties can strand
        lab, n = ndimage.label(plan.labels == a, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])   # single cells
        sizes = np.bincount(lab.ravel())[1:]
        assert sizes.max() >= 0.99 * sizes.sum()
    assert plan.info["imbalance"] < 0.10
    nfz = Polygon(g.nfz_polys[0])
    for path in plan.paths.values():
        wps = cells_to_waypoints(g, path, 40.0)
        for a, b in zip(wps, wps[1:]):
            assert LineString([a[:2], b[:2]]).distance(nfz) >= 15.0       # coordinator requirement


def test_transit_to_point_near_nfz_stops_outside_margin():
    g = _grid(obst=False)
    wps = plan_transit(g, (15, 15), (195, 170), 40.0)                  # target 5 m west of the NFZ edge
    assert nfz_signed_distance(g, *wps[-1][:2]) >= 15.0
    nfz = Polygon(g.nfz_polys[0])
    assert all(LineString([a[:2], b[:2]]).distance(nfz) >= 15.0 for a, b in zip(wps, wps[1:]))


def test_global_replan_covers_uncovered_remainder():
    g = _grid()
    todo = g.reach.copy()
    todo[:, :15] = False
    plan = plan_global_replan(g, todo, {"s0": (100, 100), "s2": (400, 250)})
    for path in plan.paths.values():
        assert all(check_path(g, path))
    assert (_imaged(g, plan.paths.values()) | ~(todo & g.coverable)).all()
    assert plan.info["n_todo"] == int((todo & g.coverable).sum())


def test_coverage_map_radius_and_altitude_gate():
    g = _grid(nfz=False, obst=False)
    cm = CoverageMap(g, survey_alt_m=40.0, alt_tol_m=5.0, cover_r_m=15.0)
    assert cm.mark_point(105, 105, 20.0) == 0                          # too low: not counted
    assert cm.mark_point(105, 105, 40.0) == 9                          # 3 x 3 block of 10 m cells
    cm.mark_segment((105, 105, 40.0), (205, 105, 40.0))
    assert cm.covered[9:12, 10:21].all() and not cm.covered[8, 15] and not cm.covered[12, 15]


def test_hungarian_beats_greedy_example():
    C = np.array([[1.0, 2.0], [2.0, 100.0]])      # greedy takes (0,0) then (1,1) = 101; optimum 4
    pairs = hungarian(C)
    assert sorted(pairs) == [(0, 1), (1, 0)]


# ---------------------------------------------------------------------- tag store
def _tag(tid, scout, x, y, conf, t=0.0, var=4.6, task=None):
    return Tag(tag_id=tid, scout_id=scout, t_first=t, t_last=t + 2, est_x=x, est_y=y, cov_xx=var, cov_xy=0.0,
               cov_yy=var, confidence=conf, n_hits=4, n_frames_in_view=5, task_id=task)


def test_tagstore_dedup_merge_and_new_track():
    ts = TagStore(CoordParams())
    ts.ingest([_tag("s0-0", "s0", 100, 100, 0.9)], t=1)
    ts.ingest([_tag("s0-0", "s0", 100, 100, 0.9)], t=2)                # resent copy: dropped
    assert len(ts.tracks) == 1 and len(ts.tracks[0].tag_ids) == 1 and ts.n_duplicates == 1
    ts.ingest([_tag("s1-0", "s1", 102, 101, 0.9, t=10)], t=12)        # other scout, inside gate: merged
    assert len(ts.tracks) == 1 and ts.tracks[0].scouts_seen == ["s0", "s1"]
    assert abs(ts.tracks[0].x[0] - 101) < 0.1                           # independent scouts: equal weights
    ts.ingest([_tag("s2-0", "s2", 160, 100, 0.9)], t=13)              # far away: new track
    assert len(ts.tracks) == 2


def test_tagstore_same_scout_looks_share_gps_error():
    p = CoordParams()
    ts = TagStore(p)
    for k in range(6):
        ts.ingest([_tag(f"s0-{k}", "s0", 100, 100, 0.9, t=5.0 * k)], t=5.0 * k + 3)
    tr = ts.tracks[0]
    assert tr.sigma_max >= p.gps_sigma_m - 1e-6                         # 6 correlated looks != 6 independent
    assert tr.state == TrackState.TENTATIVE                            # needs an independent look to confirm
    ts.ingest([_tag("s1-0", "s1", 101, 100, 0.9, t=40)], t=43)
    assert tr.sigma_max <= p.confirm_sigma_m and tr.state == TrackState.CONFIRMED


def test_tagstore_states_and_final_list():
    p = CoordParams()
    ts = TagStore(p)
    ts.ingest([_tag("s0-0", "s0", 50, 50, 0.95)], t=0)
    ts.ingest([_tag("s1-0", "s1", 50.5, 50, 0.95, t=5)], t=7)
    tr = ts.tracks[0]
    assert tr.state == TrackState.CONFIRMED and tr.conf >= 0.85
    for k in range(6):
        ts.apply_negative(tr.track_id, t=20 + k, why="confirm_miss")
    assert tr.state == TrackState.REJECTED and tr.conf <= 0.15
    ts.ingest([_tag("s0-1", "s0", 200, 200, 0.7)], t=30)
    assert [v["track_id"] for v in ts.final_list()] == [ts.tracks[1].track_id]


def test_low_confidence_look_never_worse_than_a_miss():
    p = CoordParams()
    ts = TagStore(p)
    ts.ingest([_tag("s0-0", "s0", 50, 50, 0.95)], t=0)
    l0 = ts.tracks[0].l
    ts.ingest([_tag("s1-0", "s1", 51, 50, 0.001, t=5)], t=7)           # clutter-like tag inside the gate
    assert ts.tracks[0].l == pytest.approx(l0 + p.neg_llr)


def test_sweep_negative_evidence_needs_a_long_enough_pass():
    p = CoordParams()
    ts = TagStore(p)
    ts.ingest([_tag("s0-0", "s0", 100, 100, 0.6)], t=0)
    l0 = ts.tracks[0].l
    for k in range(40):                                                 # s1 flies over at 8 m/s, 5 Hz
        x = 60 + 1.6 * k
        ts.observe_pass("s1", x, 100, 40.0, 10 + 0.2 * k, sweeping=True)
    ts.observe_pass("s1", 300, 100, 40.0, 18.2, sweeping=True)
    assert ts.process_pending_negative(19.0) == [] and ts.tracks[0].l == l0       # grace not over yet
    ts.process_pending_negative(40.0)
    assert ts.tracks[0].l == pytest.approx(l0 + p.neg_llr)


# ---------------------------------------------------------------------- heartbeat
def test_heartbeat_declares_only_when_others_heard_and_rejoins():
    hb = HeartbeatMonitor(["s0", "s1", "s2"], timeout_s=3.0)
    t = 0.0
    failed_at = None
    while t < 10:
        for s in ("s0", "s2"):
            hb.heard(s, t)
        if t < 2.0:
            hb.heard("s1", t)
        f, _ = hb.check(t)
        if f:
            failed_at = (t, f)
            break
        t = round(t + 0.2, 6)
    assert failed_at[1] == ["s1"] and 4.8 < failed_at[0] <= 5.0          # last heard 1.8 s + 3 s timeout
    assert hb.heard("s1", 12.0) is True and "s1" in hb.alive()


def test_heartbeat_full_blackout_is_an_outage_with_grace():
    hb = HeartbeatMonitor(["s0", "s1", "s2"], timeout_s=3.0)
    evs = []
    for k in range(200):
        t = k * 0.1
        blackout = 5.0 <= t < 15.0
        if not blackout:
            for i, s in enumerate(("s0", "s1", "s2")):
                if t >= 15.0 and s == "s2" and t < 15.6:     # s2's first post-blackout messages lost
                    continue
                if abs((t * 10 + i) % 2) < 1e-6 or t >= 15.0:
                    hb.heard(s, t)
        f, e = hb.check(t)
        evs += e
        assert not f
    assert [e.type for e in evs] == ["link_outage_start", "link_outage_end"]


# ---------------------------------------------------------------------- CBF
def _simulate_swap(n=3, use_latency=True, steps=900, dt=0.1, d_min=2.0, r_safe=5.0, vmax=8.0, amax=4.0):
    ang = np.arange(n) * 2 * np.pi / n + 0.1
    P = np.c_[40 * np.cos(ang), 40 * np.sin(ang), np.full(n, 40.0)]
    goals = -P.copy()
    goals[:, 2] = 40.0
    V = np.zeros_like(P)
    dmin = 1e9
    prevP, prevV = P.copy(), V.copy()
    for _ in range(steps):
        cmds = []
        for i in range(n):
            d = goals[i] - P[i]
            dist = np.linalg.norm(d)
            v_des = d / dist * min(vmax, math.sqrt(2 * 0.75 * amax * dist)) if dist > 1e-6 else np.zeros(3)
            src_P, src_V = (prevP, prevV) if use_latency else (P, V)
            nb = [(src_P[j] - src_P[i], src_V[j]) for j in range(n) if j != i]
            v, _ = cbf_filter(np.zeros(3), v_des, nb, r_safe=r_safe, v_max=vmax)
            cmds.append(v)
        prevP, prevV = P.copy(), V.copy()
        for i in range(n):
            dv = cmds[i] - V[i]
            nv = np.linalg.norm(dv)
            if nv > amax * dt:
                dv *= amax * dt / nv
            V[i] = V[i] + dv
            P[i] = P[i] + V[i] * dt
        for i in range(n):
            for j in range(i + 1, n):
                dmin = min(dmin, float(np.linalg.norm(P[i] - P[j])))
    arrived = bool(np.all(np.linalg.norm(P - goals, axis=1) < 2.0))
    return dmin, arrived


def test_cbf_antipodal_swap_keeps_separation_and_arrives():
    for n in (2, 3):
        dmin, arrived = _simulate_swap(n=n)
        assert dmin >= 2.0, (n, dmin)
        assert arrived, n                                                # right-hand bias: no deadlock


def test_cbf_ignores_drone_on_other_altitude_layer():
    v, info = cbf_filter(np.zeros(3), np.array([8.0, 0, 0]), [(np.array([3.0, 0, 20.0]), np.zeros(3))], r_safe=5.0)
    assert np.allclose(v, [8.0, 0, 0])


# ---------------------------------------------------------------------- scout policy
def _scout():
    g = GridMap.from_polygons(300, 300, 10, (15, 15))
    p = CoordParams()
    return ScoutController("s0", g, p, (15, 15, 0)), p


def _task(tid, epoch, kind="search", wps=((15, 15, 40), (285, 15, 40)), target=None):
    return Task(task_id=tid, epoch=epoch, kind=kind, assigned_scout="s0", issued_at=0.0, waypoints=wps,
                target_xy=target)


def _fly(sc, pos, t0, t1, inbox_fn=lambda t: [], dt=0.1, new_tags_fn=lambda t: []):
    pos = np.array(pos, float)
    outs = []
    t = t0
    while t < t1:
        o = sc.step(t, pos, np.zeros(3), inbox_fn(t), new_tags_fn(t), [])
        pos = pos + np.asarray(o.velocity) * dt
        outs.append((t, o))
        t = round(t + dt, 6)
    return pos, outs


def test_scout_acks_ignores_older_epochs_and_sends_telemetry():
    sc, p = _scout()
    o = sc.step(0.0, (15, 15, 0), np.zeros(3), [_task("S2-s0", 2)], [], [])
    acks = [m.msg for m in o.messages if isinstance(m.msg, TaskAck)]
    tel = [m.msg for m in o.messages if isinstance(m.msg, Telemetry)]
    assert acks and acks[0].task_id == "S2-s0" and tel and tel[0].status == Status.TAKEOFF
    sc.step(0.1, (15, 15, 0.3), np.zeros(3), [_task("S1-s0", 1, wps=((100, 100, 40),))], [], [])
    assert sc.search.task_id == "S2-s0" and sc.epoch == 2              # older epoch ignored


def test_scout_confirm_detour_then_resume_search():
    sc, p = _scout()
    beacon = lambda t: [_task("S1-s0", 1)] + ([_task("C1-s0", 1, "confirm", ((150, 105, 25.0),), (150, 105))]
                                               if 20 <= t < 60 else [])
    pos, outs = _fly(sc, (15, 15, 0), 0.0, 120.0, beacon)
    statuses = [o.status for _, o in outs]
    assert Status.CONFIRM in statuses
    assert "C1-s0" in sc.done_ids and sc.confirm is None
    min_z = min(o.velocity[2] for _, o in outs)
    assert min_z < 0                                                   # descended for the confirm look
    assert sc.search_idx == len(sc.search.waypoints)                  # search resumed and finished


def test_scout_resumes_lane_where_the_detour_left_it():
    """Regression (found on the 10 m grid): after a confirm detour the scout must rejoin the lane where it left
    it, not transit straight to the lane's end waypoint (that skipped the rest of the lane)."""
    sc, p = _scout()
    beacon = lambda t: [_task("S1-s0", 1)] + ([_task("C1-s0", 1, "confirm", ((150, 105, 25.0),), (150, 105))]
                                               if 20 <= t < 60 else [])
    pos = np.array((15.0, 15.0, 0.0))
    track = []
    t = 0.0
    while t < 150.0:
        o = sc.step(t, pos, np.zeros(3), beacon(t), [], [])
        pos = pos + np.asarray(o.velocity) * 0.1
        if abs(pos[2] - 40.0) < 2.0 and abs(pos[1] - 15.0) < 2.0:
            track.append(pos[0])
        t = round(t + 0.1, 6)
    xs = np.sort(np.array(track))
    assert xs.min() < 30 and xs.max() > 280
    assert np.diff(xs).max() < 3.0                                     # the whole lane y = 15 was flown


def test_scout_finishes_task_then_holds_without_link_and_buffers_tags():
    sc, p = _scout()
    link = lambda t: [_task("S1-s0", 1)] if t < 20 else []            # coordinator goes silent at t = 20
    tag = Tag(tag_id="s0-0", scout_id="s0", t_first=30, t_last=31, est_x=100, est_y=15, cov_xx=5, cov_xy=0,
              cov_yy=5, confidence=0.9, n_hits=3, n_frames_in_view=4)
    pos, outs = _fly(sc, (15, 15, 0), 0.0, 90.0, link, new_tags_fn=lambda t: [tag] if abs(t - 32.0) < 1e-6 else [])
    statuses = [o.status for _, o in outs]
    assert Status.SWEEP in statuses and statuses[-1] == Status.HOLD_NO_LINK
    assert sc.search_idx == len(sc.search.waypoints)                  # kept sweeping through the blackout
    sent = [m for _, o in outs for m in o.messages if isinstance(m.msg, Tag)]
    assert not sent and len(sc.tagq) == 1                              # buffered while the link is down
    o = sc.step(90.0, pos, np.zeros(3), [_task("S1-s0", 1)], [], [])
    assert any(isinstance(m.msg, Tag) for m in o.messages)            # flushed when the link returns


def test_idle_scout_holds_position_against_wind():
    """Regression (seen in swarm/sim): idle hold must be a position hold, not zero velocity, or wind gusts
    random-walk the scout (it drifted to 2.7 m from an NFZ)."""
    sc, p = _scout()
    beacon = lambda t: [_task("S1-s0", 1, wps=((15, 15, 40), (105, 15, 40)))]
    pos = np.array((15.0, 15.0, 0.0))
    wind = np.array([0.3, 0.2, 0.0])                                  # constant disturbance, m/s
    t, hold = 0.0, None
    while t < 150.0:
        o = sc.step(t, pos, np.zeros(3), beacon(t), [], [])
        pos = pos + (np.asarray(o.velocity) + (wind if pos[2] > 1.0 else 0.0)) * 0.1
        if o.status == Status.IDLE and hold is None:
            hold = pos.copy()
        t = round(t + 0.1, 6)
    assert hold is not None and np.linalg.norm(pos[:2] - hold[:2]) < 2.0     # zero-velocity "hold": ~40 m drift


def test_killed_scout_lands_and_goes_silent():
    sc, p = _scout()
    sc.kill(5.0)
    o = sc.step(5.0, (50, 50, 40), np.zeros(3), [_task("S1-s0", 1)], [], [])
    assert o.messages == [] and o.velocity[2] < 0 and o.status == Status.LANDING
    o = sc.step(30.0, (50, 50, 0.0), np.zeros(3), [], [], [])
    assert o.status == Status.LANDED


# ---------------------------------------------------------------------- scoring
def test_score_victims_counts_duplicates_and_false():
    truth = [(0, 0), (100, 0)]
    rep = [(1, 0), (2, 1), (100, 3), (50, 50)]
    s = score_victims(rep, truth, 5.0)
    assert s["matched"] == 2 and s["recall"] == 1.0 and s["precision"] == 0.5
    assert s["duplicates"] == 1 and s["false_reports"] == 1
