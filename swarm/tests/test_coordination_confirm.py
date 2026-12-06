"""Confirm-task budget and the mission-complete rule with perception on (coordination fix, Dec 5).

With real perception every look can start a new TENTATIVE track, so "complete when no track needs a confirm"
alone need not terminate. These tests pin the two rules that bound the confirm work: a confidence floor for
confirm tasks and a bounded post-coverage drain window."""
from __future__ import annotations

from dataclasses import replace

from swarm.coordination import CoordParams, GridMap, TagStore, TrackState
from swarm.coordination.controller import CoordinatorController
from swarm.interfaces import ScenarioConfig, Tag


def _tag(tid, scout, x, y, conf, t=0.0, var=4.6):
    return Tag(tag_id=tid, scout_id=scout, t_first=t, t_last=t + 2, est_x=x, est_y=y, cov_xx=var, cov_xy=0.0,
               cov_yy=var, confidence=conf, n_hits=4, n_frames_in_view=5, task_id=None)


def test_confirm_floor_skips_low_confidence_tracks():
    p = replace(CoordParams(), confirm_min_conf=0.35)
    ts = TagStore(p)
    ts.ingest([_tag("s0-0", "s0", 100, 100, 0.25)], t=1)           # weak first look
    ts.ingest([_tag("s0-1", "s0", 300, 100, 0.60)], t=1)           # plausible first look
    weak, good = ts.tracks
    assert weak.state == good.state == TrackState.TENTATIVE
    assert not ts.needs_confirm(weak, t=100) and ts.needs_confirm(good, t=100)
    assert weak.conf < p.report_p                                   # floor < report_p: no reported track is skipped
    assert p.confirm_min_conf < p.report_p


def _coord(**over):
    cfg = ScenarioConfig(seed=0, map_size="small", frames=False)
    g = GridMap.from_polygons(120, 120, 10, (15, 15))
    p = replace(CoordParams.from_scenario(cfg), **over)
    c = CoordinatorController(cfg, g, {"s0": (15, 15), "s1": (25, 15), "s2": (35, 15)}, (20, 5, 0), p)
    return c


def test_mission_completes_at_once_when_queue_is_drained():
    c = _coord(confirm_drain_s=60.0)
    assert c._check_complete(10.0) == [] and not c.mission_complete      # coverage not done
    c.cov.covered[:] = True
    ev = c._check_complete(20.0)
    assert c.mission_complete and [e.type for e in ev] == ["coverage_complete", "mission_complete"]
    assert ev[-1].details["end_rule"] == "queue_drained"


def test_drain_window_bounds_the_confirm_queue():
    c = _coord(confirm_drain_s=60.0, confirm_min_age_s=0.0)
    c.tags.ingest([_tag("s0-0", "s0", 60, 60, 0.6)], t=1.0)
    assert c.tags.needs_confirm(c.tags.tracks[0], 1e6)
    c.cov.covered[:] = True
    c._check_complete(100.0)
    assert c.t_cov_done == 100.0 and not c.mission_complete             # track still needs a confirm
    c._check_complete(159.0)
    assert not c.mission_complete
    assert c._allocate_confirms(160.0) == []                             # window over: no new confirm tasks
    ev = c._check_complete(160.0)
    assert c.mission_complete and ev[-1].details["end_rule"] == "drain_window"
    assert ev[-1].details["confirms_left_unissued"] == 1


def test_open_confirm_task_delays_completion_past_the_window():
    c = _coord(confirm_drain_s=10.0)
    c.cov.covered[:] = True
    c.confirms["C0001-s0"] = {"scout": "s0", "t_done": None}             # an open task finishes first
    c._check_complete(0.0)
    c._check_complete(50.0)
    assert not c.mission_complete
    del c.confirms["C0001-s0"]
    c._check_complete(51.0)
    assert c.mission_complete
