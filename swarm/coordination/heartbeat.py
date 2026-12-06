"""Heartbeat monitor: telemetry at 5 Hz doubles as heartbeat; timeout 3 s (team decision).

Rules (docs/research/04-coordination.md section 4.3):
- scout s is declared failed only if s has been silent for > timeout AND at least one other scout that is
  not declared failed was heard within the last `others_window_s` (1 s = 5 telemetry periods), so a full
  blackout does not declare everyone dead. The short window matters at the start of a blackout: the last
  pre-blackout messages of different scouts arrive up to a few hundred ms apart, and with a 3 s window the
  scout heard last would still count as "heard" when the first one times out (seen on a harness tuning
  seed before this fix);
- if every alive scout is silent, it is a link outage (logged once), and nobody is declared;
- after an outage ends, nobody is declared for one more timeout (grace), so a live scout whose first
  post-outage messages were lost is not declared failed; a scout that died during the outage is then
  declared at outage_end + timeout (the T-FAULT-1 clock starts there; documented limitation);
- the same grace applies after any shorter quiet gap, i.e. any interval in which no alive scout was heard
  for longer than `others_window_s` (safety fix, Dec 6). Before, the grace needed a full outage (someone
  silent > timeout while nobody was heard), so a blackout SHORTER than the timeout never started it: when
  the link came back, the scout heard first made "another scout heard within 1 s" true, and a live scout
  whose first post-blackout messages were lost was declared failed (real-simulator falsification,
  no_false_failure counterexamples, blackouts 1.8-2.7 s). Outside quiet gaps detection is unchanged; a
  scout that dies just before or during a gap is declared at gap_end + timeout at the latest;
- a declared scout that is heard again rejoins (false declarations are harmless by design).
"""
from __future__ import annotations

from swarm.interfaces import Event


class HeartbeatMonitor:
    def __init__(self, scout_ids, timeout_s: float = 3.0, t0: float = 0.0, others_window_s: float = 1.0):
        self.timeout = timeout_s
        self.others_window = others_window_s
        self.last_heard = {s: t0 for s in scout_ids}
        self.declared = {s: False for s in scout_ids}
        self.in_outage = False
        self.outage_end_t = -1e9
        self.in_gap = False              # no alive scout heard within others_window (any length of quiet)
        self.gap_end_t = -1e9
        self.declared_at: dict = {}

    def heard(self, scout_id: str, t: float) -> bool:
        """Record a message from scout_id at time t. Returns True if this is a rejoin."""
        if scout_id not in self.last_heard:
            return False
        self.last_heard[scout_id] = max(self.last_heard[scout_id], t)
        if self.declared[scout_id]:
            self.declared[scout_id] = False
            return True
        return False

    def alive(self) -> list:
        return [s for s in self.last_heard if not self.declared[s]]

    def check(self, t: float) -> tuple:
        """Returns (newly_declared_failed_ids, events)."""
        events, failed = [], []
        alive = self.alive()
        if not alive:
            return failed, events
        silent = [s for s in alive if t - self.last_heard[s] > self.timeout]
        heard = [s for s in alive if t - self.last_heard[s] <= self.others_window]
        if not heard:
            self.in_gap = True
        elif self.in_gap:
            self.in_gap = False
            self.gap_end_t = t
        if silent and not heard:
            if not self.in_outage:
                self.in_outage = True
                events.append(Event(t=t, type="link_outage_start", actor="c",
                                    details={"silent": sorted(silent)}))
            return failed, events
        if self.in_outage and heard:
            self.in_outage = False
            self.outage_end_t = t
            events.append(Event(t=t, type="link_outage_end", actor="c", details={"heard": sorted(heard)}))
        if t - max(self.outage_end_t, self.gap_end_t) < self.timeout:
            return failed, events
        for s in sorted(silent):
            self.declared[s] = True
            self.declared_at[s] = t
            failed.append(s)
            events.append(Event(t=t, type="hb_timeout", actor="c", details={
                "scout": s, "last_heard": round(self.last_heard[s], 3), "silent_s": round(t - self.last_heard[s], 3),
                "heard_others": sorted(heard)}))
        return failed, events
