"""Limits that sit between the strategy and the broker."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import RiskConfig


@dataclass
class RiskManager:
    cfg: RiskConfig
    peak: float = 0.0
    day: int = -1
    day_start: float = 0.0
    halted: str = ""  # reason, empty if trading is allowed
    log: list[str] = field(default_factory=list)

    def update(self, equity: float, now: float) -> None:
        d = int(now // 86400)
        if d != self.day:
            self.day, self.day_start = d, equity
            if self.halted.startswith("daily"):
                self.halted = ""
        self.peak = max(self.peak, equity)
        if self.peak > 0 and equity < self.peak * (1 - self.cfg.max_drawdown_frac):
            self._halt(f"drawdown: equity {equity:.2f} is more than {self.cfg.max_drawdown_frac:.0%} below peak {self.peak:.2f}")
        elif self.day_start > 0 and equity < self.day_start * (1 - self.cfg.daily_loss_frac) and not self.halted:
            self._halt(f"daily loss: equity {equity:.2f} vs {self.day_start:.2f} at the start of the day")

    def _halt(self, why: str) -> None:
        if self.halted != why:
            self.halted = why
            self.log.append(why)

    def budget(self, equity: float, event_cost: float, total_cost: float) -> float:
        """Dollars the strategy may still spend on this event right now."""
        if self.halted:
            return 0.0
        ev_room = self.cfg.max_event_frac * equity - event_cost
        tot_room = self.cfg.max_total_frac * equity - total_cost
        return max(0.0, min(ev_room, tot_room))

    def tradable_time(self, seconds_to_close: float) -> bool:
        return self.cfg.min_tte_sec <= seconds_to_close <= self.cfg.max_tte_sec
