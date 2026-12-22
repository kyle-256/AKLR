"""When a scheduled flow runs."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

BEIJING = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class FortnightlySchedule:
    """Every second week, counted from the week that starts on `anchor`. Cron cannot express it."""

    anchor: date

    @staticmethod
    def today():
        return datetime.now(BEIJING).date()

    def includes(self, day):
        return (day - self.anchor).days // 7 % 2 == 0

    def skip_reason(self, day):
        """Why a flow does not run on this day; empty when it does."""
        return "" if self.includes(day) else f"{day} is in an off week of the fortnightly schedule"


# Release Fridays are 2026-12-11 and every second Friday after it, in Beijing time; the stack check runs on the
# Sunday of the same week.
RELEASE_SCHEDULE = FortnightlySchedule(anchor=date(2026, 12, 11))
