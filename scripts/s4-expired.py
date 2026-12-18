"""Names the pods of the serving rounds and finds those past their deadline.

A pod of the serving rounds is named rl-s4-<round>-until-<YYYYMMDDTHHMMZ>:
the time, in UTC, by which it deletes itself, given to scripts/s4-start.sh as
DEADLINE too, which ends the pod's limit there when its container started
late. The operator's check, from outside the pod, deletes every such pod still
listed MARGIN minutes after that time, and any pod named rl-s4- whose name
gives no deadline.

name: prints the name of a pod of ROUND created now (or at --at) with a limit
of LIMIT minutes, the deadline rounded up to the minute.

expired: reads the JSON of a listing of pods (a list of objects with "id" and
"name", or an object holding such a list under "pods", "data" or "items")
from FILE or standard input, and prints one tab-separated line per pod to
delete: its id, its name and why. Exit status 0 when none is listed, 3 when
some are. Standard library only.

usage: python3 scripts/s4-expired.py name --round R --limit-min M [--at ISO]
       python3 scripts/s4-expired.py expired [FILE] [--margin-min 15] [--now ISO]
"""

import argparse
import datetime as dt
import json
import math
import re
import sys

ROUNDS = ("R0", "G1", "R1", "R2a", "R2b", "R2c", "M9")
NAME = re.compile(r"^rl-s4-(" + "|".join(ROUNDS) + r")-until-(\d{8}T\d{4}Z)$")


def parse_time(s):
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise SystemExit(f"{s}: give a time zone")
    return t.astimezone(dt.timezone.utc)


def name(round_, limit_min, at):
    if round_ not in ROUNDS:
        raise SystemExit(f"round {round_}: want one of {', '.join(ROUNDS)}")
    end = at + dt.timedelta(minutes=limit_min)
    if end.second or end.microsecond:
        end = end.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    return f"rl-s4-{round_}-until-{end:%Y%m%dT%H%MZ}"


def pods_of(listing):
    if isinstance(listing, dict):
        for key in ("pods", "data", "items"):
            if isinstance(listing.get(key), list):
                return listing[key]
        raise SystemExit("no list of pods in the listing")
    if not isinstance(listing, list):
        raise SystemExit("the listing is neither a list nor an object")
    return listing


def expired(listing, now, margin_min):
    out = []
    for p in pods_of(listing):
        n = str(p.get("name") or "")
        if not n.startswith("rl-s4-"):
            continue
        m = NAME.match(n)
        if not m:
            out.append((str(p.get("id")), n, "no deadline in the name"))
            continue
        end = dt.datetime.strptime(m.group(2), "%Y%m%dT%H%MZ").replace(tzinfo=dt.timezone.utc)
        if now >= end + dt.timedelta(minutes=margin_min):
            late = math.floor((now - end).total_seconds() / 60)
            out.append((str(p.get("id")), n, f"{late} min past its deadline"))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("name")
    n.add_argument("--round", required=True)
    n.add_argument("--limit-min", required=True, type=float)
    n.add_argument("--at", help="creation time, ISO 8601 with a zone; default now")
    e = sub.add_parser("expired")
    e.add_argument("file", nargs="?")
    e.add_argument("--margin-min", type=float, default=15)
    e.add_argument("--now", help="ISO 8601 with a zone; default now")
    a = p.parse_args(argv)
    if a.cmd == "name":
        at = parse_time(a.at) if a.at else dt.datetime.now(dt.timezone.utc)
        print(name(a.round, a.limit_min, at))
        return 0
    text = open(a.file, encoding="utf-8").read() if a.file else sys.stdin.read()
    now = parse_time(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    rows = expired(json.loads(text), now, a.margin_min)
    for row in rows:
        print("\t".join(row))
    return 3 if rows else 0


if __name__ == "__main__":
    sys.exit(main())
