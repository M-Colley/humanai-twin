"""Run allocated synthetic exhibits, immediate assisted trials and delayed unaided trials."""

import argparse
import csv
import getpass
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import closing, contextmanager, nullcontext
from datetime import date
from pathlib import Path

import study

SCHEDULE = (
    "slot",
    "participant",
    "period",
    "condition",
    "set",
    "immediate_response",
    "confidence_pct",
    "response_seconds",
)
EXHIBIT = ("set", "display_card", "field_note", "immediate_cue", "immediate_key")


def schedule(folder):
    with (folder / "schedule.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(SCHEDULE):
            raise ValueError("Unknown schedule format.")
        return list(reader)


def allocation(folder):
    key, sessions, _ = study.collection(folder)
    rows = schedule(folder)
    expected = {(v["participant"], v["period"], v["condition"], v["set"]) for v in key.values()}
    actual = {(r["participant"], r["period"], r["condition"], r["set"]) for r in rows}
    by_slot = {(r["slot"], r["participant"]) for r in rows}
    if (
        len(rows) != len(expected)
        or expected != actual
        or len(by_slot) != len(sessions)
        or {s for s, _ in by_slot} != {str(i) for i in range(1, len(sessions) + 1)}
    ):
        raise ValueError("Schedule differs from the original allocation.")
    response = study.read_csv(folder / "responses.csv", study.RESPONSE, "trial")
    if set(response) != set(key):
        raise ValueError("The runner needs every originally allocated follow-up cue.")
    return rows, sessions, response


@contextmanager
def journal(folder):
    # Each answer is committed before the next prompt. Only the facilitator can access this folder.
    with closing(sqlite3.connect(folder / "study-session.sqlite3", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS allocation (digest TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS visits (pid TEXT, phase TEXT, day TEXT, budget INTEGER,
                PRIMARY KEY(pid,phase));
            CREATE TABLE IF NOT EXISTS visit_days (pid TEXT, phase TEXT, day TEXT, PRIMARY KEY(pid,phase,day));
            CREATE TABLE IF NOT EXISTS exposure (pid TEXT, exhibit TEXT, part TEXT, uid TEXT,
                PRIMARY KEY(pid,exhibit,part));
            CREATE TABLE IF NOT EXISTS skipped_confidence (pid TEXT, item TEXT, PRIMARY KEY(pid,item));
            CREATE TABLE IF NOT EXISTS presentations (pid TEXT, phase TEXT, item TEXT, audit TEXT);
            CREATE TABLE IF NOT EXISTS trials (pid TEXT, phase TEXT, item TEXT, response TEXT,
                confidence INTEGER, elapsed REAL, audit TEXT, PRIMARY KEY(pid,phase,item));
        """)
        digest = hashlib.sha256((folder / "key.csv").read_bytes()).hexdigest()
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT digest FROM allocation").fetchone()
            if row is None:
                db.execute("INSERT INTO allocation VALUES (?)", (digest,))
            elif row["digest"] != digest:
                raise ValueError("The session journal belongs to another allocation.")
        yield db


@contextmanager
def active_slot(folder, pid):
    # A process crash releases the SQLite reservation. Other enrollment slots remain usable.
    with closing(sqlite3.connect(folder / (pid + ".lock.sqlite3"), timeout=0)) as guard:
        try:
            guard.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ValueError("Another session is using this enrollment slot.") from exc
        yield


def visit(db, pid, phase, budget=None):
    today = date.today().isoformat()
    with db:
        db.execute("INSERT OR IGNORE INTO visits VALUES(?,?,?,?)", (pid, phase, today, budget))
        saved = db.execute(
            "SELECT day,budget FROM visits WHERE pid=? AND phase=?", (pid, phase)
        ).fetchone()
        if saved["budget"] != budget:
            raise ValueError(
                "Continue with the retrieval budget chosen at the start of this visit."
            )
        if today < saved["day"]:
            raise ValueError("Check the local calendar date before resuming this visit.")
        db.execute("INSERT OR IGNORE INTO visit_days VALUES(?,?,?)", (pid, phase, today))


def answer(prompt, *, allow_missing=False):
    while True:
        result = input(prompt).strip()
        if result == "/stop":
            raise KeyboardInterrupt
        if allow_missing and result == "/skip":
            return ""
        if result and len(result) <= 32000:
            return result
        print("Enter an answer or use /stop to pause.")


def choice(prompt, options):
    while True:
        result = answer(prompt).casefold()
        if result in options:
            return result
        print("Choose one of the listed options.")


def clear():
    if sys.stdout.isatty():
        print("\033[2J\033[3J\033[H", end="", flush=True)


def owner_vault(folder, pid, stdin):
    from aitwin.vault import Vault

    path = folder / (pid + ".vault")
    password = input() if stdin else getpass.getpass("Study vault passphrase: ")
    if path.exists():
        return Vault.open(path, password)
    if not stdin and password != getpass.getpass("Confirm new passphrase: "):
        raise ValueError("The passphrases differed.")
    return Vault.create(path, password)


def earlier(vault):
    from aitwin.capture import observation

    description = answer("Earlier study experience (omit names, or /stop): ")
    reaction = choice(
        "Your reaction [positive/neutral/negative/unspecified]: ",
        {"positive", "neutral", "negative", "unspecified"},
    )
    if choice("Keep this description and reaction for recall [yes/no]? ", {"yes", "no"}) == "yes":
        vault.add(observation(description, reaction=reaction, uses=["recall"]))
        print("Earlier study experience approved.")


def encounter(db, vault, pid, periods, cards):
    from aitwin.capture import observation

    for row in periods:
        name = row["set"]
        for field in ("display_card", "field_note"):
            if db.execute(
                "SELECT 1 FROM exposure WHERE pid=? AND exhibit=? AND part=?", (pid, name, field)
            ).fetchone():
                continue
            clear()
            print("Exhibit card" if field == "display_card" else "Facilitator field note")
            text = cards[name][field]
            print(text)
            keep = (
                choice("Keep this observation for later recall [yes/no]? ", {"yes", "no"})
                == "yes"
            )
            uid = None
            if keep:
                key = hashlib.sha256(f"study-exhibit/{pid}/{name}/{field}".encode()).hexdigest()
                uid, _ = vault.add_once(observation(text, uses=["recall"]), ingest_key=key)
            with db:
                db.execute("INSERT INTO exposure VALUES(?,?,?,?)", (pid, name, field, uid))
    clear()


def initial_state(db, pid, row):
    saved = db.execute(
        "SELECT response,confidence FROM trials WHERE pid=? AND phase='initial' AND item=?",
        (pid, row["period"]),
    ).fetchone()
    if saved is None:
        return "complete" if row["immediate_response"] or row["response_seconds"] else "new"
    if saved["response"] and saved["confidence"] is None:
        skipped = db.execute(
            "SELECT 1 FROM skipped_confidence WHERE pid=? AND item=?", (pid, row["period"])
        ).fetchone()
        if not skipped:
            return "confidence"
    return "complete"


def collect_confidence(db, pid, item):
    while True:
        value = answer(
            f"Confidence in your submitted answer for period {item} (0 to 100, or /skip): ",
            allow_missing=True,
        )
        if not value:
            with db:
                db.execute("INSERT INTO skipped_confidence VALUES(?,?)", (pid, item))
            return
        if value.isascii() and value.isdigit() and len(value) <= 3 and 0 <= int(value) <= 100:
            with db:
                db.execute(
                    "UPDATE trials SET confidence=? WHERE pid=? AND phase='initial' AND item=?",
                    (int(value), pid, item),
                )
            return
        print("Enter a whole percentage from 0 to 100 or /skip.")


def run_trial(db, pid, phase, item, cue, shown=(), audit=None, *, evidence_guard=None):
    if db.execute(
        "SELECT 1 FROM trials WHERE pid=? AND phase=? AND item=?", (pid, phase, item)
    ).fetchone():
        return False
    with evidence_guard if evidence_guard is not None else nullcontext():
        clear()
        with db:
            db.execute(
                "INSERT INTO presentations VALUES(?,?,?,?)",
                (pid, phase, item, json.dumps(audit or {})),
            )
        start = time.monotonic()
        print(cue)
        for hit in shown:
            print(hit["description"])
        sys.stdout.flush()
    value = answer("Your answer (/skip for missing, /stop to pause): ", allow_missing=True)
    elapsed = round(time.monotonic() - start, 3)
    with db:
        db.execute(
            "INSERT INTO trials VALUES(?,?,?,?,?,?,?)",
            (pid, phase, item, value, None, elapsed, json.dumps(audit or {})),
        )
    if phase == "initial" and value:
        collect_confidence(db, pid, item)
    clear()
    return True


def initial(db, vault, pid, periods, cards, limit, one_period):
    from aitwin.model import PersonalModel

    if limit < 1:
        raise ValueError("Choose a positive retrieval budget.")
    if all(initial_state(db, pid, row) == "complete" for row in periods):
        return
    visit(db, pid, "initial", limit)
    encounter(db, vault, pid, periods, cards)
    for row in periods:
        item = row["period"]
        state = initial_state(db, pid, row)
        if state == "complete":
            continue
        if state == "confidence":
            collect_confidence(db, pid, item)
            if one_period:
                break
            continue
        cue = cards[row["set"]]["immediate_cue"]
        condition = row["condition"]
        hits = []
        guard = None
        audit = {"condition": condition, "set": row["set"], "evidence_ids": []}
        if condition != "unaided":
            revision, records = vault.records_with_revision()
            eligible = [
                r
                for r in records
                if r.get("kind") != "comparison" and "recall" in r.get("uses", [])
            ]
            weight = 0.25 if condition == "personal" else 0.0
            hits = PersonalModel(eligible, preference_weight=weight).recall(cue, limit=limit)
            guard = vault.guard_revision(revision)
            audit.update(
                weight=weight,
                limit=limit,
                revision=revision,
                eligible=len(eligible),
                rated=sum(r.get("reaction") in ("positive", "negative") for r in eligible),
                evidence_ids=[r["id"] for r in hits],
            )
        run_trial(db, pid, "initial", item, cue, hits, audit, evidence_guard=guard)
        if one_period:
            break


def followup(db, pid, session, responses, periods):
    started = db.execute(
        "SELECT day FROM visits WHERE pid=? AND phase='initial'", (pid,)
    ).fetchone()
    start = session["initial_date"] or (started["day"] if started else None)
    if not start or start > date.today().isoformat():
        raise ValueError("An initial visit must precede follow-up.")
    if any(initial_state(db, pid, row) != "complete" for row in periods):
        raise ValueError(
            "Complete or explicitly skip each assigned initial trial and confidence response before follow-up."
        )
    answered = {
        r["item"]
        for r in db.execute("SELECT item FROM trials WHERE phase='delayed' AND pid=?", (pid,))
    }
    if all(
        row["response"] or item in answered
        for item, row in responses.items()
        if row["participant"] == pid
    ):
        return
    visit(db, pid, "delayed")
    for item, row in responses.items():
        if row["participant"] == pid and not row["response"]:
            run_trial(db, pid, "delayed", item, row["cue"])


def export(folder, dest, db, periods, sessions, responses):
    # All queries share one SQLite snapshot even when another participant is responding.
    with db:
        db.execute("BEGIN")
        visits = db.execute(
            "SELECT pid,phase,day FROM visits UNION SELECT pid,phase,day FROM visit_days ORDER BY pid,phase,day"
        ).fetchall()
        trials = db.execute("SELECT * FROM trials ORDER BY pid,phase,item").fetchall()
        presentations = db.execute("SELECT * FROM presentations ORDER BY rowid").fetchall()
    index = {(r["participant"], r["period"]): r for r in periods}
    days = {}
    for row in visits:
        days.setdefault((row["pid"], row["phase"]), set()).add(row["day"])
    for (pid, phase), dates in days.items():
        col = phase + "_date"
        if sessions[pid][col] and sessions[pid][col] not in dates:
            raise ValueError(
                "Manual and collected visit dates differ. Resolve the private source dates."
            )
        # The original paired estimand requires one date per visit. Preserve all actual dates
        # separately and exclude multi-day visits from its timing eligibility.
        sessions[pid][col] = next(iter(dates)) if len(dates) == 1 else ""
    for row in trials:
        if row["phase"] == "delayed":
            target = responses[row["item"]]
            if target["response"] not in ("", row["response"]):
                raise ValueError(
                    "A delayed answer differs between the collection journal and template."
                )
            target["response"] = row["response"]
        else:
            target = index[(row["pid"], row["item"])]
            if target["immediate_response"] not in ("", row["response"]):
                raise ValueError(
                    "An immediate answer differs between the collection journal and template."
                )
            target.update(
                immediate_response=row["response"],
                confidence_pct=row["confidence"],
                response_seconds=row["elapsed"],
            )
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("key.csv", "design.json", "exhibits.csv"):
        shutil.copyfile(folder / name, dest / name)
    study.write_csv(dest / "schedule.csv", SCHEDULE, periods)
    study.write_csv(dest / "sessions.csv", study.DATES, sessions.values())
    study.write_csv(
        dest / "visit_days.csv",
        ("participant", "phase", "date"),
        ({"participant": r["pid"], "phase": r["phase"], "date": r["day"]} for r in visits),
    )
    study.write_csv(dest / "responses.csv", study.RESPONSE, responses.values())
    with (dest / "evidence.jsonl").open("x", encoding="utf-8") as target:
        for r in presentations:
            entry = {
                "participant": r["pid"],
                "phase": r["phase"],
                "item": r["item"],
                **json.loads(r["audit"]),
            }
            target.write(json.dumps(entry) + "\n")
    study.collection(dest)


def score(packet):
    """Collect binary judgements in a blinded packet, saving each before continuing."""
    with active_slot(packet.parent, packet.name):
        rows = study.read_csv(packet, study.RATING, "trial")
        if any(r["correct"] not in ("", "0", "1") for r in rows.values()):
            raise ValueError("Packet contains an invalid binary grade.")
        for row in rows.values():
            if row["correct"]:
                continue
            clear()
            print(
                row["cue"],
                "Criterion: " + row["criterion"],
                "Response: " + row["response"],
                sep="\n",
            )
            value = choice("Grade [0/1/skip] or /stop: ", {"0", "1", "skip"})
            if value == "skip":
                continue
            notes = input("Unsupported details (blank for none): ").strip()
            if notes == "/stop":
                raise KeyboardInterrupt
            row.update(correct=value, unsupported_notes=notes)
            # Readers either see the old packet or one complete, newly graded packet.
            fd, name = tempfile.mkstemp(dir=packet.parent)
            temporary = Path(name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=study.RATING)
                    writer.writeheader()
                    writer.writerows(rows.values())
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temporary, packet)
            finally:
                temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    scoring = sub.add_parser("score", help="rate one condition-blinded packet")
    scoring.add_argument("packet", type=Path)
    for name in ("earlier", "initial", "followup", "export"):
        cmd = sub.add_parser(name)
        cmd.add_argument("folder", type=Path)
        if name == "export":
            cmd.add_argument("destination", type=Path)
            continue
        cmd.add_argument("--slot", type=int, required=True)
        if name != "followup":
            cmd.add_argument(
                "--password-stdin",
                action="store_true",
                help="use first line as study vault passphrase for scripted rehearsals",
            )
        if name == "initial":
            cmd.add_argument(
                "--limit",
                type=int,
                default=2,
                help="same positive retrieval budget in both assisted conditions",
            )
            cmd.add_argument("--one-period", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.phase == "score":
            score(args.packet)
            return 0
        periods, sessions, responses = allocation(args.folder)
        with journal(args.folder) as db:
            if args.phase == "export":
                export(args.folder, args.destination, db, periods, sessions, responses)
            else:
                assigned = sorted(
                    (r for r in periods if int(r["slot"]) == args.slot),
                    key=lambda r: int(r["period"]),
                )
                if not assigned:
                    raise ValueError("Unknown enrollment slot.")
                pid = assigned[0]["participant"]
                with active_slot(args.folder, pid):
                    if args.phase == "followup":
                        followup(db, pid, sessions[pid], responses, assigned)
                    else:
                        entered = {
                            r["phase"]
                            for r in db.execute("SELECT phase FROM visits WHERE pid=?", (pid,))
                        }
                        if "delayed" in entered or sessions[pid]["delayed_date"]:
                            raise ValueError("The delayed visit has already started.")
                        if args.phase == "earlier" and (
                            "initial" in entered or sessions[pid]["initial_date"]
                        ):
                            raise ValueError(
                                "Record earlier experiences before the initial visit."
                            )
                        with owner_vault(args.folder, pid, args.password_stdin) as vault:
                            if args.phase == "earlier":
                                earlier(vault)
                            else:
                                cards = study.read_csv(
                                    args.folder / "exhibits.csv", EXHIBIT, "set"
                                )
                                initial(
                                    db, vault, pid, assigned, cards, args.limit, args.one_period
                                )
    except (EOFError, KeyboardInterrupt):
        print("Session paused. Previously submitted answers are saved.")
        return 2
    except (OSError, ValueError, csv.Error, sqlite3.Error, KeyError) as exc:
        print(f"Study error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
