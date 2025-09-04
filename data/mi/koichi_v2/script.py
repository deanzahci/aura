#!/usr/bin/env python3
"""
CLI MI cueing (2-class): MI_GRASP vs REST  [complete version]

- Balanced sequence with run-length constraint (max_run)
- High-precision UNIX timestamps via time.time_ns() (stored as seconds with 9 decimals)
- Drift-resistant scheduling using time.monotonic() with "sleep until next absolute time"
- CSV event log + JSON meta (trial order, pre-sampled ITIs, break times, seed, clock sources, etc.)
- Local/UTC ISO strings included for human readability (alignment uses UNIX)
- Designed to align with EEG (e.g., OpenBCI) recorded on the same machine/clock

Usage:
  python mi_collect_cli.py --trials-per-class 60 --fix 2 --cue 1 --mi 4 \
    --rest-base 2 --rest-jitter 2 --block-size 40 --break-sec 45 --tz local
"""

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime, timezone
import hashlib
from typing import List

LABEL_REST = 0
LABEL_MI   = 1

# ------------------------- time helpers -------------------------

def now_unix() -> float:
    """UNIX epoch [s] with high precision."""
    return time.time_ns() / 1e9

def now_iso(tz_mode: str) -> str:
    """Human-readable ISO-8601 timestamp with timezone offset."""
    if tz_mode.upper() == "UTC":
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    return datetime.now().astimezone().isoformat(timespec="seconds")

def sleep_until(target_monotonic: float, dry: bool):
    """Sleep until absolute target time on the monotonic clock (no drift accumulation)."""
    if dry:
        return
    remaining = target_monotonic - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)

# ------------------------- sequence generation -------------------------

def _has_run(seq: List[int], run_len: int = 3) -> bool:
    """Return True if seq has any run with length >= run_len."""
    cnt = 1
    for i in range(1, len(seq)):
        cnt = cnt + 1 if seq[i] == seq[i-1] else 1
        if cnt >= run_len:
            return True
    return False

def _random_k_composition(n: int, k: int, max_part: int) -> List[int]:
    """Return k positive integers (each <= max_part) that sum to n.
    Uses a capped random distribution to satisfy both the sum and the per-part cap.
    """
    if k <= 0 or k > n:
        raise ValueError("invalid k for composition")
    # Start with 1 each, then distribute the remainder while respecting caps
    parts = [1] * k
    rem = n - k
    caps = [max_part - 1] * k  # remaining capacity for each part
    while rem > 0:
        i = random.randrange(k)
        give = min(rem, caps[i])
        if give == 0:
            # find any slot that can still accept mass
            nonfull = [j for j, c in enumerate(caps) if c > 0]
            if not nonfull:
                # Should not happen if max_part is feasible, but guard anyway
                break
            i = random.choice(nonfull)
            give = min(rem, caps[i])
        add = random.randint(1, give) if give > 1 else 1
        parts[i] += add
        caps[i]  -= add
        rem      -= add
    return parts

def balanced_random_sequence(n_each: int, max_run: int = 2, max_tries: int = 1000) -> List[int]:
    """Construct a balanced REST/MI sequence with no runs longer than max_run.
    Always succeeds for n_each>=1 and max_run>=1 by building class blocks (each <= max_run)
    and alternating them.
    """
    if n_each < 1:
        raise ValueError("trials_per_class must be >= 1")
    if max_run < 1:
        raise ValueError("max_run must be >= 1")

    # Minimum number of blocks needed to respect max_run for each class
    min_blocks = (n_each + max_run - 1) // max_run
    # Keep block count modest to avoid overly choppy sequences
    max_blocks = min(n_each, min_blocks + 4)

    for _ in range(max_tries):
        k = random.randint(min_blocks, max_blocks)
        rest_parts = _random_k_composition(n_each, k, max_run)
        mi_parts   = _random_k_composition(n_each, k, max_run)

        # Alternate blocks starting from a random class
        start_label = random.choice([LABEL_REST, LABEL_MI])

        seq = []
        r_idx = m_idx = 0
        turn = start_label
        while r_idx < k or m_idx < k:
            if turn == LABEL_REST:
                if r_idx < k:
                    seq.extend([LABEL_REST] * rest_parts[r_idx])
                    r_idx += 1
                turn = LABEL_MI
            else:
                if m_idx < k:
                    seq.extend([LABEL_MI] * mi_parts[m_idx])
                    m_idx += 1
                turn = LABEL_REST

        # Sanity checks (should always pass)
        if seq.count(LABEL_REST) == n_each and seq.count(LABEL_MI) == n_each:
            # Verify run-length just in case
            ok = True
            run = 1
            for i in range(1, len(seq)):
                run = run + 1 if seq[i] == seq[i-1] else 1
                if run > max_run:
                    ok = False
                    break
            if ok:
                return seq

    # Extremely unlikely to reach here
    raise RuntimeError("Failed to construct sequence without long runs (unexpected).")

# ------------------------- argument validation -------------------------

def validate_args(a: argparse.Namespace):
    assert a.trials_per_class >= 1, "trials_per_class must be >= 1"
    assert a.max_run >= 1, "max_run must be >= 1"
    assert a.block_size >= 1, "block_size must be >= 1"
    assert a.rest_base >= 0, "rest_base must be >= 0"
    assert a.rest_jitter >= 0, "rest_jitter must be >= 0"

# ------------------------- main -------------------------

def main():
    ap = argparse.ArgumentParser(description="CLI MI cueing (MI_GRASP vs REST)")
    ap.add_argument("--trials-per-class", type=int, default=60, help="Trials per class (REST and MI_GRASP).")
    ap.add_argument("--fix", type=float, default=2.0, help="Fixation duration [s].")
    ap.add_argument("--cue", type=float, default=1.0, help="Cue display duration [s].")
    ap.add_argument("--mi", type=float, default=4.0, help="Execution window [s] for both classes.")
    ap.add_argument("--rest-base", type=float, default=2.0, help="Base inter-trial rest [s].")
    ap.add_argument("--rest-jitter", type=float, default=2.0, help="Uniform jitter added to rest [0, jitter] in seconds.")
    ap.add_argument("--block-size", type=int, default=40, help="Trials per block before a short break.")
    ap.add_argument("--break-sec", type=float, default=45.0, help="Break duration between blocks [s].")
    ap.add_argument("--hand", type=str, default="right", choices=["left", "right"],
                    help="Which hand to imagine for MI_GRASP.")
    ap.add_argument("--max-run", type=int, default=2, help="Max allowed identical runs.")
    ap.add_argument("--tz", type=str, default="local", choices=["local","UTC"], help="Timezone for ISO strings in meta/log.")
    ap.add_argument("--session-id", type=str, default=None, help="Optional session id; default = datetime.")
    ap.add_argument("--outdir", type=str, default=".", help="Output directory.")
    ap.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    ap.add_argument("--dry-run", action="store_true", help="Skip waits (testing).")
    args = ap.parse_args()

    validate_args(args)

    if args.seed is not None:
        random.seed(args.seed)

    os.makedirs(args.outdir, exist_ok=True)

    n_each = args.trials_per_class
    total = n_each * 2
    session_id = args.session_id or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    events_path = os.path.join(args.outdir, f"{session_id}_events.csv")
    meta_path   = os.path.join(args.outdir, f"{session_id}_meta.json")

    # Precompute trials & ITIs for reproducibility
    trials = balanced_random_sequence(n_each, max_run=args.max_run)
    iti_list = [args.rest_base + random.random() * args.rest_jitter for _ in range(total)]

    trials_sha1 = hashlib.sha1(",".join(map(str, trials)).encode("utf-8")).hexdigest()

    # print("=" * 70)
    # print(f"Session {session_id} | Trials per class: {n_each} (total {total})")
    # print(f"Durations: Fix {args.fix}s | Cue {args.cue}s | Window {args.mi}s | ITI {args.rest_base}+U(0,{args.rest_jitter})s")
    # print(f"Flow per trial: FIXATION -> CUE(MI_GRASP[{args.hand}]/REST) -> EXECUTE({args.mi}s) -> ITI | Block {args.block_size} (break {args.break_sec}s)")
    # print("Align EEG stream timestamps to UNIX clock if collected in a separate process.")
    # print("Ctrl+C to stop.")
    # print("=" * 70)

    # Meta (created before running)
    meta = {
        "session_id": session_id,
        "seed": args.seed,
        "hand": args.hand,
        "trials_sha1": trials_sha1,
        "created_unix": now_unix(),
        "created_iso": now_iso(args.tz),
        "timezone": args.tz,
        "clock": {"unix_source": "time.time_ns", "sched_source": "time.monotonic"},
        "params": {
            "trials_per_class": n_each,
            "fix": args.fix, "cue": args.cue, "window": args.mi,
            "rest_base": args.rest_base, "rest_jitter": args.rest_jitter,
            "block_size": args.block_size, "break_sec": args.break_sec,
            "max_run": args.max_run
        },
        "labels": {"REST": LABEL_REST, "MI_GRASP": LABEL_MI},
        "trials_order": trials,
        "iti_list": iti_list,
        "breaks": [],  # each: {"block": int, "start_unix": ..., "end_unix": ..., "start_iso": ..., "end_iso": ...}
        "notes": "Record EEG concurrently on the same machine/clock for UNIX timestamp alignment.",
        "completed_trials": 0,
        "stopped_early": False
    }

    fields = [
        "trial","block","label","label_name","sublabel_hand",
        "ts_fix_start_unix","ts_cue_onset_unix","ts_exec_start_unix","ts_exec_end_unix",
        "ts_iti_start_unix","ts_iti_end_unix",
        "ts_fix_start_iso","ts_cue_onset_iso","ts_exec_start_iso","ts_exec_end_iso",
        "ts_iti_start_iso","ts_iti_end_iso"
    ]

    # Initialize scheduling
    t0_mono = time.monotonic()
    next_t  = t0_mono

    try:
        with open(events_path, "w", newline="") as fcsv:
            wr = csv.DictWriter(fcsv, fieldnames=fields)
            wr.writeheader()

            block_idx = 1
            for i, (lbl, iti) in enumerate(zip(trials, iti_list), start=1):
                name = "MI_GRASP" if lbl == LABEL_MI else "REST"

                # ---- FIXATION ----
                ts_fix_start_unix = now_unix()
                ts_fix_start_iso  = now_iso(args.tz)
                # print(f"[{i}/{total}] Block {block_idx} | FIXATION (+)")
                next_t += args.fix
                sleep_until(next_t, args.dry_run)

                # ---- CUE ----
                ts_cue_onset_unix = now_unix()
                ts_cue_onset_iso  = now_iso(args.tz)
                cue_text = "GRASP" if lbl == LABEL_MI else "REST"
                # print(f"CUE: {cue_text}")
                next_t += args.cue
                sleep_until(next_t, args.dry_run)

                # ---- EXECUTE ----
                ts_exec_start_unix = now_unix()
                ts_exec_start_iso  = now_iso(args.tz)
                if lbl == LABEL_MI:
                    # print(f"EXECUTE: Imagine GRASP with {args.hand.upper()} hand")
                else:
                    # print("EXECUTE: Keep REST (do nothing)")
                next_t += args.mi
                sleep_until(next_t, args.dry_run)
                ts_exec_end_unix = now_unix()
                ts_exec_end_iso  = now_iso(args.tz)

                # ---- ITI ----
                ts_iti_start_unix = now_unix()
                ts_iti_start_iso  = now_iso(args.tz)
                # print(f"ITI ~{iti:.1f}s\n")
                next_t += iti
                sleep_until(next_t, args.dry_run)
                ts_iti_end_unix = now_unix()
                ts_iti_end_iso  = now_iso(args.tz)

                # ---- LOG ROW ----
                wr.writerow({
                    "trial": i,
                    "block": block_idx,
                    "label": lbl,
                    "label_name": name,
                    "sublabel_hand": args.hand,
                    "ts_fix_start_unix": f"{ts_fix_start_unix:.9f}",
                    "ts_cue_onset_unix": f"{ts_cue_onset_unix:.9f}",
                    "ts_exec_start_unix": f"{ts_exec_start_unix:.9f}",
                    "ts_exec_end_unix":   f"{ts_exec_end_unix:.9f}",
                    "ts_iti_start_unix":  f"{ts_iti_start_unix:.9f}",
                    "ts_iti_end_unix":    f"{ts_iti_end_unix:.9f}",
                    "ts_fix_start_iso": ts_fix_start_iso,
                    "ts_cue_onset_iso": ts_cue_onset_iso,
                    "ts_exec_start_iso": ts_exec_start_iso,
                    "ts_exec_end_iso":   ts_exec_end_iso,
                    "ts_iti_start_iso":  ts_iti_start_iso,
                    "ts_iti_end_iso":    ts_iti_end_iso,
                })
                fcsv.flush()
                meta["completed_trials"] = i  # persists progress even if interrupted

                # ---- BLOCK BREAK ----
                if i % args.block_size == 0 and i != total:
                    block_idx += 1
                    # print(f"--- Short break {args.break_sec:.0f}s ---\n")
                    br_start_unix = now_unix()
                    br_start_iso  = now_iso(args.tz)
                    if not args.dry_run:
                        time.sleep(args.break_sec)
                    br_end_unix = now_unix()
                    br_end_iso  = now_iso(args.tz)
                    meta["breaks"].append({
                        "block": block_idx - 1,
                        "start_unix": br_start_unix,
                        "end_unix": br_end_unix,
                        "start_iso": br_start_iso,
                        "end_iso": br_end_iso
                    })
                    # After a human-paced break, reset the monotonic schedule baseline
                    t0_mono = time.monotonic()
                    next_t  = t0_mono

    except KeyboardInterrupt:
        meta["stopped_early"] = True
        # print("\nStopped by user.")

    # Save meta
    with open(meta_path, "w") as fm:
        json.dump(meta, fm, indent=2)

    # print("Saved:", events_path)
    # print("Saved:", meta_path)
    # print("Note: Align EEG stream timestamps to UNIX clock if collected in a separate process.")

if __name__ == "__main__":
    main()
