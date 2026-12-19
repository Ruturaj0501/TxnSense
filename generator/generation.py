"""Generate synthetic UPI data for TxnSense (Python 3.10+, NumPy).

    python generation.py
    python generation.py --rows 5000 --output sample.json
    python generation.py --stream --rate 10
    python generation.py --stream --rows 0  # continuous stream
"""

import argparse
import bisect
from collections import deque
from datetime import datetime, timedelta, timezone
import heapq
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


# 1. Configuration: reuse the earlier volume-informed probability weights.
# Receiver weights, city weights, bank capacities and outages are assumptions.
BANKS = ["SBI", "Bank of Baroda", "HDFC Bank", "Union Bank of India",
         "Punjab National Bank", "Canara Bank", "Kotak Mahindra Bank",
         "Axis Bank", "India Post Payments Bank", "Indian Bank", "ICICI Bank", "Yes Bank"]
SENDER_WEIGHTS = np.array([7160.29, 1902.87, 1858.70, 1657.48, 1627, 1343.57,
                           1279.01, 1131.92, 983.08, 914.76, 858, 175.0])
SENDER_WEIGHTS /= SENDER_WEIGHTS.sum()
RECEIVER_WEIGHTS = np.array([14, 5, 12, 4, 4, 3, 4, 14, 1, 3, 10, 26]) / 100
APPS = ["PhonePe", "Google Pay", "Paytm", "Navi", "super.money", "BHIM"]
APP_WEIGHTS = np.array([45.34, 32.09, 7.96, 5, 1.65, 1.06])
APP_WEIGHTS /= APP_WEIGHTS.sum()
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune",
          "Ahmedabad", "Jaipur", "Lucknow", "Indore", "Jodhpur", "Udaipur", "Ajmer", "Bikaner", "Kota"]
CITY_TIERS = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 2]
CITY_WEIGHTS = np.array([14, 13, 11, 8, 7, 9, 6, 6, 5, 4, 4, 3, 2, 2, 6], dtype=float)
CITY_WEIGHTS /= CITY_WEIGHTS.sum()
IST = timezone(timedelta(hours=5, minutes=30))
SPECIAL_DATES = {
    # National & Gazetted Holidays
    (1, 1),   # New Year's Day
    (1, 14),  # Makar Sankranti / Pongal
    (1, 26),  # Republic Day
    (5, 1),   # Maharashtra Day / Labour Day
    (8, 15),  # Independence Day
    (10, 2),  # Gandhi Jayanti
    (12, 25), # Christmas

    # Major Indian Festival & Shopping Surge Windows (2026–2027)
    (3, 4),   # Holi
    (3, 19),  # Gudi Padwa / Ugadi
    (3, 21),  # Eid-ul-Fitr
    (8, 28),  # Raksha Bandhan
    (9, 4),   # Janmashtami
    (9, 14),  # Ganesh Chaturthi
    (10, 19), # Dussehra / Vijayadashami
    (10, 20), # Dussehra / festive shopping surge
    (11, 6),  # Dhanteras
    (11, 7),  # Choti Diwali
    (11, 8),  # Diwali / Lakshmi Pujan
    (11, 9),  # Govardhan Puja / New Year
    (11, 10), # Bhai Dooj
    (11, 24), # Guru Nanak Jayanti
}
HOPS = ["network", "payer_psp", "sender_bank", "npci_switch", "receiver_bank", "receiver_psp"]
FIELDS = """
transaction_id sender_bank receiver_bank payment_app sender_upi_id receiver_upi_id
 timestamp amount city_tier sender_bank_latency_ms receiver_bank_latency_ms
 npci_switch_latency_ms payer_psp_latency_ms receiver_psp_latency_ms network_latency_ms
 bank_load_ps bank_availability retry_count is_special_day sender_bank_latency_1m
 sender_bank_p95_5m receiver_bank_latency_1m receiver_bank_p95_5m npci_switch_latency_1m
 npci_switch_p95_5m sender_fail_rate_1m receiver_fail_rate_1m npci_fail_rate_1m
 upi_response_code is_success total_latency_ms failure_reason processing_time_ms
 settlement_due_at settled_at settlement_delay_minutes city_name hour_of_day
 city_latency_1m app_fail_rate_1m
""".split()


def iso(start, ms):
    return (start + timedelta(milliseconds=int(ms))).isoformat(timespec="milliseconds")


def is_special(date):
    return date.day <= 5 or (date.month, date.day) in SPECIAL_DATES


def traffic(date):
    """Morning, lunch and evening peaks; lower overnight arrivals."""
    hour = date.hour + date.minute / 60
    level = (0.20 + 0.65 * math.exp(-((hour - 9) / 2.6) ** 2)
             + 0.75 * math.exp(-((hour - 13.5) / 2.8) ** 2)
             + math.exp(-((hour - 20) / 2.8) ** 2))
    return level * (1.18 if is_special(date) else 1.0)


class ServiceHealth:
    """Incidents persist over time: 0 normal, 1 slow, 2 severe, 3 unavailable."""
    def __init__(self, rng, size, chance):
        self.rng = rng
        self.state = np.zeros(size, dtype=int)
        self.until = np.zeros(size, dtype=int)
        self.chance = chance
        self.last_minute = -1

    def update(self, minute):
        for m in range(self.last_minute + 1, minute + 1):
            for i in range(len(self.state)):
                if m >= self.until[i]:
                    self.state[i] = 0
                    if self.rng.random() < self.chance:
                        self.state[i] = self.rng.choice([1, 2, 3], p=[.60, .33, .07])
                        self.until[i] = m + self.rng.integers(3, 25)
        self.last_minute = minute


class RollingHealth:
    """Keep completed outcomes in 1-minute and 5-minute windows."""
    def __init__(self):
        self.minute = deque()
        self.five_minutes = deque()
        self.sorted_latencies = []
        self.total = 0
        self.failures = 0

    def add(self, completed, latency, failed):
        self.minute.append((completed, latency, failed))
        self.five_minutes.append((completed, latency))
        bisect.insort(self.sorted_latencies, latency)
        self.total += latency
        self.failures += failed

    def snapshot(self, now):
        while self.minute and self.minute[0][0] < now - 60000:
            _, latency, failed = self.minute.popleft()
            self.total -= latency
            self.failures -= failed
        while self.five_minutes and self.five_minutes[0][0] < now - 300000:
            _, latency = self.five_minutes.popleft()
            self.sorted_latencies.pop(bisect.bisect_left(self.sorted_latencies, latency))
        n = len(self.minute)
        n5 = len(self.sorted_latencies)
        average = round(self.total / n, 2) if n else None
        p95 = self.sorted_latencies[math.ceil(.95 * n5) - 1] if n5 else None
        failure_rate = round(self.failures / n, 5) if n else None
        return average, p95, failure_rate


# 2. Transaction context, failure rules and settlement.
def new_payment(rng, profile_apps, profile_cities):
    sender = int(rng.choice(len(BANKS), p=SENDER_WEIGHTS))
    receiver = int(rng.choice(len(BANKS), p=RECEIVER_WEIGHTS))
    user = int(rng.integers(0, profile_apps.shape[1]))
    payee = int(rng.integers(0, 3000))
    merchant = bool(rng.random() < .65)
    amount = round(float(np.clip(rng.lognormal(math.log(230 if merchant else 950), 1.25), 1, 100000)), 2)
    return (sender, receiver, user, payee, int(profile_apps[sender, user]),
            int(profile_cities[sender, user]), merchant, amount)


def bank_latency(utilization, state):
    return 280 + 160 * utilization + 350 * max(0, utilization - .7) ** 1.5 + 320 * state


def choose_failure(rng, risk, unavailable):
    """Organic risk-based outcomes driven by live bank, switch, and network incidents."""
    if unavailable:
        return True
    return bool(rng.random() < risk)


def simulate_outcome(rng, fail, hazards, business_risk, means, ss, rs):
    """Generate non-overlapping component latencies; stop at the failed hop."""
    stage = 5
    reason = component = None
    technical = False
    tech_risk = 1 - float(np.prod(1 - hazards))
    if fail:
        technical = bool(rng.random() < tech_risk / (tech_risk + (1 - tech_risk) * business_risk))
        if technical:
            stage = int(rng.choice(6, p=hazards / hazards.sum()))
            component = HOPS[stage]
            reason = component + "_timeout"
        else:
            stage = 2
            component = "sender_bank"
            reason = str(rng.choice(["insufficient_funds", "invalid_upi_pin", "transaction_limit_exceeded"],
                                    p=[.60, .28, .12]))
        first_down = 2 if ss == 3 else 4 if rs == 3 else 6
        if stage >= first_down:
            stage = first_down
            component = HOPS[stage]
            reason = component + "_unavailable"
            technical = True
    latencies = [None] * 6
    for hop in range(stage + 1):
        latency = rng.lognormal(math.log(means[hop]), .33)
        if fail and hop == stage:
            if technical:
                latency = (rng.integers(120, 650) if reason.endswith("_unavailable") and rng.random() < .65
                           else rng.lognormal(math.log(3600), .28))
            else:
                latency = rng.lognormal(math.log(290), .36)
        latencies[hop] = int(np.clip(latency, 8, 10000))
    codes = {"insufficient_funds": "Z9", "invalid_upi_pin": "ZM"}
    code = "00" if not fail else codes.get(reason, "SIM_" + reason.upper())
    return latencies, reason, component, technical, code


def settlement(rng, start, end, success, merchant, rs, ns):
    # Assumed merchant payout SLA: 24 hours, not official interbank settlement.
    if not success or not merchant:
        return None, None, None
    due = end + 86400000
    if rng.random() < .035 + .045 * (rs >= 2) + .035 * (ns >= 2):
        settled = due + int(np.clip(rng.lognormal(math.log(70 * 60000), .95), 60000, 36 * 3600000))
    else:
        settled = end + int(rng.uniform(1, 23.8) * 3600000)
    return iso(start, due), iso(start, settled), round(max(0, settled - due) / 60000, 3)


# 3. Main simulation. No fixed seed unless explicitly requested.
def generate_transactions(rows=100000, seed=None, start_date=None, completion_order=False):
    """Yield one 40-field record at a time; rows=None runs continuously.

    Batch yields in initiation order; stream yields in completion order.
    Rolling features use only outcomes already completed at initiation.
    """
    if rows is not None and rows <= 0:
        raise ValueError("rows must be positive or None")
    rng = np.random.default_rng(seed)
    start = (datetime.fromisoformat(start_date) if start_date else
             datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=4))
    start = start.replace(tzinfo=IST) if start.tzinfo is None else start.astimezone(IST)
    run_id = rng.bytes(12).hex().upper()
    capacity = np.round(650 + 8500 * SENDER_WEIGHTS / SENDER_WEIGHTS.max()).astype(int)
    banks = ServiceHealth(rng, len(BANKS), .022)
    switch = ServiceHealth(rng, 1, .012)
    apps = ServiceHealth(rng, len(APPS), .013)
    networks = ServiceHealth(rng, len(CITIES), .014)
    profile_apps = rng.choice(len(APPS), (len(BANKS), 1800), p=APP_WEIGHTS)
    profile_cities = rng.choice(len(CITIES), (len(BANKS), 1800), p=CITY_WEIGHTS)
    sender_history = [RollingHealth() for _ in BANKS]
    receiver_history = [RollingHealth() for _ in BANKS]
    switch_history = RollingHealth()
    city_history = [RollingHealth() for _ in CITIES]
    app_history = [RollingHealth() for _ in APPS]
    pending = []
    retries = []
    count = failures = next_new = 0
    last_minute = -1

    def finish(event):
        end, _, sender, receiver, app, city, lats, component, technical, row = event
        if lats[2] is not None:
            sender_history[sender].add(end, lats[2], int(technical and component == "sender_bank"))
        if lats[4] is not None:
            receiver_history[receiver].add(end, lats[4], int(technical and component == "receiver_bank"))
        if lats[3] is not None:
            switch_history.add(end, lats[3], int(technical and component == "npci_switch"))
        city_history[city].add(end, row["total_latency_ms"], int(technical))
        app_history[app].add(end, row["total_latency_ms"], int(technical))
        return row

    while rows is None or count < rows:
        # Retry retains the original context and occurs after the prior outcome.
        if retries and retries[0][0] <= next_new:
            now, _, context, retry_count = heapq.heappop(retries)
        else:
            now = next_new
            context = new_payment(rng, profile_apps, profile_cities)
            retry_count = 0
            date = start + timedelta(milliseconds=now)
            next_new += max(1, int(rng.exponential(1800 / traffic(date))))

        while pending and pending[0][0] < now:
            finished = finish(heapq.heappop(pending))
            if completion_order:
                yield finished

        date = start + timedelta(milliseconds=now)
        minute = now // 60000
        if minute != last_minute:
            for service in (banks, switch, apps, networks):
                service.update(minute)
            # Simulated background bank TPS, separate from this sampled stream.
            utilization = np.clip(.19 + .55 * traffic(date) + rng.normal(0, .10, len(BANKS))
                                  + banks.state * .13, .04, 1.65)
            load = np.round(utilization * capacity).astype(int)
            last_minute = minute

        sender, receiver, user, payee, app, city, merchant, amount = context
        ss, rs = int(banks.state[sender]), int(banks.state[receiver])
        ns, aps, cs = int(switch.state[0]), int(apps.state[app]), int(networks.state[city])
        unavailable = ss == 3 or rs == 3

        sh = sender_history[sender].snapshot(now)
        rh = receiver_history[receiver].snapshot(now)
        nh = switch_history.snapshot(now)
        ch = city_history[city].snapshot(now)
        ah = app_history[app].snapshot(now)
        su, ru = float(utilization[sender]), float(utilization[receiver])
        means = [55 + 35 * (CITY_TIERS[city] - 1) + cs * 95, 95 + aps * 140,
                 bank_latency(su, ss), 160 + ns * 310, bank_latency(ru, rs), 80 + aps * 95]
        hazards = np.array([
            .012 + .035 * cs, .009 + .035 * aps,
            .018 + .08 * max(0, su - .5) + [0, .065, .23, .72][ss],
            .008 + [0, .06, .23, .63][ns],
            .016 + .07 * max(0, ru - .5) + [0, .06, .20, .72][rs],
            .006 + .02 * aps,
        ])
        business_risk = .085 + .025 * (amount > 5000)
        tech_risk = 1 - float(np.prod(1 - hazards))
        risk = tech_risk + (1 - tech_risk) * business_risk
        failed = choose_failure(rng, risk, unavailable)
        lats, reason, component, technical, code = simulate_outcome(rng, failed, hazards, business_risk, means, ss, rs)
        total = sum(v for v in lats if v is not None)
        end = now + total
        due, settled, delay = settlement(rng, start, end, not failed, merchant, rs, ns)
        count += 1
        failures += int(failed)

        # Exactly the agreed 40 fields. Completion time can be reconstructed
        # from timestamp + total_latency_ms; it is tracked internally as well.
        row = {
            "transaction_id": f"TXN_{run_id}_{count:09d}",
            "sender_bank": BANKS[sender],
            "receiver_bank": BANKS[receiver],
            "payment_app": APPS[app],
            "sender_upi_id": f"sim_user_{sender:02d}_{user:05d}@simupi",
            "receiver_upi_id": f"sim_{'merchant' if merchant else 'payee'}_{receiver:02d}_{payee:05d}@simupi",
            "timestamp": iso(start, now),
            "amount": amount,
            "city_tier": CITY_TIERS[city],
            "sender_bank_latency_ms": lats[2],
            "receiver_bank_latency_ms": lats[4],
            "npci_switch_latency_ms": lats[3],
            "payer_psp_latency_ms": lats[1],
            "receiver_psp_latency_ms": lats[5],
            "network_latency_ms": lats[0],
            "bank_load_ps": int(load[sender]),
            "bank_availability": ss != 3,
            "retry_count": retry_count,
            "is_special_day": is_special(date),
            "sender_bank_latency_1m": sh[0],
            "sender_bank_p95_5m": sh[1],
            "receiver_bank_latency_1m": rh[0],
            "receiver_bank_p95_5m": rh[1],
            "npci_switch_latency_1m": nh[0],
            "npci_switch_p95_5m": nh[1],
            "sender_fail_rate_1m": sh[2],
            "receiver_fail_rate_1m": rh[2],
            "npci_fail_rate_1m": nh[2],
            "upi_response_code": code,
            "is_success": int(not failed),
            "total_latency_ms": total,
            "failure_reason": reason,
            "processing_time_ms": total,
            "settlement_due_at": due,
            "settled_at": settled,
            "settlement_delay_minutes": delay,
            "city_name": CITIES[city],
            "hour_of_day": date.hour,
            "city_latency_1m": ch[0],
            "app_fail_rate_1m": ah[2],
        }
        # Encode non-applicable outcomes without inventing measured latencies.
        if row["failure_reason"] is None:
            row["failure_reason"] = "not_applicable"
        for hop in HOPS:
            key = hop + "_latency_ms"
            if row[key] is None:
                row[key] = 0  # Hop was not reached; no processing time incurred.
        # -1 means no completed observations in the one-minute window.
        # Preserve missing settlement timestamps and five-minute percentiles.
        for key in row:
            if key.endswith("_1m") and row[key] is None:
                row[key] = -1
        assert list(row) == FIELDS
        heapq.heappush(pending, (end, count, sender, receiver, app, city, lats, component, technical, row))
        if failed and retry_count < 2 and reason != "transaction_limit_exceeded":
            if rng.random() < (.36 if technical else .17):
                retry_at = end + int(rng.integers(8000, 95000))
                heapq.heappush(retries, (retry_at, count, context, retry_count + 1))
        if not completion_order:
            yield row

    if completion_order:
        while pending:
            yield finish(heapq.heappop(pending))


# 4. Output to a JSON file or a stream using the same generator.
def save_json(records, output):
    """Write a JSON array incrementally; replace the old file only on success."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = successes = 0
    try:
        with temporary.open("w", encoding="utf-8") as file:
            file.write("[\n")
            for row in records:
                if count:
                    file.write(",\n")
                file.write(json.dumps(row, separators=(",", ":"), allow_nan=False))
                count += 1
                successes += row["is_success"]
            file.write("\n]\n")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"Saved {count:,} transactions ({len(FIELDS)} fields) to {path.resolve()}")
    print(f"Successful: {successes:,} | Failed: {count - successes:,}")


def stream_json(records, rate):
    """One JSON object per line; rate controls replay speed, not event time."""
    for row in records:
        print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
        if rate > 0:
            time.sleep(1 / rate)


def main():
    parser = argparse.ArgumentParser(description="TxnSense synthetic UPI generator")
    parser.add_argument("--rows", type=int, default=100000, help="0 for endless streaming")
    parser.add_argument("--output", default="upi_transactions.json", help="Output JSON file path")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed; fresh randomness by default")
    parser.add_argument("--start-date", default=None, help="ISO date/time; default is four days ago, midnight IST")
    parser.add_argument("--stream", action="store_true", help="Emit JSON Lines to stdout")
    parser.add_argument("--rate", type=float, default=10, help="Approximate records/sec; 0 for no delay")
    args = parser.parse_args()
    if args.rows < 0 or (args.rows == 0 and not args.stream):
        parser.error("--rows must be positive unless --stream is used")
    if not math.isfinite(args.rate) or args.rate < 0:
        parser.error("--rate must be finite and nonnegative")
    records = generate_transactions(args.rows or None, args.seed, args.start_date, args.stream)
    try:
        if args.stream:
            stream_json(records, args.rate)
        else:
            save_json(records, args.output)
    except KeyboardInterrupt:
        print("Generation stopped by user.", file=sys.stderr)
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
