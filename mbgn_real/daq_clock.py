"""Match frame timestamps to a documented, continuous DAQ clock for a shared I/U pair."""
from fractions import Fraction
from dataclasses import dataclass

import csv
import re
import numpy as np

FIELDS = ("seam_id", "sample_row_1based", "sample_time", "sample_rate_hz",
          "second_row_1based", "second_time", "evidence")
US = 1000000


def parse_us(token):
    m = re.fullmatch(r"(\d{2})[:_](\d{2})[:_](\d{2})[._](\d{1,6})", token)
    if not m:
        raise ValueError(f"Expected HH:MM:SS.ffffff on the common PC clock: {token!r}")
    h, minute, s = map(int, m.groups()[:3])
    if h >= 24 or minute >= 60 or s >= 60:
        raise ValueError(f"Invalid time {token!r}")
    return (h*3600 + minute*60 + s)*US + int(m[4].ljust(6, "0"))


@dataclass(frozen=True)
class Clock:
    row: int  # 1-based physical TXT row
    time: int  # PC time in microseconds
    rate: Fraction
    evidence: str
    last: int = 0  # second row for a bounded two-marker calibration

    def project(self, tokens, n):
        # Exact rational comparison at boundaries. The exclusive stop equals the
        # number of samples timestamped strictly before the image (zero-based slice).
        scale = US * self.rate.denominator
        delta = self.rate.numerator
        z = [(self.row-1)*scale + (parse_us(t)-self.time)*delta for t in tokens]
        def cutoff(us):
            return np.array([-((us*delta-x)//scale) for x in z], dtype=np.int64)
        lo, hi = (self.row-1, self.last-1) if self.last else (0, n-1)
        lower = np.array([x >= lo*scale for x in z])
        upper = np.array([x <= hi*scale for x in z])
        return dict(samples=np.array([x/scale for x in z]), rate=float(self.rate),
                    start=cutoff(100000), stop=cutoff(0), power_start=cutoff(125000),
                    usable=lower & upper,
                    power_ok=upper & np.array([x-125000*delta >= lo*scale for x in z]),
                    warm=upper & np.array([x-7500000*delta >= lo*scale for x in z]),
                    base=lo, evidence=self.evidence)


def load_clocks(path, counts):
    if not path.is_file():
        return {}
    result, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or set(reader.fieldnames)!=set(FIELDS):
            raise ValueError(f"Check clock file columns: {FIELDS}")
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f"Malformed clock file at line {reader.line_num}")
            r = {k:v.strip() for k,v in r.items()}
            s = r["seam_id"]
            if s not in counts or s in seen:
                raise ValueError(f"Unknown or repeated seam {s}")
            seen.add(s)
            if not any(r[k] for k in FIELDS[1:]):
                continue
            row, t = int(r["sample_row_1based"]), parse_us(r["sample_time"])
            if not (1 <= row <= counts[s] and r["evidence"]):
                raise ValueError(f"{s}: check DAQ marker row and evidence")
            last = 0
            if r["second_row_1based"] or r["second_time"]:
                last, end = int(r["second_row_1based"]), parse_us(r["second_time"])
                if not (row < last <= counts[s] and t < end) or r["sample_rate_hz"]:
                    raise ValueError(f"{s}: give two increasing markers OR one marker plus rate")
                rate = Fraction((last-row)*US, end-t)
            else:
                rate = Fraction(r["sample_rate_hz"])
            if rate <= 0:
                raise ValueError(f"Nonpositive sample rate for {s}")
            result[s] = Clock(row,t,rate,r["evidence"],last)
    return result


def duration_clock(tokens, start, end, n, hz):
    """Estimate elapsed DAQ time from normalized camera progress, no offset fit."""
    t0, t1 = parse_us(start), parse_us(end)
    span = t1-t0
    if span<=0 or n<2 or tokens[0]!=start or tokens[-1]!=end:
        raise ValueError("Check coverage of the full camera clock before duration scaling")
    # Use Python integers for cross-products. The physical first-to-last
    # sample interval is (n-1)/hz, not the buffer duration n/hz.
    nums = [(parse_us(t)-t0)*(n-1) for t in tokens]
    stop = np.array([(v+span-1)//span for v in nums],dtype=np.int64)
    exact = np.array([v/span for v in nums])
    if np.any(np.diff(exact)<=0) or stop[0]!=0 or stop[-1]!=n-1:
        raise ValueError("Nonmonotonic camera time or incomplete recording")
    def elapsed(ms):
        return np.array([v*1000 >= ms*hz*span for v in nums])
    return dict(samples=exact, rate=float(hz), start=stop-hz//10, stop=stop,
                power_start=stop-hz//8, usable=np.ones(len(stop),dtype=bool),
                power_ok=elapsed(125), warm=elapsed(7500), base=0,
                evidence="duration_estimate", scale=(n-1)*US/(hz*span))


def clock_reason(clock, k):
    if clock is None:
        return "missing_daq_clock"
    if not clock["usable"][k]:
        return "outside_daq_support"
    if k < 15 or not clock["power_ok"][k-15] or not clock["warm"][k]:
        return "warmup_or_short_history"
    return ""


def history_rows(seg,k):
    c = seg["daq"]
    if not c or clock_reason(c,k):
        return
    for j in range(k-15,k+1):
        yield dict(lag_frames=k-j, camera_time=seg["tokens"][j],
                   daq_time_s=c["samples"][j]/c["rate"],
                   first_row_1based=int(c["start"][j])+1, last_row_1based=int(c["stop"][j]),
                   power_first_row_1based=int(c["power_start"][j])+1,
                   sample_rate_hz=c["rate"])

