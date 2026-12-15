"""DAQ marker adapter for timestamped frames. The sample at the right endpoint is excluded."""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd

from gmaw_phys.physics import thermal_filter_bank


class HashedReader:
    def __init__(self, file):
        self.file, self.hash = file, hashlib.sha256()

    def __iter__(self):
        for line in self.file:
            self.hash.update(line)
            yield line

    def read(self, n=-1):
        b = self.file.read(n)
        self.hash.update(b)
        return b


def read_signal(path, n):
    result = np.empty(n, dtype=np.float64)
    start = 0
    with path.open("rb") as file:
        reader = HashedReader(file)
        for part in pd.read_csv(reader, header=None, dtype=np.float64, skip_blank_lines=False,
                                chunksize=1000000, engine="c"):
            block = part.values
            if block.shape[1] != 1 or not np.isfinite(block).all() or start + len(block) > n:
                raise ValueError(f"Invalid single-channel block at row {start+1}: {path}")
            result[start:start + len(block)] = block[:, 0]
            start += len(block)
        if start != n or file.tell() != path.stat().st_size:
            raise ValueError(f"Row count mismatch {path}: {start} vs {n}")
    return result, dict(path=str(path), rows=n, sha256=reader.hash.hexdigest(),
                        minimum=float(result.min()), maximum=float(result.max()))


def compute(current, voltage, clock, needed, dc):
    if clock is None:
        raise ValueError("No DAQ clock. Cannot pair image timestamps.")
    if len(current) != len(voltage) or not len(current):
        raise ValueError("Inconsistent native support")
    if (dc["history_frames"], dc["signal_window_s"], dc["waveform_samples"],
        dc["max_image_gap_s"], dc["warmup_s"]) != (16, .1, 10000, .2, 7.5):
        raise ValueError("Adapter requires the original research.yaml sampling configuration")
    rate = clock["rate"]
    if not np.all(clock["power_ok"][needed]):
        raise ValueError("Requested waveform outside calibrated support")
    waves = np.empty((len(needed), 2, 10000), dtype=np.float32)
    for i,k in enumerate(needed):
        a,b = clock["start"][k],clock["stop"][k]
        if not 0 <= a < b <= len(current):
            raise ValueError("Invalid 100 ms sample range")
        for channel,signal,scale in ((0,current,400.),(1,voltage,40.)):
            raw = signal[a:b]
            if rate != 100000 or len(raw)!=10000:
                # Resample only inside the half-open window. Clamp at the last
                # available value rather than interpolating across the image time.
                idx = clock["samples"][k] - np.arange(10000,0,-1)*rate/100000
                raw = np.interp(idx,np.arange(a,b),raw)
            waves[i,channel] = raw / scale

    np.multiply(current, voltage, out=current)
    if not np.isfinite(current).all() or current.min() < 0:
        raise ValueError("Invalid or negative native U*I, check polarity/timebase before training")
    lo = clock["base"]
    initial = float(current[lo])
    np.cumsum(current, out=current)
    def integral(pos):
        # Piecewise constant power, at a fractional endpoint include only
        # the elapsed fraction of the sample strictly preceding that time.
        p = np.floor(pos).astype(np.int64)
        prev = np.where(p>0, current[p-1], 0.)
        return prev+(pos-p)*(current[p]-prev)
    usable = clock["usable"]
    sample = clock["samples"]
    last = sample[usable].max()
    grid = np.unique(np.r_[lo, np.arange(lo,last,rate/8), sample[usable]])
    power = np.r_[initial, np.diff(integral(grid))/np.diff(grid)]
    state = thermal_filter_bank((grid-lo)/rate,power,dc["thermal_taus_s"],dc["power_reference_w"],initial)
    thermal = np.full((len(sample),state.shape[1]), np.nan,np.float32)
    thermal[usable] = state[np.searchsorted(grid,sample[usable])]
    mean = np.full(len(sample),np.nan,np.float32)
    active = clock["power_ok"]
    x = sample[active]
    mean[active] = (integral(x)-integral(np.maximum(x-rate/8,lo)))/(rate/8*dc["power_reference_w"])
    if not (np.isfinite(mean[needed]).all() and np.isfinite(thermal[needed]).all() and np.isfinite(waves).all()):
        raise ValueError("Non-finite electrical features")
    return waves, mean, thermal, initial


def extract(current_path, voltage_path, segment, indices, dc):
    current, c = read_signal(current_path, segment["n"])
    voltage, v = read_signal(voltage_path, segment["n"])
    waves, power, thermal, initial = compute(current, voltage, segment["daq"], indices, dc)
    return waves, power, thermal, dict(current=c, voltage=v, initial_product=initial)


