"""Read-only replay against the source channels and uncached ROI files."""
from pathlib import Path
import numpy as np

from .audit import read
from .prepare import FS, REF, TAUS, Z, channels, sha, require, native_power_integral, thermal_filter_bank
from .export import picture


def replay(out):
    sig = read(out/"signals.csv")
    tok = read(out/"tokens.csv")
    timeline = read(out/"timeline.csv")
    samples = read(out/"samples.csv")
    arrays = {key: np.load(out/"arrays"/(key+".npy"),mmap_mode="r",allow_pickle=False)
              for key in ("image","signal","power","thermal")}
    for r in sig.itertuples():
        require(sha(Path(r.source))==r.sha256,r.source)
    print("Source text digests verified",len(sig),flush=True)
    for r in samples.itertuples():
        require(np.array_equal(picture(r),arrays["image"][r.row_id]), r.name)
    errors = np.zeros(3)
    n_heat = n_wave = 0
    for s,group in tok.groupby("seam_id"):
        i,u = channels(s)
        x = timeline[timeline.seam_id==s]
        # Compare a full initial prefix against the package's original, unchunked computation.
        stop = 2000000
        ft = x.loc[x.mapped_s<stop/FS,"mapped_s"].to_numpy()
        grid = np.unique(np.r_[0.,np.arange(0.,ft[-1],.125),ft])
        init = float(i[0]*u[0])
        primitive = native_power_integral(np.arange(stop+1)/FS,i[:stop+1],u[:stop+1])
        heat = thermal_filter_bank(grid,np.r_[init,np.diff(primitive(grid))/np.diff(grid)],TAUS,REF,init)
        errors[0] = max(errors[0],np.max(abs(heat[np.searchsorted(grid,ft)]-x.iloc[:len(ft)][Z].to_numpy())))
        n_heat += len(ft)
        # Compare all exported heat states across the complete record with a
        # separate recurrence using direct left-held bin integration.
        times = x.mapped_s.to_numpy()
        grid = np.unique(np.r_[np.arange(0.,times[-1],.125),times])
        idx = grid*FS
        floor = np.floor(idx).astype(np.int64).clip(max=len(i)-1)
        at = np.searchsorted(grid,times)
        # Direct sums avoid subtracting large cumulative energies. Tiny bins
        # close to floating-point grid boundaries use a single sample.
        p = np.empty(len(grid))
        p[0] = init
        for j in range(1,len(grid)):
            a,b = floor[j-1:j+1]
            if a==b:
                p[j]=i[a]*u[a]
            else:
                middle = np.sum(i[a+1:b]*u[a+1:b])
                left = (a+1-idx[j-1])*i[a]*u[a]
                right = (idx[j]-b)*i[b]*u[b]
                p[j]=(left+middle+right)/(idx[j]-idx[j-1])
        z = thermal_filter_bank(grid,p,TAUS,REF,init)[at]
        errors[0] = max(errors[0],np.max(abs(z-x[Z].to_numpy())))
        np.testing.assert_allclose(arrays["thermal"][group.token],
                                   z[np.searchsorted(x.frame_id,group.frame_id)],atol=2e-6,rtol=0)
        for r in group.itertuples():
            end = r.mapped_s*FS
            b = min(int(end),len(i)-1)
            a = b-12500
            frac = end-b
            w = np.sum(i[a:b]*u[a:b])+frac*(i[b]*u[b]-i[a]*u[a])
            errors[1] = max(errors[1],abs(w/(12500*REF)-arrays["power"][r.token,0]))
            for k,(v,scale) in enumerate(((i,400),(u,40))):
                expected = (v[b-10000:b]*(1-frac)+v[b-9999:b+1]*frac)/scale
                errors[2] = max(errors[2],np.max(abs(expected-arrays["signal"][r.token,k])))
            n_wave += 1
    require(np.all(errors<2e-6),f"reference comparison failed {errors}")
    return dict(status="PASS",source_files=len(sig),images=len(samples),prefix_heat_frames=n_heat,
                full_heat_frames=len(timeline),wave_and_power_tokens=n_wave,
                max_abs_error=dict(zip(["heat","power","signal"],errors.tolist())),tolerance=2e-6)
