"""Isolated S7 window operators. No waveform loader."""
import numpy as np
from scipy.optimize import linear_sum_assignment
def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))
def iou(a,b,c,d):
    v=overlap(a,b,c,d)
    return v/(b-a+d-c-v)
class clock:
    @staticmethod
    def integral_at(t,v,s):
        from scipy.integrate import cumulative_trapezoid
        return np.interp(s,t,cumulative_trapezoid(v,t,initial=0))
METHODS = ['B2_Coarse20Bin_Mean', 'HARM2_Coarse20Bin', 'B3_Centroid_FineWin',
           'DenseP95_FineWin', 'HARM2_Dense208_FineWin', 'B2_Mean_FineWin_Control']
def fine_bounds(t, values, seed):
    threshold = max(1.5, .5 * float(values[seed]))
    if not np.isfinite(values[seed]) or values[seed] < threshold:
        return None
    left = right = int(seed)
    while left > 0 and values[left - 1] >= threshold:
        left -= 1
    while right + 1 < len(t) and values[right + 1] >= threshold:
        right += 1
    a, b = float(t[left]), float(t[right])
    if left > 0:
        a = float(t[left - 1] + (threshold - values[left - 1]) / (values[left] - values[left - 1]) * (t[left] - t[left - 1]))
    if right + 1 < len(t):
        b = float(t[right] + (values[right] - threshold) / (values[right] - values[right + 1]) * (t[right + 1] - t[right]))
    peak = float(t[seed])
    a = max(float(t[0]), peak - np.clip(peak - a, .1, 1.))
    b = min(float(t[-1]), peak + np.clip(b - peak, .1, 1.))
    if b - a < .2:
        a = max(float(t[0]), b - .2)
        b = min(float(t[-1]), a + .2)
    return float(a), float(b)


def time_quantile(t, values, a, b, quantile=.95):
    mids = (t[:-1] + t[1:]) / 2
    edges = np.r_[t[0], mids, t[-1]]
    weights = np.maximum(0., np.minimum(edges[1:], b) - np.maximum(edges[:-1], a))
    valid = (weights > 0) & np.isfinite(values)
    if not valid.any():
        return np.nan
    z, w = values[valid], weights[valid]
    order = np.argsort(z, kind='stable')
    return float(z[order][np.searchsorted(np.cumsum(w[order]), quantile * w.sum(), side='left')])


def ranked_nms(rows):
    ordered = sorted(rows, key=lambda r: (-r['score'], r['start_s'], r['region'], r['phase_bin']))
    kept = []; duplicates = set()
    for r in ordered:
        key = (r['region'], r['start_s'], r['end_s'])
        if key in duplicates:
            continue
        duplicates.add(key)
        if any(r['region'] == p['region'] and iou(r['start_s'], r['end_s'], p['start_s'], p['end_s']) > .5 for p in kept):
            continue
        kept.append(r)
    return kept


def candidates(t, regions, dense, com):
    phase = np.minimum(19, (t / t[-1] * 20).astype(int))
    output = {m: [] for m in METHODS}
    for k, region in enumerate(regions):
        for b in range(20):
            ids = np.flatnonzero(phase == b)
            if not len(ids):
                continue
            a, z = t[-1] * b / 20, t[-1] * (b + 1) / 20
            seed = int(ids[np.argmax(dense[ids, k])])
            mean = float((clock.integral_at(t, dense[:, k], z) - clock.integral_at(t, dense[:, k], a)) / (z - a))
            base = dict(region=region, phase_bin=b, seed_frame=seed)
            output[METHODS[0]].append(dict(**base, start_s=a, end_s=z, score=mean, peak_time_s=(a + z) / 2))
            output[METHODS[1]].append(dict(**base, start_s=a, end_s=z, score=float(dense[seed, k]), peak_time_s=float(t[seed])))
            for method in METHODS[2:]:
                values = com[:, k] if method == METHODS[2] else dense[:, k]
                if not np.isfinite(values[ids]).all():
                    continue
                f = int(ids[np.argmax(values[ids])]); bounds = fine_bounds(t, values, f)
                if bounds is None:
                    continue
                left, right = bounds
                score = time_quantile(t, values, left, right) if method == METHODS[3] else float(values[f])
                if method == METHODS[5]:
                    score = float((clock.integral_at(t, values, right) - clock.integral_at(t, values, left)) / (right - left))
                output[method].append(dict(region=region, phase_bin=b, seed_frame=f, start_s=left, end_s=right,
                                           score=score, peak_time_s=float(t[f])))
    rows = []; counts = []
    for method, proposed in output.items():
        accepted = ranked_nms(proposed)
        counts.append(dict(method=method, before_nms=len(proposed), after_nms=len(accepted)))
        for i, r in enumerate(accepted):
            rows.append(dict(**r, method=method, prediction_id=f'{method}:{i}', duration_s=float(t[-1]), regions=len(regions)))
    return rows, counts


def match_rows(truth, prediction, endpoint):
    if not truth or not prediction:
        return []
    quality = np.zeros((len(truth), len(prediction))); valid = np.zeros_like(quality, bool)
    for i, a in enumerate(truth):
        for j, b in enumerate(prediction):
            core = overlap(a['core_start_s'], a['core_end_s'], b['start_s'], b['end_s']) / (a['core_end_s'] - a['core_start_s'])
            temporal = iou(a['edit_start_s'], a['edit_end_s'], b['start_s'], b['end_s'])
            ok = core >= .5 - 1e-12 if endpoint == 'core' else temporal >= float(endpoint)
            valid[i, j] = ok and a['target_region'] == b['region']; quality[i, j] = temporal
    ii, jj = linear_sum_assignment(-(valid * (1000 + quality) - np.arange(len(prediction))[None, :] * 1e-10))
    return [(int(i), int(j), float(quality[i, j])) for i, j in zip(ii, jj) if valid[i, j]]


