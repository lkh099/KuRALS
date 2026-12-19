#!/usr/bin/env python3
"""Full-test-set accuracy of the hardware int8 residual add against the package's float residual (KuRALS ReLU / sym127 packages).

On the machine with the dataset (needs numpy, plus torch for the repo's own data loader):
  python sparsity/eval_int8_residual.py [--data <dir holding light_dataset_frame_oriented.json>] [--jobs 8] [--out <csv>]
Self-check without the dataset (the 8 sample inputs in each package):
  python sparsity/eval_int8_residual.py --samples

Modes: golden = package arithmetic.  int8rs = clip(pw + operand the block's dw already reads) in int8, package rescale at the next layer.
       int8 = the same sum, read by the next layer without a rescale.
Test-set runs first require the golden IoU to equal sparsity/summaries/sparsity_relu_sym127_eval.json.  Only the --out CSV is written (default: current directory)."""
import argparse, csv, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
MODES = ("golden", "int8rs", "int8")
def load(d):
    a = json.loads((d/"architecture.json").read_text()); M = {l["name"]: l for l in a["layers"]}
    assert all(l.get("weight_encoding") == "sym127" for l in a["layers"]), f"{d.name}: not a sym127 package"
    w = np.fromfile(d/"weights_int.bin", np.int8); sc = np.fromfile(d/"scales.bin", "<i2"); bi = np.fromfile(d/"biases.bin", "<i2"); P = {}
    for n, l in M.items():
        P[n] = (w[l["weight_offset"]:][:l["weight_bytes"]].reshape(l["weight_shape"]).astype(np.int64),
                sc[l["scale_offset"]//2:][:l["n_scale"]].astype(np.int64)[:, None, None], bi[l["bias_offset"]//2:][:l["n_bias"]].astype(np.int64)[:, None, None])
    return M, P
def forward(M, P, x8, mode):
    q = lambda x, l: np.clip(np.round(x/l["in_scale"]), -128, 127)
    def conv(x, n, A=None):
        l = M[n]; W, s, b = P[n]; A = (q(x, l) if A is None else A).astype(np.int64)
        if l["kernel_size"] == 3:
            Z = np.pad(A, ((0, 0), (1, 1), (1, 1))); _, H, X = A.shape
            acc = sum(W[:, 0, i, j][:, None, None]*Z[:, i:i+H, j:j+X] for i in range(3) for j in range(3))
        else: acc = np.tensordot(W[:, :, 0, 0], A, 1)
        t = (((acc*s) >> l["shift1"]) + b) >> l["shift2"]
        return (np.clip(t, 0, 255) if l["unsigned_out"] else np.clip(t, -128, 127))*l["out_scale"]
    mp = lambda x, f: x.reshape(x.shape[0], x.shape[1]//2, 2, x.shape[2]//2, 2).max((2, 4)) if f else x
    up = lambda x, f: x.repeat(2, 1).repeat(2, 2) if f else x
    sep = lambda x, n, A=None: conv(conv(x, n+".dw", A), n+".pw")
    sk = sep(sep(x8.astype(float)*M["stem.dw"]["in_scale"], "stem"), "stageA"); x = sk
    for n in ("down1", "down2"): x = conv(mp(conv(x, n+".dw"), M[n+".dw"].get("maxpool_after")), n+".pw")
    A = None
    for n in ("bott_c", "bott_d1", "bott_d2"):
        S = M[n+".pw"]["out_scale"]; xi = q(x, M[n+".dw"]) if A is None else A; p = sep(x, n, A)
        if mode == "golden": x = np.clip(p + x, -128*S, 127*S)
        else: s = np.clip(np.round(p/S) + xi, -128, 127); x = s*S; A = s if mode == "int8" else None
    u = up(sep(x, "upconv_b", A), M["upconv_b.pw"].get("upsample_after")); u = sep(u, "refine_b")
    u = up(sep(u, "upconv_a"), M["upconv_a.pw"].get("upsample_after"))
    return conv(sep(np.concatenate([u, sk]), "dec_a"), "head_out")
def job(a):
    d, frames = a; M, P = load(d); I = np.zeros((len(MODES), 4, 2), np.int64); ch = np.zeros((len(MODES), 2), np.int64)
    for x, y, G in frames:
        o = {}
        for k in MODES: z = forward(M, P, x, k); f = y.shape[0]//z.shape[1]; o[k] = z.repeat(f, 1).repeat(f, 2) if f > 1 else z
        if G is not None: assert np.allclose(o["golden"].astype(np.float32), G, atol=1e-5), f"{d.name}: golden replay differs from the package logits"
        g = o["golden"].argmax(0); assert g.shape == y.shape, (g.shape, y.shape)
        for i, k in enumerate(MODES):
            p = o[k].argmax(0); c = p != g; ch[i] += [c.sum(), (c & ((y > 0) | (g > 0) | (p > 0))).sum()]
            for t in range(4): I[i, t] += [((p == t) & (y == t)).sum(), ((p == t) | (y == t)).sum()]
    return I, ch
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1])); ap.add_argument("--data"); ap.add_argument("--samples", action="store_true")
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--out", default="int8_residual_eval.csv"); ap.add_argument("--packages", nargs="+")
    a = ap.parse_args(); R = Path(a.repo).expanduser().resolve(); K = R/"sparsity/packages"
    names = a.packages or sorted(p.name for p in K.glob("*relu_sym127*")); pub = {}
    if not a.samples:
        sys.path[:0] = [str(R/"sparsity"), str(R)]
        import eval_sparsity_release as ev
        if a.data: ev.DATA = str(Path(a.data).expanduser())
        F = [(x[None], y, None) for x, y in ev.legacy_test_frames()]; print(len(F), "test frames")
        pub = {r["package"]: r for r in json.load(open(R/"sparsity/summaries/sparsity_relu_sym127_eval.json"))}
    tasks = []
    for n in names:
        fr = F if not a.samples else [(np.load(f), np.load(K/n/"golden_outputs"/f.name.replace("int8", "label_u8")).squeeze(),
              np.load(K/n/"golden_outputs"/f.name.replace("int8", "logits_f32"))) for f in sorted((K/n/"sample_inputs").glob("sample_*_int8.npy"))]
        assert fr, f"{n}: no frames"
        tasks += [(n, (K/n, fr[i::a.jobs])) for i in range(a.jobs) if fr[i::a.jobs]]
    with Pool(a.jobs) as pool: res = pool.map(job, [t for _, t in tasks], chunksize=1)
    rows = []; bad = 0
    for n in names:
        I = sum(r[0] for (m, _), r in zip(tasks, res) if m == n); ch = sum(r[1] for (m, _), r in zip(tasks, res) if m == n); iou = I[:, :, 0]/np.maximum(I[:, :, 1], 1)
        if n in pub:
            ok = np.allclose(iou[0], pub[n]["test_iou_by_class"], atol=1e-9); bad += not ok
            print(f"{n}: golden IoU {'equals' if ok else 'DIFFERS FROM'} the published summary")
        elif not a.samples: print(f"{n}: no published summary to check against")
        for i, k in enumerate(MODES):
            r = dict(package=n, mode=k, miou=round(iou[i].mean(), 5), d_miou=round(iou[i].mean()-iou[0].mean(), 5), **{f"iou{c}": round(iou[i, c], 5) if I[i, c, 1] else "" for c in range(4)},
                d_uav_iou=round(iou[i, 1]-iou[0, 1], 5), pixels_changed=int(ch[i, 0]), target_pixels_changed=int(ch[i, 1]), target_union=int(I[i, 1:, 1].sum()))
            rows.append({x: float(y) if isinstance(y, np.floating) else y for x, y in r.items()})
            print(rows[-1])
    with open(a.out, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if bad: sys.exit("STOP: golden IoU differs from the published summary, so the int8 rows are not valid")
if __name__ == "__main__": main()
