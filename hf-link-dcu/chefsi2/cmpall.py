import json, glob, sys
B = "/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/"
ref = {}
for f in glob.glob(B + "gs1/results/stockA/stock_c*.log"):
    for l in open(f):
        if l.startswith("STOCK_RESULT"): p = l.split(); ref[int(p[1])] = float(p[3])
def load(f):
    its, fin = [], None
    try:
        for l in open(f):
            if l.startswith("ITER"): its.append(json.loads("{" + l.split("{", 1)[1]))
            if l.startswith("FINAL"): fin = json.loads("{" + l.split("{", 1)[1])
    except FileNotFoundError: return None
    return (its, fin) if fin else None
def parts(its, old):
    if old:
        return sum(d["eigh_s"] for d in its), sum(d["k_s"] for d in its), sum(d["j_s"] for d in its)
    return (sum(d["phases"]["eigh"]["s"] for d in its), sum(b["k_s"] for d in its for b in d["builds"]),
            sum(b["j_s"] for d in its for b in d["builds"]))
rows = []
for nc in (43, 86, 129, 172, 258, 344, 431, 516):
    big = nc >= 344
    o = load(B + f"gs1/results/{'hybL' if big else 'hybS'}/hybrid_c{nc}.log")
    v1 = load(B + f"chefsi1/results/{'chefL2' if big else 'chefS2'}/hybrid_c{nc}.log")
    v2 = load(B + f"chefsi2/results/{'chefL3' if big else 'chefS3'}/hybrid_c{nc}.log")
    for tag, r, old in (("dense", o, True), ("chefsi", v1, False), ("chefsi+cap", v2, False)):
        if r is None: print(f"C{nc} {tag}: not finished"); continue
        its, fin = r
        e, k, j = parts(its, old)
        eref = ref.get(nc)
        de = f"{fin['energy'] - eref:+.1e} g4p" if eref else f"{fin['energy'] - o[1]['energy']:+.1e} dense"
        last_de = its[-1]["delta_e"]
        eigit = e / len(its) if old else sum(d["phases"]["eigh"]["s"] for d in its[1:]) / max(len(its) - 1, 1)
        extra = "" if old else f" passes {[d['eig'].get('passes') for d in its[1:]]} fallback {sum(1 for d in its if d['eig']['mode']=='chefsi->dense')}"
        print(f"C{nc:<3} {tag:10s} E {de}  last|dE| {last_de:.1e}  it {len(its):2d}  wall {fin['seconds']:6.0f}  eig {e:5.0f} ({eigit:5.1f}/it)  K {k:5.0f}  J {j:4.0f}  peak {its[-1]['peak_gib']:5.1f} GiB{extra}")
    print()
