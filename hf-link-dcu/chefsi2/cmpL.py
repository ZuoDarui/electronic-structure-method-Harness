import json
B = "/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/"
def load(f):
    its, fin = [], None
    for l in open(f):
        if l.startswith("ITER"): its.append(json.loads("{" + l.split("{", 1)[1]))
        if l.startswith("FINAL"): fin = json.loads("{" + l.split("{", 1)[1])
    return its, fin
ref = {344: -13433.600079015087}
for nc in (344, 431, 516):
    new, fn = load(B + f"chefsi1/results/chefL2/hybrid_c{nc}.log")
    old, fo = load(B + f"gs1/results/hybL/hybrid_c{nc}.log")
    en = sum(d["phases"]["eigh"]["s"] for d in new); eo = sum(d["eigh_s"] for d in old)
    kn = [sum(b["k_s"] for b in d["builds"]) for d in new]; ko = [d["k_s"] for d in old]
    jn = [sum(b["j_s"] for b in d["builds"]) for d in new]; jo = [d["j_s"] for d in old]
    r = f"E-E_g4p {fn['energy']-ref[nc]:+.1e} (old {fo['energy']-ref[nc]:+.1e})" if nc in ref else f"E-E_olddense {fn['energy']-fo['energy']:+.1e}"
    print(f"C{nc}: {r}  it {len(new)}/{len(old)}  total {fn['seconds']:.0f}/{fo['seconds']:.0f} s  eig {en:.0f}/{eo:.0f}  K {sum(kn):.0f}/{sum(ko):.0f}  J {sum(jn):.0f}/{sum(jo):.0f}  rest {fn['seconds']-en-sum(kn)-sum(jn):.0f}/{fo['seconds']-eo-sum(ko)-sum(jo):.0f}")
    print("   eig/iter new", [round(d["phases"]["eigh"]["s"], 1) for d in new], " old", [round(d["eigh_s"]) for d in old])
    print("   K new", [round(k) for k in kn], "\n   K old", [round(k) for k in ko])
    print("   peak rss new/old", new[-1]["peak_gib"], old[-1]["peak_gib"], " diis_mb new/old", new[-1]["diis_mb"], old[-1]["diis_mb"],
          " eig split last:", {k: new[-1]["eig"].get(k) for k in ("apply_s", "orth_s", "rr_s", "products", "m")})
