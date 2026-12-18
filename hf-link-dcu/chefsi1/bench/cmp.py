import json, glob, re
ref = {}
for f in glob.glob("/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/gs1/results/stockA/stock_c*.log"):
    for l in open(f):
        if l.startswith("STOCK_RESULT"): p = l.split(); ref[int(p[1])] = float(p[3])
def load(f):
    its = []; res = None
    for l in open(f):
        if l.startswith("ITER"):
            its.append(json.loads("{" + l.split("{", 1)[1]))
        if l.startswith("FINAL"): res = json.loads("{" + l.split("{", 1)[1])
    return its, res
B = "/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/"
for nc in (43, 86, 129, 172, 258):
    new, rn = load(B + f"chefsi1/results/chefS2/hybrid_c{nc}.log")
    old, ro = load(B + f"gs1/results/hybS/hybrid_c{nc}.log")
    eig_new = sum(d["phases"]["eigh"]["s"] for d in new); eig_old = sum(d["eigh_s"] for d in old)
    jk_new = sum(d["phases"]["jk"]["s"] for d in new); jk_old = sum(d["j_s"] + d["k_s"] for d in old)
    ks_new = [round(b["k_s"]) for d in new for b in d["builds"]]
    ks_old = [round(d["k_s"]) for d in old]
    print(f"C{nc}: E-E_g4p {rn['energy']-ref[nc]:+.1e} (old {ro['energy']-ref[nc]:+.1e})  it {len(new)}/{len(old)}  total {rn['seconds']:.0f}/{ro['seconds']:.0f} s  "
          f"eig {eig_new:.0f}/{eig_old:.0f} s  jk {jk_new:.0f}/{jk_old:.0f} s  rest {rn['seconds']-eig_new-jk_new:.0f}/{ro['seconds']-eig_old-jk_old:.0f}")
    print("   K per build new", ks_new, "\n   K per iter  old", ks_old)
    print("   eig/iter new", [round(d["phases"]["eigh"]["s"], 1) for d in new], "old", round(eig_old / len(old), 1),
          " max res target ok:", all(d["eig"].get("res", 0) <= (d["eig"].get("target") or 1) for d in new),
          " modes", sorted(set(d["eig"]["mode"] for d in new)))
