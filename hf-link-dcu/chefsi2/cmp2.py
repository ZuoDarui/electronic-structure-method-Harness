import json, sys
B = "/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/"
def load(f):
    its, fin = [], None
    for l in open(f):
        if l.startswith("ITER"): its.append(json.loads("{" + l.split("{", 1)[1]))
        if l.startswith("FINAL"): fin = json.loads("{" + l.split("{", 1)[1])
    return its, fin
ref = {129: -5038.323849032728, 172: -6717.37909432645}
for nc in (129, 172):
    for tag, f in (("old-dense", f"gs1/results/hybS/hybrid_c{nc}.log"), ("chefS2", f"chefsi1/results/chefS2/hybrid_c{nc}.log"),
                   ("cap", f"chefsi2/smoke/hyb3_c{nc}.log")):
        try: its, fin = load(B + f)
        except FileNotFoundError: print(nc, tag, "missing"); continue
        ks = [d["k_s"] for d in its] if tag == "old-dense" else [sum(b["k_s"] for b in d["builds"]) for d in its]
        eig = [d["eigh_s"] for d in its] if tag == "old-dense" else [d["phases"]["eigh"]["s"] for d in its]
        norm = [round(k / ks[0], 2) for k in ks]
        extra = "" if tag == "old-dense" else " passes " + str([d["eig"].get("passes") for d in its]) + " stalled " + str(sum(1 for d in its if d["eig"].get("soft_stalled")))
        e = fin["energy"] if fin else float("nan")
        print(f"C{nc} {tag:9s} it {len(its)} E-E_g4p {e - ref[nc]:+.1e}  K/K1 {norm} sumK/K1 {sum(norm):.1f}  eig/iter {sum(eig[1:])/max(len(eig)-1,1):.1f}{extra}")
