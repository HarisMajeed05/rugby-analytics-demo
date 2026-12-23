# the .pkl files read here are this pipeline's own intermediate outputs
import os, sys, pickle, glob
os.environ["PITCH"] = "50,68"; sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); sys.path.insert(0, "work/v4")
import events_auto, holder
mode = os.environ.get("HOLDER")                                  # unset (ball only), "fill" or "only"
for n in sys.argv[1:]:
    D = pickle.load(open(f"work/v3/{n}_auto.pkl", "rb"))
    named = holder.who_has_it(n, D["ppl"], 0, D["n"], D["cands"]) if mode else None
    R = events_auto.analyse(D["ppl"], D["path"], D["M"], 0, D["n"], D["direction"], named, mode == "fill")
    print(n, [(e["f"], e["kind"], ("AUS", "RSA")[e["team"]]) for e in R["events"]])
