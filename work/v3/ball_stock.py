"""Stock-model candidates for every frame of the demo passages -> work/v3/ball_stock.pkl"""
import sys, glob, pickle, cv2
sys.path.insert(0, "work/v2"); sys.path.insert(0, "work/v3"); import events, ball_track as bt
from ultralytics import YOLO
model = YOLO("models/yolo26x.pt"); D = {}
for shot in events.SHOTS:
    n = shot["dir"]; a, b = shot["play"]; fs = sorted(glob.glob(f"work/v2/{n}/*.jpg"))
    D[n] = [bt.candidates_stock(model, cv2.imread(fs[i])) for i in range(a - 1, b)]; print(n, "done", flush=True)
pickle.dump(D, open("work/v3/ball_stock.pkl", "wb"))
