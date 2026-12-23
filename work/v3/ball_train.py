"""Train the rugby-ball detector on 640 px tiles. usage: ball_train.py <start weights> <epochs> <name>
Run the same command again after a crash or power cut: it carries on from the last finished epoch."""
import sys, os, torch
from ultralytics import YOLO
if __name__ == "__main__":
    start, epochs, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    last = os.path.abspath(f"work/v3/runs/{name}/weights/last.pt")
    ck = None
    if os.path.exists(last):
        try: ck = torch.load(last, map_location="cpu", weights_only=False)     # our own checkpoint
        except Exception as e: print("last.pt unreadable, starting again:", e)
    if ck is not None and ck.get("epoch", -1) < 0:
        print("training already finished"); sys.exit()
    if ck is not None:
        YOLO(last).train(resume=True)
    else:
        YOLO(start).train(data=os.path.abspath("work/v3/data/ball.yaml"), epochs=epochs, imgsz=960, batch=8, device=0, workers=4,
                          project=os.path.abspath("work/v3/runs"), name=name, exist_ok=True, patience=40, close_mosaic=10,
                          scale=0.5, degrees=10, hsv_v=0.4, mixup=0.0, copy_paste=0.0, plots=False, verbose=False)
