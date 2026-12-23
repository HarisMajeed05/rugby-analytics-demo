# Rugby match analytics from broadcast video

Computer vision pipeline that takes a passage of broadcast rugby and produces an annotated video with player outlines,
teams, a live pitch map, the ball, the ball carrier and match events.

This is a demo, built and measured on footage from two matches. Event detection is the weak part.

## How it works

| Step | How |
|---|---|
| Players | YOLO26x-seg at 1920 px |
| Teams | clustering of shirt, shorts and sock colours, named from two configured kit colours |
| Pitch mapping | a U-Net that labels each painted line, trained only on synthetic pitches, then line fitting with camera-model checks |
| Ball | a YOLO model trained on match footage, combined with stock YOLO26x, then a best-path search |
| Ball carrier | ConvNeXt-small that judges whether a player is holding the ball, then the most consistent sequence through time |
| Events | ball flights, who has the ball, players bunching, attackers going to ground past the try line |

## Accuracy

Measured on six passages of one match, against reviewed reference annotations. The event rules and ball path settings
were adjusted while looking at these passages, so treat those figures as optimistic.

| Item | Result |
|---|---|
| Pitch mapping, median error in the four passages with a sound reference | 0.04 to 0.22 m |
| Team label | 95.1 % of 17,871 player boxes |
| Ball, on 188 annotated frames | found 82 %, wrong place 7 %, not shown 11 % |
| Ball carrier, settings chosen on other passages (315 frames) | right 30 %, wrong 3 % |
| Ball carrier, shipped settings on the same frames | right 45 %, wrong 0 % |
| Possession | agrees on 94 % of frames |
| Kicks, tries, passes | 4 of 4, 3 of 3, 1 of 1 |
| Rucks | 5 of 6 (8 reported) |
| Carries, tackles, offloads | 1 of 3 (4 reported), 0 of 2, 0 of 1 |

On footage from a second match (another ground, kits and camera), the pitch lines and teams were right in the frames
checked by eye. There is no reference for it, and events there are not reliable.

## Run

    pip install -r requirements.txt
    python -B work/v3/auto.py aus_rsa a5 a5b                       # frames, players, pitch, teams, ball, events
    python -B work/v3/render_auto.py aus_rsa out/x.mp4 a5 a5b      # annotated video

Run from the repository root. `ffmpeg` must be on the PATH, a CUDA GPU is expected, and the renderer uses the Windows
Bahnschrift font. Video paths, passage times, kit colours and pitch size are set in `work/v3/passages.json`.

## Not included

Match footage, extracted frames, output videos and model weights are not in this repository, so it does not run as
cloned. You need your own footage in `data/`, and:

| File | What it is |
|---|---|
| `models/regnet_syn2.pt` | pitch line network, trained with `work/v3/reg_net.py` on `work/v3/synth.py` |
| `work/v3/runs/m2/weights/best.pt` | ball detector, trained with `work/v3/ball_train.py` |
| `work/v4/carrier_r3.pt` | ball carrier classifier, trained with `work/v4/train.py` |
| `models/yolo26x.pt`, `models/yolo26x-seg.pt` | Ultralytics weights |

Player detection uses Ultralytics YOLO, which is licensed under AGPL-3.0.

## Limits

* The ball carrier is named in only part of the frames where someone has the ball.
* Event counts are indications and need a person to check them.
* Close-ups and very low cameras show too few lines to map the pitch.
* Speeds and distances are estimates from broadcast video.
