"""Analyst-reviewed log: what happens to the ball in each sequence. Frames are 1-based within each shot.
hold = (kind, first, last, track) | ruck = (kind, first, last, [tracks]) | air/loose = (kind, first, last, [(frame, x, y) image px])
Team: 0 France, 1 South Africa."""
FR, SA = 0, 1
SHOTS = [
 dict(dir="s313", play=(23, 300), title="BOX KICK TO TRY", attack=SA,
      ball=[("ruck", 23, 25, [19, 23, 24, 25]), ("hold", 26, 30, 22),
             ("air", 31, 135, [(33, 812, 490), (37, 761, 396), (123, 398, 317), (127, 438, 366), (130, 479, 412), (134, 505, 457), (135, 511, 466)]),
             ("loose", 136, 191, [(136, 515, 472), (138, 514, 459), (140, 512, 439), (143, 512, 414), (153, 554, 355), (163, 635, 346), (173, 712, 360), (183, 781, 410), (189, 837, 434)]),
             ("hold", 192, 214, 16), ("hold", 215, 283, 37), ("hold", 284, 300, 38)],
      events=[(23, "RUCK", SA, "Quick ball for South Africa"), (30, "KICK", SA, "Box kick from the base"), (136, "LOOSE BALL", SA, "Contested in the air, ball bounces"), (192, "REGATHER", SA, "Winger pounces on it"), (283, "TRY", SA, "South Africa score in the corner")],
      freeze=(130, "kick")),
 dict(dir="s_b", play=(36, 232), title="CONTESTABLE KICK", attack=SA,
      ball=[("ruck", 36, 52, [9, 16, 17, 20]), ("hold", 53, 64, 4), ("air", 65, 192, [(65, 837, 818), (170, 1402, 510), (180, 1366, 521), (186, 1344, 506)]),
             ("hold", 193, 208, 25), ("hold", 209, 232, 28)],
      events=[(40, "RUCK", SA, "South Africa set the platform"), (65, "KICK", SA, "Box kick to contest"), (193, "REGATHER", SA, "South Africa win it back"), (209, "OFFLOAD", SA, "Offload in contact")],
      freeze=(186, "contest")),
 dict(dir="s_c", play=(16, 156), title="GRUBBER AND CHASE", attack=FR,
      ball=[("ruck", 16, 51, [16, 18, 19, 20, 13]), ("hold", 52, 88, 13), ("loose", 89, 134, [(90, 1312, 641), (94, 1360, 697), (98, 1469, 766), (112, 1240, 660)]), ("down", 135, 156, None)],
      events=[(20, "RUCK", FR, "France recycle close to the line"), (52, "CARRY", FR, "Snipe from the base"), (89, "KICK", FR, "Grubber in behind"), (136, "TRY", FR, "France ground it in the corner")],
      freeze=(89, "kick")),
 dict(dir="s_d", play=(86, 288), title="KICK AHEAD", attack=SA,
      ball=[("air", 86, 185, [(116, 1192, 436), (134, 1193, 388), (152, 1111, 359), (170, 1004, 374)]), ("hold", 186, 230, 18), ("hold", 231, 258, 31),
             ("loose", 259, 288, [(266, 1188, 456), (272, 1046, 490), (278, 1032, 485)])],
      events=[(100, "KICK", SA, "Ball hoisted downfield"), (186, "REGATHER", SA, "Winger gathers in space"), (256, "TACKLE", FR, "Covering tackle saves France"), (266, "LOOSE BALL", FR, "Ball spills free")],
      freeze=(224, "cover")),
 dict(dir="s_e", play=(46, 212), title="MAUL AND BREAK", attack=FR,
      ball=[("ruck", 46, 73, [7, 8, 15, 16]), ("air", 74, 82, [(74, 874, 505), (76, 854, 510), (80, 790, 512)]), ("hold", 83, 130, 2), ("ruck", 131, 212, [2, 5, 14, 18, 21])],
      events=[(48, "MAUL", FR, "France drive the maul"), (74, "PASS", FR, "Released from the back"), (86, "CARRY", FR, "Hooker hits the line"), (124, "TACKLE", SA, "South Africa shut it down"), (140, "RUCK", FR, "France recycle")],
      freeze=(84, "space")),
 dict(dir="s_f", play=(16, 150), title="POWER FINISH", attack=SA,
      ball=[("ruck", 16, 55, [13, 14, 17, 19, 20, 22]), ("hold", 56, 122, 6), ("down", 123, 150, None)],
      events=[(20, "RUCK", SA, "Pressure on the French line"), (56, "CARRY", SA, "Lock takes it up"), (96, "LINE BREAK", SA, "Through two defenders"), (123, "TRY", SA, "South Africa over by the posts")],
      freeze=(62, "space")),
]
DROP = {"s_c": {28}, "s_d": {19, 28, 32, 33}, "s_e": {25}}
TEAM = {"s_d": {10: 0, 14: 0, 17: 0, 20: 0}, "s_f": {27: 1}}
