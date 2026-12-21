"""Génère une vidéo synthétique (4 plans de couleur) pour tester le pipeline.

Usage : python make_test_video.py test.mp4
"""
import cv2, numpy as np, sys
out = sys.argv[1]; fps = 25
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
scenes = [((0,0,200),"RED",4), ((0,180,0),"GREEN",6), ((200,0,0),"BLUE",3), ((0,200,200),"YELLOW",5)]
rng = np.random.default_rng(0)
for col, name, dur in scenes:
    for i in range(dur*fps):
        f = np.full((360,640,3), col, np.uint8)
        f = cv2.add(f, rng.integers(0,20,f.shape,dtype=np.uint8))
        cv2.putText(f, name, (200+i%50,200), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 4)
        vw.write(f)
vw.release()
