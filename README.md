# The Last Train

24 s vertical pixel-art horror film (1080x1920, 30 fps), drawn and scored entirely in code.

Watch: [part 1](out/THE_LAST_TRAIN.mp4) (24 s), [part 2](out/THE_LAST_TRAIN_2_v2.mp4) (28.5 s).

| Part | Where |
|---|---|
| Ray caster (geometry, light, shadows, AO) | `engine/core.c` |
| Fixed high three-quarter camera | `film/view.py` |
| Station set / train set | `film/station.py`, `film/train.py` |
| Character rig (both men share it), face, acting | `film/man.py`, `film/face.py`, `film/acting.py` |
| Shot list, train, door and lamp timing | `film/shots.py` |
| Soundtrack, synced to the same timing data | `audio.py` |

    gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o engine/core.so engine/core.c -lm
    python3 render.py --stills 45,280,690     # preview -> out/stills.png
    python3 render.py --all                   # out/frames/*.png at 180x320
    python3 audio.py                          # out/soundtrack.wav
    ffmpeg -y -framerate 30 -i out/frames/%04d.png -i out/soundtrack.wav -vf "scale=1080:1920:flags=neighbor,format=yuv420p" -c:v libx264 -crf 14 -c:a aac -b:a 256k -movflags +faststart out/THE_LAST_TRAIN.mp4
    python3 tools/qc.py                       # numeric checks

## Part 2 (accepted)

The same story from the other side: the double is the same man, a few minutes later. 855 frames, 28.5 s. The hiding man is always in cold light so the two can be told apart; the ending repeats the meeting shot for shot.
`film2/` holds the new set, acting and shot list and only reads part 1 modules, never changes them.

    python3 render2.py --all          # frames -> out/frames2
    python3 audio2.py                 # soundtrack -> out/soundtrack2.wav
    ffmpeg -y -framerate 30 -i out/frames2/%04d.png -i out/soundtrack2.wav -vf "scale=1080:1920:flags=neighbor,format=yuv420p" -c:v libx264 -crf 14 -c:a aac -b:a 256k -movflags +faststart out/THE_LAST_TRAIN_2_v2.mp4
    python3 tools/qc2.py              # numeric checks (needs the part 1 frames too)
