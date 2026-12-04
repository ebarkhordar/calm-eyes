# calm-eyes

Takes the nervous blinking out of a talking-head video. Only the two eye areas change: the mouth,
the rest of the picture and the audio stay exactly as filmed. One natural blink is kept every few
seconds, so you don't end up with a stare.

![before and after](docs/demo.gif)

Left as filmed, right after calm-eyes. The red dot marks frames whose eyes were repainted.

I wrote it for a product video in which I blinked two to four times a second. The generative video
tools I tried either changed nothing or re-rendered my whole face at a lower resolution. This runs
on your own machine, takes a few minutes for a 40-second clip, and the video never leaves it.

## Install

You need Python 3.10 or newer and `ffmpeg` on your PATH.

```bash
pip install git+https://github.com/ebarkhordar/calm-eyes
```

The first run downloads MediaPipe's face landmark model (3.6 MB) into `~/.cache/calm-eyes`.

## Use

```bash
calm-eyes talk.mp4 -o talk-calm.mp4
```

That fixes the main face in the video. Other options:

| option | what it does |
|---|---|
| `--list-faces` | writes `talk.faces.jpg` with a number on every face it found, then stops |
| `--face 2` | work on face 2 from that list (`--face all` for every face) |
| `--blink-every 3` | keep a natural blink about every 3 seconds (default 4) |
| `--compare cmp.mp4` | also writes a before/after close-up, handy for checking |
| `--report blinks.txt` | lists every blink and what was done with it |
| `--crf 15 --preset medium` | x264 quality settings for the output |

Face tracking is cached, so a second run with other options starts straight away.

## How it works

1. **Find the faces.** MediaPipe's face landmarker gives 478 points per face and a 0 to 1 "eye
   closed" score for each eye. It misses faces that are small in the frame, so every few frames the
   picture is searched in overlapping tiles, and each face found is then followed with a crop around
   it.
2. **Sort the eye closures.** Eyes lowered for more than half a second are a look down (reading
   notes, glancing at a laptop) and are left as filmed. Shorter closures are blinks. One clean,
   complete blink, with open eyes before and after it, is kept about every four seconds.
3. **Pick keyframes.** The most open frames, at least 0.4 s apart, stay as filmed.
4. **Repaint everything in between.** For every other frame, the eye areas of the keyframe before
   and the keyframe after are aligned to the current head position, cross-faded, colour-matched to
   the skin around them and blended in with a soft edge. The alignment is a least-squares rotation,
   scale and shift fitted on landmarks that don't move with the eyelids: brows, eye corners, cheeks
   and the bridge of the nose.

My first version only replaced the frames where the eyes were closed. It didn't work: someone who
blinks in bursts never fully opens their eyes between two blinks, so the lids kept trembling
several times a second. Morphing between fully open keyframes is what fixed that.

## Limits

- Quick eye movements between two keyframes come out smoothed.
- The face needs to be roughly towards the camera. Side views aren't tracked.
- The video is re-encoded (x264, CRF 15 by default). HDR footage is read as 8-bit SDR, so export an
  SDR copy first; the tool warns you.

## Thanks

Built on [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
(Apache 2.0), OpenCV and ffmpeg.

## License

MIT
