"""Motion capture reference: recording + motion capture file -> the tool and tip pose in the canvas frame.

    run_mocap.py       runs all steps on one recording (start reading here)
    rigid_body.py      step 1: the tool's markers in the motion capture file -> a body pose per sample
    camera_scan.py     step 2: what moves and what is in front, per camera frame; the clock offset to a frame
    coarse.py          step 3: a first camera-from-mocap pose, and the sphere colour
    sphere_colour.py   the colour of the marker spheres, learned from the recording
    sphere_detect.py   the spheres located in the colour images to a fraction of a pixel
    calibration.py     step 4: camera-from-mocap pose, clock offset and drift, fitted to the located spheres
    tip.py             step 5: the tip on the body, from the carved marks
    check.py           step 6: accuracy on held-out frames; the overlay picture

README.md has the same list, how to run, and every field of the output file.
"""

import cv2

# Steps 3 and 4 spread the frames over several processes. OpenCV's own threads on top would fight them, and
# a process started while those threads exist can hang; one thread per process avoids both.
cv2.setNumThreads(1)
