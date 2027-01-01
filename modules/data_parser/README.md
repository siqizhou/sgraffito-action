# data_parser: read a recording, and show it

A recording is a RealSense `.db3` file (rosbag2 SQLite) with a colour and a depth stream.

## Run

    python modules/data_parser/data_parser.py data/trial1/Recording_1.db3     # a few lines: streams, dropped frames
    python modules/data_parser/visualize.py data/trial1/Recording_1.db3       # writes data/trial1/Recording_1.html

`visualize.py` writes the recording part of the page only. `modules/pose/run_pose_pipeline.py` writes the
same page with the tool-tip results added.

## Files

| File | What it does |
| --- | --- |
| `data_parser.py` | `RealSenseBag`: frames, times, frame counters and camera intrinsics of a recording. Needs only numpy |
| `visualize.py` | The numbers and sampled frames the page shows (`overview`), and writing the page (`write_page`) |
| `visualize_template.html` | The page itself (HTML, CSS, JavaScript); `write_page` puts the data into it |

In code:

    from data_parser import RealSenseBag          # with modules/ on the Python path
    bag = RealSenseBag("data/trial1/Recording_1.db3")
    depth_m = bag.frame("depth", 0).image * bag.depth_scale
