"""Tool-tip pose pipeline: recording -> canvas frame -> tool pose -> tip trajectory.

    run_pose_pipeline.py   runs all stages on one recording (start reading here)
    config.py              settings a new recording might need changed
    geometry.py            points, poses, planes, camera projection
    cache.py               stage results kept on disk
    rgbd.py                colour and depth frames seen through one camera
    markers.py             stage 1: fiducial markers measured in 3D
    canvas.py              stage 2: the clay surface and the canvas frame
    marker_cube.py         stage 3: the marker cube on the tool, and the tool pose it gives
    tool_model.py          stage 4: tip and handle in the tool frame, mesh of the tool
    foundation_pose.py     stage 5: the tool tracked by the FoundationPose network
    trajectory.py          stage 7: the tip in the canvas frame, per estimator
    smoother.py            stage 7: one trajectory from all estimators, smooth motion and the marks
    smoother_graph.py      the smoother's unknowns, factors and solver (GTSAM)
    report.py              stage 8: the pose part of the HTML page
    evaluate.py            the smoother's fixed check against the marks
    replay.py              video of the recording next to a rendering of the estimate

Stage 6 (strokes) is the package `strokes`.
"""
