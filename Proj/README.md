# Project 3: Monocular Metric Depth Estimation and Video Consistency

[Final report (PDF)](report/report.pdf) · [LaTeX source](report/report.tex) · [Complete results and checkpoints](https://github.com/juruohejiarui/Homework-AIAA3201/releases/tag/project3-submission-20261211)

## Demos

Both demos show the same 70 available frames of the supplied roller-coaster video at 24 fps.

1. [Relative depth baselines: RGB / Depth Anything V2 Small / Video Depth Anything Small](reports/course_part1_part2/video/rgb_da2_vda.mp4). Each model uses a fixed display range over the entire clip.
2. [Residual two-frame fusion: RGB / NYU-R / TUM-R](reports/part3_b/video_results_20261207/media/rgb_nyu_r_tum_r.mp4). The two heads are trained separately on NYU H5 and TUM RGB-D and use a shared display range in this demo.

The [depth-aware background blur](report/figures/depth_of_field.png) is the application output. The [video evaluation notes](reports/part3_b/video_results_20261207/temporal_analysis.md) document the stability metrics and full fusion comparison.

## Download the complete results

The [consolidated GitHub Release](https://github.com/juruohejiarui/Homework-AIAA3201/releases/tag/project3-submission-20261211) contains final and intermediate results, predictions, per-sample scores, training and evaluation logs, learned checkpoints, and frozen front-end weights. Reusable computation caches and external dataset links are excluded. The manifest records the contents and exclusions.

Download SHA256SUMS and all assets named in it to one directory. Verify the downloads, then extract the consolidated archive there:

~~~sh
sha256sum -c SHA256SUMS
cat outputs-no-cache.tar.gz.part-* | tar -xz -C /path/to/repository
~~~

This restores files under Proj/outputs and Proj/checkpoints. The separately listed historical NYU MAT ZIPs retain the original depth predictions from the first calibration experiment. Obtain source datasets separately using the links in the [data protocols](reports/part3_b/retrospective_20261129/01_protocols_and_splits.md).

## Reproduce the experiments

Initialize the pinned model repositories with `git submodule update --init --recursive`. The reported runs used Python 3.13, CUDA-enabled PyTorch, OpenCV, and FFmpeg. See [the recorded Python environment](requirements.txt) for package versions. Install a PyTorch build for your CUDA runtime and use a compatible FlashAttention build if needed; the recorded wheel path refers to the original machine. Restore the model weights to `Proj/checkpoints` before running GPU inference.

- [Parts 1 and 2: data, dependencies, checkpoints, commands, and results](reports/course_part1_part2/README.md)
- [Part 3: static calibration, video fusion, and full evaluation](reports/part3_b/README.md)
- [Part 3: training and evaluation commands](reports/part3_b/video_training.md) and [frozen results and reproduction](reports/part3_b/video_results_20261207/reproduce.md)

The Direction B implementation, configurations, and tests live in src/explore_b, configs/explore_b, and tests/explore_b. Earlier experiments are documented in the [project archive](.archive/project_history_20261118/README.md).
