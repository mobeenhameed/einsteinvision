# EinsteinVision

EinsteinVision is a WPI team project that turns front-camera driving footage into a 3D scene in Blender. It combines vehicle, lane, pedestrian, sign, and traffic-light detections with monocular depth. MonoDETR estimates vehicle body yaw, and optional optical flow estimates motion in the image relative to the nearby road.

![Vehicle heading on the ground plane after the optical-flow correction](docs/portfolio/einsteinvision-corrected.webp)

## Optical-flow correction

The legacy pipeline used a 2D motion bearing as a 3D yaw angle. Across 92 archived detections with both values saved, the override changed yaw by a median of 68.3° and by more than 90° in 36 cases. The corrected version keeps the detector's yaw and restores temporal smoothing for tracked MonoDETR detections in the video pipeline. Optical flow now samples the current detection box, subtracts nearby road motion, and emits a direction only for detections classified as moving.

[See the same-frame comparison, archive counts, and test conditions](docs/portfolio/README.md).

## Run a scene

1. Install Python 3.10 or newer, a compatible PyTorch and torchvision build, and the project dependencies with `python -m pip install -r requirements.txt`.
2. Stage the course footage at `P3Data/P3Data/Sequences/scene10/Undist/*front_undistort.mp4`. The video workflow reads calibration from `Code/calibration/calibration.mat`. For vehicle yaw, supply a compatible MonoDETR checkpoint and model checkout. Consult the [model references](References.md).
3. Run the same scene twice. Keep the first preview before running the second because both commands write to `Code/outputs/scene10/`.

```sh
python -X utf8 Code/make_video.py --scene 10 --stride 4 --skip_blender --monodetr --tracker bytetrack --monodetr_checkpoint Code/models/Mono_DETR/checkpoint_best_1.pth
python -X utf8 Code/make_video.py --scene 10 --stride 4 --skip_blender --monodetr --tracker bytetrack --monodetr_checkpoint Code/models/Mono_DETR/checkpoint_best_1.pth --optical_flow
```

Farneback is the default. Select `--flow_backend raft` to use torchvision RAFT. Full-resolution RAFT preserves more detail on small vehicles. The perception preview draws the motion bearing in yellow and the heading estimate in cyan.

[The keyframe pipeline](Code/pipeline.py) writes detection JSON directly and enables MonoDETR temporal smoothing with `--heading_temporal`. To render full scenes, supply Blender with `--blender` and stage the course assets under `P3Data/P3Data/Assets/`. Footage, model weights, and Blender assets have their own distribution terms.

## Run the motion regression tests

The generated test fixtures require only NumPy and OpenCV.

```sh
python -m pip install numpy opencv-python
python -X utf8 -m unittest discover -s tests -v
```

## Synchronized video exports

The video pipeline saves each run under its scene folder using a unique run ID.
The two videos have companion .frames.json manifests with source-frame indices,
source frame rate, and the render gaps. Keep the manifests beside the videos.
Run the following to combine the latest completed pair for Scene 10.

    python Code/combine_videos.py --scene 10

Use --run to select a specific run, or pass --left and --right to select files.
For archived videos without manifests, the combiner uses playback rates by
default. Pass both stride arguments when the source sampling is known. The
comparison marks gaps in the render timeline visibly.

## Credits

Project contributors include Mobeen Hameed and Lev Giffune. See [model references](References.md) for the external models and assets.
