# Models

- **YOLOv8x** (Ultralytics) — Detects vehicles, pedestrians, traffic lights, and stop signs in each frame. 
The original YOLO paper https://arxiv.org/pdf/1506.02640 
Github repo of Ultralytics Yolo implementation https://github.com/ultralytics/ultralytics
- **BoT-SORT** — Motion tracking / multi-object tracking used with YOLO when `track` mode is enabled (associates boxes across frames).  
  https://arxiv.org/pdf/2206.14651
- **UFLD** (Ultra-Fast Lane Detection, ResNet-18 + TuSimple weights) — Predicts lane polylines for the driving scene.  
  https://arxiv.org/pdf/2004.11757
- **Depth Anything V2** (Hugging Face, small/base/large) — Estimates a dense depth map to place detections in 3D.  
  https://arxiv.org/pdf/2406.09414  
  https://huggingface.co/spaces/depth-anything/Depth-Anything-V2
- **MonoDETR** — Optional (`--monodetr`); fuses 3-D heading and related debug fields with YOLO detections using `Code/models/Mono_DETR/checkpoint_best_1.pth`.
https://arxiv.org/html/2203.13310v5
https://github.com/zrrskywalker/monodetr
- **PyMAF-X** — Optional (`--pymafx`); SMPL-X body mesh for pedestrians (Blender keyframes); loads the PyMAF-X checkpoint and SMPL-X assets from the PyMAF repo checkout.
https://arxiv.org/abs/2207.06400
https://github.com/HongwenZhang/PyMAF-X
- **VehicleTypeNet** (NVIDIA TAO, ResNet-18 pruned ONNX) — Secondary classifier on COCO `car` crops for fine vehicle types (sedan, SUV, hatchback, pickup_truck); weights under `Code/models/nvidia_vehicletypenet/` or `VEHICLETYPENET_ONNX_PATH`.
https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/vehicletypenet?version=pruned_onnx_v1.1.0

- **Grounding DINO** (`IDEA-Research/grounding-dino-base` on Hugging Face) — Roadside objects (cones, bins, poles, etc.); enabled by default unless `--no_roadside`.
https://arxiv.org/abs/2303.05499
https://github.com/idea-research/groundingdino

Traffic light *state* (red/yellow/green) uses a small rule-based classifier on YOLO crops, not a separate neural model.
