# EinsteinVision optical-flow evaluation

## Same-frame yaw comparison

Both plots use the same saved vehicle detections, positions, and lane geometry from Scene 11, frame 8. The highlighted SUV's legacy flow yaw was −118°. Using its saved MonoDETR yaw gives +106°, a 135° change by the shortest angular distance. The arrows show body orientation in the ground-plane projection.

| Legacy flow override | Corrected heading lookup |
| --- | --- |
| ![Legacy overhead view showing the highlighted SUV pointing toward the bottom left](einsteinvision-legacy.webp) | ![Corrected overhead view showing the same SUV facing along the road](einsteinvision-corrected.webp) |

## Archived comparison

The last commit before the optical-flow integration was `0d0298e`. In the saved Scene 10 Blender previews, several vehicles appear across the lane in the flow-enabled output. The previews have different render lengths, so the counts below come from detections with both yaw values saved in the same JSON record.

| Archived scene | Keyframes | Detections with paired yaw | Median change | Changes over 90° |
| --- | ---: | ---: | ---: | ---: |
| Scene 11 | 270 | 74 | 52.5° | 21 |
| Scene 13 | 153 | 18 | 106.8° | 15 |
| Combined | 423 | 92 | 68.3° | 36 |

Each change is the absolute shortest angular difference between `heading_ry_rad` and `heading_ry_rad_monodetr` for detections with `heading_source: flow`. A further 21 overrides lacked a saved pose. The corrected renderer uses the saved MonoDETR yaw when available and falls back to its default asset orientation when it is absent. The archive has no independent yaw labels, so these counts measure changes to detector output.

## Controlled motion checks

Generated frame pairs shift both road texture and vehicle pixels to give a known relative motion vector. Farneback and full-resolution RAFT-small passed checks for leftward, rightward, diagonal, and stationary motion. The tests also cover absent road support, textureless images, unchanged detector yaw, and rendering legacy JSON. At 0.60× RAFT input resolution, one moving test object appeared stationary, which led to an explicit unknown state for undersampled boxes. Farneback is the default for this workflow.

The evaluation used archived exports and generated frame pairs. The original driving footage and complete Blender asset bundle were unavailable for a fresh end-to-end run. The plots contain only derived geometry from one saved detection frame.
