# İSKORPİT PIPE COUNTER PRO AI
Android 7.0+ (API 24), Java, OpenCV, ONNX Runtime. Offline photo counting; no internet permission or server.

## Status
Source code, not a verified APK. GitHub Actions builds a debug-signed APK on pushes to main or manual dispatch.

## Features
- Türkçe, English, Deutsch, Italiano, Français, Polski.
- Camera and gallery; numbered color groups; add/remove markers by touch.
- OpenCV circle detection works without an AI model. Tune min/max diameter and sensitivity. False detections and missed occluded or angled pipes are possible.
- Optional single-class pipe-mouth YOLO ONNX model loaded via file picker. NCHW RGB float32 square input; end-to-end [1,N,6] or raw [1,5,N] / [1,N,5] outputs in input pixel units. Tile overlap and center-based duplicate suppression. No pretrained model is bundled.
- Approximate diameter grouping, not length measurement. Calibration against known diameter in same plane produces approximate mm, not certified measurements.
- CSV and annotated PNG export.

## APK build
Actions → Build Android APK → download artifact ISKORPIT-PIPE-COUNTER-PRO-AI from successful run. Unzip and install debug-signed APK for testing.
Local: JDK 17, Android SDK 35, Gradle 8.9: gradle :app:assembleDebug.

## Optional model
Upstream reference: https://github.com/fhattat/YOLO-construction-material-counter . Weights are not distributed. Check model owner's permission and Ultralytics licensing before distribution. Export an authorized single-class model with yolo export model=best.pt format=onnx imgsz=640 dynamic=False; verify output and accuracy. This is independent code, not a fork.
