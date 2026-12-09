# LineWatch AI — Real-Time Conveyor Belt CCTV Analytics

End-to-end computer vision system that monitors a factory conveyor belt camera feed and outputs three live metrics:
1. **Total Objects Passed** (virtual counting line with hysteresis & anti-double-count).
2. **Per-Object Speed** (`cm/s` & `m/s` for every tracked item on the belt).
3. **Conveyor Belt Speed** (`cm/s`, `m/s`, and operational state: `RUNNING` / `SLOW` / `STOPPED`).

## How Real-World Line Challenges Are Handled
- **Touching / Clustered Objects**: Distance Transform (`cv2.distanceTransform`) + local maxima + marker-based Watershed (`cv2.watershed`) splits touching boxes/items into separate tracked instances.
- **Belt Slowing or Stopping**: Dense Farneback optical flow on the **bare belt surface** (excluding foreground object masks) measures belt speed even with zero objects on the belt. When the belt stops, MOG2 background adaptation freezes (`learningRate=0`) so stationary objects don't fade into the background.
- **Changing Lighting & Shadows**: CLAHE illumination normalization + MOG2 shadow rejection (`detectShadows=True`, filtering `fg == 255`) + median optical flow aggregation.
- **Uneven Spacing & Differential Speed**: Velocity-assisted Hungarian assignment (`scipy.optimize.linear_sum_assignment`) uses the live belt velocity as a motion prior while computing each object's own sliding-window speed.

## Quick Start
```powershell
# 1. Generate the simulated factory CCTV video (or use your own .mp4 / webcam)
.venv\Scripts\python.exe generate_demo_video.py

# 2. Run accuracy & throughput verification
.venv\Scripts\python.exe verify_pipeline.py

# 3. Start the live web dashboard (http://127.0.0.1:8000)
.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8000
```

## Free Real-World Conveyor Video Sources
You can download any of these videos and upload them directly via the **Upload Video** button in the dashboard:
- **Pexels (Free MP4s)**:
  - [Cardboard Boxes on Conveyor Belt](https://www.pexels.com/video/animation-of-cardboard-boxes-on-a-conveyor-belt-free-stock-video-footage-royalty-free-4k-hd-video-clip-15176587/)
  - [Automated Packaging Conveyor Line](https://www.pexels.com/video/efficient-packaging-on-an-automated-conveyor-belt-in-factory-setting-30045009/)
  - [Plastic Bottle Factory Conveyor](https://www.pexels.com/video/plastic-bottle-factory-free-stock-video-footage-royalty-free-4k-hd-video-clip-3929433/)
- **Wikimedia Commons**:
  - [Conveyor belts in factories](https://commons.wikimedia.org/wiki/Category:Conveyor_belts_in_factories)
- **Kaggle / Roboflow**:
  - Search *"Conveyor Object Detection"* or *"Package Counting on Conveyor"* on Roboflow Universe or *"Conveyor Belt Recyclables Dataset"* on Kaggle.
