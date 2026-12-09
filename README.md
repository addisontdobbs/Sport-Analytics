# Soccer Video Analytics

Computer-vision pipeline that turns broadcast soccer footage into player-level tracking and match analytics. The system detects and tracks players, referees, and the ball; separates teams by uniform color; estimates camera motion; maps movement into pitch coordinates; and overlays possession, speed, and distance metrics on the final video.

![Soccer analytics output showing tracked players, speed, distance, possession, and camera movement](deliverables/presentation_screenshots/sportanalytics_left_goalkeeper_possession.png)

<!--
DEMO VIDEO: After pushing your demo video to GitHub, edit this README and paste
the GitHub-generated video URL directly beneath the screenshot above. GitHub
creates the URL when you drag an MP4 into the README editor.
-->

## What it does

- Detects players, goalkeepers, referees, and the ball with a custom YOLO model
- Maintains player identities across frames with ByteTrack
- Handles intermittent ball detections through trajectory interpolation
- Assigns outfield players to teams using K-means color clustering
- Assigns goalkeepers using their position relative to the detected teams
- Estimates broadcast-camera movement with optical flow
- Converts image coordinates into real-world pitch coordinates with a perspective transform
- Calculates per-player speed and distance traveled
- Estimates team possession with temporal confirmation to reduce rapid false switches
- Renders the full analysis as an annotated MP4

## Pipeline

```text
Broadcast video
      |
      v
YOLO object detection --> ByteTrack identity tracking
      |                            |
      v                            v
Ball interpolation          Team classification
      |                            |
      +------------+---------------+
                   v
       Camera-motion compensation
                   |
                   v
        Perspective transformation
                   |
                   v
 Speed + distance + possession analytics
                   |
                   v
          Annotated output video
```

## Tech stack

Python, Ultralytics YOLO, Supervision/ByteTrack, OpenCV, NumPy, pandas, and scikit-learn.

## Project structure

```text
.
├── main.py                         # End-to-end analytics pipeline
├── trackers/                       # Detection, tracking, and visualization
├── team_assigner/                  # Uniform-color team classification
├── player_ball_assigner/           # Ball-possession proximity logic
├── camera_movement_estimator/      # Optical-flow camera compensation
├── view_transformer/               # Pixel-to-pitch coordinate mapping
├── speed_and_distance_estimator/   # Movement analytics
├── utils/                          # Video and bounding-box helpers
├── models/best.pt                  # Custom detector, stored with Git LFS
└── deliverables/                   # Portfolio-ready result imagery
```

## Run locally

The pipeline expects Python 3.10 or newer and an input clip at `input_videos/08fd33_4.mp4`.

```bash
git clone https://github.com/addisontdobbs/Sport-Analytics.git
cd Sport-Analytics

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Add your input clip at input_videos/08fd33_4.mp4, then run:
python main.py
```

The annotated result is written to `output_videos/output_video.mp4`. The first run performs detection and tracking; subsequent local runs can reuse generated pickle caches.

> The perspective-transform points and camera feature mask are calibrated for the example broadcast angle. New camera views may require updating the coordinates in `view_transformer/view_transformer.py` and `camera_movement_estimator/camera_movement_estimator.py`.

## Model and data

The custom detector was trained on the [Football Players Detection dataset on Roboflow Universe](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc), which contains labeled player, goalkeeper, referee, and ball examples and is published under CC BY 4.0.

To run the training notebook, provide your own Roboflow credential through the `ROBOFLOW_API_KEY` environment variable; credentials are never stored in the repository.

The trained portfolio checkpoint is versioned with Git LFS. Raw training images, source broadcast clips, generated videos, and intermediate training runs are excluded to keep the repository fast to browse and clone.

## Engineering highlights

- The tracker normalizes goalkeeper detections into the player tracking stream while preserving goalkeeper metadata across frames.
- Ball positions are interpolated before possession analysis to tolerate missed detections.
- Possession changes require multiple confirming frames, reducing single-frame classification noise.
- Optical-flow compensation separates player movement from broadcast-camera movement before real-world distance is calculated.
- The analytics panel uses an existing scoreboard area so overlays preserve visibility of the match.

## Current limitations

- Pitch calibration is specific to the demonstrated camera perspective.
- Team assignment relies primarily on visible shirt colors and can be affected by occlusion or lighting.
- Possession is inferred from ball-to-player proximity rather than event-level match data.
- Speed accuracy depends on the perspective calibration and the configured 24 FPS frame rate.
