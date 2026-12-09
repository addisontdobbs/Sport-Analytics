import os
import pickle
from turtle import color
import numpy as np
import pandas as pd
import cv2
import supervision as sv
from ultralytics import YOLO

from utils import get_center_of_bbox, get_bbox_width, get_foot_position


class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)  # load a pretrained YOLO model
        self.tracker = sv.ByteTrack()

    def add_position_to_track(self, tracks):
        for object_name, object_tracks in tracks.items():
            for frame_num, frame_tracks in enumerate(object_tracks):
                for track_id, track_info in frame_tracks.items():
                    bbox = track_info["bbox"]
                    if object_name == "ball":
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[object_name][frame_num][track_id]["position"] = position

    def interpolate_ball_positions(self, ball_positions):
        ball_was_detected = [1 in position for position in ball_positions]
        ball_positions = [x.get(1,{}).get("bbox",[]) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=["x1", "y1", "x2", "y2"])

        #interpolate missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [
            {1: {"bbox": bbox, "detected": detected}}
            for bbox, detected in zip(
                df_ball_positions.to_numpy().tolist(), ball_was_detected
            )
        ]

        return ball_positions


    def detect_frames(self, frames):
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i : i + batch_size], conf=0.1
            )
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            has_goalkeeper_metadata = all(
                "is_goalkeeper" in player
                for player_frame in tracks["players"]
                for player in player_frame.values()
            )
            if has_goalkeeper_metadata and len(tracks["players"]) == len(frames):
                return tracks

        detections = self.detect_frames(frames)

        tracks = {"players": [], "referees": [], "ball": []}
        goalkeeper_track_ids = set()

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convert YOLO detections to Supervision Detections
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Convert goalkeeper to player.
            detection_supervision.data["is_goalkeeper"] = (
                detection_supervision.class_id == cls_names_inv["goalkeeper"]
            )
            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if class_id == cls_names_inv["goalkeeper"]:
                    detection_supervision.class_id[object_ind] = cls_names_inv["player"]

            # Track objects.
            detection_with_tracks = self.tracker.update_with_detections(
                detection_supervision
            )

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]
                detection_data = frame_detection[5]

                if cls_id == cls_names_inv["player"]:
                    is_goalkeeper = bool(
                        detection_data.get("is_goalkeeper", False)
                    )
                    if is_goalkeeper:
                        goalkeeper_track_ids.add(track_id)
                    tracks["players"][frame_num][track_id] = {
                        "bbox": bbox,
                        "is_goalkeeper": is_goalkeeper,
                    }

                if cls_id == cls_names_inv["referee"]:
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]

                if cls_id == cls_names_inv["ball"]:
                    tracks["ball"][frame_num][1] = {"bbox": bbox}

        # A goalkeeper may occasionally be detected as a normal player. Once
        # an ID has been recognized as a goalkeeper, keep that role for all of
        # its frames.
        for player_frame in tracks["players"]:
            for track_id, player in player_frame.items():
                player["is_goalkeeper"] = track_id in goalkeeper_track_ids

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)
        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35 * width)),
            angle=0,
            startAngle=45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4,
        )
        rectangle_width = 40
        rectangle_height = 20
        x1_rect = x_center - rectangle_width // 2
        x2_rect = x_center + rectangle_width // 2
        y1_rect = (y2 - rectangle_height // 2) + 15
        y2_rect = (y2 + rectangle_height // 2) + 15

        if track_id is not None:
            cv2.rectangle(
                frame,
                (x1_rect, y1_rect),
                (x2_rect, y2_rect),
                color=color,
                thickness=-1,
            )

            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10

            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
        return frame

    def draw_triangle(self, frame, bbox, color):
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_points = np.array([
        [x, y],
        [x - 10, y - 20],
        [x + 10, y - 20]
        ])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0,0,0), 2)

        return frame

    def draw_match_info(self, frame, team_ball_control, camera_movement, frame_num):
        team_ball_control_till_frame = team_ball_control[:frame_num + 1]
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame==1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame==2].shape[0]

        total_controlled_frames = team_1_num_frames + team_2_num_frames
        if total_controlled_frames == 0:
            team_1 = 0
            team_2 = 0
        else:
            team_1 = team_1_num_frames / total_controlled_frames
            team_2 = team_2_num_frames / total_controlled_frames

        x_movement, y_movement = camera_movement

        # The source video has a black scoreboard bar in the upper-right. Keep
        # both statistics inside that area instead of covering the field.
        height, width = frame.shape[:2]
        panel_left = int(width * 0.625)
        panel_right = int(width * 0.964)
        panel_top = int(height * 0.061)
        panel_bottom = int(height * 0.139)

        cv2.rectangle(
            frame,
            (panel_left, panel_top),
            (panel_right, panel_bottom),
            (0, 0, 0),
            -1,
        )

        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = max(0.56, min(0.76, width / 1920 * 0.70))
        thickness = max(1, round(width / 1920 * 2.0))
        label_color = (80, 220, 130)
        value_color = (245, 245, 245)
        label_x = panel_left + int(width * 0.010)
        first_value_x = panel_left + int(width * 0.105)
        second_value_x = panel_left + int(width * 0.220)
        camera_y = panel_top + int(height * 0.030)
        possession_y = panel_top + int(height * 0.066)

        cv2.putText(frame, "CAMERA", (label_x, camera_y), font, font_scale,
                    label_color, thickness, cv2.LINE_AA)
        cv2.putText(frame, f"X {x_movement:.2f}", (first_value_x, camera_y),
                    font, font_scale, value_color, thickness, cv2.LINE_AA)
        cv2.putText(frame, f"Y {y_movement:.2f}", (second_value_x, camera_y),
                    font, font_scale, value_color, thickness, cv2.LINE_AA)
        cv2.putText(frame, "POSSESSION", (label_x, possession_y), font,
                    font_scale, label_color, thickness, cv2.LINE_AA)
        cv2.putText(frame, f"T1 {team_1*100:.2f}%",
                    (first_value_x, possession_y), font, font_scale,
                    value_color, thickness, cv2.LINE_AA)
        cv2.putText(frame, f"T2 {team_2*100:.2f}%",
                    (second_value_x, possession_y), font, font_scale,
                    value_color, thickness, cv2.LINE_AA)

        return frame

    def draw_annotations(
        self,
        video_frames,
        tracks,
        team_ball_control,
        camera_movement_per_frame,
    ):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            referee_dict = tracks["referees"][frame_num]
            ball_dict = tracks["ball"][frame_num]

            # Draw players.
            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))  # Default to red if team color is not assigned
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id=track_id,)

                if player.get("has_ball", False):
                    frame = self.draw_triangle(frame, player["bbox"], color=(0, 0, 255))

        # Draw referees.
            for track_id, referee in referee_dict.items():
                frame = self.draw_ellipse(
                    frame,
                    referee["bbox"],
                    color=(0, 255, 255),
                )
        #Draw ball.
            for track_id, ball in ball_dict.items():
                frame = self.draw_triangle(
                    frame,
                    ball["bbox"],
                    color=(0, 255, 0),
                )

            frame = self.draw_match_info(
                frame,
                team_ball_control,
                camera_movement_per_frame[frame_num],
                frame_num,
            )

            output_video_frames.append(frame)

        return output_video_frames
