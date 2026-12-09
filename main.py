import cv2
import numpy as np

from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator


def main():
    #Read video
    video_frames = read_video("input_videos/08fd33_4.mp4")

    #Initialize the tracker
    tracker = Tracker("models/best.pt")
    tracks = tracker.get_object_tracks(video_frames, read_from_stub=True, stub_path="tracks.pkl")

    #camera movement estimator
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement = camera_movement_estimator.get_camera_movement(
        video_frames, read_from_stub=True, stub_path="stubs/camera_movement_stub.pkl")

    #interpolate ball positions
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    #get object positions after filling in missing ball detections
    tracker.add_position_to_track(tracks)

    #adjust object positions after their positions have been calculated
    camera_movement_estimator.add_adjust_positions_to_tracks(
        tracks, camera_movement_per_frame=camera_movement
    )

    #transform adjusted pixel positions into field coordinates
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_positions_to_tracks(tracks)

    #calculate player speed and distance from transformed field positions
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    #assign player teams
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])


    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            if track.get("is_goalkeeper", False):
                continue
            team = team_assigner.get_player_team(video_frames[frame_num], track["bbox"], player_id)
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = team_assigner.team_colors[team]

        for player_id, track in player_track.items():
            if not track.get("is_goalkeeper", False):
                continue
            team = team_assigner.get_goalkeeper_team(
                track["bbox"], player_track, player_id
            )
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = team_assigner.team_colors[team]

    #assign ball aquisition
    player_ball_assigner = PlayerBallAssigner()
    team_ball_control = []
    current_team = None
    candidate_team = None
    candidate_frames = 0
    possession_confirmation_frames = 4

    for frame_num, player_track in enumerate(tracks["players"]):
        ball_bbox = tracks["ball"][frame_num][1]["bbox"]
        assigned_player = player_ball_assigner.assign_ball_to_player(player_track, ball_bbox)

        if assigned_player != -1:
            detected_team = tracks["players"][frame_num][assigned_player]["team"]

            if current_team is None or detected_team == current_team:
                current_team = detected_team
                candidate_team = None
                candidate_frames = 0
                tracks["players"][frame_num][assigned_player]["has_ball"] = True
            elif tracks["ball"][frame_num][1].get("detected", False):
                if detected_team == candidate_team:
                    candidate_frames += 1
                else:
                    candidate_team = detected_team
                    candidate_frames = 1

                if candidate_frames >= possession_confirmation_frames:
                    current_team = detected_team
                    candidate_team = None
                    candidate_frames = 0
                    tracks["players"][frame_num][assigned_player]["has_ball"] = True

        team_ball_control.append(current_team if current_team is not None else 0)

    team_ball_control = np.array(team_ball_control)

    #draw output
    ##Draw object tracks
    output_video_frames = tracker.draw_annotations(
        video_frames,
        tracks,
        team_ball_control,
        camera_movement_per_frame=camera_movement,
    )

    #draw speed and distance
    output_video_frames = speed_and_distance_estimator.draw_speed_and_distance(
        output_video_frames, tracks
    )

    #Save video
    save_video(output_video_frames, "output_videos/output_video.mp4")

if __name__ == "__main__":
    main()
