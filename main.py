from utils import read_video, save_video
from trackers import Tracker
import cv2
from team_assigner import Teamassigner

def main():
    # read video
    video_frames, fps = read_video('input_videos/cavscelticsclip.mp4')

    # initialize tracker
    tracker = Tracker('models/best.pt')

    tracks = tracker.get_object_tracks(video_frames, 
                                       read_from_stub=True, 
                                       stub_path='stubs/track_stubs.pkl'
                                       )

    # # save cropped image of player
    # for track_id, player in tracks['Player'][0].items():
    #     bbox = player['bbox']
    #     frame = video_frames[0]

    #     # crop bbox from frame
    #     cropped_image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]

    #     # save cropped image
    #     cv2.imwrite(f'output_videos/cropped_image.jpg', cropped_image)
    #     break

    # assign player teams
    team_assigner = Teamassigner()
    team_assigner.assign_team_color(video_frames[0], 
                                    tracks['Player'][0])
    
    for frame_num, player_track in enumerate(tracks['Player']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num], 
                                             track['bbox'], 
                                             player_id)
            tracks['Player'][frame_num][player_id]['team'] = team
            tracks['Player'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]
            

    # draw output
    ## draw object tracks
    output_video_frames = tracker.draw_annotations(video_frames, tracks)

    # save video
    save_video(output_video_frames, 'output_videos/output_video.mp4', fps)

if __name__ == "__main__":
    main()
