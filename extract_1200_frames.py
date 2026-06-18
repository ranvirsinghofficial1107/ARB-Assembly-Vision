import os
import cv2

video_dir = os.path.expanduser("~/CameraViewer/recordings")
output_dir = "/home/minion/Desktop/video analysis/venv/dataset/images_1200"
os.makedirs(output_dir, exist_ok=True)

# Find all avi video files
videos = [f for f in os.listdir(video_dir) if f.endswith(".avi")]

print(f"Found {len(videos)} video files.")

total_target = 1200
frames_per_video = total_target // len(videos) if len(videos) > 0 else 300

total_extracted = 0

for video_name in videos:
    video_path = os.path.join(video_dir, video_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open {video_name}")
        continue
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate step to get exactly 300 frames
    step = max(1, total_frames // frames_per_video)
    
    extracted_count = 0
    for i in range(frames_per_video):
        frame_idx = i * step
        if frame_idx >= total_frames:
            break
            
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        
        base_name = os.path.splitext(video_name)[0]
        out_filename = f"{base_name}_frame_{frame_idx:06d}.jpg"
        out_path = os.path.join(output_dir, out_filename)
        cv2.imwrite(out_path, frame)
        extracted_count += 1
        
    cap.release()
    total_extracted += extracted_count
    print(f"Extracted {extracted_count} frames from {video_name}")

print(f"\nDone! Total extracted: {total_extracted} images saved to: {output_dir}")
