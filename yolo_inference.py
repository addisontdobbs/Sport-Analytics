
from ultralytics import YOLO

model = YOLO("models/best.pt")  # load a pretrained YOLOv8x model

results =  model.predict(source="input_videos/08fd33_4.mp4", save=True)  # predict on a video

print(results[0])  # print results
print("=====================================" )
for box in results[0].boxes:
    print(box)  # print box coordinates