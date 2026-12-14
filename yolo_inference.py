from ultralytics import YOLO

model = YOLO("models/best.pt")

results = model.predict('/Users/var/Desktop/Bball Object Tracking Project/input_videos/cavscelticsclip.mp4', save=True)
print(results[0])
print('============================')
for box in results[0].boxes:
    print(box)
