from roboflow import Roboflow
from ultralytics import YOLO
import os


def download_dataset():
    rf = Roboflow(api_key="FXIeXnNL8ev041P7TS0S")
    project = rf.workspace("madrid-zcslf").project("football-players-detection-3zvbc-keb4z")
    version = project.version(1)
    dataset = version.download("yolov11")
    return dataset

def train():
    data_yaml = os.path.join(
        os.path.dirname(__file__),
        "football-players-detection-1",
        "data.yaml",
    )
    model = YOLO("yolo26l.pt")
    model.train(
        data=data_yaml,
        project=os.path.dirname(__file__),
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        name="football_players_detection",
        patience=20,
    )


if __name__ == "__main__":
    download_dataset()
    train()
