from roboflow import Roboflow
from ultralytics import YOLO
import os


def download_dataset():
    rf = Roboflow(api_key="FXIeXnNL8ev041P7TS0S")
    project = rf.workspace("madrid-zcslf").project("football-field-detection-f07vi-wjrar")
    version = project.version(1)
    dataset = version.download("yolov8")
    return dataset


def train():
    data_yaml = os.path.join(os.path.dirname(__file__), "football-field-detection-1", "data.yaml")
    model = YOLO("yolo26l-pose.pt")
    model.train(
        data=data_yaml,
        project=os.path.dirname(__file__),
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0,
        name="football_field_pose",
        patience=20,
        save=True
    )


if __name__ == "__main__":
    ## download_dataset()
    train()



