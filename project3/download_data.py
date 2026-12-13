"""CUBITAL 데이터 다운로드 (Salcedo & Peñaloza, MICAI 2023, MIT License).
https://github.com/EdwinTSalcedo/CUBITAL 의 Google Drive 공개 파일을 받아 저장소의 data/ 아래에 둔다.

    python project3/download_data.py

결과: data/cubital/square_dataset/ (영상·마스크·dataset.csv), data/validation/ (간호사 3인 표시 PNG zip, 좌표 json).
간호사 zip 은 prepare_val.py 가 처음 실행될 때 풀린다.
"""
import os, zipfile
import gdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUB = os.path.join(ROOT, "data", "cubital")
VAL = os.path.join(ROOT, "data", "validation")
os.makedirs(CUB, exist_ok=True); os.makedirs(VAL, exist_ok=True)

FILES = [
    (CUB, "square_final_dataset512x512.zip", "1-3M8C5L0zB3YdFvwDz4A7hj5jkdqO8by"),
    (VAL, "validation_annotations.json", "1HP_Nr18zNt8DMLu_GeSnY2oNic_pW5kB"),
    (VAL, "validation_aleyda.zip", "1DgSUtjmm5oxt9bZqwbhcEwurZNGOlzmY"),
    (VAL, "validation_danithsa.zip", "1s86MGd-Mn1wGQjv2ZUoPbXq8jhQXflen"),
    (VAL, "validation_paula.zip", "1DvwUp92k1SmuDOxk7C5xmTKktIwIK-mQ"),
]
for d, name, fid in FILES:
    path = os.path.join(d, name)
    if not os.path.exists(path):
        gdown.download(id=fid, output=path, quiet=False)
    print("ok", os.path.relpath(path, ROOT))

if not os.path.isdir(os.path.join(CUB, "square_dataset")):
    with zipfile.ZipFile(os.path.join(CUB, "square_final_dataset512x512.zip")) as z:
        z.extractall(CUB)
print("dataset.csv:", os.path.exists(os.path.join(CUB, "square_dataset", "dataset.csv")))
