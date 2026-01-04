import os
import pandas as pd
import numpy as np
from PIL import Image
import cv2
import onnxruntime as ort
from huggingface_hub import hf_hub_download

# 設定
TARGET_DIR = os.path.expanduser("~/media/R18")
OUTPUT_CSV = "pose_classification.csv"
THRESHOLD = 0.35  # 判定のしきい値
POSE_TAGS = ["standing", "sitting", "lying", "kneeling", "squatting", "all fours", "arms_up"]

# モデルの準備
model_path = hf_hub_download(repo_id="SmilingWolf/wd-v1-4-vit-tagger-v2", filename="model.onnx")
label_path = hf_hub_download(repo_id="SmilingWolf/wd-v1-4-vit-tagger-v2", filename="selected_tags.csv")

tags_df = pd.read_csv(label_path)
tag_names = tags_df["name"].tolist()
session = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])

def get_tags(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
        img = np.array(img).astype(np.float32)[:, :, ::-1] # RGB to BGR
        # リサイズとパディング (448x448)
        h, w = img.shape[:2]
        m = max(h, w)
        pad = np.zeros((m, m, 3), dtype=np.float32) + 255
        pad[0:h, 0:w, :] = img
        input_img = cv2.resize(pad, (448, 448)).reshape(1, 448, 448, 3)
        
        confidences = session.run(None, {session.get_inputs()[0].name: input_img})[0][0]
        # ポーズタグの中で最もスコアが高いものを抽出
        results = {tag_names[i]: confidences[i] for i in range(len(tag_names)) if tag_names[i] in POSE_TAGS}
        top_tag = max(results, key=results.get) if results else "unknown"
        return top_tag if results[top_tag] > THRESHOLD else "unknown"
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return "error"

# メイン処理
data = []
for root, _, files in os.walk(TARGET_DIR):
    for f in files:
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            full_path = os.path.join(root, f)
            print(f"Analyzing: {f}")
            pose = get_tags(full_path)
            data.append([full_path, f, pose])

df = pd.DataFrame(data, columns=["full_path", "file_name", "pose_tag"])
df.to_csv(OUTPUT_CSV, index=False)
print(f"Finished! CSV saved to {OUTPUT_CSV}")