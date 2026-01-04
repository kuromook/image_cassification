import pandas as pd
import subprocess
import os

CSV_PATH = "pose_classification.csv"

def write_tags_to_files():
    df = pd.read_csv(CSV_PATH)
    
    for _, row in df.iterrows():
        img_path = row['full_path']
        pose_tag = row['pose_tag']
        
        if pose_tag in ['unknown', 'error']:
            continue
            
        if os.path.exists(img_path):
            print(f"Writing {pose_tag} to {os.path.basename(img_path)}")
            # AI_Pose/sitting のような階層形式でキーワードを書き込む
            tag_value = f"AI_Pose|{pose_tag}"
            
            # ExifToolを使用してXMPキーワードを書き込み
            subprocess.run([
                "exiftool",
                "-overwrite_original",
                f"-xmp:Subject+={tag_value}",
                f"-Keywords+={tag_value}",
                img_path
            ], stdout=subprocess.DEVNULL)

if __name__ == "__main__":
    write_tags_to_files()