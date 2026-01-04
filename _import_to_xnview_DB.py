import sqlite3
import pandas as pd
import os

# 設定
DB_PATH = os.path.expanduser("~/xnviewdata/XnView.db")
CSV_PATH = "pose_classification.csv"

def integrate_to_xnview():
    if not os.path.exists(DB_PATH):
        print(f"Error: {DB_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        # 1. 親カテゴリー "AI_Pose" の作成
        # XnViewのTagsテーブルでは名前のカラムが 'Label' になっていることが多いです
        cursor.execute("INSERT OR IGNORE INTO Tags (Label, ParentID) VALUES (?, ?)", ("AI_Pose", -1))
        cursor.execute("SELECT TagID FROM Tags WHERE Label = 'AI_Pose'")
        parent_id = cursor.fetchone()[0]

        for _, row in df.iterrows():
            if row['pose_tag'] in ['unknown', 'error']:
                continue

            # 2. 個別カテゴリー（sitting等）の作成
            cursor.execute("INSERT OR IGNORE INTO Tags (Label, ParentID) VALUES (?, ?)", (row['pose_tag'], parent_id))
            cursor.execute("SELECT TagID FROM Tags WHERE Label = ? AND ParentID = ?", (row['pose_tag'], parent_id))
            tag_id = cursor.fetchone()[0]

            # 3. 画像のImageIDを特定
            # DB内のパスと一致させるため、ファイル名で検索
            cursor.execute("SELECT ImageID FROM Images WHERE FileName = ?", (row['file_name'],))
            img_row = cursor.fetchone()
            
            if img_row:
                image_id = img_row[0]
                # 4. 紐付け (TagsTree)
                cursor.execute("INSERT OR IGNORE INTO TagsTree (ImageID, TagID) VALUES (?, ?)", (image_id, tag_id))
                print(f"Tagged {row['file_name']} as {row['pose_tag']}")
            else:
                print(f"Skip: {row['file_name']} not found in XnView DB.")

        conn.commit()
        print("Database update complete.")
    except Exception as e:
        print(f"DB Error: {e}")
        conn.rollback()
    finally:
        conn.close()

if __name__ == "__main__":
    integrate_to_xnview()