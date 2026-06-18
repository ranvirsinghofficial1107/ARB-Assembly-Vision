import os
import random
import shutil

def split_data(val_ratio=0.4):
    train_img_dir = 'dataset_yolo_1200/train/images'
    train_lbl_dir = 'dataset_yolo_1200/train/labels'
    val_img_dir = 'dataset_yolo_1200/valid/images'
    val_lbl_dir = 'dataset_yolo_1200/valid/labels'

    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_lbl_dir, exist_ok=True)

    imgs = [f for f in os.listdir(train_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.seed(42)
    val_count = int(len(imgs) * val_ratio)
    val_imgs = random.sample(imgs, val_count)

    print(f"Moving {val_count} images ({val_ratio*100}%) from train to valid...")
    for img in val_imgs:
        # Move image
        shutil.move(os.path.join(train_img_dir, img), os.path.join(val_img_dir, img))
        # Move label if exists
        lbl = img.rsplit('.', 1)[0] + '.txt'
        src_lbl = os.path.join(train_lbl_dir, lbl)
        if os.path.exists(src_lbl):
            shutil.move(src_lbl, os.path.join(val_lbl_dir, lbl))

    print("Dataset split complete!")
    print(f"Train images: {len(os.listdir(train_img_dir))}")
    print(f"Valid images: {len(os.listdir(val_img_dir))}")

if __name__ == '__main__':
    split_data()
