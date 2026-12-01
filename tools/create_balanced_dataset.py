import os
import glob
import shutil
import yaml
from collections import defaultdict

def create_balanced_dataset():
    src_dir = 'datasets_yolo'
    dst_dir = 'datasets_yolo_balanced'
    
    if os.path.exists(dst_dir):
        print(f"Directory {dst_dir} already exists. Cleaning up...")
        shutil.rmtree(dst_dir)
        
    os.makedirs(os.path.join(dst_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'labels/val'), exist_ok=True)
    
    target_classes = {4, 5, 40, 46, 67} # Weak classes
    oversample_factor = 3
    
    # Process Train Data
    train_labels = glob.glob(os.path.join(src_dir, 'labels/train/*.txt'))
    print(f"Processing {len(train_labels)} training labels...")
    
    total_copies = 0
    oversampled_counts = defaultdict(int)
    
    for label_path in train_labels:
        if os.path.basename(label_path) == 'classes.txt':
            continue
            
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        has_target = False
        classes_in_image = set()
        for line in lines:
            parts = line.strip().split()
            if len(parts) > 0:
                cls_id = int(parts[0])
                classes_in_image.add(cls_id)
                if cls_id in target_classes:
                    has_target = True
                    
        # Always copy the original once
        base_name = os.path.splitext(os.path.basename(label_path))[0]
        img_path = os.path.join(src_dir, f'images/train/{base_name}.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(src_dir, f'images/train/{base_name}.png')
            
        if not os.path.exists(img_path):
            continue
            
        shutil.copy2(img_path, os.path.join(dst_dir, f'images/train/{base_name}.jpg'))
        shutil.copy2(label_path, os.path.join(dst_dir, f'labels/train/{base_name}.txt'))
        
        # Oversample if target class is present
        if has_target:
            for c in classes_in_image:
                if c in target_classes:
                    oversampled_counts[c] += oversample_factor
                    
            for i in range(oversample_factor):
                new_base = f"{base_name}_aug_{i}"
                shutil.copy2(img_path, os.path.join(dst_dir, f'images/train/{new_base}.jpg'))
                shutil.copy2(label_path, os.path.join(dst_dir, f'labels/train/{new_base}.txt'))
                total_copies += 1
                
    print(f"Added {total_copies} oversampled images.")
    for c, count in oversampled_counts.items():
        print(f"Class {c} duplicated {count} times.")
        
    # Process Val Data (No oversampling)
    val_labels = glob.glob(os.path.join(src_dir, 'labels/val/*.txt'))
    print(f"Copying {len(val_labels)} validation files...")
    
    for label_path in val_labels:
        if os.path.basename(label_path) == 'classes.txt':
            continue
        base_name = os.path.splitext(os.path.basename(label_path))[0]
        img_path = os.path.join(src_dir, f'images/val/{base_name}.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(src_dir, f'images/val/{base_name}.png')
            
        if os.path.exists(img_path):
            shutil.copy2(img_path, os.path.join(dst_dir, f'images/val/{os.path.basename(img_path)}'))
            shutil.copy2(label_path, os.path.join(dst_dir, f'labels/val/{os.path.basename(label_path)}'))
            
    # Copy YAML
    yaml_path = os.path.join(src_dir, 'data.yaml')
    with open(yaml_path, 'r') as f:
        data_yaml = yaml.safe_load(f)
        
    data_yaml['path'] = 'datasets_yolo_balanced'
    
    new_yaml_path = os.path.join(dst_dir, 'data_balanced.yaml')
    with open(new_yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, sort_keys=False)
        
    print(f"Created {new_yaml_path}")
    
if __name__ == '__main__':
    create_balanced_dataset()
