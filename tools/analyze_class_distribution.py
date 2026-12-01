import os
import glob
import json
import csv
from collections import defaultdict

def analyze_split(labels_dir):
    stats = defaultdict(lambda: {
        'images': 0,
        'annotations': 0,
        'widths': [],
        'heights': [],
        'areas': [],
        'small_objects': 0
    })
    
    label_files = glob.glob(os.path.join(labels_dir, '*.txt'))
    
    for file_path in label_files:
        if os.path.basename(file_path) == 'classes.txt':
            continue
            
        with open(file_path, 'r') as f:
            lines = f.readlines()
            
        present_in_image = set()
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                w, h = float(parts[3]), float(parts[4])
                area = w * h
                
                stats[cls_id]['annotations'] += 1
                stats[cls_id]['widths'].append(w)
                stats[cls_id]['heights'].append(h)
                stats[cls_id]['areas'].append(area)
                if area < 0.001:
                    stats[cls_id]['small_objects'] += 1
                    
                present_in_image.add(cls_id)
                
        for cls_id in present_in_image:
            stats[cls_id]['images'] += 1
            
    return stats

def main():
    train_dir = 'datasets_yolo/labels/train'
    val_dir = 'datasets_yolo/labels/val'
    yaml_path = 'datasets_yolo/data.yaml'
    
    import yaml
    with open(yaml_path, 'r') as f:
        data_yaml = yaml.safe_load(f)
        names = data_yaml['names']
        
    train_stats = analyze_split(train_dir)
    val_stats = analyze_split(val_dir)
    
    total_train_images = len(glob.glob(os.path.join(train_dir, '*.txt')))
    total_val_images = len(glob.glob(os.path.join(val_dir, '*.txt')))
    
    results = []
    results_dict = {}
    
    for cls_id, cls_name in names.items():
        t_stat = train_stats[cls_id]
        v_stat = val_stats[cls_id]
        
        avg_w = sum(t_stat['widths']) / len(t_stat['widths']) if t_stat['widths'] else 0
        avg_h = sum(t_stat['heights']) / len(t_stat['heights']) if t_stat['heights'] else 0
        avg_a = sum(t_stat['areas']) / len(t_stat['areas']) if t_stat['areas'] else 0
        
        row = {
            'class_id': cls_id,
            'class_name': cls_name,
            'train_images': t_stat['images'],
            'train_annotations': t_stat['annotations'],
            'train_freq_pct': (t_stat['images'] / total_train_images * 100) if total_train_images else 0,
            'val_images': v_stat['images'],
            'val_annotations': v_stat['annotations'],
            'val_freq_pct': (v_stat['images'] / total_val_images * 100) if total_val_images else 0,
            'avg_width': avg_w,
            'avg_height': avg_h,
            'avg_area': avg_a,
            'small_objects': t_stat['small_objects']
        }
        results.append(row)
        results_dict[cls_name] = row
        
    os.makedirs('runs/mvtec/analysis', exist_ok=True)
    
    csv_path = 'runs/mvtec/analysis/class_distribution.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
        
    json_path = 'runs/mvtec/analysis/class_distribution_report.json'
    with open(json_path, 'w') as f:
        json.dump(results_dict, f, indent=4)
        
    print(f'Saved analysis to {csv_path} and {json_path}')

if __name__ == '__main__':
    main()
