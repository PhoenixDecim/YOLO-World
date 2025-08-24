import json
import os

def update_file_name_to_path(json_path, output_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    for img in data['images']:
        img['file_name'] = img['path']
        # img.pop('path', None)

    with open(output_path, 'w') as f:
        json.dump(data, f)

    print(f"Updated file_name in: {output_path}")

# Input paths
train_json = '/home/phoenixdecim/Documents/LOCO_YW/annotations/train.json'
val_json = '/home/phoenixdecim/Documents/LOCO_YW/annotations/val.json'

# Output paths
train_out = '/home/phoenixdecim/Documents/LOCO_YW/annotations/train_fullpath.json'
val_out = '/home/phoenixdecim/Documents/LOCO_YW/annotations/vall_fullpath.json'

update_file_name_to_path(train_json, train_out)
update_file_name_to_path(val_json, val_out)
