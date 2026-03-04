import os
import glob
import json

import os
import shutil
# 指定文件生成json，用于验证集
def get_image_paths(directory):
    img_paths = []

    for img_path in glob.glob(os.path.join(directory, '*.jpg')):
        img_paths.append(img_path)

    return img_paths


directory = './data/SC/test_data/images'

image_paths = get_image_paths(directory)

json_file = 'sc_test.json'
with open(json_file, 'w') as f:
    json.dump(image_paths, f, indent=4)

# 文件转移
# json_file_path = 'SC_val.json'
# #
# # with open(json_file_path, 'r') as f:
# #     data = json.load(f)
# #
# # output_folder = 'val_data/ground_truth/'
# #
# # if not os.path.exists(output_folder):
# #     os.makedirs(output_folder)

# for image_path in data:
#
#     image_name = os.path.basename(image_path)
#     output_image_path = os.path.join(output_folder, image_name)
#
#     img = Image.open(image_path)
#     img.save(output_image_path)
# for h5_path in data:
#
#     file_name = os.path.basename(h5_path)
#     output_file_path = os.path.join(output_folder, file_name)
#
#     if os.path.exists(h5_path):
#         shutil.copy(h5_path, output_file_path)

# 文件改名
with open('fj_val.json', 'r') as file:
    data = json.load(file)
old_part = 'h5'
new_part = 'jpg'
updated_paths = [path.replace(old_part, new_part) for path in data]


with open('fj_val.json', 'w') as file:
    json.dump(updated_paths, file, indent=4)

for path in updated_paths:
    print(path)
