import h5py
import scipy.io as io
import PIL.Image as Image
import numpy as np
import os
import glob
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter
import scipy
import cv2
import json
from matplotlib import cm as CM
from image import *
from model import MobileASPDNet
import torch

# 生成训练集
#this is borrowed from https://github.com/davideverona/deep-crowd-counting_crowdnet
def gaussian_filter_density(gt):
    density = np.zeros(gt.shape, dtype=np.float32)
    gt_count = np.count_nonzero(gt)
    if gt_count == 0:
        return density

    # pts = np.array(zip(np.nonzero(gt)[1], np.nonzero(gt)[0]))
    pts = np.array(list(zip(np.nonzero(gt)[1].ravel(), np.nonzero(gt)[0].ravel())))
    leafsize = 2048
    # build kdtree
    tree = scipy.spatial.KDTree(pts.copy(), leafsize=leafsize)
    # query kdtree
    distances, locations = tree.query(pts, k=4)

    print('generate density...')
    for i, pt in enumerate(pts):
        pt2d = np.zeros(gt.shape, dtype=np.float32)
        pt2d[pt[1], pt[0]] = 1.
        if gt_count > 1:
            sigma = (distances[i][1]+distances[i][2]+distances[i][3])*0.1
        else:
            sigma = np.average(np.array(gt.shape))//2.//2. #case: 1 point
        density += scipy.ndimage.filters.gaussian_filter(pt2d, sigma, mode='constant')
    print ('done.')
    return density

# set the root to the building dataset you download
root = r'F:\College\PyCharm Community Edition 2023.3.2\working files\pythonProject2\ASPDNet-pytorch2\data'

# now generate the RSOC_building ground truth
FJ_train = os.path.join(root, 'FJ/train_data', 'images')
FJ_test = os.path.join(root, 'FJ/test_data', 'images')
SC_train = os.path.join(root, 'SC/train_data', 'images')
SC_test = os.path.join(root, 'SC/test_data', 'images')
# path_sets = [FJ_train,FJ_test]
path_sets = [SC_train, SC_test]

img_paths = []
for path in path_sets:
    for img_path in glob.glob(os.path.join(path, '*.jpg')):
        img_paths.append(img_path)

print(f"Total images found: {len(img_paths)}")

if len(img_paths) == 0:
    print("ERROR: No images found! Please check your folder names.")
    exit() # 没找到图就直接停下

for img_path in img_paths:
    mat = io.loadmat(img_path.replace('.jpg', '.mat').replace('images', 'ground_truth').replace('IMG_', 'GT_IMG_'))
    img = plt.imread(img_path)
    #  创建二值点图
    k = np.zeros((img.shape[0], img.shape[1]))
    gt = mat['center'][0, 0]
    for i in range(0, len(gt)):
        if int(gt[i][1]) < img.shape[0] and int(gt[i][0]) < img.shape[1]:
            k[int(gt[i][1]), int(gt[i][0])]=1

    # k = gaussian_filter_density(k)
    k = gaussian_filter(k, 10)  # 根据二值点图生成密度图，15--10，改小高斯核1.20

    groundtruth = np.asarray(k)
    save_path = img_path.replace('.jpg', '.h5').replace('images', 'ground_truth')

    # 强制打印出来看看！
    print(f"正在写入: {save_path}")

    # 检查路径是否真的变了？
    if "ground_truth" not in save_path:
        print("【警告】路径替换失败！文件被保存到了图片文件夹！请检查文件夹名大小写。")

    with h5py.File(save_path, 'w') as hf:
        hf['density'] = k

