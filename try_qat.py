# # #
# import torch
# import torchvision.datasets as datasets
# import torchvision.transforms as transforms
# import torch.nn as nn
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# from pathlib import Path
# import json
# import torch.quantization as quant
# import dataset
# from model import ASPDNet
# from torch.autograd import Variable
#
#
# model = ASPDNet().cuda()
#
# checkpoint = torch.load('./buiding1_1000_3.65.tar')
#
# model.load_state_dict(checkpoint['state_dict'])
#
# model.eval()
#
# # model.qconfig = quant.get_default_qconfig('fbgemm')
# model.qconfig = torch.quantization.get_default_qconfig('qnnpack')
#
# quant.prepare(model, inplace=True)
#
# def calibrate(model, calibrate_data_loader):
#     model.eval()
#     with torch.no_grad():
#         for i, (img, target) in enumerate(test_loader):
#             img = img.cuda()
#             img = Variable(img)
#             model(img)
#
#
# test_json = './fj_test.json'
# with open(test_json, 'r') as outfile:
#     val_list = json.load(outfile)
# test_loader = torch.utils.data.DataLoader(
#     dataset.listDataset(val_list,
#                         shuffle=False,
#                         transform=transforms.Compose([
#                             transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                                                         std=[0.229, 0.224, 0.225]),
#                         ]), train=False),
#     batch_size=1)
#
# calibrate(model, test_loader)
#
# #
# quant.convert(model, inplace=True)
#
# # 保存量化后的模型
# torch.save(model.state_dict(), 'quantized_model.pth')
#
# #

#  上面的是原来的，下面的是修正之后的
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path
import json
import torch.quantization as quant
import dataset
from model import MobileASPDNet
from torch.autograd import Variable


model = MobileASPDNet().cuda()

checkpoint = torch.load('./buiding1_1000_3.65.tar')

model.load_state_dict(checkpoint['state_dict'])

model.eval()

# model.qconfig = quant.get_default_qconfig('fbgemm')
model.qconfig = torch.quantization.get_default_qconfig('qnnpack')

quant.prepare(model, inplace=True)

def calibrate(model, calibrate_data_loader):
    model.eval()
    with torch.no_grad():
        for i, (img, target) in enumerate(test_loader):
            img = img.cuda()
            img = Variable(img)
            model(img)


test_json = './fj_test.json'
with open(test_json, 'r') as outfile:
    val_list = json.load(outfile)
test_loader = torch.utils.data.DataLoader(
    dataset.listDataset(val_list,
                        shuffle=False,
                        transform=transforms.Compose([
                            transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                        std=[0.229, 0.224, 0.225]),
                        ]), train=False),
    batch_size=1)

calibrate(model, test_loader)

#
quant.convert(model, inplace=True)

# 保存量化后的模型
torch.save(model.state_dict(), 'quantized_model.pth')

