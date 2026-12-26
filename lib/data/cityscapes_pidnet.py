#!/usr/bin/env python3

# ------------------------------------------------------------------------------
# Modified based on https://github.com/HRNet/HRNet-Semantic-Segmentation
# ------------------------------------------------------------------------------
import os
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils import data

y_k_size = 6
x_k_size = 6


class BaseDataset(data.Dataset):
    def __init__(
        self,
        ignore_label=255,
        base_size=2048,
        crop_size=(512, 1024),
        scale_factor=16,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ):

        self.base_size = base_size
        self.crop_size = crop_size
        self.ignore_label = ignore_label

        self.mean = mean
        self.std = std
        self.scale_factor = scale_factor

        self.files = []

    def __len__(self):
        return len(self.files)

    def input_transform(self, image, city=True):
        if city:
            image = image.astype(np.float32)[:, :, ::-1]
        else:
            image = image.astype(np.float32)
        image = image / 255.0
        image -= self.mean
        image /= self.std
        return image

    def label_transform(self, label):
        return np.array(label).astype(np.float32)

    def pad_image(self, image, h, w, size, padvalue):
        pad_image = image.copy()
        pad_h = max(size[0] - h, 0)
        pad_w = max(size[1] - w, 0)
        if pad_h > 0 or pad_w > 0:
            pad_image = cv2.copyMakeBorder(
                image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=padvalue
            )

        return pad_image

    def rand_crop(self, image, label, edge):
        h, w = image.shape[:-1]
        image = self.pad_image(image, h, w, self.crop_size, (0.0, 0.0, 0.0))
        label = self.pad_image(label, h, w, self.crop_size, (self.ignore_label,))
        if edge is not None:
            edge = self.pad_image(edge, h, w, self.crop_size, (0.0,))

        new_h, new_w = label.shape
        x = random.randint(0, new_w - self.crop_size[1])
        y = random.randint(0, new_h - self.crop_size[0])
        image = image[y : y + self.crop_size[0], x : x + self.crop_size[1]]
        label = label[y : y + self.crop_size[0], x : x + self.crop_size[1]]
        if edge is not None:
            edge = edge[y : y + self.crop_size[0], x : x + self.crop_size[1]]
        return image, label, edge

    def multi_scale_aug(
        self, image, label=None, edge=None, rand_scale=1, rand_crop=True
    ):
        long_size = np.int(self.base_size * rand_scale + 0.5)
        h, w = image.shape[:2]
        if h > w:
            new_h = long_size
            new_w = np.int(w * long_size / h + 0.5)
        else:
            new_w = long_size
            new_h = np.int(h * long_size / w + 0.5)

        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if label is not None:
            label = cv2.resize(label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            if edge is not None:
                edge = cv2.resize(edge, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            return image

        if rand_crop:
            image, label, edge = self.rand_crop(image, label, edge)

        return image, label, edge

    def gen_sample(
        self,
        image,
        label,
        multi_scale=True,
        is_flip=True,
        edge_pad=True,
        edge_size=4,
        city=True,
    ):

        # if multi_scale:
        #     rand_scale = 0.5 + random.randint(0, self.scale_factor) / 10.0
        #     image, label, edge = self.multi_scale_aug(image, label, None,
        #                                         rand_scale=rand_scale)

        image = self.input_transform(image, city=city)
        label = self.label_transform(label)
        image = image.transpose((2, 0, 1))

        # if is_flip:
        #     flip = np.random.choice(2) * 2 - 1
        #     image = image[:, :, ::flip]
        #     label = label[:, ::flip]

        return image, label

    def inference(self, config, model, image):
        size = image.size()
        pred = model(image)

        if config.MODEL.NUM_OUTPUTS > 1:
            pred = pred[config.TEST.OUTPUT_INDEX]

        pred = F.interpolate(
            input=pred,
            size=size[-2:],
            mode="bilinear",
            align_corners=config.MODEL.ALIGN_CORNERS,
        )

        return pred.exp()


# ------------------------------------------------------------------------------
# Modified based on https://github.com/HRNet/HRNet-Semantic-Segmentation
# ------------------------------------------------------------------------------


class PIDNetCityScapes(BaseDataset):
    def __init__(
        self,
        root,
        list_path,
        num_classes=19,
        multi_scale=True,
        flip=True,
        ignore_label=255,
        base_size=2048,
        crop_size=(512, 1024),
        eval_size=(512, 1024),
        # crop_size=(1024, 2048),
        scale_factor=16,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        bd_dilate_size=4,
    ):
        super(PIDNetCityScapes, self).__init__(
            ignore_label,
            base_size,
            crop_size,
            scale_factor,
            mean,
            std,
        )

        # self.crop_size = [1024, 2048]
        self.root = root
        self.list_path = list_path
        self.num_classes = num_classes
        self.lb_ignore = ignore_label

        self.multi_scale = multi_scale
        self.flip = flip

        self.img_list = [line.strip().split() for line in open(list_path)]
        self.files = self.read_files()

        self.label_mapping = {
            -1: ignore_label,
            0: ignore_label,
            1: ignore_label,
            2: ignore_label,
            3: ignore_label,
            4: ignore_label,
            5: ignore_label,
            6: ignore_label,
            7: 0,
            8: 1,
            9: ignore_label,
            10: ignore_label,
            11: 2,
            12: 3,
            13: 4,
            14: ignore_label,
            15: ignore_label,
            16: ignore_label,
            17: 5,
            18: ignore_label,
            19: 6,
            20: 7,
            21: 8,
            22: 9,
            23: 10,
            24: 11,
            25: 12,
            26: 13,
            27: 14,
            28: 15,
            29: ignore_label,
            30: ignore_label,
            31: 16,
            32: 17,
            33: 18,
        }
        self.class_weights = torch.FloatTensor(
            [
                0.8373,
                0.918,
                0.866,
                1.0345,
                1.0166,
                0.9969,
                0.9754,
                1.0489,
                0.8786,
                1.0023,
                0.9539,
                0.9843,
                1.1116,
                0.9037,
                1.0865,
                1.0955,
                1.0865,
                1.1529,
                1.0507,
            ]
        ).cuda()

        self.bd_dilate_size = bd_dilate_size

    def read_files(self):
        files = []
        if "test" in self.list_path:
            for item in self.img_list:
                image_path = item
                name = os.path.splitext(os.path.basename(image_path[0]))[0]
                files.append(
                    {
                        "img": image_path[0],
                        "name": name,
                    }
                )
        else:
            for item in self.img_list:
                image_path, label_path = item
                name = os.path.splitext(os.path.basename(label_path))[0]
                files.append({"img": image_path, "label": label_path, "name": name})
        return files

    def convert_label(self, label, inverse=False):
        temp = label.copy()
        if inverse:
            for v, k in self.label_mapping.items():
                label[temp == k] = v
        else:
            for k, v in self.label_mapping.items():
                label[temp == k] = v
        return label

    def __getitem__(self, index):
        item = self.files[index]
        name = item["name"]
        image = cv2.imread(
            os.path.join(self.root, "cityscapes", item["img"]), cv2.IMREAD_COLOR
        )
        size = image.shape

        if "test" in self.list_path:
            image = self.input_transform(image)
            image = image.transpose((2, 0, 1))

            return image.copy(), np.array(size), name

        label = cv2.imread(
            os.path.join(self.root, "cityscapes", item["label"]), cv2.IMREAD_GRAYSCALE
        )
        label = self.convert_label(label)
        image, label = self.gen_sample(
            image, label, self.multi_scale, self.flip, edge_size=self.bd_dilate_size
        )
        label = label.astype(np.int32)
        # return image.copy(), label.copy()#, edge.copy(), np.array(size), name
        # import time
        # time.sleep(10)
        return torch.as_tensor(image.copy()), torch.as_tensor(label.copy()).type(
            torch.LongTensor
        )

    def single_scale_inference(self, config, model, image):
        pred = self.inference(config, model, image)
        return pred

    def save_pred(self, preds, sv_path, name):
        preds = np.asarray(np.argmax(preds.cpu(), axis=1), dtype=np.uint8)
        for i in range(preds.shape[0]):
            pred = self.convert_label(preds[i], inverse=True)
            save_img = Image.fromarray(pred)
            save_img.save(os.path.join(sv_path, name[i] + ".png"))
