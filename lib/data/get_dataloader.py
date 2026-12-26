import torch
import torch.distributed as dist
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import lib.data.transform_cv2 as T
from lib.data.ade20k import ADE20k
from lib.data.camvid import CamVid
from lib.data.camvid_enet import ENetCamVid
from lib.data.camvid_pidnet import PIDNetCamVid
from lib.data.cityscapes_cv2 import CityScapes
from lib.data.cityscapes_enet import ENetCityScapes, PILToLongTensor
from lib.data.cityscapes_pidnet import PIDNetCityScapes
from lib.data.coco import CocoStuff
from lib.data.customer_dataset import CustomerDataset
from lib.data.sampler import RepeatedDistSampler


def get_data_loader(cfg, mode="train"):
    if mode == "train":
        trans_func = T.TransformationTrain(cfg.scales, cfg.cropsize)
        batchsize = cfg.ims_per_gpu
        annpath = cfg.train_path
        shuffle = True
        drop_last = True
    elif mode == "val" or mode == "test":
        trans_func = T.TransformationVal()
        batchsize = cfg.eval_ims_per_gpu
        annpath = cfg.val_path
        shuffle = False
        drop_last = False

    if cfg.dataset == "CityScapes":
        # for cityscapes want to include the model type  as this affects how the
        # mean and variance are used
        ds = CityScapes(
            cfg.im_root,
            annpath,
            trans_func=trans_func,
            mode=mode,
            model_type=cfg.model_type,
        )
    elif cfg.dataset == "ENetCityScapes":
        image_transform = transforms.Compose(
            [
                transforms.Resize((cfg.cropsize[0], cfg.cropsize[1])),
                transforms.ToTensor(),
            ]
        )
        label_transform = transforms.Compose(
            [
                transforms.Resize((cfg.cropsize[0], cfg.cropsize[1]), Image.NEAREST),
                PILToLongTensor(),
            ]
        )
        ds = ENetCityScapes(
            cfg.im_root,
            transform=image_transform,
            label_transform=label_transform,
            mode=mode,
        )
    elif cfg.dataset == "PIDNetCityScapes":
        data_path = cfg.train_path if mode == "train" else cfg.val_path
        ds = PIDNetCityScapes(
            cfg.im_root,
            data_path,
            crop_size=cfg.cropsize,
            multi_scale=(mode == "train"),
            flip=(mode == "train"),
        )
    elif cfg.dataset == "PIDNetCamVid":
        data_path = cfg.train_path if (mode == "train") else cfg.val_path
        ds = PIDNetCamVid(
            cfg.im_root,
            data_path,
            crop_size=cfg.cropsize,
            multi_scale=(mode == "train"),
            flip=(mode == "train"),
        )

    elif cfg.dataset == "ENetCamVid":
        image_transform = transforms.Compose(
            [
                transforms.Resize((cfg.cropsize[0], cfg.cropsize[1])),
                transforms.ToTensor(),
            ]
        )

        label_transform = transforms.Compose(
            [
                transforms.Resize((cfg.cropsize[0], cfg.cropsize[1]), Image.NEAREST),
                PILToLongTensor(),
            ]
        )
        ds = ENetCamVid(
            cfg.im_root,
            transform=image_transform,
            label_transform=label_transform,
            mode=mode,
        )
    else:
        # for cityscapes want to include the model type  as this affects how the
        # mean and variance are used
        ds = eval(cfg.dataset)(cfg.im_root, annpath, trans_func=trans_func, mode=mode)

    # if dist.is_initialized():
    if False:
        assert dist.is_available(), "dist should be initialzed"
        if mode == "train":
            assert not cfg.max_iter is None
            n_train_imgs = cfg.ims_per_gpu * dist.get_world_size() * cfg.max_iter
            sampler = RepeatedDistSampler(ds, n_train_imgs, shuffle=shuffle)
        else:
            sampler = torch.utils.data.distributed.DistributedSampler(
                ds, shuffle=shuffle
            )
            batchsampler = torch.utils.data.sampler.BatchSampler(
                sampler, batchsize, drop_last=drop_last
            )
            dl = DataLoader(
                ds,
                batch_sampler=batchsampler,
                num_workers=16,
                pin_memory=False,
            )
    else:
        dl = DataLoader(
            ds,
            batch_size=batchsize,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=8,
            pin_memory=True,
        )
    return dl


# import torch
# from torch.utils.data import Dataset, DataLoader
# import torch.distributed as dist
#
# import lib.data.transform_cv2 as T
# from lib.data.sampler import RepeatedDistSampler
#
#
# from lib.data.cityscapes_enet import ENetCityScapes, PILToLongTensor
# from lib.data.camvid_enet import ENetCamVid
# from lib.data.cityscapes_pidnet import PIDNetCityScapes
# from lib.data.camvid_pidnet import PIDNetCamVid
# from lib.data.cityscapes_cv2 import CityScapes
# from lib.data.coco import CocoStuff
# from lib.data.ade20k import ADE20k
# from lib.data.camvid import CamVid
# from lib.data.customer_dataset import CustomerDataset
#
# import torchvision.transforms as transforms
# from PIL import Image
#
#
#
# def get_data_loader(cfg, mode='train'):
#     if mode == 'train':
#         trans_func = T.TransformationTrain(cfg.scales, cfg.cropsize)
#         batchsize = cfg.ims_per_gpu
#         annpath = cfg.train_im_anns
#         shuffle = True
#         drop_last = True
#     elif mode == 'val' or mode == 'test':
#         trans_func = T.TransformationTrain(cfg.scales, cfg.cropsize)
#         # trans_func = T.TransformationVal()
#         batchsize = cfg.eval_ims_per_gpu
#         annpath = cfg.val_im_anns
#         shuffle = False
#         drop_last = False
#
#     if cfg.dataset == 'CityScapes':
#         # for cityscapes want to include the model type  as this affects how the
#         # mean and variance are used
#         ds = CityScapes(cfg.im_root, annpath, trans_func=trans_func, mode=mode, model_type=cfg.model_type)
#     elif cfg.dataset == 'ENetCityScapes':
#         image_transform = transforms.Compose(
#             [transforms.Resize((cfg.cropsize[0], cfg.cropsize[1])),
#              transforms.ToTensor()])
#         label_transform = transforms.Compose([
#             transforms.Resize((cfg.cropsize[0], cfg.cropsize[1]), Image.NEAREST),
#             PILToLongTensor()
#             ])
#         ds = ENetCityScapes(cfg.im_root, transform=image_transform, label_transform=label_transform,  mode=mode)
#     elif cfg.dataset == 'PIDNetCityScapes':
#         ds = PIDNetCityScapes(cfg.im_root, cfg.list_path,
#                               crop_size=cfg.cropsize,
#                               multi_scale=(mode=='train'),
#                               flip=(mode=='train'))
#     elif cfg.dataset == 'PIDNetCamVid':
#         list_path = cfg.train_path if (mode == 'train') else cfg.val_path
#         ds = PIDNetCamVid(cfg.im_root, list_path,
#                           crop_size=cfg.cropsize,
#                           multi_scale=(mode=='train'),
#                           flip=(mode=='train'))
#
#     elif cfg.dataset == 'ENetCamVid':
#         image_transform = transforms.Compose(
#             [transforms.Resize((cfg.cropsize[0], cfg.cropsize[1])),
#              transforms.ToTensor()])
#
#         label_transform = transforms.Compose([
#             transforms.Resize((cfg.cropsize[0], cfg.cropsize[1]), Image.NEAREST),
#             PILToLongTensor()
#             ])
#         ds = ENetCamVid(cfg.im_root, transform=image_transform, label_transform=label_transform,  mode=mode)
#     else:
#         # for cityscapes want to include the model type  as this affects how the
#         # mean and variance are used
#         # ds = CityScapes(cfg.im_root, annpath, trans_func=trans_func, mode=mode, model_type=cfg.model_type)
#
#         ds = eval(cfg.dataset)(cfg.im_root, annpath, trans_func=trans_func, mode=mode)
#
#     # if dist.is_initialized():
#     if False:
#         assert dist.is_available(), "dist should be initialzed"
#         if mode == 'train':
#             assert not cfg.max_iter is None
#             n_train_imgs = cfg.ims_per_gpu * dist.get_world_size() * cfg.max_iter
#             sampler = RepeatedDistSampler(ds, n_train_imgs, shuffle=shuffle)
#         else:
#             sampler = torch.utils.data.distributed.DistributedSampler(
#                 ds, shuffle=shuffle)
#         batchsampler = torch.utils.data.sampler.BatchSampler(
#             sampler, batchsize, drop_last=drop_last
#         )
#         dl = DataLoader(
#             ds,
#             batch_sampler=batchsampler,
#             num_workers=6,
#             pin_memory=False,
#         )
#     else:
#         dl = DataLoader(
#             ds,
#             batch_size=batchsize,
#             shuffle=shuffle,
#             drop_last=drop_last,
#             num_workers=8,
#             pin_memory=True,
#         )
#     return dl
