# 添加了对loss的低分辨率策略
import argparse
import os
import statistics

import torch
import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset
       
from opencood.loss.mine_loss import CorrectorLoss

def train_parser():
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument("--hypes_yaml", type=str, default='/root/autodl-tmp/ermvp/opencood/hypes_yaml/point_pillar_mine3.yaml',
                        help='data generation yaml file needed ')
    parser.add_argument('--model_dir', default='',
                        help='Continued training path')
    parser.add_argument("--half", default=False,action='store_true', help="whether train with half precision")
    opt = parser.parse_args()
    return opt


def main():
    opt = train_parser()
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)

    print('Dataset Building')
    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)
    opencood_validate_dataset = build_dataset(hypes,
                                              visualize=False,
                                              train=False)
    train_loader = DataLoader(opencood_train_dataset,
                              batch_size=hypes['train_params']['batch_size'],
                              num_workers=8,
                              collate_fn=opencood_train_dataset.collate_batch_train,
                              shuffle=True,
                              pin_memory=False,
                              drop_last=True)
      
    val_loader = DataLoader(opencood_validate_dataset,
                            batch_size=hypes['train_params']['batch_size'],
                            num_workers=8,
                            collate_fn=opencood_train_dataset.collate_batch_train,
                            shuffle=False,
                            pin_memory=False,
                            drop_last=True)

    print('Creating Model')
    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # we assume gpu is necessary
    if torch.cuda.is_available():
        model.to(device)

    # 【修改】除了原来的检测损失，我们还创建补偿损失的实例
    criterion = train_utils.create_loss(hypes)

    # 检查是否启用了补偿模块，如果启用，则创建对应的损失函数
    use_corrector = hypes['model']['args'].get('feature_corrector', {}).get('enabled', False)
    if use_corrector:
        # 假设补偿损失的参数配置在 hypes['loss']['args']['corrector_loss_args']
        corrector_criterion = CorrectorLoss(hypes['loss']['args']['corrector_loss_args'])
    else:
        corrector_criterion = None

    # optimizer setup
    optimizer = train_utils.setup_optimizer(hypes, model)
    # lr scheduler setup
    num_steps = len(train_loader)
    scheduler = train_utils.setup_lr_schedular(hypes, optimizer, num_steps)

    # if we want to train from last checkpoint.
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(saved_path, model)

    else:
        init_epoch = 0
        # if we train the model from scratch, we need to create a folder
        # to save the model,
        saved_path = train_utils.setup_train(hypes)

    # record training
    writer = SummaryWriter(saved_path)

    # half precision training
    if opt.half:
        scaler = torch.cuda.amp.GradScaler()

    print('Training start')
    epoches = hypes['train_params']['epoches']
    # used to help schedule learning rate
    for epoch in range(init_epoch, max(epoches, init_epoch)):
        if hypes['lr_scheduler']['core_method'] != 'cosineannealwarm':
            scheduler.step(epoch)
        for param_group in optimizer.param_groups:
            print('learning rate %f' % param_group["lr"])
        pbar2 = tqdm.tqdm(total=len(train_loader), leave=True)
        for i, batch_data in enumerate(train_loader):
            model.train()
            optimizer.zero_grad()

            if batch_data is None:
                continue
            batch_data = train_utils.to_device(batch_data, device)

            # 模型前向传播
            output_dict = model(batch_data['ego'])

            # 1. 计算原有的检测损失
            detection_loss = criterion(output_dict, batch_data['ego']['label_dict'])
            if 'psm_ego' in output_dict:
                single_loss = criterion(output_dict, batch_data['ego']['ego_label_dict'], prefix='_ego')
                detection_loss += single_loss

            # 2. 计算补偿损失
            total_loss = detection_loss
            if use_corrector and corrector_criterion is not None and 'compensated_features' in output_dict:
                compensated_features = output_dict['compensated_features']
                offset = output_dict['offset']
                mask = output_dict['modulation_mask']
                gt_features = output_dict['ground_truth_feature']
                record_len = batch_data['ego']['record_len']

                B, max_cav = compensated_features.shape[0], compensated_features.shape[1]
                arange = torch.arange(max_cav, device=record_len.device).view(1, -1).repeat(B, 1)
                valid_mask = arange < record_len.view(-1, 1)

                if valid_mask.any():
                    corrector_loss = corrector_criterion(
                        compensated_features[valid_mask],
                        gt_features[valid_mask],
                        offset[valid_mask],
                        mask[valid_mask]
                    )
#                     # --- 【方案C修改】: 开始 ---
#                     # 1. 获取全分辨率的特征图
#                     comp_feat_full = compensated_features[valid_mask]
#                     gt_feat_full = gt_features[valid_mask]

#                     # 2. 将用于 loss_recon 的特征图下采样
#                     #    我们使用 avg_pool2d 来平滑特征
#                     comp_feat_low = F.avg_pool2d(comp_feat_full, kernel_size=2, stride=2)
#                     gt_feat_low = F.avg_pool2d(gt_feat_full, kernel_size=2, stride=2)

#                     # 3. 调用损失函数
#                     #    我们传入低分辨率的特征图 (comp_feat_low, gt_feat_low)
#                     #    但保持 offset 和 mask 是全分辨率的
#                     corrector_loss = corrector_criterion(
#                         comp_feat_low,
#                         gt_feat_low,
#                         offset[valid_mask],  # 保持全分辨率
#                         mask[valid_mask]  # 保持全分辨率
#                     )
#                     # --- 【方案C修改】: 结束 ---

                total_loss = detection_loss + corrector_loss

            final_loss = total_loss

            # --- 反向传播 ---
            if not opt.half:
                final_loss.backward()
                optimizer.step()
            else:
                scaler.scale(final_loss).backward()
                scaler.step(optimizer)
                scaler.update()

            # --- 日志记录 ---
            pbar2.update(1)

            corrector_loss_dict = None
            if use_corrector and corrector_criterion is not None and 'compensated_features' in output_dict:
                corrector_loss_dict = corrector_criterion.loss_dict
                corrector_criterion.logging(writer, epoch, i, len(train_loader))

            # 调用主 logger 进行打印
            criterion.logging(epoch, i, len(train_loader), writer, pbar=pbar2, extra_losses=corrector_loss_dict)

            if hypes['lr_scheduler']['core_method'] == 'cosineannealwarm':
                scheduler.step_update(epoch * num_steps + i)

        if epoch % hypes['train_params']['eval_freq'] == 0:
            valid_ave_loss = []

            with torch.no_grad():
                for i, batch_data in enumerate(val_loader):
                    model.eval()

                    batch_data = train_utils.to_device(batch_data, device)
                    ouput_dict = model(batch_data['ego'])

                    final_loss = criterion(ouput_dict,
                                           batch_data['ego']['label_dict'])
                    valid_ave_loss.append(final_loss.item())
            valid_ave_loss = statistics.mean(valid_ave_loss)
            print('At epoch %d, the validation loss is %f' % (epoch,
                                                              valid_ave_loss))
            with open(os.path.join(saved_path, 'valid_ave_loss.txt'), 'a+') as f:
                msg = 'Epoch: {} | valid_ave_loss: {:.04f} \n'.format(epoch, valid_ave_loss)
                f.write(msg)

            writer.add_scalar('Validate_Loss', valid_ave_loss, epoch)

        if epoch % hypes['train_params']['save_freq'] == 0:
            torch.save(model.state_dict(),
                       os.path.join(saved_path,
                                    'net_epoch%d.pth' % (epoch + 1)))

        opencood_train_dataset.reinitialize()

    print('Training Finished, checkpoints saved to %s' % saved_path)


if __name__ == '__main__':
    main()