import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.autograd import Variable
from torch.nn.parameter import Parameter

import math
# import utils
# import argparse
# import data_loader

# import rits
# from sklearn import metrics

# from ipdb import set_trace
def binary_cross_entropy_with_logits(input, target, weight=None, size_average=True, reduce=True):
    if not (target.size() == input.size()):
        raise ValueError("Target size ({}) must be the same as input size ({})".format(target.size(), input.size()))

    max_val = (-input).clamp(min=0)
    loss = input - input * target + max_val + ((-max_val).exp() + (-input - max_val).exp()).log()

    if weight is not None:
        loss = loss * weight

    if not reduce:
        return loss
    elif size_average:
        return loss.mean()
    else:
        return loss.sum()
    
# SEQ_LEN = 48
# RNN_HID_SIZE = 64


class FeatureRegression(nn.Module):
    def __init__(self, input_size):
        super(FeatureRegression, self).__init__()
        self.build(input_size)

    def build(self, input_size):
        self.W = Parameter(torch.Tensor(input_size, input_size))
        self.b = Parameter(torch.Tensor(input_size))

        m = torch.ones(input_size, input_size) - torch.eye(input_size, input_size)
        self.register_buffer('m', m)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(0))
        self.W.data.uniform_(-stdv, stdv)
        if self.b is not None:
            self.b.data.uniform_(-stdv, stdv)

    def forward(self, x):
        z_h = F.linear(x, self.W * Variable(self.m), self.b)
        return z_h

class TemporalDecay(nn.Module):
    def __init__(self, input_size, output_size, diag = False):
        super(TemporalDecay, self).__init__()
        self.diag = diag

        self.build(input_size, output_size)

    def build(self, input_size, output_size):
        self.W = Parameter(torch.Tensor(output_size, input_size))
        self.b = Parameter(torch.Tensor(output_size))

        if self.diag == True:
            assert(input_size == output_size)
            m = torch.eye(input_size, input_size)
            self.register_buffer('m', m)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(0))
        self.W.data.uniform_(-stdv, stdv)
        if self.b is not None:
            self.b.data.uniform_(-stdv, stdv)

    def forward(self, d):
        if self.diag == True:
            gamma = F.relu(F.linear(d, self.W * Variable(self.m), self.b))
        else:
            gamma = F.relu(F.linear(d, self.W, self.b))
        gamma = torch.exp(-gamma)
        return gamma

class rits_Model(nn.Module):
    def __init__(self, enc_in, rnn_hid_size, impute_weight, label_weight):
        super(rits_Model, self).__init__()
        self.C = enc_in
        self.rnn_hid_size = rnn_hid_size
        self.impute_weight = impute_weight
        self.label_weight = label_weight

        self.build()

    def build(self):
        self.rnn_cell = nn.LSTMCell(self.C * 2, self.rnn_hid_size)

        self.temp_decay_h = TemporalDecay(input_size = self.C, output_size = self.rnn_hid_size, diag = False)
        self.temp_decay_x = TemporalDecay(input_size = self.C, output_size = self.C, diag = True)

        self.hist_reg = nn.Linear(self.rnn_hid_size, self.C)
        self.feat_reg = FeatureRegression(self.C)

        self.weight_combine = nn.Linear(self.C * 2, self.C)

        self.dropout = nn.Dropout(p = 0.25)
        self.out = nn.Linear(self.rnn_hid_size, 1)

    def forward(self, data, direct):
        # Original sequence with 24 time steps
        values = data[direct]['values']
        masks = data[direct]['masks']
        deltas = data[direct]['deltas']

        # evals = data[direct]['evals']
        # eval_masks = data[direct]['eval_masks']

        # labels = data['labels'].view(-1, 1)
        # is_train = data['is_train'].view(-1, 1)

        h = Variable(torch.zeros((values.size()[0], self.rnn_hid_size)))
        c = Variable(torch.zeros((values.size()[0], self.rnn_hid_size)))

        if torch.cuda.is_available():
            h, c = h.cuda(), c.cuda()

        x_loss = 0.0
        y_loss = 0.0

        imputations = []
        B,seq_len,C = values.shape
        for t in range(seq_len):
            x = values[:, t, :]
            m = masks[:, t, :]
            d = deltas[:, t, :]

            gamma_h = self.temp_decay_h(d)
            gamma_x = self.temp_decay_x(d)

            h = h * gamma_h

            x_h = self.hist_reg(h)
            x_loss += torch.sum(torch.abs(x - x_h) * m) / (torch.sum(m) + 1e-5)

            x_c =  m * x +  (1 - m) * x_h

            z_h = self.feat_reg(x_c)
            x_loss += torch.sum(torch.abs(x - z_h) * m) / (torch.sum(m) + 1e-5)

            alpha = self.weight_combine(torch.cat([gamma_x, m], dim = 1))

            c_h = alpha * z_h + (1 - alpha) * x_h
            x_loss += torch.sum(torch.abs(x - c_h) * m) / (torch.sum(m) + 1e-5)

            c_c = m * x + (1 - m) * c_h

            inputs = torch.cat([c_c, m], dim = 1)

            h, c = self.rnn_cell(inputs, (h, c))

            imputations.append(c_c.unsqueeze(dim = 1))

        imputations = torch.cat(imputations, dim = 1)

        return {"loss": x_loss * self.impute_weight,"imputations": imputations}
        # y_h = self.out(h)
        # y_loss = binary_cross_entropy_with_logits(y_h, labels, reduce = False)
        # y_loss = torch.sum(y_loss * is_train) / (torch.sum(is_train) + 1e-5)

        # y_h = F.sigmoid(y_h)

        # return {'loss': x_loss * self.impute_weight + y_loss * self.label_weight, 'predictions': y_h,\
        #         'imputations': imputations, 'labels': labels, 'is_train': is_train,\
        #         'evals': evals, 'eval_masks': eval_masks}

    def run_on_batch(self, data, optimizer, epoch = None):
        ret = self(data, direct = 'forward')

        if optimizer is not None:
            optimizer.zero_grad()
            ret['loss'].backward()
            optimizer.step()

        return ret
    
def generate_deltas(mask):
    # mask: [B,T,C]
    deltas = torch.zeros_like(mask)

    for t in range(1, mask.size(1)):
        deltas[:, t, :] = (
            1.0
            + (1.0 - mask[:, t - 1, :])
            * deltas[:, t - 1, :]
        )

    return deltas

class Model(nn.Module):
    def __init__(self,configs ):# rnn_hid_size, impute_weight, label_weight
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.C = configs.enc_in
        self.rnn_hid_size = configs.rnn_hid_size
        self.impute_weight = configs.impute_weight
        self.label_weight = configs.label_weight

        self.build()

    def build(self):
        self.rits_f = rits_Model(self.C, self.rnn_hid_size, self.impute_weight, self.label_weight)
        self.rits_b = rits_Model(self.C, self.rnn_hid_size, self.impute_weight, self.label_weight)

    def forward(self, x_enc,batch_y,**kwargs):
        x = x_enc[:, :, :self.C]  # (B, T, C)
        mask = x_enc[:, :, self.C:2*self.C]  # (B, T, C)
        time_dif = x_enc[:, :, 2*self.C:3*self.C]  # (B, T, C)
        target = batch_y # (B, T, C)
        future_values = torch.zeros_like(target)
        future_masks = torch.zeros_like(target)

        # 从历史最后一个位置继续生成未来 delta
        future_deltas = []
        last_delta = time_dif[:, -1, :]
        last_mask = mask[:, -1, :]
        for _ in range(self.pred_len):
            next_delta = (
                1.0
                + (1.0 - last_mask) * last_delta
            )

            future_deltas.append(next_delta.unsqueeze(1))

            last_delta = next_delta
            last_mask = torch.zeros_like(last_mask)

        future_deltas = torch.cat(future_deltas, dim=1)

        # 完整序列：[历史, 未来缺失区域]
        values_f = torch.cat([x, future_values],dim=1,)       # [B,seq_len+pred_len,C]

        masks_f = torch.cat([mask, future_masks],dim=1,)

        deltas_f = torch.cat([time_dif, future_deltas],dim=1,)


        # --------------------------------------------------
        # 反向序列
        # --------------------------------------------------
        values_b = torch.flip(values_f, dims=[1])
        masks_b = torch.flip(masks_f, dims=[1])
        deltas_b = generate_deltas(masks_b)

        data = {
            "forward": {
                "values": values_f,
                "masks": masks_f,
                "deltas": deltas_f,
            },
            "backward": {
                "values": values_b,
                "masks": masks_b,
                "deltas": deltas_b,
            },
        }

        ret_f = self.rits_f(data, 'forward')
        ret_b = self.reverse(self.rits_b(data, 'backward'))

        ret = self.merge_ret(ret_f, ret_b)
        pred_y = ret['imputations'][:, -self.pred_len:, :]
        loss = ret['loss']
        return pred_y, loss

    def merge_ret(self, ret_f, ret_b):
        loss_f = ret_f['loss']
        loss_b = ret_b['loss']
        loss_c = self.get_consistency_loss(ret_f['imputations'], ret_b['imputations'])

        loss = loss_f + loss_b + loss_c

        # predictions = (ret_f['predictions'] + ret_b['predictions']) / 2
        imputations = (ret_f['imputations'] + ret_b['imputations']) / 2

        ret_f['loss'] = loss
        # ret_f['predictions'] = predictions
        ret_f['imputations'] = imputations

        return ret_f

    def get_consistency_loss(self, pred_f, pred_b):
        loss = torch.abs(pred_f - pred_b).mean() * 1e-1
        return loss

    def reverse(self, ret):
        def reverse_tensor(tensor_):
            if tensor_.dim() <= 1:
                return tensor_
            indices = range(tensor_.size()[1])[::-1]
            indices = Variable(torch.LongTensor(indices), requires_grad = False)

            if torch.cuda.is_available():
                indices = indices.cuda()

            return tensor_.index_select(1, indices)

        for key in ret:
            ret[key] = reverse_tensor(ret[key])

        return ret

    def run_on_batch(self, data, optimizer, epoch=None):
        ret = self(data)

        if optimizer is not None:
            optimizer.zero_grad()
            ret['loss'].backward()
            optimizer.step()

        return ret

    @staticmethod
    def add_model_specific_args(parent_parser):
        # 👇 核心秘籍：开启“覆盖模式”。遇到冲突时，新的覆盖旧的！
        parent_parser.conflict_handler = 'resolve'
        
        parser = parent_parser.add_argument_group('BRITS Model Specific Arguments')
        parser.add_argument('--rnn_hid_size', type=int, default=64, help='hidden size of RNN')
        parser.add_argument('--impute_weight', type=float, default=1.0, help='weight for imputation loss')
        parser.add_argument('--label_weight', type=float, default=1.0, help='weight for label loss')
        return parent_parser