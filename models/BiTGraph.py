from layers.BiTGraph.BiaTCGNet_layer import *
import torch.nn as nn
import torch
from torch.nn.utils import weight_norm
# model=Model(True, True, 2, node_number,args.kernel_set,
#             'cuda:0', predefined_A=None,
#             dropout=0.3, subgraph_size=5,
#             node_dim=3,
#             dilation_exponential=1,
#             conv_channels=8, residual_channels=8,
#             skip_channels=16, end_channels= 32,
#             seq_length=args.seq_len, in_dim=1,out_len=args.pred_len, out_dim=1,
#             layers=2, propalpha=0.05, tanhalpha=3, layer_norm_affline=True) #2 4 6
class Model(nn.Module):
    def __init__(self, configs,dropout=0.3, subgraph_size=5, node_dim=3, dilation_exponential=1, conv_channels=8, residual_channels=8, skip_channels=16, end_channels=32, 
                 in_dim=1, out_dim=1, layers=2, propalpha=0.05, tanhalpha=3, layer_norm_affline=True):
        super(Model, self).__init__()

        num_nodes = configs.enc_in
        device = configs.devices
        seq_length = configs.seq_len
        out_len = configs.pred_len
        self.C = configs.enc_in


        static_feat = None
        self.gcn_true = True
        self.buildA_true = True #true
        self.gcn_depth = 2
        self.num_nodes = configs.enc_in
        self.kernel_set= configs.kernel_set
        self.dropout = dropout
        self.predefined_A = None
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.output_dim=out_dim
        self.start_conv = nn.Conv2d(in_channels=in_dim, #1
                                    out_channels=residual_channels, #16
                                    kernel_size=(1, 1))
        self.gc = graph_constructor(num_nodes, subgraph_size, node_dim, device, alpha=tanhalpha, static_feat=static_feat)
        self.seq_length = seq_length
        kernel_size = self.kernel_set[-1]#7
        if dilation_exponential>1:
            self.receptive_field = int(1+(kernel_size-1)*(dilation_exponential**layers-1)/(dilation_exponential-1))
        else:
            self.receptive_field = layers*(kernel_size-1) + 1

        for i in range(1):
            if dilation_exponential>1:
                rf_size_i = int(1 + i*(kernel_size-1)*(dilation_exponential**layers-1)/(dilation_exponential-1))
            else:
                rf_size_i = i*layers*(kernel_size-1)+1
            new_dilation = 1
            dilationsize=[]#[18,12,6]
            for j in range(1,layers+1):
                if dilation_exponential > 1:
                    rf_size_j = int(rf_size_i + (kernel_size-1)*(dilation_exponential**j-1)/(dilation_exponential-1))
                else:
                    rf_size_j = rf_size_i+j*(kernel_size-1)
                assert (seq_length-(kernel_size-1)*j) >0, 'Please decrease the kernel size or increase the input length'
                dilationsize.append(seq_length-(kernel_size-1)*j)

                self.filter_convs.append(dilated_inception(residual_channels, conv_channels,self.kernel_set, dilation_factor=new_dilation))
                self.gate_convs.append(dilated_inception(residual_channels, conv_channels,self.kernel_set, dilation_factor=new_dilation))
                self.residual_convs.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=residual_channels,
                                                 kernel_size=(1, 1)))
                if self.seq_length>self.receptive_field:
                    self.skip_convs.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=skip_channels,
                                                    kernel_size=(1, self.seq_length-rf_size_j+1)))
                else:
                    self.skip_convs.append(nn.Conv2d(in_channels=conv_channels,
                                                    out_channels=skip_channels,
                                                    kernel_size=(1, self.receptive_field-rf_size_j+1)))

                if self.gcn_true:# state1,mask=self.gconv1[i](x, adp,mask_filter,k,flag=0)
                    self.gconv1.append(mixprop(conv_channels, residual_channels, self.gcn_depth, dropout, propalpha,dilationsize[j-1],num_nodes,self.seq_length,out_len))
                    self.gconv2.append(mixprop(conv_channels, residual_channels, self.gcn_depth, dropout, propalpha,dilationsize[j-1],num_nodes,self.seq_length,out_len))

                if self.seq_length>self.receptive_field: #
                    self.norm.append(LayerNorm((residual_channels, num_nodes,self.seq_length - rf_size_j + 1),elementwise_affine=layer_norm_affline))
                else:
                    self.norm.append(LayerNorm((residual_channels, num_nodes,  self.receptive_field - rf_size_j + 1),elementwise_affine=layer_norm_affline)) #

                new_dilation *= dilation_exponential #2

        self.layers = layers
        self.end_conv_1 = weight_norm(nn.Conv2d(in_channels=skip_channels,
                                             out_channels=end_channels,
                                             kernel_size=(1,1),
                                             bias=True))
        self.end_conv_2 = weight_norm(nn.Conv2d(in_channels=end_channels,
                                             out_channels=out_len*out_dim,
                                             kernel_size=(1,1),
                                             bias=True))
        if self.seq_length > self.receptive_field:
            self.skip0 = weight_norm(nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, self.seq_length), bias=True))
            self.skipE = weight_norm(nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, self.seq_length-self.receptive_field+1), bias=True))

        else:
            self.skip0 = weight_norm(nn.Conv2d(in_channels=in_dim, out_channels=skip_channels, kernel_size=(1, self.receptive_field), bias=True))
            self.skipE = weight_norm(nn.Conv2d(in_channels=residual_channels, out_channels=skip_channels, kernel_size=(1, 1), bias=True))


        self.idx = torch.arange(self.num_nodes).cuda()#to(device)


    # def forward(self, input,mask, k, idx=None):#tx,id
    def forward(self, x_enc, **kwargs):#tx,id
        k = 0 # 在BiTGraph中，k的值中没有被使用，而是直接 _, topk_A = torch.topk(A, k=5, dim=-1, largest=True) 指定为5
        # 拓展成4维
        input = x_enc[:, :, :self.C].unsqueeze(-1)  # (B, T, C, 1)
        mask = x_enc[:, :, self.C:2*self.C].unsqueeze(-1)  # (B, T, C, 1)
        
        input=input.transpose(1,3)
        mask=mask.transpose(1,3).float()
        idx = None

        input=input*mask
        seq_len = input.size(3)
        assert seq_len==self.seq_length, 'input sequence length not equal to preset sequence length'
        if self.seq_length<self.receptive_field:
            input = nn.functional.pad(input,(self.receptive_field-self.seq_length,0,0,0))
        if self.gcn_true:
            if self.buildA_true:#True
                if idx is None:
                    adp = self.gc(self.idx)
                else:
                    adp = self.gc(idx)
            else:
                adp = self.predefined_A

        x = self.start_conv(input)

        skip = self.skip0(F.dropout(input, self.dropout, training=self.training))

        for i in range(self.layers): #5
            residual = x
            filter,mask_filter = self.filter_convs[i](x,mask)
            filter = torch.tanh(filter)
            gate,mask_gate = self.gate_convs[i](x,mask)
            gate = torch.sigmoid(gate)
            x = filter * gate
            x = F.dropout(x, self.dropout, training=self.training)
            s = x
            s = self.skip_convs[i](s)
            skip = s + skip

            if self.gcn_true:
                state1,mask=self.gconv1[i](x, adp,mask_filter,k,flag=0)
                state2,mask2=self.gconv2[i](x, adp.transpose(1,0),mask_filter,k,flag=0)
                x = state1+state2
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            if idx is None:
                x = self.norm[i](x,self.idx)
            else:
                x = self.norm[i](x,idx)
        skip = self.skipE(x) + skip
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        B,T,N,D=x.shape
        x=x.reshape(B,-1,self.output_dim,N)

        x=x.permute(0,1,3,2)
        x = x.squeeze(-1)
        return x

    @staticmethod
    def add_model_specific_args(parent_parser):
        # 👇 核心秘籍：开启“覆盖模式”。遇到冲突时，新的覆盖旧的！
        parent_parser.conflict_handler = 'resolve'
        parser = parent_parser.add_argument_group('BiTGraph Model Specific Args')
        parser.add_argument('--kernel_set', type=list, default=[2,3,6,7], help='kernel set')
        parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
        parser.add_argument('--fc_dropout', default=0.2, type=float)
        parser.add_argument('--head_dropout', default=0, type=float)
        parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
        parser.add_argument('--patch_len', type=int, default=8, help='patch length')
        parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
        parser.add_argument('--revin', type=int, default=0, help='RevIN; True 1 False 0')
        parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
        parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
        parser.add_argument('--decomposition', type=int, default=0, help='decomposition; True 1 False 0')

        return parent_parser