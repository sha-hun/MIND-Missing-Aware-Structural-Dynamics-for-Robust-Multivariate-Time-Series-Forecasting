import torch
import torch.nn as nn

from layers.AMD.common import RevIN
from layers.AMD.common import DDI
from layers.AMD.common import MDM
from layers.AMD.tsmoe import AMS


class Model(nn.Module):
    """Implementation of AMD."""

    def __init__(self, config):
        super(Model, self).__init__()

        self.target_slice = None
        self.norm = config.norm
        self.k=config.mix_layer_num
        self.c=config.mix_layer_scale
        input_shape = (config.seq_len, config.enc_in)
        if self.norm:
            self.rev_norm = RevIN(input_shape[-1])

        self.pastmixing = MDM(input_shape, k=self.k, c=self.c, layernorm=config.layernorm)

        self.fc_blocks = nn.ModuleList([DDI(input_shape, dropout=config.dropout, patch=config.patch, alpha=config.alpha, layernorm=config.layernorm)
                                        for _ in range(config.n_block)])

        self.moe = AMS(input_shape, config.pred_len, ff_dim=2048, dropout=config.dropout, num_experts=8, top_k=2)

    def forward(self, x_enc,**kwargs):
        # [batch_size, seq_len, feature_num]
        x = x_enc
        # layer norm
        if self.norm:
            x = self.rev_norm(x, 'norm')
        # [batch_size, seq_len, feature_num]

        # [batch_size, seq_len, feature_num]
        x = torch.transpose(x, 1, 2)
        # [batch_size, feature_num, seq_len]

        time_embedding = self.pastmixing(x)

        for fc_block in self.fc_blocks:
            x = fc_block(x)

        # MOE
        x, moe_loss = self.moe(x, time_embedding)  # seq_len -> pred_len

        # [batch_size, feature_num, pred_len]
        x = torch.transpose(x, 1, 2)
        # [batch_size, pred_len, feature_num]
        if self.norm:
            x = self.rev_norm(x, 'denorm', self.target_slice)
        # [batch_size, pred_len, feature_num]

        if self.target_slice:
            x = x[:, :, self.target_slice]
        return x, moe_loss

    @staticmethod
    def add_model_specific_args(parent_parser):
       
        parent_parser.conflict_handler = 'resolve'
        parser = parent_parser.add_argument_group('AMD Model Specific Arguments')
        parser.add_argument(
        # 1 2 3
        '--n_block',
        type=int,
        default=1,
        help='number of block for deep architecture',
        )
        parser.add_argument(
            # 0.0  0.5  1.0
            '--alpha',
            type=float,
            default=0.0,
            help='feature feature dimension',
        )
        parser.add_argument(
            '--mix_layer_num',
            type=int,
            default=3,
            help='num of mix layer',
        )
        parser.add_argument(
            '--mix_layer_scale',
            type=int,
            default=2,
            help='scale of mix layer',
        )
        parser.add_argument(
            # 4 8 16
            '--patch',
            type=int,
            default=16,
            help='fully-connected history len',
        )
        parser.add_argument(
            '--norm',
            type=bool,
            default=True,
            help='RevIN',
        )
        parser.add_argument(
            '--layernorm',
            type=bool,
            default=True,
            help='layernorm',
        )
        parser.add_argument(
            '--dropout', type=float, default=0.1, help='dropout rate'
        )

        return parent_parser