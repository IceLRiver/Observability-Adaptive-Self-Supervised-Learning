import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary



import math
class PreLN_TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        # Pre-LN 注意力子层
        src_norm = self.norm1(src)
        attn_out, _ = self.self_attn(
            src_norm, src_norm, src_norm,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            is_causal=is_causal
        )
        src = src + self.dropout(attn_out)

        # Pre-LN FFN 子层
        src_norm = self.norm2(src)
        ffn_out = self.linear2(self.dropout(self.activation(self.linear1(src_norm))))
        src = src + self.dropout(ffn_out)
        return src
    
class OrbitTransformer(nn.Module):
    def __init__(
        self,
        seq_len: int = 40,          # 观测时刻数
        input_dim: int = 6,          # 每时刻原始观测维度
        expand_factor: int = 7,      # 每个原始特征扩展出的特征数
        d_model: int = 128,          # Transformer 隐层维度
        nhead: int = 8,              # 多头注意力头数
        num_layers: int = 12,         # Transformer 编码器层数
        dim_feedforward: int = 256,  # FFN 隐层维度
        dropout: float = 0.1,
        use_cls_token: bool = True,  # 是否使用 [CLS] 标记进行序列聚合
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.expand_factor = expand_factor
        self.d_model = d_model
        self.use_cls_token = use_cls_token

        # 扩展后的每个时刻的特征维度 = 6 * 7 = 42
        self.token_dim = input_dim * expand_factor

        # 将扩展后的特征投影到 d_model
        self.input_proj = nn.Linear(self.token_dim, d_model)

        # 可学习的位置编码（序列长度 = 40）
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))

        # 可选的 [CLS] 标记
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Transformer 编码器（batch_first=True 方便操作）
        # encoder_layer = nn.TransformerEncoderLayer(
        #     d_model=d_model,
        #     nhead=nhead,
        #     dim_feedforward=dim_feedforward,
        #     dropout=dropout,
        #     batch_first=True
        # )
        encoder_layer = PreLN_TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出层：将聚合后的 d_model 向量映射到 1 维
        self.output_head = nn.Linear(d_model, 1)

        self.dropout = nn.Dropout(dropout)

    def expand_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        对输入的最后一级特征进行非线性扩展。
        输入形状: (..., 6)  输出形状: (..., 42)
        扩展方式: a, a², a³, sin(2πa), cos(2πa), ln(|a|+1e-8), e^a
        """
        eps = 1e-8
        a = x
        a2 = a ** 2
        a3 = a ** 3
        sin_term = torch.sin(2 * math.pi * a)
        cos_term = torch.cos(2 * math.pi * a)
        ln_term = torch.log(torch.abs(a) + eps)
        exp_term = torch.exp(a)
        # 沿最后一维拼接
        expanded = torch.cat([a, a2, a3, sin_term, cos_term, ln_term, exp_term], dim=-1)
        return expanded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 240)  批次输入，240 = 40 时刻 × 6 维
        返回: (B, 1)  预测的目标值（例如观测星距离）
        """
        B = x.size(0)

        # 1. 重塑为 (B, 40, 6) 以保留时刻结构
        x = x.view(B, self.seq_len, self.input_dim)   # (B, 40, 6)

        # 2. 特征扩展: (B, 40, 6) -> (B, 40, 42)
        x_exp = self.expand_features(x)               # (B, 40, 42)

        # 3. 投影到 d_model 并添加位置编码
        x_proj = self.input_proj(x_exp)               # (B, 40, d_model)
        x_proj = x_proj + self.pos_embedding          # 广播相加

        # 4. 如果使用 [CLS] 标记，则拼接到序列开头
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
            x_proj = torch.cat([cls_tokens, x_proj], dim=1)  # (B, 41, d_model)

        x_proj = self.dropout(x_proj)

        # 5. Transformer 编码
        encoded = self.transformer_encoder(x_proj)    # (B, seq_len_plus, d_model)

        # 6. 序列聚合
        if self.use_cls_token:
            agg = encoded[:, 0, :]                     # 取 [CLS] 位置的输出
        else:
            agg = encoded.mean(dim=1)                   # 全局平均池化

        # 7. 输出层
        y = self.output_head(agg)                       # (B, 1)
        return y




class PhysKANLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 32,
        learnable_omega: bool = True,
        omega_init: float = 1.0,
        use_residual_gate: bool = True,
        bias: bool = True,
    ):
        """
        in_dim:  输入维度 d
        out_dim: 输出维度 m
        hidden_dim: 残差 MLP 的隐藏层维度
        learnable_omega: sin/cos 的频率是否可学习
        omega_init: omega 初值
        use_residual_gate: 是否对残差项加 per-input gate (更稳)
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_residual_gate = use_residual_gate

        # 物理基函数系数：每个输出维 j、每个输入维 i 各一组
        # shape: (out_dim, in_dim)
        self.w_x   = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.w_sin = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.w_cos = nn.Parameter(torch.zeros(out_dim, in_dim))

        # sin/cos 频率 omega：可以是标量，也可以是 per-input
        if learnable_omega:
            # per-input omega 更灵活，也更稳
            self.omega = nn.Parameter(torch.full((in_dim,), float(omega_init)))
        else:
            self.register_buffer("omega", torch.full((in_dim,), float(omega_init)))

        # 残差 MLP：共享结构，但对每个输入维都可用
        # 输入: (B, in_dim, 1) -> 输出: (B, in_dim, out_dim)
        self.res_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )

        # 残差 gate：每个输入维一个 gate（广播到 out_dim）
        # 让残差从小开始，训练更稳定
        if use_residual_gate:
            self.res_gate = nn.Parameter(torch.zeros(in_dim))  # 初值 0 => gate ~ 0
        else:
            self.res_gate = None

        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        # 物理项系数用小值初始化（避免一上来过强振荡）
        nn.init.normal_(self.w_x,   mean=0.0, std=0.02)
        nn.init.normal_(self.w_sin, mean=0.0, std=0.02)
        nn.init.normal_(self.w_cos, mean=0.0, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

        # 残差 MLP 默认初始化即可；gate 初始为 0 (若启用)
        if self.res_gate is not None:
            nn.init.zeros_(self.res_gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, in_dim)
        return: (B, out_dim)
        """
        # 物理基函数
        # (B, in_dim)
        x_lin = x
        x_sin = torch.sin(x * self.omega)   # omega 会广播 (in_dim,)
        x_cos = torch.cos(x * self.omega)

        # 将 (B, in_dim) 与 (out_dim, in_dim) 做按 input 维的加权求和：
        # 计算：sum_i w[:,i]*f(x_i)
        # 用 einsum 很直接：'bi,oi->bo'
        y_phys = (
            torch.einsum("bi,oi->bo", x_lin, self.w_x) +
            torch.einsum("bi,oi->bo", x_sin, self.w_sin) +
            torch.einsum("bi,oi->bo", x_cos, self.w_cos)
        )

        # 残差项：对每个输入维 x_i 做 MLP_res(x_i) 得到 (B, in_dim, out_dim)，然后 sum_i
        x_exp = x.unsqueeze(-1)  # (B, in_dim, 1)
        y_res_all = self.res_mlp(x_exp)  # (B, in_dim, out_dim)

        if self.use_residual_gate:
            # gate: (in_dim,) -> (1, in_dim, 1) -> broadcast
            gate = torch.tanh(self.res_gate).view(1, self.in_dim, 1)
            y_res_all = y_res_all * gate

        y_res = y_res_all.sum(dim=1)  # (B, out_dim)

        y = y_phys + y_res
        if self.bias is not None:
            y = y + self.bias
        return y


import math
import torch
import torch.nn as nn
class OrbitPhysKAN(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,                # 原始每时刻观测维度
        seq_len: int = 38,                  # 三时刻组合数量
        d_model: int = 64,
        kan_hidden: int = 32,
        output_dim: int = 1,
        learnable_omega: bool = True,
        omega_init: float = 1.0,
        use_residual_gate: bool = True,
        dropout: float = 0.0,
        temporal_pool: str = "attn",
        expand_factor: int = 7,             # 每个特征扩展为 7 个特征（含 ln 和 exp）
        num_mid_layers: int = 2,             # 中间 PhysKANLayer 的数量（增加深度）
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.d_model = d_model
        self.output_dim = output_dim
        self.temporal_pool = temporal_pool
        self.expand_factor = expand_factor
        self.num_mid_layers = num_mid_layers

        # 扩展后每个时刻的特征维度
        self.expanded_dim = input_dim * expand_factor
        # 三时刻组合后的输入维度
        self.combined_dim = self.expanded_dim * 3

        # 嵌入层：输入 combined_dim 维，输出 d_model
        self.embed = PhysKANLayer(
            in_dim=self.combined_dim,
            out_dim=d_model,
            hidden_dim=kan_hidden,
            learnable_omega=learnable_omega,
            omega_init=omega_init,
            use_residual_gate=use_residual_gate,
            bias=True,
        )

        # 中间层（堆叠多个 PhysKANLayer，保持维度 d_model）
        if num_mid_layers > 0:
            self.mid_layers = nn.ModuleList([
                PhysKANLayer(
                    in_dim=d_model,
                    out_dim=d_model,
                    hidden_dim=kan_hidden,
                    learnable_omega=learnable_omega,
                    omega_init=omega_init,
                    use_residual_gate=use_residual_gate,
                    bias=True,
                ) for _ in range(num_mid_layers)
            ])
        else:
            self.mid_layers = None

        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 可选注意力池化
        if temporal_pool == "attn":
            self.attn_score = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1)
            )
        else:
            self.attn_score = None

        # 输出头：d_model -> 6
        self.head = PhysKANLayer(
            in_dim=d_model,
            out_dim=output_dim,
            hidden_dim=kan_hidden,
            learnable_omega=learnable_omega,
            omega_init=omega_init,
            use_residual_gate=use_residual_gate,
            bias=True,
        )

    def expand_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        将输入特征 a 扩展为 7 个特征：
            a, a², a³, sin(2πa), cos(2πa), ln(|a|+ε), e^a
        其中 ε = 1e-8 避免对数零或负数。
        x: (..., 6) 任意形状，最后一维为特征维
        返回: (..., 42)  (6*7=42)
        """
        eps = 1e-8
        a = x
        a2 = a ** 2
        a3 = a ** 3
        sin_term = torch.sin(2 * math.pi * a)
        cos_term = torch.cos(2 * math.pi * a)
        ln_term = torch.log(torch.abs(a) + eps)
        exp_term = torch.exp(a)
        # 沿最后一维拼接
        expanded = torch.cat([a, a2, a3, sin_term, cos_term, ln_term, exp_term], dim=-1)
        return expanded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 240)  # 原始输入 40 次观测 * 6 维
        """
        B = x.size(0)

        # 重塑为 (B, 40, 6)
        x = x.view(B, 40, self.input_dim)  # (B,40,6)

        # 特征扩展： (B,40,6) -> (B,40,42)
        x_expanded = self.expand_features(x)  # (B,40,42)

        # 构造三时刻组合：时刻 1, n, 40 (n=2..39)
        comb_list = []
        for n in range(2, 40):  # n = 2..39
            indices = [0, n-1, 39]  # 三个时刻的索引
            triple = x_expanded[:, indices, :]  # (B,3,42)
            # 拼接三个时刻，得到 (B,126)
            triple_flat = triple.view(B, -1)
            comb_list.append(triple_flat)

        # 堆叠所有组合，得到 (B,38,126)
        combs = torch.stack(comb_list, dim=1)  # (B,38,126)

        # 对每个组合进行嵌入
        feats = []
        for t in range(self.seq_len):
            ft = self.embed(combs[:, t, :])  # (B, d_model)
            feats.append(ft)
        h = torch.stack(feats, dim=1)  # (B,38,d_model)

        # ---------- 增加中间层深度 ----------
        if self.mid_layers is not None:
            # 将时间步展平，以便一次性处理所有样本
            B, T, D = h.shape
            h_flat = h.view(B * T, D)  # (B*38, d_model)
            for layer in self.mid_layers:
                h_flat = h_flat + layer(h_flat)  # 每个中间层保持维度
            h = h + h_flat.view(B, T, D)    # 恢复序列形状
        # -----------------------------------

        h = self.norm(h)
        h = self.drop(h)

        # 时间聚合
        if self.temporal_pool == "mean":
            h_agg = h.mean(dim=1)  # (B,d_model)
        elif self.temporal_pool == "max":
            h_agg = h.max(dim=1).values
        elif self.temporal_pool == "attn":
            score = self.attn_score(h).squeeze(-1)  # (B,38)
            alpha = torch.softmax(score, dim=1).unsqueeze(-1)  # (B,38,1)
            h_agg = (h * alpha).sum(dim=1)
        else:
            raise ValueError(f"Unsupported temporal_pool: {self.temporal_pool}")

        # 输出目标与观测星距离
        y = self.head(h_agg)  # (B,1)
        return y

if __name__ == "__main__":
    model = OrbitTransformer()
    # model = OrbitMLP()
    # model = OrbitCNN1D()
    # model = OrbitPhysKAN(output_dim=1)
    summary(model, input_size=(128, 240))
