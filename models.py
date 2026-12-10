import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                dilation=dilation
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.block(x)


class DilatedResidualBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class GenomicRegulation(nn.Module):
    def __init__(
        self,
        in_channels=4,
        dropout_rate=0.4,
        use_transformer=True,
        n_transformer_layers=2,
        n_attention_heads=8,
        transformer_ff_dim=1024
    ):
        super().__init__()
        self.use_transformer = use_transformer

        # Encoder
        self.enc1 = ConvBlock1D(in_channels, 128, kernel_size=15, padding=7)
        self.res1 = DilatedResidualBlock1D(128, kernel_size=3, dilation=2)
        self.pool1 = nn.MaxPool1d(kernel_size=4, stride=4)

        dilation2 = 2
        kernel2 = 15
        pad2 = ((kernel2 - 1) * dilation2) // 2
        self.enc2 = ConvBlock1D(128, 256, kernel_size=kernel2, padding=pad2, dilation=dilation2)
        self.pool2 = nn.MaxPool1d(kernel_size=4, stride=4)

        self.enc3 = ConvBlock1D(256, 512, kernel_size=9, padding=4)
        self.pool3 = nn.MaxPool1d(kernel_size=5, stride=5)

        # Bottleneck Transformer
        if self.use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=512,
                nhead=n_attention_heads,
                dim_feedforward=transformer_ff_dim,
                dropout=dropout_rate,
                activation='gelu',
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)

        # Decoder com Skip Connections
        self.dec_conv3 = ConvBlock1D(512, 256, kernel_size=9, padding=4)
        self.dec_conv2 = ConvBlock1D(256, 128, kernel_size=15, padding=7)
        self.dec_conv1 = ConvBlock1D(128, 128, kernel_size=15, padding=7)
        self.dec_res1 = DilatedResidualBlock1D(128, kernel_size=3, dilation=1)

        # Pred_Head
        self.out_conv = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1)
        )

    def forward(self, x):
        # Encoder
        enc1 = self.res1(self.enc1(x))
        p1 = self.pool1(enc1)

        enc2 = self.enc2(p1)
        p2 = self.pool2(enc2)

        enc3 = self.enc3(p2)
        p3 = self.pool3(enc3)

        # Bottleneck
        b = p3
        if self.use_transformer:
            b = b.transpose(1, 2)  # (Batch, Bins, Channels)
            b = self.transformer(b)
            b = b.transpose(1, 2)  # (Batch, Channels, Bins)

        # Decoder com Skip Connections
        dec3 = F.interpolate(b, size=enc3.size(2), mode='linear', align_corners=False)
        dec3 = self.dec_conv3(dec3 + enc3)

        dec2 = F.interpolate(dec3, size=enc2.size(2), mode='linear', align_corners=False)
        dec2 = self.dec_conv2(dec2 + enc2)

        dec1 = F.interpolate(dec2, size=enc1.size(2), mode='linear', align_corners=False)
        dec1 = self.dec_conv1(self.dec_res1(dec1 + enc1))

        # Softplus
        out = self.out_conv(dec1).squeeze(1)
        rate = F.softplus(out)
        return rate

    def predict_rc_ensemble(self, x):
        pred_fwd = self.forward(x)
        x_rc = torch.flip(x, dims=[2])[:, [3, 2, 1, 0], :]
        pred_rc_raw = self.forward(x_rc)
        pred_rc = torch.flip(pred_rc_raw, dims=[1])
        return 0.5 * (pred_fwd + pred_rc)


class PoissonLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, mask):
        loss = pred - target * torch.log(pred + 1e-8)
        masked_loss = loss * mask
        return masked_loss.sum() / torch.clamp(mask.sum(), min=1.0)


def predict_variant_effect(model, ref_onehot, mut_position, alt_base, device='cpu'):
    model.eval()

    if ref_onehot.dim() == 2:
        ref_onehot = ref_onehot.unsqueeze(0)

    if ref_onehot.dim() != 3:
        raise ValueError("Dimensão incorreta da sequência.")

    if ref_onehot.shape[0] != 1 or ref_onehot.shape[1] != 4:
        raise ValueError("Formato esperado: (1, 4, L).")

    if not 0 <= mut_position < ref_onehot.shape[2]:
        raise ValueError("Posição da mutação fora da sequência.")

    ref_onehot = ref_onehot.to(device)
    alt_onehot = ref_onehot.clone()

    base_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    idx_to_base = {v: k for k, v in base_map.items()}

    alt_base = alt_base.upper()

    if alt_base not in base_map:
        raise ValueError("Base alternativa inválida.")

    ref_vector = ref_onehot[0, :, mut_position]

    if not (
        ((ref_vector == 0) | (ref_vector == 1)).all()
        and ref_vector.sum().item() == 1.0
    ):
        raise ValueError("Base de referência inválida ou desconhecida.")

    ref_idx = int(torch.argmax(ref_vector).item())
    ref_base = idx_to_base[ref_idx]

    if ref_base == alt_base:
        raise ValueError(
            f"A base alternativa é igual à referência: {ref_base}."
        )

    alt_idx = base_map[alt_base]

    alt_onehot[0, :, mut_position] = 0.0
    alt_onehot[0, alt_idx, mut_position] = 1.0

    with torch.no_grad():
        ref_pred = model.predict_rc_ensemble(
            ref_onehot
        ).squeeze(0).cpu().numpy()

        alt_pred = model.predict_rc_ensemble(
            alt_onehot
        ).squeeze(0).cpu().numpy()

    delta_profile = alt_pred - ref_pred

    total_ref = np.sum(ref_pred)
    total_alt = np.sum(alt_pred)

    log2_fc = np.log2(
        (total_alt + 1e-6) / (total_ref + 1e-6)
    )

    return {
        "mutation_position": mut_position,
        "ref_base": ref_base,
        "alt_base": alt_base,
        "ref_profile": ref_pred,
        "alt_profile": alt_pred,
        "delta_profile": delta_profile,
        "total_ref_signal": total_ref,
        "total_alt_signal": total_alt,
        "log2_fold_change": log2_fc,
        "max_abs_delta": np.max(np.abs(delta_profile))
    }
