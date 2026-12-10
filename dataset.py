import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import pysam
import pyBigWig

_LUT_ONEHOT = np.zeros((256, 4), dtype=np.float32)
for base, vec in [('A', [1, 0, 0, 0]), ('C', [0, 1, 0, 0]), ('G', [0, 0, 1, 0]), ('T', [0, 0, 0, 1])]:
    _LUT_ONEHOT[ord(base)] = vec
    _LUT_ONEHOT[ord(base.lower())] = vec

_LUT_VALID = np.zeros(256, dtype=np.float32)
for base in ['A', 'C', 'G', 'T', 'a', 'c', 'g', 't']:
    _LUT_VALID[ord(base)] = 1.0


def one_hot_encode(seq):
    seq_bytes = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
    return _LUT_ONEHOT[seq_bytes].T


def get_sequence_validity_mask(seq):
    seq_bytes = np.frombuffer(seq.encode('ascii'), dtype=np.uint8)
    return _LUT_VALID[seq_bytes]


def apply_reverse_complement_batch(X_batch):
    X_flipped = torch.flip(X_batch, dims=[2])
    return X_flipped[:, [3, 2, 1, 0], :]


def load_scale_factor(path="data/scale_factor.json"):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Arquivo {path} não encontrado. "
            "Execute split_janelas.py primeiro."
        )

    with open(path) as f:
        info = json.load(f)

    scale_factor = float(info["scale_factor"])

    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("Scale factor inválido.")

    if info.get("method") != "median_p99_train_only":
        raise ValueError("Método de normalização inesperado.")

    print(f"[INFO] Scale factor: {scale_factor:.6f}")

    return scale_factor

class GenomicDataset(Dataset):
  
    def __init__(self, fasta_path, bigwig_path, coordinates_list, scale_factor=1.0, window_size=10000):
        self.default_fasta = fasta_path
        self.default_bw = bigwig_path
        self.coordinates = coordinates_list
        self.scale_factor = float(scale_factor)

        if not np.isfinite(self.scale_factor) or self.scale_factor <= 0:
            raise ValueError("Scale factor inválido.")
  
        self.window_size = window_size
        self._fasta_handles = {}
        self._bw_handles = {}

    def __len__(self):
        return len(self.coordinates)

    def _get_handles(self, fasta_file, bw_file):
        if fasta_file not in self._fasta_handles:
            self._fasta_handles[fasta_file] = pysam.FastaFile(fasta_file)
        if bw_file not in self._bw_handles:
            self._bw_handles[bw_file] = pyBigWig.open(bw_file)
        return self._fasta_handles[fasta_file], self._bw_handles[bw_file]

    def __getitem__(self, idx):
        row = self.coordinates[idx]
        chrom, orig_start, orig_end = row[0], int(row[1]), int(row[2])
        fasta_file = row[3] if len(row) > 3 and pd.notna(row[3]) else self.default_fasta
        bw_file = row[4] if len(row) > 4 and pd.notna(row[4]) else self.default_bw

        fasta_handle, bw_handle = self._get_handles(fasta_file, bw_file)

        start, end = orig_start, orig_end
        target_len = end - start

        if start < 0 or end <= start:
           raise ValueError(
                 f"Coordenadas inválidas: {chrom}:{start}-{end}"
           )

        if self.window_size is not None:
           if target_len != self.window_size:
               raise ValueError(
                    f"Tamanho incorreto da janela: "
                    f"{chrom}:{start}-{end}"
               )

        fasta_chrom_len = fasta_handle.get_reference_length(chrom)
        bw_chrom_len = bw_handle.chroms(chrom)

        if bw_chrom_len is None:
            raise ValueError(f"Cromossomo {chrom} ausente no BigWig.")

        if fasta_chrom_len != bw_chrom_len:
            raise ValueError(
                  f"Comprimentos cromossômicos incompatíveis: {chrom}"
            )

        if end > fasta_chrom_len:
            raise ValueError(
                  f"Janela fora dos limites: {chrom}:{start}-{end}"
            )
    
        seq = fasta_handle.fetch(chrom, start, end)

        if len(seq) != target_len:
            raise ValueError(
                  f"Comprimento incorreto da sequência: "
                  f"{chrom}:{start}-{end}"
            )

        X = one_hot_encode(seq)
        seq_mask = get_sequence_validity_mask(seq)

        raw_signal = np.asarray(
            bw_handle.values(chrom, start, end),
            dtype=np.float32
        )

        if raw_signal.shape != (target_len,):
            raise ValueError(
                f"Comprimento incorreto do sinal: "
                f"{chrom}:{start}-{end}"
            )
        
        if np.isinf(raw_signal).any():
            raise ValueError("Sinal contém valores infinitos.")
        
        valid_signal = np.isfinite(raw_signal)
        
        if np.any(raw_signal[valid_signal] < 0):
            raise ValueError("Sinal contém valores negativos.")
        
        cov_mask = valid_signal.astype(np.float32)
        
        y = np.where(
            valid_signal,
            raw_signal,
            0.0
        ).astype(np.float32)
        
        y = y / self.scale_factor
        
        y_mask = seq_mask * cov_mask
        
        if not np.isfinite(y).all():
            raise ValueError("Sinal normalizado inválido.")
        
        if y_mask.sum() == 0:
            raise ValueError(
                f"Janela sem posições válidas: "
                f"{chrom}:{start}-{end}"
            )

        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(y_mask, dtype=torch.float32),
        )
