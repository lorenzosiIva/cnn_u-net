import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import GenomicDataset, apply_reverse_complement_batch, load_scale_factor
from models import GenomicRegulation, PoissonLoss, predict_variant_effect

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Dispositivo de execução: {device}")


def compute_metrics(preds, targets, mask):

    valid = mask > 0.5
    if valid.sum() <= 1:
        return 0.0, 0.0, 0.0

    p_val = preds[valid]
    t_val = targets[valid]

    mse = torch.mean((p_val - t_val) ** 2).item()
    mae = torch.mean(torch.abs(p_val - t_val)).item()

    pred_log = torch.log1p(p_val)
    target_log = torch.log1p(t_val)
    pearson_matrix = torch.corrcoef(torch.stack([pred_log, target_log]))
    pearson_r = pearson_matrix[0, 1].item()
    pearson_r = 0.0 if np.isnan(pearson_r) else pearson_r

    return pearson_r, mse, mae


def prepare_splits(df_coords):

    required_columns = {
        "chrom", "start", "end", "region_type", "split"
    }

    missing = required_columns - set(df_coords.columns)

    if missing:
        raise ValueError(
            f"Colunas ausentes no CSV: {missing}"
        )

    required_splits = {
        "train", "val", "test", "external_test"
    }

    observed_splits = set(df_coords["split"].unique())

    if observed_splits != required_splits:
        raise ValueError(
            f"Splits incorretos. Encontrados: {observed_splits}"
        )

    expected_chromosomes = {
        "external_test": {"chr1", "chr8", "chr9"},
        "test": {"chr2", "chr11"},
        "val": {"chr3", "chr12"},
        "train": {
            "chr4", "chr5", "chr6", "chr7", "chr10",
            "chr13", "chr14", "chr15", "chr16",
            "chr17", "chr18", "chr19"
        }
    }

    for split, expected in expected_chromosomes.items():

        observed = set(
            df_coords.loc[
                df_coords["split"] == split, "chrom"
            ].unique()
        )

        if not observed.issubset(expected):
            raise ValueError(
                f"Cromossomos inesperados em {split}: "
                f"{observed - expected}"
            )

    chromosome_splits = df_coords.groupby("chrom")["split"].nunique()

    if (chromosome_splits > 1).any():
        raise ValueError(
            "Existe cromossomo compartilhado entre conjuntos."
        )

    if not (df_coords["end"] - df_coords["start"]).eq(10000).all():
        raise ValueError("Existem janelas com tamanho diferente de 10 kb.")

    if df_coords.duplicated(["chrom", "start", "end"]).any():
        raise ValueError("Existem janelas duplicadas.")

    print("[OK] Divisão cromossômica validada.")
    print("[OK] Nenhuma divisão aleatória será realizada.")

    return df_coords


def load_split_coordinates(df_coords, split_name):
    cols = ["chrom", "start", "end"]
    if "fasta_path" in df_coords.columns and "bigwig_path" in df_coords.columns:
        cols += ["fasta_path", "bigwig_path"]
    return df_coords[df_coords["split"] == split_name][cols].values


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n_samples = 0.0, 0

    for X, y, y_mask in loader:
        X, y, y_mask = X.to(device), y.to(device), y_mask.to(device)

        if torch.rand(1).item() > 0.5:
            X = apply_reverse_complement_batch(X)
            y = torch.flip(y, dims=[1])
            y_mask = torch.flip(y_mask, dims=[1])

        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y, y_mask)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        n_samples += X.size(0)

    return total_loss / max(n_samples, 1)


def evaluate_model(model, loader, criterion, device, use_rc_ensemble=True):
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_targets, all_masks = [], [], []

    with torch.no_grad():
        for X, y, y_mask in loader:
            X, y, y_mask = X.to(device), y.to(device), y_mask.to(device)

            if use_rc_ensemble and hasattr(model, 'predict_rc_ensemble'):
                pred = model.predict_rc_ensemble(X)
            else:
                pred = model(X)

            loss = criterion(pred, y, y_mask)
            total_loss += loss.item() * X.size(0)
            n_samples += X.size(0)

            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())
            all_masks.append(y_mask.cpu())

    mean_loss = total_loss / max(n_samples, 1)
    flat_preds = torch.cat(all_preds)
    flat_targets = torch.cat(all_targets)
    flat_masks = torch.cat(all_masks)

    pearson_r, mse, mae = compute_metrics(flat_preds, flat_targets, flat_masks)
    return mean_loss, pearson_r, mse, mae, flat_preds, flat_targets, flat_masks


def demonstrate_ism_variant_scoring(model, sample_batch, device, window_size=10000):
    print("\n--- ISM - In Silico Mutagenesis ---")

    X_sample, _, _ = sample_batch
    ref_seq = X_sample[0]

    valid_positions = torch.where(
        ref_seq.sum(dim=0) == 1
    )[0]

    if valid_positions.numel() == 0:
        print("[AVISO] Nenhuma base válida para ISM.")
        return

    center = window_size // 2

    nearest = torch.argmin(
        torch.abs(valid_positions - center)
    )

    mut_pos = int(valid_positions[nearest].item())

    ref_idx = int(ref_seq[:, mut_pos].argmax().item())

    ref_base = "ACGT"[ref_idx]
    alt_base = "ACGT"[(ref_idx + 1) % 4]

    ism_result = predict_variant_effect(
        model=model,
        ref_onehot=ref_seq,
        mut_position=mut_pos,
        alt_base=alt_base,
        device=device
    )

    print(f"Posição mutada (índice): {mut_pos}")
    print(f"Substituição: {ref_base} -> {alt_base}")
    print(f"Sinal Total Predito (Ref): {ism_result['total_ref_signal']:.4f}")
    print(f"Sinal Total Predito (Alt): {ism_result['total_alt_signal']:.4f}")
    print(f"Log2 Fold Change: {ism_result['log2_fold_change']:.4f}")
    print(f"Delta Máximo Local: {ism_result['max_abs_delta']:.4f}")
    print("------------------------------------------------------------------------")

def main():
    csv_path = "data/coordenadas_genomicas.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Arquivo não encontrado.")

    df_coords = prepare_splits(pd.read_csv(csv_path))

    coords_train = load_split_coordinates(df_coords, "train")
    coords_val = load_split_coordinates(df_coords, "val")
    coords_test = load_split_coordinates(df_coords, "test")

    fasta_file = "data/genome/mm10.fa"
    bigwig_file = "data/encode/dnase_signal.bigWig"
    scale_factor = load_scale_factor("data/scale_factor.json")
    window_size = 10000  # Janela inicial de 10 kb (10.000 pb)

    train_dataset = GenomicDataset(fasta_file, bigwig_file, coords_train, scale_factor=scale_factor, window_size=window_size)
    val_dataset = GenomicDataset(fasta_file, bigwig_file, coords_val, scale_factor=scale_factor, window_size=window_size)
    test_dataset = GenomicDataset(fasta_file, bigwig_file, coords_test, scale_factor=scale_factor, window_size=window_size)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    N_REPLICAS = 5
    replica_val_preds, replica_test_preds = [], []
    val_targets_ref = test_targets_ref = None
    last_trained_model = None

    for replica_idx in range(N_REPLICAS):
        print(f"\n===== Réplica {replica_idx + 1}/{N_REPLICAS} =====")
        torch.manual_seed(replica_idx)

        model = GenomicRegulation(
            in_channels=4,
            dropout_rate=0.4,
            use_transformer=True,
            n_transformer_layers=2,
            n_attention_heads=8
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = PoissonLoss()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-5)

        best_r = -1.0
        no_improve = 0
        ckpt_path = f"checkpoint_replica_{replica_idx + 1}.pt"

        for epoch in range(100):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_r, val_mse, _, _, _, _ = evaluate_model(
                model, val_loader, criterion, device, use_rc_ensemble=False
            )
            scheduler.step()

            print(
                f"Época [{epoch + 1:02d}] -> "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val MSE: {val_mse:.4f} | "
                f"Val Pearson R: {val_r:.4f}"
            )

            if val_r > best_r:
                best_r = val_r
                torch.save(model.state_dict(), ckpt_path)
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= 15:
                print(f"[Early Stopping] Época {epoch + 1}. Melhor Pearson R = {best_r:.4f}")
                break

        model.load_state_dict(torch.load(ckpt_path, weights_only=True))

        _, _, _, _, val_preds_best, val_targets, val_masks = evaluate_model(
            model, val_loader, criterion, device, use_rc_ensemble=True
        )
        _, _, _, _, test_preds_best, test_targets, test_masks = evaluate_model(
            model, test_loader, criterion, device, use_rc_ensemble=True
        )

        replica_val_preds.append(val_preds_best)
        replica_test_preds.append(test_preds_best)

        if val_targets_ref is None:
            val_targets_ref, val_masks_ref = val_targets, val_masks
        if test_targets_ref is None:
            test_targets_ref, test_masks_ref = test_targets, test_masks

        last_trained_model = model

    ensemble_val_pred = torch.stack(replica_val_preds, dim=0).mean(dim=0)
    ensemble_test_pred = torch.stack(replica_test_preds, dim=0).mean(dim=0)

    val_r, val_mse, val_mae = compute_metrics(ensemble_val_pred, val_targets_ref, val_masks_ref)
    test_r, test_mse, test_mae = compute_metrics(ensemble_test_pred, test_targets_ref, test_masks_ref)

    print("\n===== Resultados Finais do Ensemble (Média das 5 Réplicas + RC-Ensemble) =====")
    print(f"Validação -> Pearson R: {val_r:.4f} | MSE: {val_mse:.4f} | MAE: {val_mae:.4f}")
    print(f"Teste     -> Pearson R: {test_r:.4f} | MSE: {test_mse:.4f} | MAE: {test_mae:.4f}")

    if last_trained_model is not None:
        sample_batch = next(iter(test_loader))
        demonstrate_ism_variant_scoring(last_trained_model, sample_batch, device, window_size=window_size)


if __name__ == "__main__":
    main()
