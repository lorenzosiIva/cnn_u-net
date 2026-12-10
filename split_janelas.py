import os
import json
import numpy as np
import pandas as pd
import pysam
import pyBigWig

# 20% (hold-out) e em 50% train, 25% val, 25% test
CHROM_SPLITS_MM10 = {
    "external_test": ["chr1", "chr8", "chr9"],
    "test":          ["chr2", "chr11"],
    "val":           ["chr3", "chr12"],
    "train":         [
        "chr4", "chr5", "chr6", "chr7", "chr10",
        "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19"
    ]
}

SPLIT_LOOKUP = {
    chrom: split
    for split, chroms in CHROM_SPLITS_MM10.items()
    for chrom in chroms
}


import gzip

def load_bed_intervals(bed_path):
    intervals = {}
    if not bed_path or not os.path.exists(bed_path):
        return intervals

    with open(bed_path, "rb") as test_f:
        is_gz = (test_f.read(2) == b"\x1f\x8b")

    opener = gzip.open if is_gz else open
    with opener(bed_path, "rt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            intervals.setdefault(chrom, []).append((start, end))
    return intervals


def overlaps_blacklist(chrom, start, end, blacklist_dict):
    for b_start, b_end in blacklist_dict.get(chrom, []):
        if start < b_end and end > b_start:
            return True
    return False


def compute_train_scale_factor(df_train, bw_path, percentile=99.0, max_samples=2000):
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(df_train), size=min(len(df_train), max_samples), replace=False)
    subset = df_train.iloc[sample_indices]

    bw = pyBigWig.open(bw_path)
    high_vals = []

    for _, row in subset.iterrows():
        vals = np.array(bw.values(row["chrom"], int(row["start"]), int(row["end"])), dtype=np.float32)
        vals = vals[~np.isnan(vals)]
        vals = vals[vals > 0]
        if len(vals) > 0:
            high_vals.append(np.percentile(vals, percentile))

    bw.close()
    scale_factor = float(np.median(high_vals)) if high_vals else 1.0
    return max(scale_factor, 1e-3)


def main():
    fasta_path = "data/genome/mm10.fa"
    bw_path = "data/encode/dnase_signal.bigWig"
    peaks_bed = "data/encode/dnase_peaks.bed"
    blacklist_bed = "data/encode/mm10-blacklist.v2.bed"

    output_csv = "data/coordenadas_genomicas.csv"
    output_scale = "data/scale_factor.json"

    window_size = 10000      
    min_distance = 10000      
    background_ratio = 0.15  

    os.makedirs("data", exist_ok=True)
    peaks = load_bed_intervals(peaks_bed)
    blacklist = load_bed_intervals(blacklist_bed)

    fasta = pysam.FastaFile(fasta_path)
    chrom_lengths = dict(zip(fasta.references, fasta.lengths))
    fasta.close()

    rng = np.random.default_rng(42)
    rows = []

    for chrom, split_name in SPLIT_LOOKUP.items():
        if chrom not in chrom_lengths:
            continue
        chrom_len = chrom_lengths[chrom]
        used_centers = []

        # janelas centralizadas em picos de cromatina aberta
        chrom_peaks = peaks.get(chrom, [])
        rng.shuffle(chrom_peaks)

        for p_start, p_end in chrom_peaks:
            center = (p_start + p_end) // 2
            start = center - window_size // 2
            end = start + window_size

            if start < 0 or end > chrom_len:
                continue
            if overlaps_blacklist(chrom, start, end, blacklist):
                continue
            if any(abs(center - c) < min_distance for c in used_centers):
                continue

            used_centers.append(center)
            rows.append({
                "chrom": chrom,
                "start": start,
                "end": end,
                "region_type": "peak",
                "split": split_name
            })

        # janelas de fundo
        n_bg = int(len(used_centers) * background_ratio)
        attempts = 0
        bg_added = 0
        while bg_added < n_bg and attempts < n_bg * 20:
            attempts += 1
            center = int(rng.integers(window_size, chrom_len - window_size))
            start = center - window_size // 2
            end = start + window_size

            if overlaps_blacklist(chrom, start, end, blacklist):
                continue
            if any(abs(center - c) < window_size for c in used_centers):
                continue

            used_centers.append(center)
            bg_added += 1
            rows.append({
                "chrom": chrom,
                "start": start,
                "end": end,
                "region_type": "background",
                "split": split_name
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)

    scale_factor = compute_train_scale_factor(df[df["split"] == "train"], bw_path)
    with open(output_scale, "w") as f:
        json.dump({
            "scale_factor": scale_factor,
            "method": "median_p99_train_only",
            "window_size": window_size
        }, f, indent=2)

    print(f"[OK] {len(df)} janelas de {window_size} pb salvas em {output_csv}")
    print(df.groupby(["split", "region_type"]).size())
    print(f"[OK] scale_factor = {scale_factor:.4f} salvo em {output_scale}")


if __name__ == "__main__":
    main()
