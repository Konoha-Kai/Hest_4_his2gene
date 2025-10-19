import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from vis_model import HisToGene
from dataset import ViT_HEST
from utils import comp_tsne_km
from predict import model_predict


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def compute_mean_gene_corr(adata_pred, adata_truth) -> float:
    x_pred = np.asarray(adata_pred.X)
    x_true = np.asarray(adata_truth.X)
    if x_pred.shape != x_true.shape:
        raise ValueError(f"Shape mismatch: pred {x_pred.shape} vs true {x_true.shape}")
    num_genes = x_true.shape[1]
    corrs = []
    for g in range(num_genes):
        r, _ = pearsonr(x_pred[:, g], x_true[:, g])
        corrs.append(r)
    return float(np.nanmean(corrs))


def plot_loss_curves(metrics_csv: str, out_png: str) -> None:
    if not os.path.exists(metrics_csv):
        return
    df = pd.read_csv(metrics_csv)
    train_df = df[df['train_loss'].notna()][['epoch', 'train_loss']]
    train_epoch = train_df.groupby('epoch', as_index=False)['train_loss'].mean().rename(columns={'train_loss': 'train_loss_epoch'})
    val_df = df[df['valid_loss'].notna()][['epoch', 'valid_loss']]
    val_epoch = val_df.groupby('epoch', as_index=False)['valid_loss'].mean().rename(columns={'valid_loss': 'valid_loss_epoch'})
    plot_df = pd.merge(train_epoch, val_epoch, on='epoch', how='outer').sort_values('epoch')

    plt.figure(figsize=(6, 4))
    if len(plot_df) > 0:
        if 'train_loss_epoch' in plot_df:
            plt.plot(plot_df['epoch'], plot_df['train_loss_epoch'], label='train_loss', marker='o')
        if 'valid_loss_epoch' in plot_df:
            plt.plot(plot_df['epoch'], plot_df['valid_loss_epoch'], label='valid_loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train/Valid Loss per Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_valid_corr(metrics_csv: str, out_png: str) -> None:
    if not os.path.exists(metrics_csv):
        return
    df = pd.read_csv(metrics_csv)
    if 'valid_corr_mean' not in df.columns:
        return
    corr = df[df['valid_corr_mean'].notna()][['epoch', 'valid_corr_mean']].groupby('epoch', as_index=False)['valid_corr_mean'].mean()
    if len(corr) == 0:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(corr['epoch'], corr['valid_corr_mean'], marker='o', label='valid_corr_mean')
    plt.xlabel('Epoch')
    plt.ylabel('Pearson Correlation (mean)')
    plt.title('Validation Correlation per Epoch')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def best_valid_corr_from_metrics(metrics_csv: str):
    if not os.path.exists(metrics_csv):
        return None, None
    df = pd.read_csv(metrics_csv)
    if 'valid_corr_mean' not in df.columns or 'epoch' not in df.columns:
        return None, None
    dfv = df[df['valid_corr_mean'].notna()][['epoch', 'valid_corr_mean']]
    if len(dfv) == 0:
        return None, None
    by_epoch = dfv.groupby('epoch', as_index=False)['valid_corr_mean'].mean()
    if len(by_epoch) == 0:
        return None, None
    idx = by_epoch['valid_corr_mean'].idxmax()
    best_epoch = int(by_epoch.loc[idx, 'epoch'])
    best_value = float(by_epoch.loc[idx, 'valid_corr_mean'])
    return best_epoch, best_value


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    tag = '-htg_hest_auto_ngenes_32_cv'

    ensure_dir('model')
    ensure_dir('log')

    all_results = []

    for fold in range(36):
        # Datasets
        train_dataset = ViT_HEST(train=True, fold=fold)
        val_dataset = ViT_HEST(train=False, fold=fold, val=True)
        train_loader = DataLoader(train_dataset, batch_size=1, num_workers=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=1, num_workers=4, shuffle=False)

        # Infer n_genes from validation sample
        sample_patches, sample_positions, sample_exps = val_dataset[0]
        n_genes = sample_exps.shape[1]

        # Model and logger
        model = HisToGene(n_layers=8, n_genes=n_genes, learning_rate=5e-4)
        logger = CSVLogger(save_dir='logs', name=f'htg{tag}_fold{fold}', version=f'fold{fold}')

        trainer = pl.Trainer(
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=[0] if torch.cuda.is_available() else None,
            max_epochs=60,
            logger=logger,
            log_every_n_steps=1,
            enable_checkpointing=False,
        )
        trainer.fit(model, train_loader, val_loader)

        ckpt_path = os.path.join('model', f'last_train_{tag}_{fold}.ckpt')
        trainer.save_checkpoint(ckpt_path)

        # Make and save training curves
        metrics_dir = os.path.join('logs', f'htg{tag}_fold{fold}', f'fold{fold}')
        metrics_csv = os.path.join(metrics_dir, 'metrics.csv')
        plot_loss_curves(metrics_csv, os.path.join(metrics_dir, 'loss_curves.png'))
        plot_valid_corr(metrics_csv, os.path.join(metrics_dir, 'valid_corr.png'))
        best_epoch, best_valid_corr = best_valid_corr_from_metrics(metrics_csv)

        # Test prediction on test set (non-val), compute correlation, save visuals
        test_dataset = ViT_HEST(train=False, fold=fold)
        test_loader = DataLoader(test_dataset, batch_size=1, num_workers=4, shuffle=False)

        model = HisToGene.load_from_checkpoint(ckpt_path, n_layers=8, n_genes=n_genes, learning_rate=1e-5)
        adata_pred, adata_truth = model_predict(model, test_loader, attention=False, device=device)

        # Spatial clustering visualization
        adata_vis = comp_tsne_km(adata_pred.copy(), 4)
        plt.figure(figsize=(6, 6))
        import scanpy as sc
        sc.pl.spatial(adata_vis, img=None, color='kmeans', spot_size=112, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(metrics_dir, 'spatial_kmeans.png'), dpi=200)
        plt.close()

        # Pearson mean correlation across genes
        test_corr_mean = compute_mean_gene_corr(adata_pred, adata_truth)

        # Persist fold result
        fold_result = {
            'fold': fold,
            'ckpt_path': ckpt_path,
            'metrics_csv': metrics_csv,
            'test_corr_mean': test_corr_mean,
            'best_valid_corr': best_valid_corr,
            'best_epoch': best_epoch,
        }
        all_results.append(fold_result)

        # Save per-fold JSON
        with open(os.path.join(metrics_dir, 'test_result.json'), 'w') as f:
            json.dump(fold_result, f, indent=2)

    # Save summary CSV
    summary_csv = os.path.join('log', 'folder_test_summary.csv')
    ensure_dir(os.path.dirname(summary_csv))
    pd.DataFrame(all_results).to_csv(summary_csv, index=False)


if __name__ == '__main__':
    main()
