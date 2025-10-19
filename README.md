# Hest_4_his2gene

hest是一个非常庞大好用的py库，里面包含了很多空间转录组数据，我希望通过它来复现his2gene从而使得复现和使得该模型能在更大规模数据集上扩充

## Data preparation

Using hest Download the **HEST** file you need

## Usage

python folder_test.py

## Python Enviornment

Required package:
- PyTorch >= 1.8
- pytorch-lightning >= 1.4
- scanpy >= 1.8

## Parameters
- `n_genes`: int.  
  Amount of genes.
- `patch_size`: int.  
  Width/diameter of the spots.
- `n_layers`: int, default `4`.  
  Number of Transformer blocks.
- `dim`: int.  
  Dimension of the embeddings.
- `learning_rate`: float between `[0, 1]`, default `1e-5`.  
  Learning rate.
- `dropout`: float between `[0, 1]`, default `0.1`.  
  Dropout rate in the Transformer.
- `n_pos`: int, default `64`.  
   Maximum number of the coordinates.

# HisToGene pipeline
See [tutorial.ipynb](tutorial.ipynb)

# References

his2gene模型结构来源

[maxpmx/HisToGene: PyTorch implementation of HisToGene](https://github.com/maxpmx/HisToGene)

原始数据来源

https://github.com/almaan/her2st

HEST数据来源

Jaume, G., Doucet, P., Song, A. H., Lu, M. Y., Almagro-Perez, C., Wagner, S. J., Vaidya, A. J., Chen, R. J., Williamson, D. F. K., Kim, A., & Mahmood, F. HEST-1k: A Dataset for Spatial Transcriptomics and Histology Image Analysis. _Advances in Neural Information Processing Systems_, December 2024.

```
@inproceedings{jaume2024hest,
    author = {Guillaume Jaume and Paul Doucet and Andrew H. Song and Ming Y. Lu and Cristina Almagro-Perez and Sophia J. Wagner and Anurag J. Vaidya and Richard J. Chen and Drew F. K. Williamson and Ahrong Kim and Faisal Mahmood},
    title = {HEST-1k: A Dataset for Spatial Transcriptomics and Histology Image Analysis},
    booktitle = {Advances in Neural Information Processing Systems},
    year = {2024},
    month = dec,
}

```

