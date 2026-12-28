# Transformers-in-Action
Chapter-by-chapter study notes, theory summaries, and runnable Python/PyTorch code reproductions from "Transformers in Action"

# Transformers in Action

Catatan belajar, ringkasan teori, dan reproduksi kode Python/PyTorch (beserta visualisasi `matplotlib`) berdasarkan buku ***Transformers in Action*** karya **Nicole Königstein** (*Manning Publications, 2026*).

## Daftar Materi / Notebook

| Chapter | Topik | Notebook |
| :--- | :--- | :--- |
| **Chapter 5** | Preference Alignment (SFT, RLHF, DPO) & Retrieval-Augmented Generation (RAG, Hybrid Search / RRF) | [`Chapter 05.ipynb`](./Chapter%2005.ipynb) |

> *Repositori ini akan diperbarui secara bertahap seiring penambahan chapter berikutnya.*

## Highlight Chapter 5: Preference Alignment & RAG

Notebook `Chapter 05.ipynb` mencakup **8 demo kode yang bisa dijalankan langsung**:
1. **Overlapping Document Chunker** untuk pemotongan teks pada pipeline RAG.
2. **Cosine Similarity Vector Retriever** + visualisasi bar plot skor kemiripan.
3. **Grounded RAG Prompt Builder** dengan aturan sitasi dan *safe abstention*.
4. **Hybrid Search dengan Reciprocal Rank Fusion (RRF)** untuk menggabungkan *dense* dan *sparse* (BM25) ranking.
5. **Direct Preference Optimization (DPO) Loss** menggunakan PyTorch.
6. **Kurva DPO Loss** terhadap *preference margin* dan nilai $\beta$.
7. **Pairwise Reward Model Loss (Bradley-Terry)** beserta akurasi *pairwise*.
8. **Evaluasi Retrieval RAG** menggunakan metrik `Recall@k` dan `MRR`.

## Persyaratan & Cara Menjalankan
**Lingkungan:**
- Python 3.13
- `torch` (PyTorch)
- `numpy`
- `matplotlib`
- Jupyter Notebook / VS Code

**Instalasi dependensi:**
```bash
pip install torch numpy matplotlib jupyter
```

**Menjalankan notebook:**
```bash
git clone https://github.com/dheaawrdhani/Transformers-in-Action.git
cd Transformers-in-Action
jupyter notebook
```

## Referensi
- Nicole Königstein, *Transformers in Action*, Manning Publications, 2026.

## Author
- **Dhea Kusuma Wardhani** 


