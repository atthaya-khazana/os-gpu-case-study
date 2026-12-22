# Analisis Eksekusi Konkuren dan Paralel untuk Inferensi AI pada GPU

Tugas Assignment of Learning (AOL) mata kuliah Operating System, BINUS University.

| | |
| --- | --- |
| Mata kuliah | Operating System (COMP6716031), kelas LB75 |
| Dosen | Dr. Abdul Haris Rangkuti, S.Kom., M.M., M.Si. |
| Anggota | Atthaya Khazana (2802466392) |
| | Balqis Keyla Ghassani (2802535603) |
| | Zahra Pinggala Khairunnisa (2802460590) |

## Deskripsi

Program membandingkan beberapa strategi eksekusi inferensi ResNet-18 (PyTorch) pada data uji CIFAR-10, lalu mengukur waktu eksekusi dan pemakaian VRAM. Tujuannya melihat bagaimana penjadwalan, sinkronisasi, dan manajemen memori pada sistem operasi memengaruhi beban kerja AI di satu GPU.

| Strategi | Mekanisme |
| --- | --- |
| Sekuensial (GPU dan CPU) | Satu task demi satu task, sebagai pembanding |
| Konkuren (thread) | 3 worker, priority queue, semaphore (2 slot GPU), dan lock untuk hasil |
| Konkuren teroptimasi | Thread ditambah mixed precision dan deteksi input duplikat dengan hash |
| Konkuren sadar VRAM | Task baru berjalan jika perkiraan memorinya masih dalam anggaran 504 MB (Condition) |
| Paralel (multiproses) | 3 proses dengan metode spawn, di GPU dan di CPU |

## Beban kerja

Terdapat 8 task, masing-masing berisi 256 gambar, dengan prioritas 0 sampai 2 (angka kecil dikerjakan lebih dulu).

- Task 5: input duplikat dari task 1, untuk menguji penghindaran komputasi ulang.
- Task 6: input rusak (NaN), ditandai `gagal` tanpa menghentikan worker.
- Task 7: OOM yang disimulasikan, dipulihkan dengan melepas cache dan memperkecil batch.

Kejadian OOM adalah simulasi, bukan kehabisan VRAM sungguhan. Pada pengujian CPU, mekanisme yang sama tetap simulasi dan tidak menguji kehabisan RAM.

## Lingkungan pengujian

- Google Colab dengan GPU NVIDIA Tesla T4 (15 GB)
- 2 core CPU
- Python 3 dengan PyTorch dan torchvision (sudah tersedia di Colab)
- Dataset CIFAR-10 dan bobot ResNet-18 diunduh otomatis saat pertama kali dijalankan

## Struktur repositori

```
os_gpu_case_study.py   kode utama
hasil.csv              hasil mentah (3 percobaan per strategi)
nvidia-smi.png         tangkapan layar spesifikasi GPU
README.md              dokumen ini
```

## Cara menjalankan (Google Colab)

1. Pilih Runtime > Change runtime type > GPU, lalu Save.
2. Upload `os_gpu_case_study.py` lewat ikon folder di sisi kiri.
3. Jalankan tiap bagian pada sel terpisah:

```
!python -u os_gpu_case_study.py gpu
!python -u os_gpu_case_study.py sadar
!python -u os_gpu_case_study.py paralel
!python -u os_gpu_case_study.py cpu
```

Hasil ditambahkan ke `hasil.csv` setelah tiap strategi selesai. Ulangi tiap perintah 3 kali, lalu hitung rata-ratanya:

```python
import pandas as pd
df = pd.read_csv("hasil.csv")
df.groupby("strategi", sort=False).mean().round(2)
```

Untuk melihat spesifikasi GPU, jalankan `!nvidia-smi` pada sel Colab.

## Hasil (rata-rata 3 percobaan)

| Strategi | Waktu (s) | VRAM tensor (MB) | VRAM device (MB) |
| --- | --- | --- | --- |
| Sekuensial GPU | 1,02 | 357 | 635 |
| Thread GPU | 0,90 | 509 | 695 |
| Thread teroptimasi | 0,48 | 331 | 530 |
| Sadar VRAM | 0,60 | 457 | 584 |
| Multiproses GPU | 11,82 | tidak diukur | 1433 |
| Sekuensial CPU | 28,72 | - | - |
| Multiproses CPU | 36,30 | - | - |

## Kolom hasil

| Kolom | Arti |
| --- | --- |
| `strategi` | Nama strategi yang diuji |
| `waktu_s` | Waktu eksekusi total strategi (detik) |
| `vram_tensor_mb` | Puncak alokasi tensor PyTorch di proses utama |
| `vram_device_mb` | Puncak memori seluruh GPU menurut `nvidia-smi` |
| `gagal` | Jumlah task gagal (1 = input rusak yang disengaja) |

## Catatan dan keterbatasan

- GPU diberi pemanasan sebelum diukur. Pada multiproses, waktu pembuatan proses dan pemuatan model ikut terhitung.
- `vram_tensor_mb` kosong untuk multiproses karena alokasi terjadi di proses worker, sedangkan statistik alokasi PyTorch hanya dapat dibaca dari proses yang bersangkutan.
- `nvidia-smi` dicuplik tiap 0,1 detik, sehingga puncak singkat dapat terlewat.
- Strategi sadar VRAM memakai ukuran batch campuran dan waktunya mencakup pengukuran awal kebutuhan memori, sehingga tidak sepenuhnya setara dengan strategi lain.
- Penurunan VRAM pada versi teroptimasi berasal dari mixed precision dan deduplikasi sekaligus, sehingga kontribusi masing-masing belum dapat dipisahkan.
- Anggaran VRAM berupa perkiraan, bukan batas yang dijamin CUDA.
- Beban kerja kecil dan hanya diulang 3 kali, sehingga hasilnya peka terhadap variasi sistem.

## Penggunaan AI

Kode, diagram, dan draf laporan dibuat dengan bantuan AI generatif sebagaimana dicantumkan pada formulir deklarasi AI. Eksperimen dijalankan oleh anggota kelompok di Google Colab.
