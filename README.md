# Analisis Efisiensi Penggunaan Meja pada Coffee Shop Berdasarkan Kapasitas dan Tingkat Okupansi

Repositori ini berisi rangkaian lengkap proyek Ujian Akhir Semester (UAS) mata kuliah **Visualisasi Data** — Program Studi Teknologi Informasi, Universitas Lambung Mangkurat, yang meliputi Exploratory Data Analysis (EDA), pengujian kuantitatif (*Insight Discovery*), aplikasi dashboard interaktif berbasis Streamlit, serta desain poster A3 cetak.

**Penyusun:** Fadhil Syahdama Mahatma Putra (2410817210026)

---

## Ringkasan Proyek

Kapasitas tempat duduk yang tersedia pada sebuah coffee shop tidak selalu mencerminkan pemanfaatan ruang yang efektif. Ketika satu orang menempati meja berkapasitas empat kursi, tiga kursi lainnya tidak dapat digunakan oleh pengunjung lain. Evaluasi operasional yang hanya melihat status meja (*Optimal* atau terisi) cenderung menutupi besarnya kapasitas kursi fisik yang menganggur.

Analisis dalam proyek ini menggunakan **data primer hasil observasi langsung** sebanyak **1.193 observasi**, mencakup **62 meja unik** (`Id_Meja`) di **3 coffee shop** (`Cafe 1815`, `Kopi Kenangan Km. 7`, dan `Kubiek`) pada **41 slot waktu** (`12:30`–`22:30`) dengan total pasokan **4.576 kursi-slot**.

### Ringkasan Metrik Utama (Baseline Global)

| Metrik | Nilai | Keterangan / Denominator |
| :--- | :---: | :--- |
| Total Observasi | **1.193** | `Cafe 1815` (527), `Kopi Kenangan Km. 7` (458), `Kubiek` (208) |
| Meja Unik (`Id_Meja`) | **62** | `Cafe 1815` (27), `Kopi Kenangan Km. 7` (23), `Kubiek` (12) |
| Total Kapasitas Kursi | **4.576** | Total akumulasi kapasitas kursi-slot tersedia |
| Total Pengunjung Teramati | **1.575** | `1.560` kursi terisi efektif + `15` selisih dari `12` observasi *Over crowded* |
| *Weighted Capacity Utilization* | **34,42%** | `SUM(Jumlah_Pengunjung) / SUM(Kapasitas_Meja)` |
| *Mean Occupancy Ratio* | **33,79%** | Rata-rata rasio okupansi per observasi |
| Kursi Tidak Terpakai | **65,91%** | `3.016` dari `4.576` kursi-slot (`54,64%` kosong total, `45,36%` parsial) |
| Proporsi Observasi *Optimal* | **45,68%** | `545` dari `1.193` observasi (`443` di antaranya menyisakan `731` kursi kosong) |
| Meja *Dead Zone* | **7 Meja** | `11,29%` dari 62 meja unik (`Unused + Under estimated = 100%`; 4 meja kosong 100%) |

---

## Empat Temuan Kunci

1. **Kapasitas Tersembunyi pada Meja Terisi Sebagian:** Sebanyak **65,91%** kapasitas (**3.016 kursi-slot**) tidak terpakai, dan **45,36%** di antaranya (**1.368 kursi-slot**) justru berasal dari meja yang sedang ditempati sebagian — termasuk **731 kursi sisa** dari **443 observasi berstatus *Optimal***. Sebanyak **85,25%** observasi mencatat 0–2 pengunjung di tengah dominasi meja 4 kursi (`60,77%`).
2. **Trade-off Ukuran Meja:** Meja **4 kursi** menyumbang **63,37%** pasokan kursi tetapi menyerap **74,98%** pengunjung dengan utilisasi **40,72%** (unggul **+18,43 pp** atas meja 2 kursi dan **+17,47 pp** atas meja 8 kursi). Meja permanen berkapasitas besar (8 kursi) hanya mencapai utilisasi **23,25%**. *(Catatan: meja 5 dan 6 kursi masing-masing hanya terdiri dari 1 meja unik dengan `n = 26`.)*
3. **Asosiasi Ketersediaan Stopkontak:** Meja dengan stopkontak mencatat utilisasi **36,66%** berbanding **23,01%** (**+13,66 pp**) dan konsisten unggul pada analisis berstrata meja 2 kursi (**+6,07 pp**) maupun di ketiga coffee shop (`Cafe 1815` **+10,48 pp**, `Kopi Kenangan Km. 7` **+27,80 pp**, `Kubiek` **+18,14 pp**). Meja tanpa stopkontak kosong pada **60,35%** observasi *(asosiasi observasional, bukan klaim kausalitas murni)*.
4. **Kesenjangan Temporal dan Meja *Dead Zone*:** Utilisasi pada fase Malam Puncak (`20:30`–`22:30`, **48,65%**) mencapai dua kali lipat fase Siang (`12:30`–`15:45`, **24,01%**, selisih **+24,64 pp**), dengan **62,10%** kursi menganggur terjadi sebelum pukul 19:00. Selain itu, terdapat **7 meja *dead zone*** dan **4 meja kosong 100%** sepanjang pengamatan (`M030`, `M031`, `M032`, `M034`).

---

## Pratinjau Visual

### Dashboard Interaktif (Streamlit + Plotly)
![Pratinjau Dashboard Interaktif](assets/dashboard_preview.png)

### Poster Infografis A3 Cetak
![Poster A3 Efisiensi Meja Coffee Shop](assets/poster_a3.png)

---

## Struktur Repositori

```text
├── app.py                      # Aplikasi utama Streamlit Interactive Dashboard
├── requirements.txt            # Daftar dependensi Python
├── README.md                   # Dokumentasi proyek
├── .gitignore                  # Filter file cache, virtual environment, dan file sementara
├── .streamlit/
│   └── config.toml             # Konfigurasi tema Light dan palet warna dashboard
├── data/
│   └── Dataset visdat.csv      # Dataset primer observasi okupansi (1.193 baris, 10 kolom)
├── notebooks/
│   ├── EDA.ipynb               # Exploratory Data Analysis dan audit kualitas data
│   └── Insight_Discovery.ipynb # Pengujian kuantitatif dan validasi 4 temuan kunci
└── assets/
    ├── dashboard_preview.png   # Tangkapan layar dashboard final
    └── poster_a3.png           # Ekspor poster A3 final
```

---

## Normalisasi Data (Single Source of Truth)

Seluruh analisis pada `app.py`, `notebooks/EDA.ipynb`, dan `notebooks/Insight_Discovery.ipynb` membaca `data/Dataset visdat.csv` secara *read-only* dan menerapkan normalisasi yang identik di memori:

- **`Nama_Cafe`**: menyeragamkan nilai `"1815"` menjadi `"Cafe 1815"`.
- **`Ketersediaan_Stopkontak`**: menyeragamkan variasi kapitalisasi (`"TIdak"` → `"Tidak"`) sehingga hanya terdiri dari `"Ada"` (`908`) dan `"Tidak"` (`285`).
- **`Status_Okupansi`**: membersihkan spasi/kapitalisasi ke kategori terurut `["Unused", "Under estimated", "Optimal", "Over crowded"]`.
- **`Jam_Pengamatan`**: mengonversi format float (`12.3`, `19.0`) menjadi string kronologis `HH:MM` (`12:30`–`22:30`, 41 slot waktu) dan mengelompokkannya ke 4 fase waktu.
- **Metrik Turunan**: `Rasio_Hitung = Jumlah_Pengunjung / Kapasitas_Meja` dan `Unused_Capacity = max(Kapasitas_Meja - Jumlah_Pengunjung, 0)`.

---

## Cara Menjalankan Proyek

### 1. Clone Repositori
```bash
git clone https://github.com/Fadhil1123/UAS-VISDAT.git
cd UAS-VISDAT
```

### 2. Buat Virtual Environment dan Pasang Dependensi
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Jalankan Dashboard Interaktif
```bash
streamlit run app.py
```
Dashboard akan terbuka secara lokal di `http://localhost:8501`.

### 4. Menjalankan Notebook Analisis
Buka `notebooks/EDA.ipynb` atau `notebooks/Insight_Discovery.ipynb` menggunakan Jupyter Notebook, JupyterLab, atau VS Code. Kedua notebook membaca dataset melalui path relatif `../data/Dataset visdat.csv`.
