# Sistem Deteksi Keaslian Bukti Bayar QRIS Berbasis CNN dan ELA

> **Versi yang dipublikasikan: `site/`** — situs statis yang menjalankan seluruh pemrosesan di browser
> (ELA dengan Pillow via Pyodide, CNN dengan ONNX Runtime Web). Bisa di-hosting di hosting PHP biasa.
> Folder `app/` adalah versi server Flask (ELA identik bit-per-bit dengan notebook) untuk hosting yang mendukung Python.
>
> Membangun ulang model browser: `python tools/build_onnx.py model site/model/model.onnx`.

Web prototype untuk penelitian *Peak-Preserving Error Level Analysis with a Compact CNN for QRIS
Payment Proof Forgery Detection*. Pengguna mengunggah screenshot bukti bayar, sistem mengembalikan
label **ASLI/PALSU**, tingkat keyakinan, peta ELA, dan overlay Grad-CAM.

- **Preprocessing identik notebook penelitian**: ELA q = 75, gain 3, max filter k × k lalu nearest neighbour ke 512 × 256.
- **Tanpa TensorFlow di server.** CNN dijalankan dengan numpy dari bobot hasil ekspor (BatchNorm dilebur ke konvolusi).
  Selisih probabilitas terhadap Keras ~1e-7 dan Grad-CAM identik dengan `GradientTape` (diuji di notebook ekspor).
  Dependensi cuma Flask, numpy, Pillow, jadi aman untuk shared hosting.
- **Privasi.** Gambar hanya diproses di memori. Riwayat disimpan di `localStorage` browser pengguna, bukan di server.

```
deteksi-qris-web/
├── app/
│   ├── engine.py          # ELA, peak-preserving resize, CNN numpy, Grad-CAM
│   ├── visual.py          # pratinjau, tampilan ELA, overlay Grad-CAM
│   ├── __init__.py        # Flask: /, /cara-kerja, /api/predict, /healthz
│   ├── templates/         # base, index, cara_kerja
│   └── static/            # css, js, logo
├── model/                 # diisi hasil ekspor (manifest.json + seed*_*.{json,npz})
├── tools/
│   ├── ekspor_model_web.ipynb   # jalankan di Colab: .keras -> paket web + uji paritas
│   └── export_keras.py          # konverter yang dipakai notebook di atas
├── tests/test_app.py
├── wsgi.py                # entry point gunicorn / lokal (Render)
├── passenger_wsgi.py      # entry point cPanel (qween.my.id)
├── render.yaml
└── requirements.txt
```

## 1. Model

Folder `model/` sudah berisi model **seed 1 dari run 1 naskah** (`results_run1_naskah`, τ* = 0,769), sudah diuji paritas dengan Keras.
Langkah di bawah hanya perlu kalau mau mengganti model (misalnya ensemble 3 seed).

### Mengganti model (di Colab)

1. Upload folder `deteksi-qris-web` ke Google Drive (`MyDrive/deteksi-qris-web`).
2. Buka `tools/ekspor_model_web.ipynb` di Colab, sesuaikan path di **Blok 2**:
   `RESULTS_DIR` = folder berisi `model_relu_seed*.keras` + `model_thresholds.json` (run 1), `TEST_DIR` = folder TEST.
3. Run all. Pastikan:
   - **Blok 5** mencetak `PARITAS OK: web = Keras`.
   - **Blok 6** menghasilkan akurasi yang sama dengan seed tersebut di hasil run 1.
4. Extract `model_web.zip` ke folder `model/` di repo, lalu commit (total ~2 MB per model).

`SEEDS = [1]` memakai satu model. `SEEDS = [1, 2, 3]` mengaktifkan voting tiga model, masing-masing dengan τ*-nya sendiri
(lebih stabil, tapi waktu proses ×3).

## 2. Jalankan lokal

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python wsgi.py                                         # buka http://localhost:5000
pytest -q                                              # tes otomatis
```

## 3. Deploy ke Render

1. Push repo ke GitHub (folder `model/` ikut ter-commit).
2. Render → **New → Blueprint** → pilih repo. `render.yaml` sudah mengatur build, start command, Python 3.11, dan health check.
3. Setelah status *Live*, buka `https://<nama-service>.onrender.com/healthz` → harus `"ready": true`.

Free tier tidur setelah 15 menit idle. Request pertama setelah tidur butuh ±30–60 detik. Buka web beberapa menit
sebelum demo/seminar.

## 4. Deploy ke qween.my.id (cPanel)

**Cek dulu:** login cPanel, cari menu **Setup Python App** (bagian *Software*). Kalau tidak ada, paket hostingmu
hanya PHP. Pakai jalur B.

### Jalur A — hosting mendukung Python App

1. **File Manager** → upload zip repo ke home (mis. `/home/<user>/deteksi-qris-web`) → Extract.
2. **Setup Python App → Create Application**:
   | Field | Isi |
   |---|---|
   | Python version | 3.11 (atau versi tertinggi yang tersedia, minimal 3.9) |
   | Application root | `deteksi-qris-web` |
   | Application URL | `qween.my.id` + path, mis. `/cek-qris` (atau pilih subdomain `qris.qween.my.id`) |
   | Application startup file | `passenger_wsgi.py` |
   | Application Entry point | `application` |
3. Klik **Create**. Di bagian *Configuration files* isi `requirements.txt` → **Run Pip Install**.
4. Klik **Restart**, lalu buka `https://qween.my.id/cek-qris/healthz`.

App aman dipasang di sub-path: semua URL dibangun dengan `url_for`, jadi `/cek-qris/static/...` dan
`/cek-qris/api/predict` otomatis benar.

Kalau error: buka `stderr.log` di folder app. Penyebab paling umum adalah **memori proses dibatasi** (LVE). Proses app
butuh ±250 MB RAM saat memeriksa satu gambar. Kalau limitnya di bawah itu, pakai jalur B.

### Jalur B — subdomain diarahkan ke Render

1. Render → service → **Settings → Custom Domains → Add** `qris.qween.my.id`.
2. cPanel → **Zone Editor** → tambah record **CNAME**: name `qris`, target `<nama-service>.onrender.com`.
3. Tunggu DNS (biasanya < 1 jam). Render memasang HTTPS otomatis.

## 5. API

`POST /api/predict` (multipart, field `file`, JPG/PNG/WEBP, maks. 10 MB) →

```json
{
  "label": "PALSU", "confidence": 0.71, "agreement": "1/1",
  "models": [{"name": "seed1", "p_tampered": 0.933, "threshold": 0.769, "is_fake": true, "confidence": 0.71, "evidence": 2.63}],
  "image": {"width": 1080, "height": 2400, "format": "JPEG", "kernel": 5},
  "seconds": 0.62, "has_cam": true,
  "views": {"original": "data:image/jpeg;base64,...", "ela": "...", "gradcam": "..."}
}
```

**Tingkat keyakinan** = jarak skor dari ambang yang dinormalkan: PALSU → (P − τ*) / (1 − τ*), ASLI → (τ* − P) / τ*.

## Batasan

Sama dengan naskah: performa turun pada resolusi layar yang tidak ada di data latih, gambar yang sudah dikompres ulang
aplikasi chat bisa menyamarkan jejak ELA, data latih berupa JPEG (PNG/WEBP belum teruji), dan hasil sistem bukan
pengganti pengecekan mutasi rekening.
