# Folder model

Isi folder ini dengan hasil notebook `tools/ekspor_model_web.ipynb` (extract `model_web.zip` di sini):

```
model/
├── manifest.json
├── seed1_spec.json
└── seed1_weights.npz      (~2 MB, aman di-commit ke GitHub)
```

Selama folder ini belum berisi `manifest.json`, web tetap jalan tapi menampilkan peringatan
"Model belum terpasang" dan tombol periksa nonaktif.
