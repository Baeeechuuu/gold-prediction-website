# Gold Price Prediction Web App

Platform prediksi harga emas berbasis Machine Learning menggunakan Flask dan XGBoost.

## Fitur

- 🧠 Prediksi harga emas menggunakan XGBoost
- 📊 Analisis berdasarkan indikator pasar global (SPX, USO, SLV, EUR/USD)
- 🎨 UI modern dengan HTML, CSS, dan JavaScript
- ⚡ Prediksi real-time
- 📱 Responsive design

## Teknologi

- **Backend:** Flask (Python)
- **Machine Learning:** XGBoost, scikit-learn, pandas, numpy
- **Frontend:** HTML5, CSS3, JavaScript
- **Icons:** Font Awesome

## Instalasi

1. Clone atau download repository ini

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Jalankan aplikasi:
```bash
python app.py
```

4. Buka browser dan akses: `http://localhost:5000`

## Cara Menggunakan

1. **Latih Model**
   - Buka halaman "Prediksi"
   - Klik tombol "Latih Model"
   - Tunggu hingga proses training selesai

2. **Lakukan Prediksi**
   - Masukkan nilai indikator:
     - SPX (S&P 500 Index)
     - USO (United States Oil Fund)
     - SLV (Silver ETF)
     - EUR/USD (Nilai tukar Euro/Dollar)
   - Klik "Prediksi Sekarang"
   - Lihat hasil prediksi

## Struktur Project

```
gold price prediction/
├── app.py                 # Flask application
├── model_training.py      # Model training script
├── gld_price_data.csv    # Dataset
├── requirements.txt       # Python dependencies
├── templates/
│   ├── index.html        # Homepage
│   ├── predict.html      # Prediction page
│   └── about.html        # About page
└── static/
    ├── css/
    │   └── style.css     # Styles
    └── js/
        ├── script.js     # Main JavaScript
        └── predict.js    # Prediction logic
```

## Dataset

Dataset berisi data historis dari 2008 dengan kolom:
- Date
- SPX (S&P 500 Index)
- GLD (Gold Price - target)
- USO (Oil Fund)
- SLV (Silver)
- EUR/USD (Exchange Rate)

## Model

- **Algorithm:** XGBoost Regressor
- **Features:** SPX, USO, SLV, EUR/USD
- **Target:** GLD (Gold Price)
- **Preprocessing:** 
  - Missing value handling
  - Outlier detection
  - Feature correlation analysis
  - MinMaxScaler normalization

## Disclaimer

Prediksi yang dihasilkan adalah untuk tujuan edukasi dan referensi saja. Tidak menjamin pergerakan harga emas yang sebenarnya. Selalu lakukan riset dan konsultasi sebelum membuat keputusan investasi.

## License

MIT License

---

Dibuat dengan ❤️ menggunakan Flask

