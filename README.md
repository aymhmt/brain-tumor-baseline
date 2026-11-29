# MRI Beyin Tümörü Sınıflandırması

PyTorch tabanlı bir araştırma/öğrenme projesi. `tumor.py`, MRI görüntülerini ön işleyip sınıflandırma modellerini eğitmek ve değerlendirmek için tek dosyalı bir pipeline içerir. Ön işleme ve veri artırma örnek görselleri README ile aynı dizindedir.

> Bu proje eğitim ve araştırma amaçlıdır; klinik tanı aracı değildir.

## Gereksinimler

- Python 3.8 veya üzeri
- Eğitim için PyTorch'un desteklediği bir ortam; CUDA uyumlu GPU önerilir ancak zorunlu değildir

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri kümesi

Veri kümesini kendiniz edinip aşağıdaki gibi düzenleyin. Görüntüleri veya model ağırlıklarını bu depoya eklemeyin; veri kümesinin lisans ve kullanım koşullarını kaynağında kontrol edin.

```text
archive/
├── training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

`tumor.py` içindeki `Config.TRAIN_PATH` ve `Config.TEST_PATH` varsayılanları Google Drive'a özgü yollardır. Kendi makinenizdeki `archive/training` ve `archive/testing` dizinlerine göre bu değerleri güncelleyin.

## Çalıştırma

```bash
python tumor.py
```

Kod; veri kümesini yükler, ön işleme ve artırma uygular, tanımlı modelleri eğitir ve değerlendirme çıktıları üretir. Eğitim süresi donanıma/veri boyutuna göre değişir. Tekrarlanabilir sonuçlar için veri kümesi sürümünü, donanımı ve kullanılan parametreleri not edin.

## Dosyalar

- `tumor.py`: yapılandırma, ön işleme, veri kümesi, model eğitimi ve değerlendirme
- `on-isleme.png`, `veri-arttirma.png`: örnek görselleştirmeler
- `requirements.txt`: Python bağımlılıkları

Bu depoda lisans dosyası bulunmuyor; yeniden kullanım için lisans ekleyin ve veri/görsel haklarını doğrulayın.
