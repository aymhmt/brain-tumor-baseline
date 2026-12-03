# BraTS Beyin Tümörü Segmentasyonu

Proje, 3B ve çoklu modaliteli MRI üzerinde tek bir **nnU-Net v2 3D full-resolution** modeli eğitir. Aynı model tümör alt-bölgelerini voksel düzeyinde segmentler; tahmin maskesinden üretilen vaka özeti de her bölgenin varlığını ve hacmini sınıflandırılmış sonuç olarak verir.

## Çıktı sınıfları

| Model etiketi | BraTS etiketi | Bölge |
|---|---:|---|
| `NCR_NET` | 1 | Nekrotik / kontrastlanmayan tümör çekirdeği |
| `ED` | 2 | Tümör çevresi ödem |
| `ET` | 4 | Kontrastlanan tümör |

Bu veri kümesi glioma üzerine odaklıdır; glioma/meningioma/pituitary histoloji sınıflandırması yapmaz. Önceki JPEG sınıflandırma verisi mevcutsa bu 3B akışta kullanılmaz.

## Veri kümesini edinme

BraTS verisine erişim kayıt ve veri kullanım koşullarına tabidir. Eğitim için **etiketli BraTS** verisini yetkili kaynaktan indirip arşivden çıkarın:

- [BraTS 2020 resmi veri sayfası ve kayıt](https://www.med.upenn.edu/cbica/brats2020/data.html)
- Veri; T1, T1ce, T2, FLAIR ve uzman anotasyonlu `seg` NIfTI hacimlerini içerir. BraTS verisini kullanırken resmi sayfadaki yayın atıflarını ve kullanım koşullarını izleyin.

Beklenen örnek klasör yapısı:

```text
BraTS2020_TrainingData/
└── BraTS20_Training_001/
    ├── BraTS20_Training_001_t1.nii
    ├── BraTS20_Training_001_t1ce.nii
    ├── BraTS20_Training_001_t2.nii
    ├── BraTS20_Training_001_flair.nii
    └── BraTS20_Training_001_seg.nii
```

`.nii` ve `.nii.gz` girişleri desteklenir; nnU-Net çıktısı `.nii.gz` olarak hazırlanır. `--source-dir` olarak vaka klasörlerinin doğrudan bulunduğu dizini verin. Ham MRI verileri depoya eklenmez.

## Kurulum

Python 3.10–3.12 önerilir. Apple Silicon Mac'te PyTorch MPS'yi, desteklenen NVIDIA sistemlerinde CUDA'yı kullanabilir; yoksa CPU'ya düşer. Büyük BraTS eğitimi için GPU önerilir.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tam nnU-Net eğitimi GPU, RAM ve disk alanı gerektirir. İlk planlama ve ön işleme adımı veri boyutuna göre uzun sürebilir. Hızlı CPU demosu için aşağıdaki [Mac hızlı demo](#mac-icin-hizli-demo-egitimi) bölümüne bakın.

Kurulumu ve CLI komutlarını doğrulamak için:

```bash
python app.py --help
python -m unittest discover -s tests -v
```

## Proje yapısı

```text
app.py                  CLI giriş noktası
brats_pipeline.py       Veri hazırlama, nnU-Net eğitim ve tahmin akışı
quick_demo.py            Süre sınırlı 2B demo eğitim ve tahmini
tests/                   Birim testleri
```

MRI verileri, ön işlenmiş hacimler, model ağırlıkları ve tahmin çıktıları yerel tutulur; `.gitignore` bu dosyaların Git'e eklenmesini engeller.

## Hazırlama ve eğitim

BraTS etiketindeki `4` değeri nnU-Net sınıfı `3` olarak eşlenir; tahmin maskelerinde bölge anlamları `NCR_NET=1`, `ED=2`, `ET=3` olarak korunur.

`prepare`, eksik/çift dosyaları, 3B olmayan veya boş MRI'ları, NaN/sonsuz değerleri, geometri uyuşmazlıklarını ve geçersiz maske etiketlerini kontrol eder. Sorunlu vakalar sessizce kullanılmaz; dışlanan vakalar ve nedenleri rapora yazılır. Kaynak görüntüler değiştirilmez; yoğunluk normalizasyonunu nnU-Net kendi ön işleme aşamasında yapar.

```bash
python app.py prepare \
  --source-dir /veri/BraTS2020_TrainingData \
  --raw-dir ./nnUNet_raw

python app.py train \
  --raw-dir ./nnUNet_raw \
  --preprocessed-dir ./nnUNet_preprocessed \
  --results-dir ./nnUNet_results \
  --fold 0
```

Hazırlama sonrasında `nnUNet_raw/Dataset501_BraTSRegions/reports/` altında:

- `dataset_overview.png`: kabul/ret edilen vaka sayıları, etiket voksel dağılımı ve tümör bölgesi bulunan vaka sayıları.
- `data_quality_report.json`: kalite kontrol sonuçları, dışlama nedenleri ve etiket istatistikleri.
- `ground_truth/`: her kabul edilen vakanın gerçek maskesini FLAIR kesiti üzerinde gösteren PNG.
- `augmentation_preview.png`: aynı geometrik dönüşümün görüntü ve maskeye birlikte uygulandığı örnekler.

Artırma önizlemesi görsel amaçlı 2B kesit örneğidir; eğitimde nnU-Net 3B yamalara kendi çevrimiçi rastgele artırmalarını uygular. Dengeleme için nnU-Net'in ön plan yaması aşırı örneklemesi ve Dice tabanlı kaybı kullanılır; veri kopyalanmaz. Bu yaklaşım arka plan/tümör dengesine yardımcı olur, ancak nadir alt-bölgelerin sayısını eşitlemez. Rapor, sınıf dengesizliğini görünür kılar; sentetik veri üretimi veya bölge başına özel ağırlıklandırma yapılmaz.

Eğitim, `3d_fullres` nnU-Net konfigürasyonunun tek çapraz doğrulama fold'unu çalıştırır. Diğer fold'ları eğitmek için `--fold 1` … `--fold 4` seçin. Varsayılan tahmin komutu yalnızca seçilen fold'u kullanır.

`train` komutu aygıtı otomatik seçer: CUDA, varsa Apple MPS, yoksa CPU. CPU eğitimi çok yavaş olabilir. Gerekirse `--device cpu`, `--device mps` veya `--device cuda` ile aygıtı açıkça seçebilirsiniz.

## Mac için hızlı demo eğitimi

M2 MacBook Air'de CUDA/MPS kullanılamıyorsa aşağıdaki ayrı demo akışı, 24 vakaya kadar seçilmiş veriyle küçük bir 2B U-Net'i 96×96 kesitlerde en fazla 8 dakika eğitir:

```bash
python app.py quick-train \
  --raw-dir ./nnUNet_raw \
  --output-dir ./outputs/quick_demo \
  --time-limit-minutes 8
```

Çıktıda `quick_brats_segmenter.pth`, validation özeti ve `quick_training_curve.png` bulunur. Bu, hızlı çalıştırma ve görsel deneme içindir; tam veriyle eğitilen 3B nnU-Net'in yerini tutmaz ve klinik kullanım için uygun değildir. Hızlı modelle tahmin için önce `prepare-predict` adımını çalıştırın, sonra:

```bash
python app.py quick-predict \
  --input-dir ./input \
  --model-path ./outputs/quick_demo/quick_brats_segmenter.pth \
  --output-dir ./outputs/quick_demo/predictions
```

## Tahmin

İndirilmiş, etiketsiz BraTS vakalarını önce nnU-Net giriş biçimine çevirin:

```bash
python app.py prepare-predict \
  --source-dir /veri/BraTS2020_TestingData \
  --output-dir ./input
```

Bu işlem her vaka için T1/T1ce/T2/FLAIR kanallarını `_0000`…`_0003` son ekleriyle hazırlar. Ardından tahmin edin:

```bash
python app.py predict \
  --input-dir ./input \
  --output-dir ./outputs/brats_predictions \
  --raw-dir ./nnUNet_raw \
  --preprocessed-dir ./nnUNet_preprocessed \
  --results-dir ./nnUNet_results \
  --fold 0
```

Çıktıda nnU-Net'in `.nii.gz` voksel maskesi, her bölgenin varlığını/hacmini içeren `tumor_region_summary.json`, vakaya özel kesit bindirmeleri (`previews/*_overlay.png`) ve vaka başına tümör bölgesi hacimlerini gösteren `segmentation_overview.png` bulunur. Bu 3B model tek bir 2B görüntü dosyasıyla çalışmaz.

## Değerlendirme ve sınırlamalar

nnU-Net kendi planlama, eğitim ve tahmin araçlarını kullanır. Model başarısı, eğitim sırasında ayrılan fold doğrulama sonuçlarıyla değerlendirilmelidir; depoda önceden ölçülmüş başarı iddiası yoktur. Bu yazılım araştırma/eğitim amaçlıdır; klinik tanı veya tedavi kararları için kullanılmamalıdır.

Bu depoda şu anda bir açık kaynak lisansı tanımlı değildir. Yeniden kullanım ve dağıtım koşullarını belirlemek için GitHub'a yayımlamadan önce uygun bir `LICENSE` ekleyin.
