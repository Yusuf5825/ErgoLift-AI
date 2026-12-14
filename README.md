# ErgoLift AI

**[Akademik raporu oku · PDF, 16 sayfa](docs/ErgoLift-AI.pdf)** · [Tam metni indir](https://github.com/Yusuf5825/ErgoLift-AI/raw/refs/heads/main/docs/ErgoLift-AI.pdf)

*İnsan-nesne etkileşimi ve zamansal derin öğrenme ile video tabanlı yük kaldırma tekniklerinin tespiti ve sınıflandırılması*
Yusuf Demir · Derin Öğrenme Dersi Dönem Projesi · Aralık 2026

## Araştırma özeti

ErgoLift AI, tek kameradan alınan videoda yük kaldırma anlarını bulur ve hareketleri **Squat**, **Semi-squat** veya **Stoop** olarak sınıflandırır. Sistem, boş elle eğilme ile yük kaldırmayı ayırt etmek için kişinin duruşunu, bilek hareketini ve nesnenin izlediği yolu birlikte değerlendirir.

**151 klipte 12 model varyantı**, beş farklı rastgele başlangıç değeriyle toplam 60 deneyde karşılaştırıldı. Doğrulama sonuçlarına göre seçilen **GRU + Temporal Attention / Angles Only**, dört açı ve dört geçerlilik maskesi kullanıyor. Beş koşuda ortalama macro F1 doğrulamada **%95,82**, testte **%88,41** oldu. En yüksek ortalama test macro F1 değerini **%92,46** ile sade GRU elde etti.

> **23/23 neyi gösteriyor?** Seçilen seed 7 modeli, iki katılımcıya ait 23 test klibinin tamamını doğru sınıflandırdı. Ham videoda kaldırma olaylarını bulma ve nesne etkileşimini doğrulama başarısı bağımsız bir testte henüz ölçülmedi.

[Deney kayıtları](benchmark_data/) · [Araştırma defterleri](research/notebooks/) · [Dosya doğrulama](config/artifacts.json) · [Teknik rapor](REFACTOR_REPORT.md)

## Problem ve katkılar

Yerden bir nesne alma ile boş elle eğilme benzer iskelet hareketleri üretebilir. Bu nedenle sistem hareket adaylarını, eldeki nesne kanıtını ve teknik sınıflandırmasını ayrı kaydeder. Birden fazla kişinin bulunduğu videolarda her iz kendi zaman çizelgesine sahiptir. Kaydedilen pozlar farklı ağlarla karşılaştırılırken algılayıcıların tekrar çalışması gerekmez.

## Mimari

```mermaid
flowchart TD
  V[Video] --> P[YOLO26n veya YOLO26m Pose]
  P --> T[ByteTrack kişi izleri]
  T --> A[Action Detector V3]
  V --> O[YOLO-World V2 ve optik akış]
  T --> R[Dinamik ROI]
  R --> O
  O --> H[HOI V6.1]
  A --> H
  A --> F[Özellikler ve normalizasyon]
  F --> G[GRU ve Temporal Attention]
  H --> M[Motion Lab]
  G --> M
  M --> L[Yerel analiz arşivi]
  L --> B[Model laboratuvarı ve PDF]
```

Yeni uygulama, raporlama, eğitim, değerlendirme, veri işleme ve deney modülleri [src/ergolift](src/ergolift/) altında bulunur. Önceki komutlar için src girişleri korunur. Arşiv anahtarına giren modüller ile model sınıflarının özgün kaynakları eski yerlerindedir. Paket aynı sınıfları içe aktarır. [Eski belgeler](docs/history/) tarihsel bağlam sağlar.

## Veri seti ve ön işleme

V2 için SAFELIFT’in 182 kaydından 86’sı ve proje kapsamında çekilen 67 videodan 65’i seçildi. Araştırmacı, 151 klibin hareket aralıklarını yeniden inceledi. Etiketler bağımsız uzman doğrulamasından geçmedi.

| Kaynak | Squat | Semi-squat | Stoop | Toplam |
|---|---:|---:|---:|---:|
| SAFELIFT | 21 | 45 | 20 | 86 |
| Yerel çekimler | 24 | 15 | 26 | 65 |
| **Toplam** | **45** | **60** | **46** | **151** |

Veri katılımcı bazında ayrıldı. Yerel manifestlerde bölümler arasında ortak video veya katılımcı kimliği görülmedi.

| Bölüm | Video | Katılımcı kimliği |
|---|---:|---:|
| Eğitim | 106 | 12 |
| Doğrulama | 22 | 5 |
| Test | 23 | 2 |
| Toplam | 151 | 19 |

Pozlardan eklem açıları, yer değiştirme ve hız özellikleri çıkarılır. 60 adıma örneklenen dizilerde 12 özellik ve 12 geçerlilik maskesi bulunur. Eğitim bölümünün ölçekleyicisi sabit tutulur. [V2 özeti](data/dataset_v2/build_summary.json) bir etiket değişikliği ve 87 pending_quality kaydı bildirir. Kalite işareti, inceleme kararı bekleyen veya poz ve özellik kapsamı açısından kontrol gerektiren kayıtları gösterir. Bu 87 kayıt veri kümesinden çıkarılmadı. Ortalama özellik kapsamı %98,33 olsa da beş videoda diz açısı hiç ölçülemedi. Geçerlilik maskeleri eksik ölçümü gerçek sıfırdan ayırır.

## Mimariler, ablation ve beş seed

MLP düzleştirilmiş girdiyi, LSTM ve GRU zaman sırasını kullanır. Attention katmanı zaman adımlarına öğrenilen ağırlıklar verir. MLP V3 ile LSTM V3, V2 mimarilerinin ayrı eğitim yapılandırmalarıdır. Ablation çalışması attention, açı alt kümesi, maske, hız ve diz özelliklerinin katkısını inceler.

Aynı bölümlerde 42, 123, 2026, 7 ve 99 seed değerleriyle toplam 60 eğitim kaydı vardır. Aşağıdaki macro F1 değerleri beş koşunun ortalaması ve örnek standart sapmasıdır. Doğruluk sütunu test ortalamasıdır.

| Model | Doğrulama macro F1 | Test macro F1 | Doğruluk | Parametre |
|---|---:|---:|---:|---:|
| MLP V1 | 0.9105 ± 0.0000 | 0.6527 ± 0.1017 | 72.17% | 195,267 |
| MLP V2 | 0.9020 ± 0.0190 | 0.7863 ± 0.1203 | 81.74% | 94,595 |
| MLP V3 | 0.8917 ± 0.0257 | 0.7814 ± 0.0639 | 80.87% | 94,595 |
| LSTM V1 | 0.7505 ± 0.1020 | 0.8801 ± 0.1054 | 87.83% | 25,347 |
| LSTM V2 | 0.9410 ± 0.0235 | 0.8115 ± 0.0934 | 83.48% | 29,699 |
| LSTM V3 | 0.9488 ± 0.0210 | 0.8723 ± 0.1187 | 88.70% | 29,699 |
| GRU | 0.9316 ± 0.0243 | 0.9246 ± 0.0887 | 93.04% | 23,939 |
| GRU + Temporal Attention | 0.9325 ± 0.0235 | 0.8546 ± 0.0842 | 86.96% | 28,227 |
| **Angles Only** | 0.9582 ± 0.0000 | 0.8841 ± 0.0816 | 89.57% | 25,155 |
| No Mask | 0.9582 ± 0.0000 | 0.8745 ± 0.0814 | 88.70% | 25,923 |
| No Velocity | 0.9496 ± 0.0192 | 0.8649 ± 0.0639 | 87.83% | 26,307 |
| No Knee | 0.9229 ± 0.0198 | 0.8729 ± 0.1028 | 88.70% | 27,459 |

[Doğrulama](benchmark_data/validation_summary.csv) · [Test](benchmark_data/test_summary.csv) · [V1 ve V2](results/dataset_v2/comparison.csv) · [Ablation](results/dataset_v2/ablation/comparison.csv) · [Karışıklık matrisleri](benchmark_data/classification_reports.json)

### Nihai seçim

Raporda açıklanan seçim test sonuçları görülmeden yapıldı. Angles Only ve No Mask beş koşunun her birinde %95,82 doğrulama macro F1 elde etti. Angles Only daha düşük ortalama doğrulama kaybıyla (0,244 ve 0,263) ve zaman adımı başına 12 yerine 8 girdiyle öne çıktı. Seed 7, bu varyantta en düşük doğrulama kaybını verdi (0,235184).

Model laboratuvarı her varyant için önce en yüksek doğrulama macro F1 değerini, eşitlikte düşük doğrulama kaybını, ardından küçük seed değerini kullanır. Sabit model [primary_model.json](benchmark_data/primary_model.json) ile belgelenmiştir. Angles Only, diz ve kalça fleksiyonu ile gövde ve uyluk eğimini, bunlara ait dört maskeyle birlikte kullanır. Beş koşunun test ortalaması tek bir checkpoint’in skorundan farklıdır. Test ortalaması daha yüksek olan GRU’ya sonradan geçilmemiştir.

## Kurulum

Yerel doğrulama Windows x64 ve Python 3.12.11 üzerinde yapıldı. Yeni bir ortam için PowerShell komutlarını depo kökünde çalıştırın. Var olan çalışan ortamı değiştirmeyin. CLIP sabit Git revizyonundan kurulduğu için Git gerekir.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt
```

Yerel referans sürümleri torch 2.6.0+cu124 ve torchvision 0.21.0+cu124. CPU ortamında PyTorch komutundaki cu124 yerine cpu kullanın ve arayüzde CPU seçin. CUDA sonuçlarıyla aynı olasılıkların çıkacağı varsayılmamalıdır. Notebook çalışmaları için requirements-research.txt temel gereksinimleri de içerir. Temiz kurulum sınanmadı.

## Model ağırlıkları ve veri erişimi

Depoda kod, yapılandırma, özet tablolar ve eğitim kayıtları bulunur. Video, bireysel tahmin, ölçekleyici ve ağırlıklar ayrıca sağlanır. Özel dosyalar olmadan model laboratuvarı özet tabloyu açar. Güvenilir, kullanım izni bulunan özgün proje ağacını kullanarak aşağıdaki işlemleri yapabilirsiniz.

```powershell
& $py tools/artifacts.py --from-dir "..\OriginalProject"
& $py tools/artifacts.py
```

Örnek kaynak yolunu kendi yerel kökünüzle değiştirin. Araç 131 dosyayı SHA-256 ile denetler ve mevcut dosyaların üzerine yazmaz. Araştırma grubu, mevcut deneyleri tam olarak tanımak için 60 doğrulama tahmin dosyasını da içerir. Sadece video analizi için ilk komuta `--group app` eklenebilir. Kıyaslama için app ve benchmark grupları birlikte gerekir. Tam araştırma için üç grup ve ilgili özel veriler gerekir. Ham videolar ve kişisel analiz arşivi otomatik taşınmaz.

- Nihai ağırlık `results/dataset_v2/multi_seed/ablation/angles_only/seed_7/best.pt`
- Ölçekleyici `data/dataset_v2/normalized/scaler.npz`
- Hareket parametreleri `config/action_v3_optimized.json`
- Poz ve nesne ağırlıkları depo kökünde, CLIP ise `weights/clip/ViT-B-32.pt` altında tutulur. Ultralytics weights_dir ayarını kontrol edin.

## Motion Lab

```powershell
.\Start_ErgoLift.ps1
# Başka bir ortam kullanılıyorsa
.\Start_ErgoLift.ps1 -Python $py -Port 8501
```

Alternatif olarak `python -m streamlit run src/demo_app_final.py --server.address 127.0.0.1` komutunu kullanın. Başlatıcı yalnızca yerel adrese bağlanır. Yüklenen dosyalar ve analiz sonuçları results/video_library altında kalıcıdır. Bu kayıtları paylaşmayın. Arşivden açma kayıtlı sonucu kullanır. Yeni videoda modellerin birbirine katılma oranı, doğruluk ölçüsü değildir.

[Raporun 15. sayfasındaki Şekil 12](docs/ErgoLift-AI.pdf#page=15), video, iskelet ve grafiklerin ortak zaman ekseninde gösterildiği geliştirme ekranını içerir.

## Eğitim ve değerlendirme

Önce yalnızca yürütme planını inceleyin. Mevcut veriyi korumak için yeni ve boş çıktı yolları kullanın.

```powershell
& $py src/multi_seed_experiment.py --plan-only --output runs/reproduction
& $py src/final_test_evaluation.py --plan-only
```

Aşağıdaki komutlar ayrı bir araştırma çalışması içindir. İlk komut eğitim başlatır. İkincisi özgün multi_seed klasöründeki sabit checkpoint’leri değerlendirir. Yeni eğitimin klasörünü otomatik seçmez.

```powershell
& $py src/multi_seed_experiment.py --device cuda --output runs/reproduction
& $py src/final_test_evaluation.py --device cuda --output runs/frozen_evaluation
```

Notebook’lar dosya yazabilir ve eğitim başlatabilir. Çıktısız kopyaları yalnızca ayrı bir araştırma dizininde, hücreleri inceleyerek kullanın.

## Testler

```powershell
& $py tests/smoke.py
& $py -m unittest discover -s tests
& $py tests/test_action_detector_v2.py
& $py tests/test_action_detector_v3.py
node tests/player.cjs
& $py tests/ui.py
# Özel dosyalar, arşiv ve replay için CUDA gerekir
& $py tests/weights.py
& $py tests/archive.py
& $py tests/replay.py
```

## Sınırlılıklar ve akademik rapor

İki test katılımcısı ve aynı bölümlerin tekrarı genelleme yorumunu sınırlar. Örtüşme, kamera açısı ve nesne görünürlüğü ayrı hata kaynaklarıdır. Üç teknik sınıfı üzerinden yaralanma riski çıkarımı yapılmaz. [Doğrulama raporu](REFACTOR_REPORT.md) yazılım kontrollerini belgeler.

**Rapor sonrası güncelleme** · [Özgün PDF’nin](docs/ErgoLift-AI.pdf) son sayfasında eksik olduğu belirtilen eğitim geçmişleri artık [60 koşunun klasörlerinde](results/dataset_v2/multi_seed/) `history.csv` adıyla bulunuyor. PDF, hazırlandığı tarihteki hâliyle yayımlandı.

## Kaynakça ve lisans durumu

- [SAFELIFT veri seti](https://zenodo.org/records/18243098) · Raporda belirtilen lisans CC BY-NC-SA 4.0 (kaynak 12).
- [Projenin deney kayıtları](results/dataset_v2/multi_seed/) ve [V2 yöntemi](docs/history/README_V2.md)
- [Ultralytics](https://github.com/ultralytics/ultralytics), [ByteTrack](https://github.com/ifzhang/ByteTrack), [YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- [CLIP bağımlılığının sabit sürümü](https://github.com/ultralytics/CLIP/tree/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40), [PyTorch](https://pytorch.org/), [Streamlit](https://streamlit.io/)

Yerel Ultralytics paket metadata kaydı AGPL-3.0 bildiriyor. Proje lisansı seçilmedi. Veri seti, üçüncü taraf ağırlıklar ve özel kayıtların yeniden dağıtım izinleri ayrıca doğrulanmalıdır.
