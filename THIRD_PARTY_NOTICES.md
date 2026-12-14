# Kullanım ve dağıtım notları

Bu depo için bir yazılım lisansı seçilmedi. Herkese açık erişim, tüm bileşenleri yeniden lisanslama veya ticari kullanma izni sağlamaz. Aşağıdaki anahtarlar [dosya envanterindeki](config/artifacts.json) her kaydın `policy` alanına karşılık gelir. Kaynak, bayt, SHA-256, erişim biçimi ve grup dosya bazındadır.

| Anahtar | Kullanım ve yeniden dağıtım |
|---|---|
| repository | Projeye ait yapılandırma, eğitim geçmişi ve toplu istatistikler. Akademik inceleme için erişilebilir. Ayrı bir yeniden kullanım lisansı verilmedi. |
| trained | Proje sahibinin teyidiyle [60 checkpoint ve V2 ölçekleyici](https://github.com/Yusuf5825/ErgoLift-AI/releases/tag/models-v1) yayıma ayrıldı. İzin bu paketle sınırlı. Üçüncü kişilere sınırsız yeniden dağıtım hakkı tanımlanmadı. Kullanım amacınıza göre proje sahibi ve kaynak veri koşullarını kontrol edin. |
| restricted | Katılımcı bazlı metrik ve tahminler, bölme kayıtları ve normalize örnekler. Yalnızca yetkili yerel çalışma. Yeniden yayımlanmaz. |
| ultralytics | YOLO26n/m Pose ve YOLOv8s-WorldV2, [üreticinin varlık deposundan](https://github.com/ultralytics/assets/releases/tag/v8.4.0) doğrudan alınır. [Ultralytics koşulları](https://www.ultralytics.com/license) kapsamında AGPL-3.0 yükümlülüklerini veya geçerli Enterprise lisansını değerlendirin. Proje paketine gömülmez. |
| clip | ViT-B/32, kurulu CLIP kaynak kodundaki OpenAI model adresi ve özetiyle doğrulanır. [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/LICENSE) kodunun MIT bildirimi korunmalı. Kullanılan [Ultralytics çatallamasının](https://github.com/ultralytics/CLIP/tree/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40) kurulu LICENSE dosyası AGPL-3.0. Kod lisansından ağırlıkları yeniden dağıtma izni çıkarılmadı. |

## Veri ve görseller

Dibenedetto ve diğerleri, [SAFELIFT Dataset](https://zenodo.org/records/18243098), 2026. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) altında atıf, değişikliklerin belirtilmesi, ticari olmayan kullanım ve uyarlamaların aynı koşullarda paylaşılması gerekir. 86 klip seçildi, 65 yerel çekimle birleştirildi, hareket aralıkları gözden geçirildi ve poz özellikleri türetildi. Eğitim ağırlıklarına veri lisansının nasıl uygulanacağı ayrıca değerlendirilmelidir. Ham video, yerel arşiv ve kimlik eşlemeleri dağıtılmaz.

Raporun 15. sayfasındaki ve README’deki aynı geliştirme görüntüsünde yüz bulanıklaştırıldı. Bu işlem kimliğin tüm bağlamlardan çıkarılamayacağını garanti etmez. Önceki PDF Git geçmişinde kalır.

## Diğer bileşenler

PyTorch ve torchvision, NumPy, SciPy, pandas ve scikit-learn gibi bileşenler kendi dağıtımlarından kurulur. [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE), [Streamlit](https://github.com/streamlit/streamlit/blob/develop/LICENSE) ve [FFmpeg](https://ffmpeg.org/legal.html) bildirimlerini kullanılan sürüm ve derleme üzerinden inceleyin. FFmpeg ikilisi veya CUDA çalışma zamanı bu depoda yeniden paketlenmez. Kurulu paketlerin lisans bilgilerini `python -m pip inspect` ile inceleyebilirsiniz.
