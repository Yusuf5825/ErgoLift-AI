# ErgoLift AI — Demo V2 / geliştirme denetimi

ZIP'i <PROJECT_ROOT> klasörüne çıkartın. V1 ve V2 veri setleri, eğitim kodları ve model ağırlıkları değiştirilmez. Paketteki action_detector_v3.py mevcut V3 ile aynı kopyadır. Yeni dosyalar V3 optimize edilmiş ayarlarını sabit config dosyasından okur. Nihai sınıflandırıcı Angles Only seed 7'dir; checkpoint SHA-256 kontrolü korunur.

```powershell
python -u src/batch_demo_audit.py --plan-only
python -u src/batch_demo_audit.py --device cuda
python -m streamlit run src/demo_app_v2.py
```

Varsayılan giriş: data/demo_validation/development. Recorder'da Kaydet işlemi yapılmış olmalıdır. Bağımsız test ve çoklu kişi klasörleri kullanılmaz. Farklı bir geliştirme klasörü için `--input "C:\Videolar\development"` verilebilir. Kamera videosu sabit FPS kabulü ile okunur. Yüklü mevcut proje modülleri, YOLO ağırlığı, Dataset V2 scaler ve frozen checkpoint gerekir. GPU yoksa `--device cpu` kullanın. Streamlit ve matplotlib kurulu değilse `python -m pip install streamlit matplotlib`.

## Çıktı

results/demo_v2_audit/<tarih_saat>/video_summary.csv ve candidate_predictions.csv dosyaları her video ve her otomatik hareket adayı için sonuç verir. Her video alt klasöründe report.json, poses.npz, signals.npz ve timeline.png yer alır. Pose dizileri daha sonraki geliştirmelerde yeniden YOLO çalıştırmadan kullanılabilir. run_config.json deney ayarlarını kaydeder. review_candidates.csv ve review_videos.csv isteğe bağlı manuel gözlem alanları içerir; bu dosyalar tahmin girdisi değildir. Henüz referans zaman damgaları olmadığı için bu çalıştırma accuracy veya tIoU üretmez.

Bu sürüm yalnızca tek kişi için pose tabanlı hareket adayları üretir. Nesne taşıma/kaldırma doğrulaması yoktur; indirme, ayakkabı bağlama ve yüksüz eğilme yanlış pozitif olabilir. Önden çekim deneysel olup eğitim açılarıyla aynı değildir. Çoklu kişi veya belirgin takip kopması reddedilir; sistem bir takip algoritması değildir. Video oynatımı tarayıcı codec desteğine bağlıdır; iskelet önizlemesi kare seçmelidir. Model eğitimi, kalibrasyon veya otomatik eşik araması yapılmaz. Yeni videolar geliştirme verisi olarak kalır.
