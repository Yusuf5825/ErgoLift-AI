# ErgoLift AI — HOI V6.1

ZIP'i proje köküne çıkarın. V4 ve V6 dosyaları, checkpoint ve mevcut ortam gereklidir. Eski dosyalar değiştirilmez.

```powershell
python -u src/test_action_verifier_v61.py
python -u src/replay_hoi_v61.py --plots
python -m streamlit run src/demo_app_v61.py
```

Replay en son `results/demo_v6_audit` altındaki tamamlanmış çalışmayı seçer. İsterseniz `--audit "results/demo_v6_audit/GERCEK_KLASOR"` ile açıkça belirleyin. Konsolda kaynak klasör yazılır. YOLO veya GPU çalıştırılmaz; önceden gözlemlenen kanıtlar kullanılır. Yeni sonuçlar `results/demo_v61_audit/` altında oluşur: `video_summary.csv`, `verification_candidates.csv`, `object_diagnostics.csv`, raporlar ve `--plots` ile nesne yörüngesi grafikleri. Eski süreler önbellekten gelir; replay süresi yeni karar süresidir.

V6.1, yalnızca aynı nesne takip kimliğinde, yükselme kanıtlarının tamamı alçalmadan önceyse ve en az bir ortak el için evreler arasında en fazla 0,65 sn boşluk varsa, çelişkili adayı kaldırma olarak yeniden değerlendirir. Bu süre mevcut takip toleransına dayalı deneysel bir varsayımdır. Gerçek yerleştirme kesin olarak doğrulanmış sayılmaz. Ters sıra, çakışma, farklı nesne veya eksik kanıt belirsiz kalır. V4 segmentasyonu, GRU ağırlıkları, V6 algılama ve takip eşikleri değişmez. Çoklu kişi ortak nesne belirsizliği korunur.

Yeni ham video için Streamlit uygulaması tam pipeline çalıştırır. Sabit, yan/çapraz kamera önerilir. Nesne kanıtı olmayan adaylar kaldırma sayısına dahil edilmez; önden çekimlerde 2D açı hatası devam eder. Geliştirme videoları bağımsız test değildir. Gerçek model/CUDA ve arayüz yerel bilgisayarda test edilmelidir.
