# ErgoLift AI — Person Tracking güncellemesi

ZIP'i mevcut <PROJECT_ROOT> klasörüne çıkarın. Önceki Demo V2 entegrasyonunun `inference_pipeline_v3.py`, `batch_demo_audit.py`, `action_detector_v3.py`, `config/action_v3_optimized.json` dosyaları ve eğitimde kullanılan diğer modüller gereklidir. Hiçbir eski dosyanın üzerine yazılmaz. Model ve scaler değişmez.

```powershell
python -m pip install lap
python -u src/test_person_tracker.py
python -u src/batch_demo_audit_v4.py --plan-only
python -u src/batch_demo_audit_v4.py --device cuda
python -m streamlit run src/demo_app_v3.py
```

`lap` ByteTrack bağımlılığıdır; mevcut Ultralytics sürümünün istediği sürüm kullanılmalıdır. Alternatif takipçi: `--tracker botsort.yaml`. Çoklu kişi geliştirme klasörünü ayrıca çalıştırmak için `--input data/demo_validation/multi_person`. Tek video: `python -u src/inference_pipeline_v4.py "C:\Videolar\video.mp4" --device cuda`.

Her videoda takipçi sıfırlanır. Her Track ID ayrı işlenir; kısa izler (bir saniyelik pencerede en az 0.75 saniyelik gözlem sayısı, 30 FPS için 23 kare) analize alınmaz. Uzun boşluklar (>0.30 s, V3 ayarı) veya büyük konum sıçramaları ayrı segmentler oluşturur; farklı ID'ler birleştirilmez. Kısa gerçek kişi izleri de reddedilebilir, uzun süreli sahte izler geçebilir. Takipçi ID'si gerçek kişi kimliği değildir; örtüşme ve ID değişimleri mümkündür. Süreler video FPS'ine göre hesaplanır.

Çıktı: `results/demo_v4_audit/<tarih_saat>/video_summary.csv`, `candidate_predictions.csv`, `track_summary.csv`, `review_candidates.csv`, `review_videos.csv`, `run_config.json`; her video için `report.json`, `poses.npz` (track_ids, keypoints_<id>, timestamps, fps), `signals.npz` (score_<id>, timestamps), `timeline.png`. Yeni NPZ şeması çoklu kişi içindir; eski NPZ okuyucuları doğrudan kullanılamaz. multi_track_frames ham YOLO kişi sayısı değil takip sonucu birden fazla ID görülen kare sayısıdır.

Nesne doğrulaması yoktur; adaylar gerçek kaldırma olarak doğrulanmaz. Action Detector V3 eşikleri değiştirilmemiştir. Kaldırma/indirme ve negatif aktiviteler bir sonraki geliştirme konusudur. Yeni videolar geliştirme verisidir, bağımsız test değildir.

Doğrulama: dört sentetik birim testi ve Python sözdizimi başarılı; yüklenen gerçek 900 karelik pose dizisi ve yapay 15 karelik ikinci iz ile mock sınıflandırıcı kullanılarak üç eski hareket aralığının korunduğu doğrulandı. Ultralytics, GPU, gerçek checkpoint ve Streamlit arayüzü bu ortamda uçtan uca denenmedi.
