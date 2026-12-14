# ErgoLift AI HOI V6
ZIP'i proje köküne çıkarın. Önceki V1–V5 dosyaları ve checkpoint gereklidir. Yeni eğitim yok.

```powershell
python -u src/test_action_verifier_v6.py
python -u src/batch_demo_audit_v6.py --audit "results/demo_v4_audit/20261213_205847" --device cuda
python -m streamlit run src/demo_app_v5.py
```

V4 pose önbelleği toplu analizde tekrar kullanılır. V6 nesne algılaması 960 piksel, yaklaşık 10 FPS; hareket tahminiyle ilişkilendirme ve aynı bileğin nesneyle birlikte hareket ettiği yerel aralıklar değerlendirilir. Eksik nesne konumu uydurulmaz. Çelişen yönler belirsizdir. Arayüz yeni ham video alır ve pose, takip, segmentasyon, sınıflandırma, nesne doğrulaması çalıştırır. Yalnız lift_supported sayılır; sınıf tahmini ayrıca gösterilir. Nesne kutuları yalnız örneklenen karelerde gösterilir. Sabit kamera, yan/çapraz açı önerilir. Nesne hareketi görüntü düzlemindedir; fiziksel ağırlık ve ergonomik güvenlik ölçülmez. Gerçek model/CUDA ve tarayıcı doğrulaması kullanıcı bilgisayarında yapılmalıdır. Geliştirme videoları bağımsız test değildir.
