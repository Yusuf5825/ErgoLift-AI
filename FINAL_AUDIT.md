# ErgoLift AI · Akademik teslim denetimi

15 Aralık 2026 · [Denetlenen kod ve testler · 1e7ab31](https://github.com/Yusuf5825/ErgoLift-AI/commit/1e7ab31a96bacb118b71a6c83b48d2b8c62756a5) · [Bu belgenin güncel commit’i](https://github.com/Yusuf5825/ErgoLift-AI/commits/main/FINAL_AUDIT.md)

[16 sayfalık akademik rapor](docs/ErgoLift-AI.pdf) · [Model paketi](https://github.com/Yusuf5825/ErgoLift-AI/releases/tag/models-v1) · [Kurulum](README.md) · [Git dosya listesi](GITHUB_FILES.txt)

## Teslim kapsamı

**Model paketi yayımlandı.** GitHub’da 12 varyantın beşer koşusuna ait 60 checkpoint ve eğitim ölçekleyicisi bulunuyor. Bir kullanıcı özel proje klasörüne ihtiyaç duymadan özetleri inceleyebilir ve bu 61 dosyayı kurabilir. Kayıtlı test tahminlerinin tamamını yeniden üretmek için yetkili veri erişimi gerekir.

Dataset V1 ve V2, 151 klibin katılımcı bazlı 106/22/23 ayrımı, özellik sırası, model ağırlıkları ve kayıtlı sonuçlar korundu. Eğitim çalıştırılmadı. Doğrulamayla seçilen GRU + Temporal Attention / Angles Only seed 7 sabit kaldı. Beş seed ortalama Macro F1 doğrulamada %95,82, testte %88,41. Sade GRU’nun test ortalaması %92,46. **23/23**, seçili checkpoint’in iki katılımcıdan alınmış segmentlenmiş kliplerdeki sınıflandırma sonucudur. Bağımsız ham video testi yapılmadı.

## Dağıtım ve gizlilik

[Envanter](config/artifacts.json) her dosyanın yolunu, bayt boyutunu, SHA-256 değerini, kaynağını ve [izin anahtarını](THIRD_PARTY_NOTICES.md) içerir. A grubunda uygulama için 7, B grubunda karşılaştırma için 68, C grubunda araştırma için 290 kayıt vardır.

| Erişim | Dosya | İçerik |
|---|---:|---|
| Git | 234 | V3 parametreleri, toplu metrikler, deney özetleri ve 60 history.csv dahil |
| [models-v1 ZIP](https://github.com/Yusuf5825/ErgoLift-AI/releases/download/models-v1/ErgoLift-Models-v1.zip) | 61 | Proje sahibinin dağıtım iznini teyit ettiği 60 ağırlık ve scaler.npz |
| Üretici | 4 | YOLO26n/m Pose, YOLO-World V2 ve CLIP |
| Yetkili yerel erişim | 66 | Örnekler, tahminler ve gruplara ilişkin araştırma dosyaları |

GitHub’ın ZIP için verdiği SHA-256 yerel arşivle eşleşti. 11.671.201 baytlık paketin özeti `7b307629f6450ee5ba2996f665f2515c01863c4e36e7b6a403f881aef4455773`. Üçüncü taraf ağırlıkları, ham videolar, kullanıcı arşivi ve katılımcı kayıtları pakete alınmadı. SAFELIFT ve bağımlılıkların koşulları ayrı belgelendi. Proje lisansı seçilmedi.

## Düzeltilen sorunlar

- Yeni raporun 15. sayfasındaki yüz, gömülü görüntüde bulanıklaştırıldı. Metin ve bulgular korundu. README’de [gerçek oynatıcı görüntüsü](docs/screenshots/sync-player.png) ve [rapordaki karşılaştırma](docs/screenshots/model-comparison.png) kullanıldı. Git geçmişi değiştirilmedi. Eski kopyalar bu düzenlemeden etkilenmez.
- [Kurulum betiği](Setup_ErgoLift.ps1) mevcut ortamı korur. CPU ve CUDA kurulumu [PyTorch sürümleriyle](requirements-torch.txt) belgelendi. [Başlatıcı](Start_ErgoLift.ps1) ve önceki komutlar korundu.
- [Dosya aracı](tools/artifacts.py) yerel kopya, ZIP ve üretici kaynaklarını destekler. Boyut ve özet doğrulanmadan dosya kurmaz. Eksik ağırlık uyarıları ve CUDA bulunmadığında cihaz seçimi düzeltildi.
- Model Laboratuvarı özel tahminler eksikken de karşılaştırmaları, eğitim eğrilerini ve kayıtlı karışıklık matrislerini gösteriyor. Örnek bazlı uyum hesabı için ilgili tahminler gerekir.
- [Depo doğrulaması](tests/validate_repository.py) ve [Actions iş akışı](.github/workflows/ci.yml) eklendi. Windows konsolunda Türkçe etiketlerin test çıktısını durdurması giderildi.

## Kanıt ve sınırlar

| Kontrol | Sonuç |
|---|---|
| Depo | 180 Python dosyasının sözdizimi, 15 notebook’un kod hücreleri, JSON ve CSV yapıları, yerel Markdown yolları, 60 koşu ve geçmişleri kontrol edildi. Notebook eğitimi yürütülmedi. |
| Yayın taraması | İzlenen dosyalarda tanımlı anahtar, yerel yol, geçici dosya ve özel veri kalıplarına rastlanmadı. 10 MB sınırını aşan dosya yok. Tarama bilinen kalıplarla sınırlı. |
| GitHub | PDF önizleme sayfası açıldı. İndirilen PDF’nin SHA-256 değeri yerel kopyayla eşleşti. 16 sayfa ve PDF nesne dizini doğrulandı. |
| [GitHub Actions koşusu](https://github.com/Yusuf5825/ErgoLift-AI/actions/runs/49415765327) | 54b1c95 üzerinde geçti. Linux, Python 3.12 ve Node 22 ile özel verisiz CPU kontrolleri. GPU ve tam uygulama kurulumu kapsam dışı. |
| Temiz kaynak ağacı | Git arşivine 61 paket dosyası kuruldu ve doğrulandı. Mevcut Python ortamıyla 26 birim testi, V2/V3 hareket senaryoları ve Streamlit AppTest geçti. Ana sayfa, 12 varyant ve arşiv görünümü açıldı. |
| Windows referans ortamı | Python 3.12.11, PyTorch 2.6.0+cu124. pip check ve 147 modül içe aktarma kontrolü geçti. Başlatıcı başsız modda sınandı. |
| Yetkili yerel kopya | 365 dosya doğrulandı. İki poz ağırlığı, ByteTrack ayarları, YOLO-World ve CLIP yüklendi. Ölçekleyici ve 60 checkpoint kontrol edildi. |
| CUDA ile tekrar | 60 × 23 = 1.380 sınıf tahmini kayıtlarla eşleşti. En büyük mutlak olasılık farkı 1,49 × 10⁻⁷. Önceki CPU denemesinde 37 koşu toleransı aşmıştı. CPU eşitliği doğrulanmadı. |
| Benchmark Plus | Üç kayıtlı aday için 12 ve 60 modelle 36 ve 180 karşılaştırma hatasız tamamlandı. İki modda da PDF ve ZIP üretildi. |
| Oynatıcı | Arşiv anahtarı ve 900 karelik 30 FPS kayıt kontrol edildi. Node ile 8 saat, katman ve grafik senaryosu geçti. Canlı tarayıcıda ileri ve geri sarma ile görsel eşzamanlılık doğrulanamadı. |

## Sürüm kararı

Yeni sanal ortam oluşturuldu ancak ağda PyTorch sunucusunun adı çözülemedi. Üretici ağırlıklarının otomatik indirme denemesi de DNS aşamasında durdu. Mevcut çalışan ortam değiştirilmedi. Temiz bilgisayarda kurulum, üretici indirmeleri ve gerçek tarayıcıda oynatma doğrulandıktan sonra v1.0.0 yazılım sürümünün değerlendirilmesi önerilir. Bu denetimde yalnızca model paketi etiketlendi.
