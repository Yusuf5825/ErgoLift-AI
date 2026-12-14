# ErgoLift AI · Yeniden düzenleme ve doğrulama raporu

15 Aralık 2026 · Windows x64 · Python 3.12.11 · torch 2.6.0+cu124

**İlk inceleme sırasındaki durum** Yerel inceleme sürümü hazır. Uzak depo oluşturulmadı, push ve eğitim yapılmadı. Tarayıcıyla etkileşimli kabul deneyi, dağıtım izinleri ve lisans kararı açık kaldı.

## Koruma ve kapsam

Özgün klasör Git çalışma ağacı değildi. Kaynak dosyaları yerinde kaldı. .venv dahil 52.516 dosya ayrı ZIP64 yedeğine alındı. Her üyenin SHA-256 özeti kaynağıyla karşılaştırıldı. Çalışma kopyası başlangıçta sanal ortam ve Python önbellekleri hariç aynı doğrulamadan geçti. Düzenleme sonrasında data, results, benchmark_data, ağırlıklar ve asıl notebook dosyalarının içerikleri başlangıç özetleriyle karşılaştırıldı. Yedek, proje geçmişi ve özel veriler dağıtım ZIP’ine dahil edilmedi.

Yerel main dalı sadece koruma kurallarını içeriyor. refactor/ergolift-layout dalı bu tabandan ayrıldı. Dolayısıyla main karşılaştırması ilk kaynak içe aktarımını da kapsar. Özgün projede izlenen bir commit bulunmadığından bu diff yalnızca taşıma miktarını göstermez.

## Uygulanan değişiklikler

- 51 Python uygulama ve araç modülü paketlere ayrıldı. Eski adlar küçük giriş modülleri üzerinden çalışır. Arşiv parmak izinde kullanılan kaynaklar, model sınıfları ve eğitim kayıt tablosunun kanonik dosyaları yerinde kaldı. HTML şablonu sync_player.py ile aynı paket dizinine alındı.
- Özgün etiket inceleme aracı için 9 Aralık tarihli kullanıcı dosyası auto_labeler_v2.py geri getirildi. classify ve SIDES içe aktarıldı. Etiket incelemesi çalıştırılmadı ve etiketler üretilmedi.
- 15 notebook’un çıktısız paylaşım kopyasına taşınabilir kök çözümlemesi eklendi. Özgün çıktılar yerelde kaldı. 11 önceki README belgesi docs/history altında toplandı. Yedi eski test tests dizinine alındı.
- PowerShell başlatıcısı yorumlayıcı, port ve headless parametrelerini destekliyor. Ana sayfa ile özet tablo ağırlık olmadan açılıyor. Eksik yerel varlıklar için kullanıcıya açıklama gösteriliyor.
- 131 araştırma dosyasının boyutu ve SHA-256 özeti config/artifacts.json içinde. Yerel geri yükleme aracı dosyaları kopyalamadan önce denetliyor. Var olan farklı içeriklerin üzerine yazmıyor. İlk denemede Windows bağlantı izni sorunu giderildi. Ardından eksik koşu uyarısı veren 60 doğrulama tahmini araştırma grubuna eklendi. Çıkarılan pakette hem varsayılan eğitim planı hem yeni çıktı hedefi tekrar denendi.

## Test kanıtları

| Kontrol | Gözlem |
|---|---|
| tests/smoke.py | Paket kopyasında 179 Python dosyası bellekte derlendi ve 147 modül içe aktarıldı. Notebook kod hücreleri derlendi. Kamera ve Streamlit girişleri toplu import dışında bırakıldı. |
| unittest discover, V2 ve V3 script testleri | Özgün sürümde ve çalışma kopyasında 26 birim testi ve iki bağımsız test scripti geçti. |
| tests/weights.py | YOLO26n, YOLO26m, ByteTrack YAML yolu, ana GRU, YOLO-World ve CLIP yerel yükleme kontrolü geçti. |
| tests/replay.py · CUDA | 60 ağırlık SHA-256, mimari, seed, giriş ve sınıf denetiminden geçti. 23 × 60 tahmin iki sürümde de referansla eşleşti. En yüksek olasılık farkı 1,49 × 10⁻⁷. |
| Özgün CPU kontrolü | 37 koşuda 10⁻⁴ olasılık toleransı aşıldı. Bu durum değişikliklerden önce de vardı. CPU eşdeğerliği onaylanmadı. Tolerans ve kayıtlı sonuçlar değiştirilmedi. |
| V2 normalizasyon | 12 özellik sırası, ortalama ve pozitif standart sapmalar kontrol edildi. Test tensörü 23 × 60 × 24. Geçmiş scaler hash kaydı yok. |
| Arşivden benchmark | Üç adayda 12 temsilci için 36, 60 checkpoint için 180 satır. Hata yok. CPU karşılaştırmasında süre alanı hariç önceki ve yeni JSON çıktıları birebir eşleşti. |
| tests/archive.py | Kaynak hash’i, arşiv anahtarı, ayara göre ayrışma ve eski kayıt okuma doğrulandı. Kaynak ve oynatma 900 kare, 30 FPS. İlk, orta ve son kareler okundu. Geçici FFmpeg dönüşümü ve HTML oluşturma geçti. |
| node tests/player.cjs | Sekiz zaman, kare, olay sınırı ve grafik eşlemesi geçti. Test, gerçek render fonksiyonunu tarayıcı öğelerini taklit ederek çağırdı. |
| PDF ve ZIP | Videolu ve videosuz PDF başlık ve son işaretleri doğrulandı. ZIP içindeki 26 ve 19 dosyanın CRC denetimleri geçti. PDF sayfalarının görsel incelemesi yapılmadı. |
| Streamlit ve PowerShell | Başlatıcı farklı dizinden yerel sunucuyu başlattı ve deneme sonunda durduruldu. AppTest hareket, laboratuvar ve arşiv sayfalarını açtı. Özel dosyasız paket 12 model özetini gösterdi. Süreç içi ASGI testi ana sayfa ve sağlık isteği için HTTP 200 döndürdü. |
| Eğitim ve değerlendirme | İki --plan-only komutu tamamlandı. Yeniden eğitim, test verisine göre seçim ve ağırlık güncellemesi yapılmadı. |

## Açık kontroller

Tarayıcıdan yerel sunucuya bağlantı zaman aşımına uğradı. Gerçek tarayıcıda oynatma, ileri geri sarma, tam ekran ve video–grafik uyumu henüz gözle doğrulanmadı. İlk incelemede uygulama ekran görüntüsü eklenmemişti. Güncel README nihai rapordaki geliştirme görüntüsünü içerir. Yeni ham videodan uçtan uca doğruluk, kamera donanımı, temiz ortam kurulumu, eski demolar ve notebook’ların baştan sona çalıştırılması bu sonuçların kapsamı dışında. Yeni ham video denemesi için paylaşım izni olan bir örnek kullanılmalı.

## GitHub’a hazırlık

[Dosya listesi](GITHUB_FILES.txt) Git ağacındaki yolları gösterir. Gizli anahtar örüntüsü, kişisel Windows yolları, özel video, arşiv, ağırlık ve önbellek kontrolleri uygulandı. İki araştırma notebook’unda özgün örnekleri seçen takma video numaraları korunuyor. Ham kayıtlar ve kimlik eşleme tabloları pakette yok. Otomatik tarama lisans veya gizlilik onayı yerine geçmez.

Üçüncü taraf ağırlıkların dağıtım izinleri teyit edilene kadar yerel geri yüklemeyi kullanın. CLIP dosyası yaklaşık 354 MB. Dağıtım izni verilirse büyük dosyalar için GitHub Releases veya LFS planlanabilir. Akademik ağırlıkların paylaşımı da veri kullanım koşulları ve proje sahibinin onayına bağlıdır. İlk incelemeden sonra [akademik rapor](docs/ErgoLift-AI.pdf) depoya eklendi.

Yayın öncesi Git kontrolleri için `git status --short --branch`, `git diff --check main...HEAD`, `git diff --stat main...HEAD` ve `git log --oneline main..HEAD` kullanılabilir. Çalışma dalı yerelde tutuldu.
