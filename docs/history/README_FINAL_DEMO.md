# ErgoLift AI — Final Demo / Senkron oynatıcı

Bu paket sadece arayüzü değiştirir. Mevcut V4 pose pipeline, HOI V6.1, YOLO-World V2, Action Detector V3, GRU+Attention checkpoint ve normalizasyon aynen kullanılır. Önceki dosyaları silmeyin.

## Kurulum (Windows / PowerShell)

ZIP'i `<PROJECT_ROOT>` köküne çıkarın (yeni `src` dosyaları mevcut `src` ile birleşir).

```powershell
cd <PROJECT_ROOT>
.\.venv\Scripts\Activate.ps1
python -m pip install imageio-ffmpeg
python -m streamlit run src/demo_app_final.py
```

Sistemdeki FFmpeg önce kullanılır; yoksa imageio-ffmpeg'in birlikte gelen çalıştırılabilir dosyası kullanılır. Video 720p sınırına kadar H.264/yuv420p MP4 olarak hazırlanır. Orijinal dosya değişmez. Ses kaldırılır. FPS ve kare sayısı analizle karşılaştırılır; uyuşmazsa oynatma başlatılmaz. Dönüştürme hatasında analiz bellekte korunur. Yerel video veya dosya yükle, ardından `Videoyu analiz et`.

## Sekmeler

- **Video ve canlı grafikler:** tek video, aynı görüntüde seçilen Track ID iskeleti, nesne kutuları ve aktif hareket; oynat/duraklat, ±5 saniye, zaman kaydırıcısı, hız ve hareket başlangıcına atlama. Hareket skoru ve 2D açı grafikleri mevcut video zamanına kadar çizilir. Geri sarıldığında gelecekteki noktalar silinir. Sayaçlar bitmiş hareketlerden hesaplanır. Grafik açılarında mevcut 60 noktalı örnekler gerçek aday zamanlarına eşlenir; adaylar dışındaki boşluklar doldurulmaz.
- **Analiz sonuçları:** tüm video zaman çizelgesi, kaldırma/indirme/belirsiz sayıları, doğrulanan kaldırma tekniği dağılımı, CSV/JSON.
- **Teknik ayrıntılar:** kişi takip tablosu, seçilen hareketin Softmax, Attention, nesne yörüngesi ve isteğe bağlı JSON. Sonuç grafikleri videoya göre değişmez.

Yeşil: nesneyle desteklenen kaldırma. Mavi: indirme. Turuncu: belirsiz. Belirsiz adaylar kaldırma sayısına eklenmez. Nesne kutuları 10 FPS örneklerinin yakınında gösterilir, uzun iz boşluklarında gösterilmez. Kişi seçici yalnızca seçilen takip kimliğinin iskeletini ve grafiklerini gösterir.

Oynatım tarayıcı içinde yapılır, zaman kaydırma Python inference çalıştırmaz. Bu offline çıkarımın senkron tekrar gösterimidir; canlı kamera/online inference değildir. Video analizi bitince oynatıcı açılır. Sunum modu tarayıcı iframe izinlerine bağlıdır. Teknik sekmedeki Streamlit seçimi/indirme gibi bir Python rerun tetikleyen işlemler oynatıcıyı başa alabilir; normal video kontrolleri rerun tetiklemez. Kısa demo videoları için video ve veri iframe'e yerel olarak gömülür; çok uzun videolar bellek ve Streamlit mesaj boyutu sınırına takılabilir.

## Doğrulama

Gerçek 30 saniyelik AVI (900 kare, 30 FPS) H.264 MP4'e dönüştürüldü; kare sayısı/FPS korundu. Mevcut V6.1 raporu, kaydedilmiş pose, hareket skoru ve nesne izleriyle Chromium'da oynatma, duraklatma, ileri/geri seek, hareket başlangıcına atlama, sayaçların geri sarılması ve grafiklerin geri sarılması doğrulandı. Statik grafikler çizdirildi ve Python sözdizimi kontrol edildi. Windows üzerindeki Streamlit ve CUDA model çıkarımı burada yeniden çalıştırılmadı.
