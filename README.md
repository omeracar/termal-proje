# Termal Kamera ile Kayıp Personel Tespiti – Karar Destek Prototipi

Termal görüntülerde kişi adaylarını bulan; klasik görüntü işleme ve isteğe bağlı YOLO dedektörünü, manuel etiketleme/eğitim hattını, PostgreSQL kayıtlarını ve PDF raporlamayı birleştiren araştırma prototipidir.

> **Klasik dedektör** eşikleme, morfoloji, kontur/geometri ve sinyal işleme yöntemlerine dayanır. YOLO tabanlı öğrenen dedektör ve termal veriye özel fine-tuning iş akışı bu dalda ayrıca eklenmiştir.

## Uygulananlar

- Klasik OpenCV ile aday bölge çıkarımı: gürültü azaltma, yerel kontrast haritası, çok seviyeli adaptif eşikleme, morfoloji, kontur/geometri filtreleri, yan yana duran kişilerin ayrılması, parçalanmış kişilerin birleştirilmesi ve arayüz grafiklerinin (renk skalası, yazı) elenmesi.
- **Kararlılık tabanlı seçim (MSER benzeri, klasik):** 12 eşik × 3 kapama yapılandırmasında tekrar eden kutular kümelenir; kutu küme ortancasıdır, skor = geometri skoru + kararlılık (destek). Ek olarak sıcak çekirdek kutusuna küçük bir pay (`pad_x/pad_y`) eklenir. Eski davranış `LEGACY_PARAMS` ile korunur.
- **Solunum için alternatif klasik yöntemler** (`app/services/breathing_methods.py`): ani basamak onarımı, ortak kamera kayması çıkarma, üç bağımsız hız kestirimi (Welch / özilinti / sıfır geçiş) ve uzlaşı kapısı, karo bazlı solunum bandı haritası ve çapraz-parça (seçim yanlılığı önleyen) tutarlı karo birleştirme. **Gerçek LCAS kaydında henüz doğrulanmadı** (aşağıya bakın).
- Aday bölgeler açıkça "doğrulanmış kişi" olarak etiketlenmez.
- Ham piksel yoğunluğu (DN) ile kalibre edilmiş radyometrik sıcaklık (°C) birbirinden ayrı tutulur.
- Görüntü ve video analizi uç noktaları.
- Her aday için bölge istatistiği (ortalama, min, max, std), **çevre karşılaştırması** (aday ile çevresindeki halka) ve **değer dağılımı histogramı**. Kalibre edilmiş °C haritası yoksa tüm değerler "DN (görece)" etiketiyle gösterilir ve fiziksel sıcaklık olarak yorumlanmamalıdır.
- **Isı haritası** (renk skalalı, görece yoğunluk) ve videoda iz kutularıyla **işaretli önizleme kareleri** (ilk, orta, son).
- Yaşam belirtisi sonucu şartnamedeki üç ifadeden biriyle verilir: "Yaşam belirtisiyle uyumlu bulgu tespit edildi.", "Yaşam belirtisi belirlenemedi.", "Analiz için yeterli veri bulunmuyor." (`vital_signs.finding`).
- PDF rapor, varsa `data/eval_metrics.json` içindeki dedektör doğrulama ölçümlerini de içerir.
- Sezgisel video ilgi bölgesi (ROI) takibi ve keşif amaçlı Welch PSD sinyal analizi.
- Görüntü ve video sonuçlarının PostgreSQL'e kaydı.
- Analiz geçmişi ve ayrıntı uç noktaları.
- Her kayıtlı analiz için indirilebilir PDF rapor.
- Yükleme, geçmiş, kayıt ayrıntıları ve PDF indirme için React arayüzü.

## PostgreSQL kurulumu

Depoda `docker-compose.yml` içinde yerel bir PostgreSQL servisi vardır.

1. Depo kök klasöründen PostgreSQL'i başlatın:
```bash
docker compose up -d postgres
```

2. Arka uç ortam dosyasını oluşturun:
```bash
cd backend
cp .env.example .env
```

3. Gereksinimleri kurun ve API'yi başlatın:
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Örnek bağlantı adresi yerel Docker PostgreSQL servisini hedefler:
`postgresql+psycopg2://thermal_user:thermal_password@localhost:5432/thermal_camera`

API açılırken SQLAlchemy gerekli tabloları yoksa oluşturur. Bu prototipte şema oluşturma `create_all` ile yapılır; üretim ortamına geçmeden önce sürümlü bir Alembic göç (migration) düzeni eklenmelidir.

PostgreSQL olmadan hızlı yerel geliştirme için `backend/.env` dosyasını silin ya da yeniden adlandırın; uygulama yerel bir SQLite dosyasına geçer.

## Analiz geçmişi ve PDF uç noktaları

- `POST /api/v1/analyze` — görüntüyü analiz eder ve sonucu kaydeder.
- `POST /api/v1/analyze-video` — videoyu analiz eder ve sonucu kaydeder.
- `GET /api/v1/analyses?limit=50&offset=0` — kayıtlı analizleri listeler.
- `GET /api/v1/analyses/{id}` — tek bir analizi ve saklanan sonuç verisini getirir.
- `GET /api/v1/analyses/{id}/report.pdf` — PDF raporu indirir.

PDF raporları analiz üst verisini, özet ölçütleri, teknik sonuç verisini ve yorum/güvenlik sınırlamalarını içerir. Sunucuda DejaVu Sans, Liberation Sans ya da Arial gibi Unicode destekli bir yazı tipi varsa Türkçe karakterler korunur; yoksa ASCII'ye çevrilir.

## Arayüz

`frontend` klasöründen:
```bash
npm install
npm run dev
```

Arayüz analiz numarasını, yenilenebilir analiz geçmişini, kayıt ayrıntılarını ve PDF indirme bağlantılarını gösterir.

## Dedektör değerlendirmesi

Gerçek Precision/Recall/F1 değerleri için elle etiketlenmiş gerçek veri gerekir. Görüntüleri depodaki fareyle çalışan araçla etiketleyin:

1. `tools/label_boxes.html` dosyasını tarayıcıda açın (çift tıklama yeterli; sunucu ya da internet gerekmez).
2. **Klasör seç** düğmesiyle `data/samples` klasörünü seçin (tek dosyalar için **Görüntü seç**).
3. Görünen her kişinin etrafına sıkı bir kutu sürükleyerek çizin. `E` tuşu görüntüyü "insan yok" olarak işaretler, `Z` geri alır, `Delete` seçili kutuyu siler, ok tuşları görüntüler arasında geçer. İlerleme tarayıcıda otomatik kaydedilir.
4. **Dışa aktar** düğmesine basın ve inen `ground_truth.json` dosyasını `data/samples/` içine koyun. Yalnızca gözden geçirilmiş görüntüler dışa aktarılır.
5. Değerlendirmeyi çalıştırın (`--vis` ile sonuç resimleri de üretilir: yeşil = doğru, kırmızı = yanlış tespit, sarı = kaçırılan kişi):

```bash
cd backend
python scripts/evaluate_detector.py --images ../data/samples --truth ../data/samples/ground_truth.json --vis ../data/eval_vis --out ../data/eval_metrics.json
```

Kutular görüntü pikseli cinsinden `[x, y, genişlik, yükseklik]` biçimindedir; IoU ≥ 0,5 olan tespit doğru sayılır (bire bir açgözlü eşleştirme). Etiket dosyası **Etiket yükle (JSON)** ile araca geri yüklenip etiketlemeye devam edilebilir.

### Ölçülen başarım (10 elle etiketli görüntü, IoU ≥ 0,5)

| Ölçüt | v1 (önceki) | **v2 (güncel)** | v2, LOO (dışarıda bırakılan görüntüde) |
|---|---|---|---|
| Etiketli görüntü / kişi | 10 / 55 | 10 / 55 | 10 / 55 |
| Doğru tespit (TP) | 14 | **23** | 22 |
| Yanlış tespit (FP) | 31 | **13** | 15 |
| Tespit edilemeyen kişi (FN) | 41 | **32** | 33 |
| **Precision** | 0,311 | **0,639** | 0,595 |
| **Recall** | 0,255 | **0,418** | 0,400 |
| **F1** | 0,280 | **0,505** | **0,478** |
| Görüntü başına süre | 0,13 s | 0,19 s | – |

Görüntü bazlı sonuçlar `data/eval_metrics.json`, ızgara duyarlılığı ve LOO ayrıntısı `data/loo_result.json` dosyalarındadır (`scripts/evaluate_detector.py [--legacy] [--exclude ...]`, `scripts/tune_detector_loo.py`).

**Nasıl iyileşti ve neden güvenilir sayılmalı / sayılmamalı:**
- Tanı: ham aday kümesi 55 kişinin 34'ünü IoU ≥ 0,5 ile zaten kapsıyordu, ama v1 yalnızca 14'ünü seçiyordu. Darboğaz aday üretimi değil, **seçim ve kutu hizalamasıydı**. Kararlılık (kaç eşik/kapama yapılandırmasında aynı kutunun tekrar ettiği) doğru/yanlış adayı ayırmada en iyi özellikti (AUC 0,81; v1'in tek geometri skoru 0,74; en/boy oranı 0,49 ≈ şans).
- **Parametreler artık bu 10 görüntüye bakılarak seçildi** (önceki README'deki "ayarlanmamıştır" ifadesi artık geçerli değildir). Bu yüzden asıl tahmin **LOO F1 = 0,478**'dir (her görüntü için parametreler diğer 9 görüntüde seçildi, 10 turun 8'inde aynı parametre seçildi). 48 hücrelik parametre ızgarasının *en kötü* F1'i 0,337 (> v1: 0,280), medyanı 0,468; kazanç tek bir parametre noktasına bağlı değil.
- **Kutu payı kısmen etiket stiline uyumdur:** etiket kutuları sıcak çekirdekten sistematik olarak büyüktür (tüm gövde + pay). `pad` her yana %15/%8 olarak seçildi; payı 0'dan 0,2'ye artırmak F1'i tek başına ≈ 0,41 → 0,52 yapıyordu. Başka bir etiketleyici/stil için bu katsayı yeniden ayarlanmalıdır.
- **`4.jpeg` etiketleri insan değil geyiktir** (4 kutu). İnsan tespiti hedefi için bu bir etiket tutarsızlığı olabilir; dosya olduğu gibi bırakıldı. Onsuz (`--exclude 4.jpeg`): v1 F1 0,322 → v2 F1 0,500 (P 0,690, R 0,392).
- Kalan hatalar: 10.jpeg'de (25 kişi, uzak, düşük kontrast) 18 kişi hâlâ kaçırılıyor (55 kişinin %45'i bu tek görüntüde); 5.jpeg (yakın plan, gövde soğuk → parçalanma) ve 7/9.jpeg (iç içe duran kişiler) çözülmedi. Kutu iyileştirme (yarı-maksimum genişlik) denendi, kazanç vermedi ve kaldırıldı.
- Örneklem küçük ve tek kaynaklıdır; bu değerler genelleştirilemez. Sıcaklık ölçüm hatası ve solunum başarısı için ölçüm ayrıca aşağıdadır.

## Solunum algılayıcısının doğrulanması (LCAS veri seti)

Yaşam belirtisi (solunum) algılayıcısı önce simülasyonla, ardından gerçek kayıtlarla sınanmıştır. Gerçek veriyle sınamak için [LCAS Thermal Physiological Monitoring Dataset](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/lcas-thermal-physiological-monitoring-dataset/) kullanılır (Optris PI-450 termal kamera, radyometrik veri: °C = (ham − 1000) / 10, referans solunum olay kaydı; lisans CC BY-NC-SA 3.0, yalnızca ticari olmayan kullanım — veri setinin kendisi depoya eklenmez, `data/validation/` git'e girmez).

**Sonuç: Bu yöntemle solunum, LCAS kayıtlarında referansla doğrulanamadı (olumsuz bulgu).**

5 kişinin hepsinde (Joao, anestis, Claudio, Manuel, Jaime; yaklaşık 26–27 Hz Optris PI-450 kaydı, `scripts/lcas_batch.py` ile çalıştırıldı) 40 sn'lik pencerelerde otomatik ROI ile algılama oranı 0 çıktı; ortalama mutlak hata 13–19 nefes/dk. Dört ROI yapılandırması (sabit, sabit − arka plan, baş takipli, baş takipli − arka plan) denendi, hiçbirinde tutarlı iyileşme olmadı (yalnızca Jaime'de bir yapılandırma pencerelerin %20'sinde ±3 nefes/dk içinde kaldı). Olay-tetikli ortalama tanılamasında (referans kullanan, başarım ölçütü olmayan bir tanı) beş testten yalnızca Jaime anlamlı çıktı (p=0,0099, sınırda); Joao (0,079) ve Manuel (0,059) anlamlı değil, anestis (0,63) ve Claudio (0,50) sinyal göstermedi.

| Kişi | fps | Algılama oranı | Ort. hata (nefes/dk) | ±3 içinde | Olay-tetikli p |
|---|---|---|---|---|---|
| Joao | 26,9 | 0,0 | 13,52 | 0,0 | 0,079 |
| anestis | 26,5 | 0,0 | 18,55 | 0,0 | 0,634 |
| Claudio | 26,8 | 0,0 | 14,39 | 0,0 | 0,495 |
| Manuel | 26,4 | 0,0 | 12,96 | 0,0 | 0,059 |
| Jaime | 26,5 | 0,0 | 15,62 | 0,0 | 0,0099 |

Gözlemler ve sınırlar:
- Sabit ROI ortalama serisinde yaklaşık 1–1,5 °C'lik ani basamaklar görüldü (kamera kaymaları/yeniden kalibrasyon olabilir; kesin neden belirlenmedi). Solunum genliği bu basamakların çok altında kalıyor. Ardışık özdeş ROI değeri oranı kayıtlarda %6–7 çıktı (yinelenen kareler).
- Başarısızlığın nedeni bilinmemektedir: kayıtta solunum bulunmaması, ROI'nin yanlış seçilmesi, kamera/sensör gürültüsü ya da algılayıcının kendisi olabilir. Bu sonuç "kişi nefes almıyor" anlamına gelmez, "bu yöntem bu kayıtlarda referansı yakalayamadı" anlamına gelir.
- Otomatik ROI sezgiseldir (en sıcak bağlı bileşen). Algılayıcı eşikleri bu kayıtlara göre ayarlanmamıştır; çok sayıda ROI/yapılandırma deneyip en iyisini seçmek seçim yanlılığı yaratacağından tüm sonuçlar raporlanmıştır.
- `scripts/lcas_batch.py` tüm kişiler için tek komutla yeniden üretir (`--bags`, `--truth`, `--out`).

1. Veri setinden bir kişinin `.bag` dosyasını ve aynı kişinin `*_respiration.csv` dosyasını indirin (ikisinin zaman damgası aynı olmalı, örn. `2016-11-22-14-23-08-Claudio`).
2. Rosbag'i inceleyin (gerçek kare hızı, konu adı, kodlama; hiçbir şey yazmaz):
```bash
pip install rosbags numpy
python tools/lcas_rosbag_to_npz.py KAYIT.bag --info
```
3. Dönüştürün ve doğrulayın:
```bash
python tools/lcas_rosbag_to_npz.py KAYIT.bag --out data/validation/kayit.npz
cd backend
python scripts/validate_breathing.py --npz ../data/validation/kayit.npz --reference ../data/validation/KISI_respiration.csv --roi auto --roi-preview ../data/validation/roi.png --out ../data/validation/breathing_result.json --plot ../data/validation/breathing.png
```

Betik, ROI (`auto` = en sıcak bölge; ya da `--roi x,y,w,h`) ortalama sıcaklık serisini çıkarır ve 40 sn'lik pencerelerde algılayıcının nefes/dakika tahminini referanstaki nefes olaylarının ortanca aralığıyla karşılaştırır. Raporlanan ölçütler: referansı olan pencerelerde algılama oranı, ortalama/ortanca mutlak hata (nefes/dk) ve ±3 nefes/dk içinde kalan pencere oranı. `--roi-preview` ile ROI kutusunu gözle kontrol edin; otomatik ROI sezgiseldir. İki bilgisayarın saati farklıysa `--offset` kullanın.

## Solunum: alternatif klasik yöntemler (gerçek veride DOĞRULANMADI)

Mevcut algılayıcı LCAS'ta başarısız olduğundan (yukarıda), `app/services/breathing_methods.py` içinde alternatifler yazıldı. **Bu geliştirme sırasında LCAS rosbag verisine erişilemedi; aşağıdakiler gerçek veride ölçülmüş başarım DEĞİLDİR**, yalnızca birim testleri (`tests/test_breathing_methods.py`, sentetik sinyal, matematiksel doğruluk sınaması) ve çalışma mekanizmasının sentetik gösterimidir.

Yöntemler: (1) basamak onarımı (birinci farkta MAD tabanlı sıçrama kırpma), (2) arka plan serisiyle ortak kayma çıkarma, (3) Welch + özilinti + histerezisli sıfır geçiş hız kestirimi ve en az iki yöntemin uyuşmasını isteyen uzlaşı kapısı, (4) karo başına solunum bandı güç oranı haritası ve işaret/faz hizalı tutarlı karo birleştirme.

Sentetik sınamalardan çıkan, gerçek veride sınanması gereken **hipotezler**:
- **Basamaklar mevcut algılayıcıyı kör ediyor olabilir.** Temiz solunum + 1–1,2 °C'lik iki basamakta mevcut algılayıcı 10 denemenin ≥ 8'ini kaçırırken, basamak onarımlı hat ≥ 8'ini yakaladı. Mekanizma: basamaklar 1/f arka plan eğrisini şişirir ve tepe/arka plan testi geçilemez hale gelir. Bu, LCAS'taki "5 kişide 0 algılama" bulgusuyla uyumludur ama onu **kanıtlamaz**; kayıtlarda basamaklar gerçekten ana neden mi, `scripts/breathing_methods_compare.py` ile sınanmalıdır.
- **Bedeli yanlış pozitiftir.** Aynı rastgele-sürüklenme gürültü modelinde (hiç solunum yok): mevcut algılayıcı basamaksız 40 sn'de ≈ %12, basamaklı ≈ %0 (kör); onarımlı hat basamak olsa da olmasa da ≈ %5–9 (40 sn), ≈ %4–5 (60 sn); uzlaşı kapısı yanlış pozitifi azaltır ama sıfırlamaz (tasarım gereği hiçbir zaman artıramaz). Önceki README'deki "%2–4 / %0" değerleri farklı bir gürültü modeline aittir.
- **Seçim yanlılığı gerçek bir tuzaktır.** ROI/karo/işareti sınanan sinyalle aynı veriden seçmek, saf gürültüden bile solunum bandı tepesi üretir (testte ölçüldü). Bu yüzden tutarlı karo birleştirme kaydın bir yarısında seçilir, diğerinde sınanır (çapraz-parça).

LCAS'ta tüm yöntemleri aynı pencerelerle, hiçbirini seçmeden karşılaştırmak için:
```bash
cd backend
python scripts/breathing_methods_compare.py --npz ../data/validation/kayit.npz --reference ../data/validation/KISI_respiration.csv --out-dir ../data/validation/methods
```
Çıktı: M0 (taban çizgisi, README'deki sonucu yeniden üretir) … M5 satırlarının tamamı (algılama oranı, ortalama hata, ±3 nefes/dk içinde oran). `scripts/breathing_locate.py` ve `scripts/breathing_windows.py` ROI konumlama ve pencere dökümü için eklenmiştir. Gerçek veride yanlış pozitif oranı da ölçülmelidir (örn. referans olayları kaydırılmış/boş pencerelerde); aksi halde algılama oranı tek başına yanıltıcıdır. Bu yöntemler API'ye **bağlanmadı**: `/api/v1/analyze-video` mevcut algılayıcıyı kullanmaya devam eder.

## Veri seti belgelendirmesi

Kullanılan gerçek termal kamera veri setleri (aşağıdaki bağlantılar ve lisans/radyometri bilgileri veri setlerinin yayın sayfalarından ayrıca doğrulanmalıdır):

| Veri seti | Kullanım amacı | Erişim | Radyometrik °C? | Video / doğrulama etiketi | Lisans notu |
|---|---|---|---|---|---|
| FLIR ADAS Thermal Dataset | İnsan tespiti örnek görüntüleri | [https://www.flir.com/oem/adas/adas-dataset-form/](https://oem.flir.com/solutions/automotive/adas-dataset-form/#anchor1)  | 16 bit görüntüler var; kameraya özgü kalibrasyonla °C'ye çevrilmeden doğrudan °C kabul edilmemelidir | Kare tabanlı, nesne etiketli; solunum etiketi yok | FLIR'in veri seti koşulları (genellikle araştırma amaçlı) |
| KAIST Multispectral Pedestrian Dataset | İnsan tespiti örnek görüntüleri | https://soonminhwang.github.io/rgbt-ped-detection/ | Hayır (8 bit görüntü) | Yaya kutu etiketi; solunum etiketi yok | Araştırma amaçlı; yayın sayfasındaki koşullara bakın |
| LLVIP | Düşük ışıkta insan tespiti örnek görüntüleri | https://bupt-ai-cz.github.io/LLVIP/ | Hayır (8 bit kızılötesi) | Kutu etiketli; solunum etiketi yok | Yalnızca araştırma amaçlı; yayın sayfasındaki koşullara bakın |
| LCAS Thermal Physiological Monitoring Dataset | Solunum doğrulaması | https://lcas.lincoln.ac.uk/wp/research/data-sets-software/lcas-thermal-physiological-monitoring-dataset/ | Evet (Optris PI-450, °C = (ham − 1000) / 10) | Evet, solunum olay referansı (5 kişi) | CC BY-NC-SA 3.0, ticari olmayan |

`data/samples` içindeki 10 görüntü yukarıdaki FLIR, KAIST ve LLVIP veri setlerinden alınmıştır. **Hangi dosyanın hangi veri setinden geldiği dosya bazında kaydedilmemiştir;** bilinen dosyalar için bu bilgi eklenmelidir. 8 bit JPEG örneklerden °C hesaplanamaz; bu görüntülerde sıcaklık değerleri DN (görece) cinsindendir. Radyometrik çalışma yalnızca LCAS verisiyle yapılmıştır.

Şartnamede önerilen Zenodo, IEEE DataPort ve akademik veri setleri bu çalışmada incelenmemiştir.

## Şartnameye göre eksikler (güncel)

- **Gerçek sıcaklık (°C):** `/api/v1/analyze` artık 16 bit tek kanallı TIFF/PNG için `raw_offset` ve `raw_scale` form alanlarıyla °C = (ham − offset) / scale hesaplar (ortalama, min/max, çevre farkı, histogram °C olur). Formül kameraya özgüdür ve kullanıcı tarafından verilir; sistem kalibrasyonu doğrulamaz, sıcaklık ölçüm hatası referans veriyle ölçülmemiştir. Arayüzde görüntü seçilince "Radyometrik sıcaklık" ofset/ölçek alanları görünür.
- **Yaşam belirtisi:** LCAS ile gerçek doğrulama yapıldı ve olumsuz çıktı (yukarıdaki bölüm). Bulgu yalnızca keşif amaçlıdır.
- **Başarım:** Dedektör iyileştirildi: F1 0,28 → 0,505 (LOO 0,478; P 0,639, R 0,418). Recall hâlâ düşük (uzak/yoğun kalabalık, yakın plan parçalanması) ve parametreler küçük bir etiketli kümeye bakılarak seçildi; farklı kaynak/çevre koşullarında bağımsız bir test kümesiyle ölçülmelidir.
- **Solunum:** Alternatif klasik yöntemler kodlandı ve birim testlerle sınandı, fakat gerçek LCAS kaydında ÖLÇÜLMEDİ; yukarıdaki betikle yerelde çalıştırılmalıdır.
- **Veri seti belgelendirmesi:** Veri setleri tabloda belgelendi; 10 örnek görüntünün dosya bazında kaynağı kayıtlı değildir.

## Önemli teknik sınırlamalar

1. Aday bölgeler doğrulanmış kişi değildir. Eşikleme ve geometri, insanı sıcak nesnelerden, hayvanlardan, yansımalardan ya da araziden güvenilir biçimde ayıramaz.
2. Video ROI eşleştirmesi basit bir en yakın merkez sezgisidir; kamera hareketi, örtülme ve kesişen kişiler iz kimliğini bozabilir.
3. Video analizinde zamansal sinyal DN cinsinden gri seviye piksel yoğunluğudur; °C yalnızca tek görüntü API'sinde, kullanıcı formülüyle hesaplanır.
4. Solunum bandındaki periyodiklik keşif amaçlıdır ve gerçek LCAS kayıtlarında doğrulanamamıştır (yukarıya bakın). Algılayıcı, tepe gücünü sinyalin kendi 1/f arka plan eğrisiyle karşılaştırır ve en az 3 tam döngü ister. Yanlış olumlu oranları simülasyonla ölçülmüştür: hiç solunum yokken (beyaz/pembe gürültü, rastgele sürüklenme) yanlış olumlu oranı 20 sn'lik sinyalde yaklaşık %2–4, 60 sn'lik sinyalde yaklaşık %0 çıkmıştır; gürültü genliğine eşit bir periyodik bileşen yaklaşık %95+ yakalanır. Gerçek kamera gürültüsü (otomatik kazanç, hareket, hava akımı) bunlardan farklıdır, bu oranlar gerçek başarım değildir. Olumlu bileşen nefes almanın ya da yaşamın kanıtı değildir; olumsuz sonuç da ölümün kanıtı değildir.
5. Kameraya özgü radyometrik çözücü yoktur; yalnızca kullanıcının verdiği doğrusal formül desteklenir.
6. Yalnızca 10 etiketli görüntüyle ölçüm yapılmıştır (v2: F1 0,505; LOO 0,478); parametreler bu görüntülere bakılarak seçilmiştir, bağımsız test kümesi yoktur. Sıcaklık ölçüm hatası bilinmemektedir, solunum algılama LCAS'ta doğrulanamamıştır ("Dedektör değerlendirmesi" bölümüne bakın). Hayvanlar insanlardan ayrılamaz, yakın plan özneler parçalara bölünebilir, küçük öznelerden oluşan yoğun kalabalıklar eksik sayılır.
7. PostgreSQL analiz üst verisini ve sonuç JSON'unu saklar. Yüklenen kaynak medya dosyalarının kendisi veritabanında ya da nesne depolamada arşivlenmez.

## Güvenlik

Bu bir araştırma prototipidir; tıbbi cihaz ya da doğrulanmış bir arama-kurtarma yaşam algılayıcısı değildir. Çıktısı, kurtarma, triyaj ya da yaşam/ölüm kararlarında asla tek dayanak olarak kullanılmamalıdır. İnsan denetimi ve bağımsız kurtarma prosedürleri vazgeçilmezdir.

API belgeleri: `http://localhost:8000/docs`

## YOLO kişi tespiti ve manuel termal etiketleme

Bu geliştirme dalında tek görüntü analizi için YOLO tabanlı kişi dedektörü eklendi. Video analiz hattı şimdilik mevcut klasik takip yöntemini kullanır.

### Kurulum ve çalışma

Backend ortamında:
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env  # mevcut .env dosyanız varsa üzerine yazmayın; YOLO satırlarını ekleyin
uvicorn app.main:app --reload
```

İlk YOLO çalıştırmasında YOLO_MODEL ile belirtilen ağırlıklar yerelde yoksa Ultralytics bunları indirebilir. Varsayılan yolo11n.pt, COCO üzerinde eğitilmiş genel amaçlı bir başlangıç ağırlığıdır; termal görüntüler üzerinde eğitilmiş değildir. Dolayısıyla termal görüntülerde sonuçlar zayıf olabilir. Model yüklenemezse API klasik dedektöre geri döner ve yanıtta detection_warning alanı görünür. DETECTOR_BACKEND=classical ile klasik dedektör seçilebilir.

### Elle kutu çizme

1. React arayüzünde bir JPG/PNG/TIFF/BMP görüntüsü seçin.
2. Etiketleme / YOLO eğitimi sekmesine geçin.
3. Her kişinin çevresine fareyle sürükleyerek kutu çizin. Kutunun içine tıklayıp seçin; Delete ile silin.
4. İnsan bulunmayan ama kontrol edilmiş görüntüyü sıfır kutuyla kaydedin (negatif örnek).
5. Etiketleri kaydet ile görüntü ve etiketleri backend'e gönderin.

POST /api/v1/annotations görüntüyü inference hattıyla aynı 8-bit gri seviye gösterimine dönüştürür; koordinatları normalize edilmiş YOLO biçiminde class x_center y_center width height olarak kaydeder. Kaynak veri data/yolo_dataset/images/all ve labels/all altında tutulur. Bu klasör Git'e eklenmez. GET /api/v1/annotations/status etiketli örnek sayısını verir.

### YOLO modelini termal veriye uyarlama

Yeterli ve çeşitli görüntü etiketlendikten sonra:
```bash
cd backend
python scripts/train_yolo.py --model yolo11n.pt --epochs 100 --imgsz 640 --batch 8
```

Betik sabit seed ile train/validation ayrımı yapar, veri YAML dosyasını üretir ve fine-tuning başlatır. En iyi ağırlık varsayılan olarak backend/runs/yolo/thermal-person/weights/best.pt altında oluşur. Sonra .env içinde YOLO_MODEL=runs/yolo/thermal-person/weights/best.pt ve DETECTOR_BACKEND=yolo değerlerini kullanıp backend'i yeniden başlatın.

Eğitim/validation verisi küçükse metrikler güvenilir olmaz; aynı sahnenin ardışık karelerini train ve validation'a dağıtmak veri sızıntısı yaratabilir. Kayıt/sahne bazlı ayrım betik tarafından `group_id` üzerinden yapılır; en az iki farklı kaynak grubu gerekir. Ayrıca model seçimi için eğitimde kullanılmayan ayrı bir test kümesi tutun.

Önemli: Kutuları çizmek modeli anında öğretmez. Önce yeterli etiket birikir, ardından eğitim betiği çalıştırılır. COCO başlangıç modeli ve ince ayar sonrası model için Precision, Recall, F1 ve IoU tabanlı bağımsız termal test gerekir. Bu prototip tıbbi veya arama-kurtarma yaşam/ölüm kararı için tek başına kullanılamaz.

### Etiketli kümede Precision / Recall / F1 ölçümü

Eğitim betiği `val` ayrımını hazırladıktan sonra backend klasöründen:

```bash
python scripts/evaluate_detector.py --dataset ../data/yolo_dataset --split val --backend yolo --vis ../data/yolo_eval
```

Klasik dedektörle aynı kümede karşılaştırma:

```bash
python scripts/evaluate_detector.py --dataset ../data/yolo_dataset --split val --backend classical --vis ../data/classical_eval
```

Eski klasik parametrelerle A/B testi için `--legacy` eklenebilir. Betik ayrıca eski `ground_truth.json` formatını `--images` ve `--truth` ile destekler. Gerçek genelleme başarımı için validation sırasında kullanılmayan ayrı bir test kümesi saklayın; eğitimde kullanılan görüntülerdeki metrikler başarı göstergesi olarak sunulmamalıdır.
