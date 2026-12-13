# Yapay Zeka Destekli Montaj Sıralamasının Otomatik Tespiti ve Denetimi

Bu depo, Assembly101 tabanlı bir video anomali tespiti projesinin otokodlayıcı (autoencoder) kullanan anomali tespiti bölümünü içermektedir. Amaç, önceden çıkarılmış video ve el pozu (hand-pose) özniteliklerini kullanarak, çok açılı montaj videolarındaki anormal veya hatalı montaj eylemlerini tespit etmektir.

## Nihai sistem **TSM + El Pozu özniteliklerini** kullanır, **her kamera açısı için ayrı bir otokodlayıcı** eğitir ve kamera düzeyindeki anomali skorlarını **karar düzeyinde maksimum füzyon (decision-level max fusion)** ile birleştirir.

## 1. Projenin Motivasyonu

Montaj süreçleri genellikle birden fazla kamera açısından kaydedilir. Yapılan bir hata bir kameradan net bir şekilde görülebilirken, başka bir kameradan daha az görünür olabilir. Bu nedenle, tüm kamera açılarından gelen görüntüleri tek bir büyük havuzlanmış veri kümesi olarak değerlendirmek yerine, bu proje her kamera açısını ayrı ayrı değerlendirir ve ardından anomali skorlarını karar düzeyinde birleştirir.

Temel fikir şudur:

1. Doğru montaj pencerelerinden (windows) normal montaj düzenini öğrenmek.
2. Normal öznitelik vektörlerini düşük hata ile yeniden yapılandırmak (reconstruct).
3. Anormal pencereler için daha yüksek yeniden yapılandırma hatası üretmek.
4. Yeniden yapılandırma hatası bir eşik değerini (threshold) aştığında anomalileri tespit etmek.
5. Birden fazla kamera açısından gelen anomali kanıtlarını birleştirmek.

---

## 2. Veri Kümesi ve Öznitelik Gösterimi

Projede, Assembly101 videolarından çıkarılan öznitelik dosyaları kullanılmaktadır. Ham videolar doğrudan otokodlayıcıya verilmez. Bunun yerine, öznitelik çıkarma aşaması sabit uzunluktaki video pencerelerinden sayısal öznitelik vektörleri üretir.

Seçilen nihai öznitelik gösterimi şu şekildedir:

- **TSM görsel öznitelikleri**
- **3D el pozu / el nirengi noktası (hand landmark) öznitelikleri**
- **Pencere tabanlı (window-based) gösterim**
- **Kamera başına öznitelik dosyaları**

Kamera başına nihai TSM öznitelik dosyalarının şu dizin altında bulunması beklenmektedir:

```text
per_camera_tsm/
├── train_features_correct_tsm_C10095.npy
├── train_features_correct_tsm_C10118.npy
├── train_features_correct_tsm_C10119.npy
├── train_features_correct_tsm_C10390.npy
├── train_features_correct_tsm_C10404.npy
├── test_features_tsm_C10095.npy
├── test_features_tsm_C10118.npy
├── test_features_tsm_C10119.npy
├── test_features_tsm_C10390.npy
├── test_features_tsm_C10404.npy
├── test_features_tsm_window_labels_C10095.npy
├── test_features_tsm_window_labels_C10118.npy
├── test_features_tsm_window_labels_C10119.npy
├── test_features_tsm_window_labels_C10390.npy
└── test_features_tsm_window_labels_C10404.npy

```

Nihai kurulumda:

- `correct` (doğru) pencereler normal olarak kabul edilir.
- `mistake` (hata) ve `correction` (düzeltme) pencereleri değerlendirme sırasında anomali olarak kabul edilir.
- Model yalnızca doğru/normal pencereler üzerinde eğitilir.

---

## 3. Genel İş Hattı (Pipeline)

Nihai anomali tespiti iş hattı şu şekildedir:

```text
Montaj videosu
    ↓
Pencere tabanlı öznitelik çıkarma
    ↓
TSM + El Pozu öznitelik vektörü
    ↓
Kamera başına ayrı otokodlayıcı
    ↓
Kamera başına yeniden yapılandırma hatası
    ↓
Kamera başına eşik değeri karşılaştırması
    ↓
Kamera başına normalize edilmiş anomali skoru
    ↓
Kameralar arası maksimum füzyon (Max fusion)
    ↓
Normal / Anomali kararı

```

Nihai sistem kare tabanlı (frame-based) değil, **pencere tabanlıdır (window-based)**. Demoda, görselleştirme amacıyla her tahmin yaklaşık bir kare/zaman aralığına eşlenir.

---

## 4. Neden Otokodlayıcı (Autoencoder)?

Anomali verileri sınırlı ve çok çeşitli olabileceği için bu projede otokodlayıcı kullanılmıştır. Olası her hata türüne ait birçok örnek içeren denetimli bir sınıflandırıcı (supervised classifier) eğitmek yerine, otokodlayıcı yalnızca normal montaj düzenini öğrenir.

Test sırasında:

```text
Düşük yeniden yapılandırma hatası  → Normal
Yüksek yeniden yapılandırma hatası → Anomali

```

Model, anomali sınıflarını doğrudan öğrenmez. Normal öznitelik kalıplarını yeniden yapılandırmayı öğrenir. Hata (mistake) ve düzeltme (correction) örnekleri yalnızca değerlendirme aşamasında kullanılır.

---

## 5. Neden Kamera Başına Modeller?

İlk olarak, havuzlanmış (pooled) çok açılı deneyler test edildi. Havuzlanmış kurulumda, farklı kameralardan gelen öznitelikler tek bir eğitim havuzuna yerleştirildi ve tek bir otokodlayıcı tüm kamera dağılımlarını birlikte öğrenmeye çalıştı.

Ancak her kamera açısının kendine özgü bir görsel dağılımı vardır. Tek bir havuzlanmış model normal bölgeyi çok genişletebilir ve anomali ayrımını azaltabilir.

Bu nedenle nihai sistem şunları kullanır:

```text
C10095  → Otokodlayıcı 1
C10118  → Otokodlayıcı 2
C10119  → Otokodlayıcı 3
C10390  → Otokodlayıcı 4
C10404  → Otokodlayıcı 5

```

Test zamanında her kamera kendi anomali skorunu üretir. Bu skorlar kameraya özgü eşik değeriyle normalize edilir ve füzyon (birleştirme) yöntemi kullanılarak bir araya getirilir.

Seçilen nihai füzyon stratejisi şudur:

```text
max fusion (maksimum füzyon)

```

Bu, herhangi bir kamera bir anomaliyi güçlü bir şekilde tespit ederse, nihai sistemin o pencereyi anormal olarak işaretleyeceği anlamına gelir.

---

## 6. Özellik Çıkarma Süreci

Özellik çıkarma işleminden önce `videos/` klasöründeki bağlantı dosyasından videoları indirip ilgili klasöre yerleştirmeniz gerekmektedir.

`main.py` scripti ile çıkarılacak tabloların türleri aşağıdaki argümanlarla belirlenebilir:

```bash
# Sadece test verisi
python main.py --mode test

# Sadece eğitim verisi
python main.py --mode train

# Her ikisi
python main.py --mode both

# Belirli kameralarla
python main.py --mode test --cameras C10095 C10118 C10119
```

Bu çıkarım süreci sonrasında tüm kameraların özellikleri tek bir tabloda birleştirilmiş olarak kaydedilir. Hangi satırın hangi kameraya ait olduğu bu tabloda ayrıca belirtilmez. Nihai sistem olan TSM + El Pozu + Ayrıştırılmış Görüş Açıları için her kameranın özelliklerinin ayrı tablolarda bulunması gerekmektedir. Bu ayrıştırma işlemi aşağıdaki script ile gerçekleştirilir:

```bash
python FeSplitPOVRatingTSM.py
```

Elde edilen çıktılar `per_camera_tsm/` klasörüne kaydedilir ve autoencoder eğitimi için kullanılır.

> **Not:** Özellik çıkarma işlemi tüm oturumlar için tasarlanmıştır. Ancak sistemin test edilmesi amacıyla `videos/` klasörüne yalnızca tek bir video yerleştirip çalıştırılması da mümkündür. Bu durumda yalnızca mevcut videonun tabloları üretilecektir.

---

## 7. Deneysel Geliştirme Süreci

Proje üç deneysel aşamada geliştirilmiştir.

### 7.1 Aşama 1 — Baz Çizgi (Baseline) Karşılaştırması

Dosya:

```text
BaselineAutoencoderExperiments.py

```

Amaç:

- Havuzlanmış ve kamera başına otokodlayıcı stratejilerini karşılaştırmak.
- SlowFast + El Pozu ile TSM + El Pozu özniteliklerini karşılaştırmak.
- Temel füzyon yöntemlerini test etmek: ortalama (mean), maksimum (max) ve en yüksek 2 değerin ortalaması (top-2 mean).

Bu aşama şunları gösterdi:

- Havuzlanmış modeller daha zayıftı.
- Kamera başına çalışan otokodlayıcılar daha iyi performans gösterdi.
- Nihai otokodlayıcı kurulumu için TSM + El Pozu öznitelikleri, SlowFast + El Pozu özniteliklerine göre daha uygundu.

Ana çıktı dizini:

```text
BaselineAE_Results/

```

Ana çıktı özeti:

```text
BaselineAE_Results/baseline_summary.csv

```

---

### 7.2 Aşama 2 — Optimize Edilmiş Kamera Başına Deneyler

Dosya:

```text
OptimizedPerCameraAEExperiments.py

```

Amaç:

- Havuzlanmış deneyleri ana araştırmadan çıkarmak.
- Yalnızca kamera başına SlowFast ve kamera başına TSM verilerine odaklanmak.
- Farklı otokodlayıcı boyutlarını ve regülarizasyon (düzenlileştirme) ayarlarını test etmek.
- Birden fazla eşik yüzdeliğini (percentile) ve füzyon yöntemini test etmek.

Bu aşama, kamera başına TSM modellerinin en güçlü yönelim olduğunu doğruladı.

Ana çıktı dizini:

```text
OptimizedPerCameraAE_Results/

```

Ana çıktı özeti:

```text
OptimizedPerCameraAE_Results/optimized_per_camera_summary.csv

```

---

### 7.3 Aşama 3 — Nihai TSM Kamera Başına İnce Ayar (Tuning)

Dosya:

```text
FinalTSMPerCameraTuning.py

```

Amaç:

- Yalnızca seçilen nihai veri türüne odaklanmak: `per_camera_tsm`.
- Nihai otokodlayıcı varyantlarını test etmek.
- Eşik yüzdeliklerini test etmek: 70, 75, 80, 85, 90.
- Füzyon yöntemlerini test etmek: ortalama (mean), maksimum (max), en yüksek 2 değerin ortalaması (top-2 mean).
- En iyi nihai yapılandırmayı kaydetmek.

En iyi nihai yapılandırma şu şekilde belirlendi:

```text
Öznitelik türü: TSM + Hand Pose
Model türü: Kamera başına Otokodlayıcı (Per-camera Autoencoder)
Mimari: small_no_dropout
Füzyon: max
Eşik yüzdeliği (Threshold percentile): 75

```

Nihai performans:

| Metrik               | Değer  |
| -------------------- | ------ |
| Doğruluk (Accuracy)  | %91.18 |
| Kesinlik (Precision) | %77.25 |
| Duyarlılık (Recall)  | %92.49 |
| F1-skoru             | %84.19 |
| AUROC                | %95.73 |

Nihai karmaşıklık matrisi (confusion matrix) değerleri:

| Değer | Anlamı                                                            | Sayı |
| ----- | ----------------------------------------------------------------- | ---- |
| TP    | Doğru tespit edilen anomali pencereleri                           | 197  |
| FP    | Hatalı bir şekilde anomali olarak tespit edilen normal pencereler | 58   |
| FN    | Gözden kaçan anomali pencereleri                                  | 16   |
| TN    | Doğru tespit edilen normal pencereler                             | 568  |

Ana çıktı dizini:

```text
FinalTSMPerCameraAE_Results/

```

Önemli nihai dosyalar:

```text
FinalTSMPerCameraAE_Results/final_tuning_summary.csv
FinalTSMPerCameraAE_Results/final_best_config.json
FinalTSMPerCameraAE_Results/small_no_dropout/fusion/max_p75/fusion_test_results.csv
FinalTSMPerCameraAE_Results/small_no_dropout/fusion/max_p75/fusion_distribution.png

```

---

## 8. Önemli Terimler ve Metrikler

### Yeniden Yapılandırma Hatası (Reconstruction Error)

Yeniden yapılandırma hatası, yeniden yapılandırılan öznitelik vektörünün girdi öznitelik vektöründen ne kadar farklı olduğunu ölçer.

```text
reconstruction_error = mean((input_feature - reconstructed_feature)^2)

```

Düşük bir yeniden yapılandırma hatası genellikle örneğin normal eğitim verilerine benzer olduğu anlamına gelir. Yüksek bir yeniden yapılandırma hatası ise anormal bir duruma işaret eder.

### Eşik Değeri (Threshold)

Eşik değeri, bir pencerenin normal mi yoksa anormal mi olduğuna karar vermek için kullanılır.

```text
reconstruction_error > threshold → anomali
reconstruction_error ≤ threshold → normal

```

Bu projede eşik değerleri, doğrulama (validation) setindeki normal yeniden yapılandırma hatalarından hesaplanır. Bu durum, modelin doğrudan test anomalilerine göre ayarlanmasını önler.

### Kesinlik (Precision)

Kesinlik, yapılan anomali tahminlerinin ne kadar güvenilir olduğunu ölçer.

```text
Precision = TP / (TP + FP)

```

Yüksek kesinlik, modelin daha az yanlış alarm ürettiği anlamına gelir.

### Duyarlılık (Recall)

Duyarlılık, gerçek anomalilerin ne kadarının tespit edilebildiğini ölçer.

```text
Recall = TP / (TP + FN)

```

Yüksek duyarlılık, daha az anomalinin gözden kaçtığı anlamına gelir.

### F1-skoru

F1-skoru kesinlik ve duyarlılık değerlerini dengeler.

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)

```

Bu metrik, hem yanlış alarmların hem de gözden kaçan anomalilerin önemli olduğu durumlarda kullanışlıdır.

### AUROC

AUROC, anomali skorunun farklı eşik değerleri genelinde normal ve anomali örneklerini ne kadar iyi ayırabildiğini ölçer. 1.0'a yakın bir değer güçlü bir ayrımı, 0.5 civarındaki bir değer ise rastgele seviyede bir ayrımı ifade eder.

---

## 9. Demo Uygulaması

Dosya:

```text
demo_app.py

```

Streamlit demosu, tek bir videoya ait anomali tespiti sonucunu görselleştirir. Modeli yeniden eğitmez ve öznitelik çıkarmayı tekrar çalıştırmaz. Önceden hesaplanmış bir zaman çizelgesi (timeline) CSV dosyasını okur ve şunları görüntüler:

- Giriş videosu,
- Yeniden yapılandırma hatası zaman çizelgesi,
- Tespit edilen anomali aralıkları,
- Seçilen video için TP / FP / FN / TN değerleri,
- Aralık düzeyinde doğruluk,
- Pencere düzeyinde tahmin sonuçları.

### Demo Klasörü

Demo dosyalarının şu dizin altında bulunması beklenmektedir:

```text
single_video_poster_outputs_for_demo_app/

```

Beklenen yapı:

```text
single_video_poster_outputs_for_demo_app/
├── 9064-c13a_9064_C10095_timeline.csv
├── video_download_link.txt
└── 9064C10095_rgb.mp4

```

Dosya boyutu sınırlandırmaları nedeniyle video dosyası depoya doğrudan dahil edilmemiştir.

> ⚠️ **Önemli:** Demo için kullanılan video (`9064C10095_rgb.mp4`) orijinal Assembly101 videosundan farklıdır — demo amacıyla özel olarak düzenlenmiş ve kısaltılmıştır. Bu nedenle bu video özellik çıkarma (`main.py`) için kullanılmamalıdır. Özellik çıkarma işlemi için orijinal Assembly101 videolarını `videos/` klasörüne yerleştirin.

Demoyu doğru şekilde çalıştırmak için:

1. Şu klasörü açın:

```text
single_video_poster_outputs_for_demo_app/

```

2. Video indirme bağlantısını içeren metin dosyasını açın.
3. Videoyu sağlanan bağlantıdan indirin.
4. Videoyu aynı klasöre tam olarak şu isimle yerleştirin:

```text
9064C10095_rgb.mp4

```

5. Demoyu başlatın:

```bash
streamlit run demo_app.py

```

6. Yan menüde (sidebar):

- Varsayılan video yolu `single_video_poster_outputs_for_demo_app/9064C10095_rgb.mp4` dosyasını göstermelidir.
- Aynı klasördeki zaman çizelgesi CSV dosyasını yükleyin.
- FPS değerini `60` olarak bırakın.
- Pencere süresini (window duration) `2.0` saniye olarak bırakın.

---

## 10. Kurulum

Python 3.11 veya 3.13 önerilir. Bu projede Python 3.13 kullanılmıştır.

Sanal bir ortam (virtual environment) oluşturun ve aktifleştirin:

```bash
python -m venv venv

```

Windows PowerShell için:

```powershell
.\venv\Scripts\activate

```

Gerekli paketleri yükleyin:

```bash
pip install torch==2.12.0 torchvision==0.27.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

```

CUDA destekli PyTorch gerekiyorsa, PyTorch'u yerel GPU/CUDA kurulumunuza uygun olarak resmi PyTorch CUDA tekerlek (wheel) sayfasından yükleyin.

Bu projede kullanılan ortam için, NVIDIA GeForce RTX GPU ile CUDA destekli PyTorch başarıyla kullanılmıştır.

---

## 11. Sistemi Çalıştırma

Betikler, öznitelik klasörlerinin bulunduğu proje kök dizininden (project root) çalıştırılmalıdır.

Eğer bu projenin sistemlerini incelemek istiyorsanız bu komutları çalıştırabilirsiniz. demo uygulamasını çalıştırmak için ihtiyacınız olucak girdiler bu paket ile birlikte size sağlanıcaktır ama eğer extraction ve autoencoder-testing fonksiyonlarını test etmek istiyorsanız aşağıdaki adımları takip edebilirsiniz. ama eğer sadece arayüzlü demo ile çıktıları incelemek istiyorsanız Demo aşamasına atlayabilirsiniz.

### 1 : Klasöre geçiş

```bash
cd assembly-anomaly-detection
```

### 2 : Extraction

```bash
python main.py --mode test
python FeSplitPOVRatingTSM.py

```

#### 3 : Autoencoder işlemleri

eğer eğitim ve test verilerini birlikte sistemde işlenmesini istiyorsanız 3.3 aşamasını çalıştırabilirsiniz ama autoencoder modelimiz zaten eğitilmiştir. bu yüzden 3.4 aşamasındaki test verilerinin incelenmesini sağlayan scriptimizi de çalıştırabilirsiniz.

### 3.1 — Baz Çizgi (Baseline)

```bash
python BaselineAutoencoderExperiments.py

```

Beklenen ana çıktı:

```text
BaselineAE_Results/baseline_summary.csv

```

### 3.2 — Optimize Edilmiş Kamera Başına Deneyler

```bash
python OptimizedPerCameraAEExperiments.py

```

Beklenen ana çıktı:

```text
OptimizedPerCameraAE_Results/optimized_per_camera_summary.csv

```

### 3.3 — Nihai TSM Kamera Başına İnce Ayar

```bash
python FinalTSMPerCameraTuning.py

```

Beklenen ana çıktı:

```text
FinalTSMPerCameraAE_Results/final_tuning_summary.csv
FinalTSMPerCameraAE_Results/final_best_config.json

```

### 3.4 - Test Denemesi

bu işlem için "Feature Testing Enviroment" klasöründeki README.md'ye başvurabilirsiniz.

### 4 : Demo

```bash
streamlit run demo_app.py

```

---

## 12. Depo İçeriği

Önerilen nihai depo yapısı:

```text
project_root/
├── BaselineAutoencoderExperiments.py
├── OptimizedPerCameraAEExperiments.py
├── FinalTSMPerCameraTuning.py
├── demo_app.py
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── FESplitPOVRatingTSM.py
├── SlowfastExtract.py
├── BaselineAutoencoderExperimentsResults.txt
├── OptimizedPerCameraAEExperimentsResults.txt
├── FinalTSMPerCameraTuningResults.txt
├── per_camera_tsm/
│   ├── test_features_tsm_C10095.npy
│   └── test_features_tsm_window_labels_C10095.npy
│   ├── train_features_tsm_C10095.npy
│   └── test_features_tsm_C10118.npy
    .
    .
    .
├── tsm_pipeline/
│   ├── extractor.py
│   └── __init__.py
│   ├── constants.py
│   └── dataset.py
│   ├── test.py
│   └── train.py
│   ├── utils.py
├── videos/
│   ├── video-extraction-link.txt
├── single_video_poster_outputs_for_demo_app/
│   ├── 9064-c13a_9064_C10095_timeline.csv
│   └── demo-video-drive-link.txt
├──Feature_Testing_Environment
│   ├── TestEnvironment_README.md
│   └── TestSingleVideoWithFinalAE.py
│   ├── FinalTSMPerCameraAE_Results/
│   └── single_video_inference_outputs /
├──AutoencoderOutputs
│   ├── autoencoder_best.pth
│   ├── error_distribution.png
│   └── scaler.pkl
│   ├── test_results.csv
│   └── threshold.npy
├──annots/

```

---

## 13. Notlar ve Sınırlamalar

- Nihai model tam bir gerçek zamanlı iş hattı (pipeline) değildir.
- Öznitelik çıkarma işlemi, otokodlayıcı testinden önce gerçekleştirilir.
- Demo uygulaması, önceden hesaplanmış anomali skorlarını görselleştirir.
- Tespit işlemi kesin kare düzeyinde değil, pencere düzeyindedir.
- Demo grafiklerinde gösterilen kare indeksi; pencere indeksinden, FPS'ten ve pencere süresinden türetildiği için yaklaşık bir değerdir.
- Mevcut nihai model, sınırlı bir Assembly101 alt kümesi üzerinde optimize edilmiştir.
- Daha fazla video ve kamera açısı sistemin gürbüzlüğünü (robustness) artırabilir.
- Gelecekteki çalışmalar, dizi düzeyinde (sequence-level) LSTM/Transformer otokodlayıcılarını ve gerçek zamanlı öznitelik çıkarmayı içerebilir.

---

## 14. Sunum Özeti

Bu projede, TSM + El Pozu öznitelikleri ve kamera başına otokodlayıcılar kullanılarak çok açılı bir montaj anomalisi tespit sistemi geliştirilmiştir. Sistem üç deneysel aşamada test edilmiştir. İlk olarak, havuzlanmış ve kamera başına stratejiler karşılaştırılmıştır. Ardından, kamera başına SlowFast ve TSM modelleri optimize edilmiştir. Son olarak, seçilen kamera başına TSM yöntemi detaylı bir şekilde ayarlanmıştır. Nihai model, maksimum füzyon (max fusion) özellikli küçük, dropout içermeyen bir otokodlayıcı kullanmış ve %84.19 F1-skoru ile %95.73 AUROC değerine ulaşmıştır. Ayrıca, örnek bir video üzerinde tespit edilen anomali aralıklarını görselleştirmek için bir Streamlit demosu oluşturulmuştur.

