# WeatherVision AI
### FET312 – Derin Öğrenme Final Projesi

**GitHub deposu:** https://github.com/ghadirghadir972-tech/WeatherVisionAI-FET312

**Sunum videosu (YouTube):** https://youtu.be/jDHFza0y05w

## 1. Proje Hakkında

WeatherVision AI, hava olaylarını görüntüler üzerinden sınıflandırmak amacıyla geliştirilen bir derin öğrenme projesidir.

Bu çalışmada, sıfırdan oluşturulan bir Evrişimsel Sinir Ağı (CNN) ile ImageNet üzerinde önceden eğitilmiş MobileNetV2 modeli karşılaştırılmıştır. Temel amaç, aktarım öğrenmesinin sıfırdan eğitilen bir modele göre sınıflandırma performansını artırıp artırmadığını incelemektir.

**Araştırma Sorusu:**
Aynı veri bölünmesi ve karşılaştırılabilir eğitim bütçesi kullanıldığında, MobileNetV2 ile aktarım öğrenmesi sıfırdan eğitilen CNN modelinden daha yüksek makro-F1 başarısı sağlar mı?

## 2. Proje Ekibi

- **Ghadir M A Mushtaha** – 23040301133 (Not Defteri 1: veri, temel modeller, A modeli)
- **Haya Karbouj** – 24040301041 (Not Defteri 2: B modeli, test, karşılaştırma, hata analizi)

## 3. Veri Seti

Projede Kaggle platformunda yayımlanan **Weather Image Recognition** veri seti kullanılmıştır.

- Kaynak: [Weather Image Recognition – Kaggle](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) (J. Bhathena, lisans CC0)
- Başlangıçtaki görüntü sayısı: 6.862
- Veri denetimi sonrasındaki görüntü sayısı: 6.673 (187 birebir kopya ve 2 çelişkili etiket çıkarıldı)
- Sınıf sayısı: 11

Veri seti, eğitim, doğrulama ve test kümelerine ayrılmıştır: 4.666 / 1.001 / 1.006 görüntü (≈ %70 / %15 / %15). Bölünme katmanlı ve gruplu yapılmıştır (`StratifiedGroupKFold(n_splits=20)`, tohum 2027); birbirine çok benzeyen görüntüler aynı bölünmede tutulmuştur. Bütün modellerde aynı veri bölünmesi (`splits/split.csv`) kullanılarak karşılaştırmanın adil olması amaçlanmıştır.

**Veriyi edinme:** Veriyi elle indirmeye gerek yoktur; Not Defteri 1, `kagglehub` ile `jehanbhathena/weather-dataset` veri setini indirir. Bu çalışmazsa veri seti Kaggle sayfasından ZIP olarak indirilip Google Drive'da `MyDrive/weather-dataset.zip` adıyla saklanabilir; not defteri bu dosyayı açar.

**Depodaki veri seti:** Kaggle'daki orijinal ZIP, GitHub'ın dosya boyutu sınırı nedeniyle parçalara bölünerek GitHub deposunun `veri/` klasörüne konmuştur (`weather-dataset.zip.001`, `weather-dataset.zip.002`, …). Parçalar birleştirildiğinde orijinal ZIP elde edilir: Windows'ta bütün parçalar aynı klasöre indirilir ve `.001` dosyası 7-Zip ile açılır; Colab/Linux'ta `cat weather-dataset.zip.0* > weather-dataset.zip` komutu kullanılır. Oluşan dosya Drive'a `MyDrive/weather-dataset.zip` adıyla konursa Not Defteri 1 onu açar.

## 4. Kullanılan Yöntemler

Proje kapsamında aşağıdaki modeller uygulanmıştır:

**Temel Modeller**
- Çoğunluk sınıfı sınıflandırıcısı
- Lojistik Regresyon (32 × 32 piksel; C doğrulamayla seçildi)

**Model A – Sıfırdan CNN**
- A1 (3 evrişim bloğu, 94.667 parametre), A2 (+ BatchNorm) ve A3 (+ 4. blok, 391.723 parametre) olmak üzere farklı mimari aşamaları denenmiştir.
- Doğrulama sonuçlarına göre A3 modeli seçilmiştir.

**Model B – MobileNetV2**
- B1: Yalnızca sınıflandırma başlığının eğitilmesi.
- B2: Son katmanların (`features[10:]`) kısmi olarak ince ayarlanması.
- B3: Tüm katmanların ince ayarlanması.

MobileNetV2 modelinde ImageNet üzerinde önceden eğitilmiş ağırlıklar (`IMAGENET1K_V2`) kullanılmıştır. B2 ve B3, en iyi B1 ağırlıklarından başlar.

**Deney ayarları (özet)**
- Girdi 224 × 224; normalleştirme A için yalnızca eğitim kümesinden, B için ImageNet istatistikleri. Veri artırma (`RandomResizedCrop(224, scale=(0.6, 1.0))` + yatay çevirme) yalnızca eğitimde.
- Adam (ağırlık azaltma 1e-4), yığın 64, `ReduceLROnPlateau` (sabır 2), erken durdurma (doğrulama makro-F1, sabır 5), ağırlıksız çapraz entropi.
- Bütçe: A en fazla 30 epoch; B1 en fazla 15 + B2/B3 en fazla 15 epoch.
- Bütün ayarlar yalnızca doğrulama kümesine göre (tohum 42) seçilmiştir. Son modeller 42, 123 ve 2026 tohumlarıyla eğitilmiş; sonuçlar ortalama ± standart sapma olarak verilmiştir.
- En iyi A ve en iyi B, test öncesinde `sonuclar/final_selection.json` dosyasına kaydedilmiş; test kümesi bütün modeller için en sonda yalnızca bir kez kullanılmıştır.
- `sonuclar/A_layer_table.csv` başlangıç mimarisi A1'in katman tablosudur (94.667 parametre); son model A3'ün tablosu raporda Tablo 4'tedir (391.723 parametre).
- Not: İlk denemelerde test kümesi aşamalı kullanıldığı için bütün deneyler yeni bir bölünmeyle (tohum 2027) baştan yapılmıştır; bu depodaki bütün sonuçlar bu son deneylere aittir.

## 5. Deneysel Sonuçlar

Modellerin performansı makro-F1 ve doğruluk ölçütleri kullanılarak değerlendirilmiştir (test kümesi, 3 tohum ortalaması ± standart sapma).

| Model | Test Makro-F1 | Test Doğruluk |
|---|---:|---:|
| Çoğunluk sınıfı | 0,026 | 0,170 |
| Lojistik Regresyon | 0,503 | 0,556 |
| A3 – CNN | 0,823 ± 0,019 | 0,824 ± 0,018 |
| B1 – MobileNetV2 | 0,891 ± 0,004 | 0,888 ± 0,004 |
| B2 – MobileNetV2 | 0,911 ± 0,004 | 0,907 ± 0,003 |
| B3 – MobileNetV2 | 0,908 ± 0,001 | 0,904 ± 0,003 |

Sonuçlara göre MobileNetV2 modelleri, sıfırdan eğitilen CNN modelinden daha yüksek performans göstermiştir. Doğrulama sonuçlarına göre en iyi model B3 olarak belirlenmiştir (doğrulama makro-F1 0,9170; B2 0,9166). B3, A3'ü testte ≈ 0,085 puan geçmiştir. Bütün tablo: `sonuclar/comparison_table.csv`.

## 6. Proje Dosyaları

Depoda aşağıdaki dosya ve klasörler bulunmaktadır (`…` = `GhadirMAMushtaha_23040301133_HayaKarbouj_24040301041_WeatherVisionAI`):

| Dosya / Klasör | Açıklama |
|---|---|
| `notebooks/…_FET312_1.ipynb` | Not Defteri 1: veri indirme ve denetim, bölünme, ön işleme, temel modeller, A modeli |
| `notebooks/…_FET312_2.ipynb` | Not Defteri 2: B modeli, son seçim, tek seferlik test, karşılaştırma, hata analizi |
| `scripts/` | Notebook dosyalarının Python kodu biçimindeki sürümleri |
| `splits/` | Eğitim, doğrulama ve test veri bölünmesini içeren `split.csv` dosyası |
| `sonuclar/` | Deney sonuçları, model karşılaştırmaları, değerlendirme çıktıları ve şekiller |
| `requirements.txt` | Projede kullanılan Python kütüphaneleri ve sürümleri |
| `veri/` | Veri seti: Kaggle'daki orijinal ZIP, parçalara bölünmüş (lisans CC0; birleştirme için bkz. Bölüm 3) |
| `…_FET312_ProjectReport.pdf` | Proje raporu |
| `…_FET312_Presentation.pptx` | Proje sunumu |
| `…_FET312_Presentation.mp4` | Sunum videosu (MP4) |

Not defterleri, çalıştırma sonuçları ve grafiklerle birlikte kaydedilmiştir. Model ağırlıkları boyut nedeniyle GitHub deposuna eklenmemiştir; veri seti `veri/` klasöründedir.

## 7. Çalışma Ortamı ve Kullanılan Teknolojiler

Proje geliştirme ve deneyler Google Colab ortamında (T4 GPU) gerçekleştirilmiştir.

Kullanılan başlıca teknolojiler ve sürümleri:

- Python 3.13.18
- PyTorch 2.14.1
- Torchvision 0.29.1
- Scikit-learn 1.6.1
- NumPy 2.4.6
- Pandas 2.2.3
- Matplotlib 3.10.0
- Pillow 13.0.0, joblib 1.6.0, kagglehub 1.0.3

Bütün sürümler `requirements.txt` dosyasında sabitlenmiştir. Tohumlar: bölünme 2027; eğitim 42, 123, 2026. Tohumlar sabit olsa da GPU'daki bazı işlemler bit düzeyinde belirlenimci değildir; yeniden çalıştırmada küçük farklar çıkabilir.

## 8. Projenin Çalıştırılması

Proje kodları Google Colab ortamında çalıştırılabilecek şekilde hazırlanmıştır.

1. Kayıtlı bölünmeyi kullanmak için `splits/split.csv` dosyası Google Drive'da `MyDrive/WeatherVisionAI_v2/splits/` klasörüne konur. (Dosya yoksa Not Defteri 1 bölünmeyi tohum 2027 ile oluşturup oraya kaydeder.)
2. Not Defteri 1 Colab'da açılır, **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçilir ve **Tümünü çalıştır** denir. Drive bağlantısına izin verilir. Veri seti otomatik indirilir (≈ 1,5 saat).
3. Not Defteri 1 bittikten sonra Not Defteri 2 aynı şekilde çalıştırılır; Not Defteri 1'in ürettiği dosyaları okur (≈ 1 saat).
4. Sonuçlar Drive'da `MyDrive/WeatherVisionAI_v2_sonuclar/` klasörüne yazılır. Bağlantı koparsa not defterini yeniden çalıştırmak yeterlidir: tamamlanan eğitimler dosyadan okunur, tekrar yapılmaz.

Kodun hatasız çalıştığını hızlıca görmek için kurulum hücresinde `HIZLI_DENEME = True` yapılabilir (1 epoch, küçük alt kümeler, ayrı sonuç klasörü).

Deneylerin yeniden gerçekleştirilebilmesi için gerekli kodlar, veri seti ve veri bölünmesi dosyası depoda bulunmaktadır.

## 9. Sonuç

Bu proje kapsamında farklı derin öğrenme yaklaşımları kullanılarak hava durumu görüntülerinin sınıflandırılması gerçekleştirilmiştir.

Deneysel sonuçlar, ImageNet üzerinde önceden eğitilmiş MobileNetV2 modelinin sıfırdan eğitilen CNN modeline kıyasla daha yüksek sınıflandırma başarısı sağladığını göstermiştir; üç tohumun her birinde B3, A3'ten daha iyidir.

Proje, aktarım öğrenmesi ve sıfırdan model eğitimi yaklaşımlarının aynı veri seti üzerinde karşılaştırılmasını sağlamıştır.

## 10. Kaynaklar

- J. Bhathena, *Weather Image Recognition*, Kaggle, 2021.
- M. Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR, 2018.
- PyTorch Documentation: https://pytorch.org/docs/
- Torchvision Documentation: https://pytorch.org/vision/
