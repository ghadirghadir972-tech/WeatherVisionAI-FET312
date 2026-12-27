# Bu dosya GhadirMAMushtaha_23040301133_HayaKarbouj_24040301041_WeatherVisionAI_FET312_1.ipynb not defterinden dışa aktarıldı (kod hücreleri aynen, Markdown hücreleri yorum olarak).
# Sonuçlar not defterinden üretildi; çalıştırmak için not defterini kullanın (bkz. README).

# %% [markdown]
# # WeatherVision AI — Not Defteri 1: Veri, temel modeller ve A modeli (sıfırdan CNN)
# **FET312 Derin Öğrenme · Final projesi** · Hazırlayan: **Ghadir M A Mushtaha** (23040301133)
#
# **Araştırma sorusu:** Aynı veri bölünmesi ve karşılaştırılabilir eğitim bütçesiyle, ImageNet üzerinde önceden eğitilmiş
# MobileNetV2 (B modeli), sıfırdan eğitilen CNN'den (A modeli) daha yüksek makro-F1 sağlar mı?
#
# Bu not defterindeki adımlar:
# 1. Veriyi indirip denetliyoruz (bozuk dosya, kopya görüntü, çelişkili etiket).
# 2. Katmanlı ve gruplu bölünmeyi oluşturup `splits/split.csv` dosyasına kaydediyoruz ve sızıntı kontrolü yapıyoruz.
# 3. Görüntüleri bir kez küçültüp önbelleğe yazıyoruz; normalleştirme istatistiklerini **yalnızca eğitim kümesinden** hesaplıyoruz.
# 4. Temel modelleri (çoğunluk sınıfı, lojistik regresyon) doğrulama kümesinde ölçüyoruz.
# 5. A modelini basit başlatıp (A1) adım adım büyütüyoruz (A2: BatchNorm, A3: dördüncü blok); bütün seçimleri
#    doğrulama kümesiyle yapıyoruz ve seçilen sürümü 3 tohumla eğitiyoruz.
#
# **Test kümesi bu not defterinde hiç kullanılmıyor;** bütün modeller seçildikten sonra Not Defteri 2'nin sonunda
# yalnızca bir kez kullanılıyor.
#
# **Not (v2):** İlk çalışmamızda test değerlendirmesi aşamalı yapılmıştı. Kurala tam uymak için bütün deneyleri yeni bir
# bölünmeyle (tohum 2027) ve yeni bir sonuç klasörüyle baştan yaptık.

# %% [markdown]
# ## 0. Kurulum
# Colab'da **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçilmeli. Veri hazırlama ve temel modeller CPU'da
# da çalışır, ama CNN eğitimi GPU olmadan çok yavaş.
#
# `HIZLI_DENEME = True` yapılırsa her eğitim 1 epoch ve küçük alt kümelerle yapılır. Bu yalnızca kodun hatasız çalıştığını
# görmek için; sonuçlar ayrı bir klasöre yazılır, gerçek sonuçlara karışmaz.

# %%
import copy, json, math, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix

HIZLI_DENEME = False      # True: 1 epoch + küçük alt kümelerle hızlı kontrol

# Sınıflar: klasör adları alfabetik sırada (etiket numarası = listedeki sıra)
CLASSES = ["dew", "fogsmog", "frost", "glaze", "hail", "lightning",
           "rain", "rainbow", "rime", "sandstorm", "snow"]
DISP = ["Dew", "Fog/Smog", "Frost", "Glaze", "Hail", "Lightning",
        "Rain", "Rainbow", "Rime", "Sandstorm", "Snow"]
NUM_CLASSES = len(CLASSES)

SPLIT_SEED = 2027         # bölünme tohumu (v2: yeni bölünme)
SEEDS = [42, 123, 2026]   # her son model bu 3 tohumla eğitilir
CACHE_SIZE = 232          # kısa kenar 232 -> 232x232 merkez kırpma (MobileNetV2 ağırlıklarının boyutu)
IMG_SIZE = 224            # modele giren görüntü: 3 x 224 x 224 (A ve B için aynı)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BATCH_SIZE = 64
NUM_WORKERS = 2
WEIGHT_DECAY = 1e-4
PATIENCE = 5              # erken durdurma: doğrulama makro-F1 5 epoch iyileşmezse dur
EPOCHS_A = 30
EPOCHS_B1 = 15
EPOCHS_B2 = 15            # B1 + B2 <= 30 epoch = A'nın bütçesi (adil karşılaştırma)
EPOCHS_B3 = 15            # B1 + B3 <= 30 epoch
if HIZLI_DENEME:
    EPOCHS_A = EPOCHS_B1 = EPOCHS_B2 = EPOCHS_B3 = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"   # GPU'da karma duyarlık (float16): daha hızlı, daha az bellek

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print("PyTorch", torch.__version__, "| torchvision", torchvision.__version__, "| cihaz:", device)
if device.type == "cpu":
    print("UYARI: GPU yok. Eğitim hücreleri için T4 GPU seçin.")

# %%
# Google Drive: proje klasörü (splits/ burada) ve sonuçların yazılacağı klasör
try:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJE = Path("/content/drive/MyDrive/WeatherVisionAI_v2")
    CIKTI = Path("/content/drive/MyDrive/WeatherVisionAI_v2_sonuclar")
    ONBELLEK = Path("/content/onbellek")
except ImportError:          # Colab dışında çalıştırırken (not defteri notebooks/ içinde)
    PROJE = Path("..")
    CIKTI = Path("../sonuclar")
    ONBELLEK = Path("../onbellek")

if HIZLI_DENEME:
    CIKTI = CIKTI.parent / (CIKTI.name + "_hizli_deneme")

RUNS = CIKTI / "runs"                # her eğitimin geçmişi ve sonucu (JSON)
CKPT = CIKTI / "checkpoints"         # model ağırlıkları
FIG = CIKTI / "sekiller"
for p in [PROJE / "splits", CIKTI, RUNS, CKPT, FIG, ONBELLEK]:
    p.mkdir(parents=True, exist_ok=True)
print("Proje klasörü:", PROJE)
print("Sonuçlar     :", CIKTI)

# %% [markdown]
# ## 1. Veri setini indirme
# Veri seti: Kaggle "Weather Image Recognition" (J. Bhathena, lisans CC0). Önce `kagglehub` ile indirmeyi deniyoruz;
# olmazsa Drive'a elle yüklenen ZIP dosyası açılıyor (README'de anlatıldı).

# %%
# Önce kagglehub; olmazsa Drive'a elle yüklenen ZIP (ayrıntı yukarıdaki açıklamada)
def find_dataset_root(base):
    """11 sınıf klasörünün hepsini içeren klasörü bulur."""
    for d in [Path(base)] + [p for p in Path(base).rglob("*") if p.is_dir()]:
        if set(CLASSES).issubset({p.name.lower() for p in d.iterdir() if p.is_dir()}):
            return d
    raise FileNotFoundError(f"{base} altında sınıf klasörleri bulunamadı")

try:
    import kagglehub
    DATA_ROOT = find_dataset_root(kagglehub.dataset_download("jehanbhathena/weather-dataset"))
except Exception as e:
    print("kagglehub ile indirilemedi:", e)
    zip_yolu = Path("/content/drive/MyDrive/weather-dataset.zip")   # Kaggle sayfasından indirilen ZIP
    if not Path("/content/data").exists():
        os.system(f"unzip -q '{zip_yolu}' -d /content/data")
    DATA_ROOT = find_dataset_root("/content/data")
print("Veri klasörü:", DATA_ROOT)

# %% [markdown]
# ## 2. Veri kalitesi denetimi
# Eğitimden önce her dosyayı açıp kontrol ediyoruz:
# * Dosya okunabiliyor mu? Biçimi, renk modu ve boyutu ne?
# * **MD5:** dosya içeriğinin özeti. Aynı MD5 = birebir aynı dosya.
# * **dHash:** görüntünün 9 × 8 gri küçük hâlinden çıkan 64 bitlik özet. Aynı dHash = büyük ihtimalle aynı fotoğrafın
#   farklı bir kaydı (yakın kopya).
#
# Yakın kopyaları silmiyoruz ama bölünmede aynı tarafa koyuyoruz. Böylece eğitimdeki bir fotoğrafın kopyası doğrulama ya da
# testte çıkmıyor (sızıntı olmuyor).

# %%
def dhash(img):
    """64 bitlik fark özeti: komşu pikseller arasındaki parlaklık farkının işareti."""
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"

import hashlib
rows = []
for cls in CLASSES:
    for f in sorted((DATA_ROOT / cls).rglob("*")):
        if not f.is_file():
            continue
        row = {"relpath": f"{cls}/{f.relative_to(DATA_ROOT / cls).as_posix()}", "label": cls,
               "readable": False, "format": None, "mode": None, "width": None, "height": None,
               "md5": hashlib.md5(f.read_bytes()).hexdigest(), "dhash": None}
        try:
            with Image.open(f) as im:
                im.verify()                      # bozuk dosya varsa burada hata verir
            with Image.open(f) as im:
                row["format"], row["mode"] = im.format, im.mode
                im = ImageOps.exif_transpose(im).convert("RGB")
                row["width"], row["height"] = im.size
                row["dhash"] = dhash(im)
            row["readable"] = True
        except Exception as e:
            print("okunamadı:", f, e)
        rows.append(row)
audit = pd.DataFrame(rows)
print("Bulunan dosya:", len(audit), "| okunamayan:", (~audit["readable"]).sum())

# %%
# Kopyalar:
#  - aynı MD5 ama farklı sınıf  -> çelişkili etiket, tüm kopyaları çıkar
#  - aynı MD5, aynı sınıf       -> birini tut, diğerlerini çıkar
audit["keep"] = audit["readable"]
audit["exclude_reason"] = np.where(audit["readable"], "", "okunamadı")
for md5, g in audit[audit["keep"]].groupby("md5"):
    if len(g) < 2:
        continue
    if g["label"].nunique() > 1:
        audit.loc[g.index, ["keep", "exclude_reason"]] = [False, "çelişkili etiket"]
    else:
        audit.loc[g.sort_values("relpath").index[1:], ["keep", "exclude_reason"]] = [False, "birebir kopya"]

# Yakın kopyalar: aynı dHash'e sahip görüntüler aynı gruba girer.
# Düz / tek renk görüntüler tesadüfen aynı dHash'i verebilir; bu yüzden 5'ten kalabalık gruplar birleştirilmez.
audit["group_id"] = np.arange(len(audit))
kept = audit[audit["keep"]]
near_groups = 0
for h, g in kept.groupby("dhash"):
    if 2 <= len(g) <= 5 and h not in ("0" * 16, "f" * 16):
        audit.loc[g.index, "group_id"] = g.index.min()
        near_groups += 1

kept = audit[audit["keep"]]
print("Çıkarılanlar:", audit.loc[~audit["keep"], "exclude_reason"].value_counts().to_dict())
print("Kalan görüntü:", len(kept))
print("RGB olmayan modlar:", kept.loc[kept["mode"] != "RGB", "mode"].value_counts().to_dict())
print("Biçimler:", kept["format"].value_counts().to_dict())
print("Olası yakın kopya grubu:", near_groups)
print("Genişlik min / ortanca / max:", kept["width"].min(), int(kept["width"].median()), kept["width"].max())
print("Yükseklik min / ortanca / max:", kept["height"].min(), int(kept["height"].median()), kept["height"].max())
audit.to_csv(CIKTI / "audit.csv", index=False)

# %% [markdown]
# ## 3. Eğitim / doğrulama / test bölünmesi
# Bölünme **katmanlı ve gruplu**: `StratifiedGroupKFold(n_splits=20)`, tohum `SPLIT_SEED` (2027). 20 kattan 3'ü test,
# 3'ü doğrulama, 14'ü eğitim (≈ %70 / %15 / %15).
# * **Katmanlı:** her sınıfın oranı üç bölünmede de aynı kalıyor.
# * **Gruplu:** aynı yakın kopya grubundaki görüntüler aynı bölünmeye düşüyor.
#
# Bölünme ilk çalıştırmada oluşturulup `splits/split.csv` dosyasına kaydediliyor; dosya varsa okunuyor. **Bütün modeller
# bu dosyayı kullanıyor.** Ardından sızıntı kontrolü yapıyoruz.

# %%
from sklearn.model_selection import StratifiedGroupKFold

def make_split(kept, seed):
    kept = kept.reset_index(drop=True).copy()
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.full(len(kept), -1)
    y = kept["label"].map(CLASSES.index)
    for k, (_, te) in enumerate(sgkf.split(kept, y, kept["group_id"])):
        fold[te] = k
    kept["label_idx"] = y
    kept["split"] = np.select([fold <= 2, fold <= 5], ["test", "val"], "train")
    kept["fold"] = fold
    return kept[["relpath", "label", "label_idx", "split", "fold", "group_id", "md5", "width", "height"]]

SPLIT_FILE = PROJE / "splits" / "split.csv"
if SPLIT_FILE.exists():
    split_df = pd.read_csv(SPLIT_FILE)                       # kayıtlı bölünme (her modelde aynı)
    print("Kayıtlı bölünme okundu:", SPLIT_FILE)
else:
    split_df = make_split(audit[audit["keep"]], SPLIT_SEED)
    split_df.to_csv(SPLIT_FILE, index=False)
    print("Yeni bölünme oluşturuldu ve kaydedildi:", SPLIT_FILE)
print("Bölünmedeki dosyalar denetimde 'tutulan' dosyalarla aynı mı:",
      set(split_df["relpath"]) == set(audit.loc[audit["keep"], "relpath"]))

# Sızıntı kontrolü: aynı dosya (MD5) ya da aynı yakın kopya grubu iki farklı bölünmede olmamalı
print("Bölünmeler arası ortak MD5:", int((split_df.groupby("md5")["split"].nunique() > 1).sum()),
      "| ortak grup:", int((split_df.groupby("group_id")["split"].nunique() > 1).sum()))

tablo = pd.crosstab(split_df["label"], split_df["split"])[["train", "val", "test"]]
tablo.loc["TOPLAM"] = tablo.sum()
print(tablo)
split_df.to_csv(CIKTI / "split.csv", index=False)        # Not Defteri 2 buradan okur

# %% [markdown]
# ## 4. Ön işleme ve önbellek
# Görüntü boyutları çok farklı (genişlik 117 ile 4.863 piksel arası). Büyük JPEG'leri her epoch'ta yeniden açmak çok yavaş
# olacağı için her görüntüyü **bir kez** işleyip tek bir NumPy dosyasına (önbellek) yazıyoruz:
# 1. EXIF yönüne göre döndür, RGB'ye çevir (gri, RGBA ve paletli görüntüler de var),
# 2. kısa kenarı 232 piksele küçült (bilineer),
# 3. ortadan 232 × 232 kırp.
#
# 232 değeri MobileNetV2 ağırlıklarının ön işlemesinden geliyor (`weights.transforms()`: 232 → 224). Adil karşılaştırma
# için A modeline de aynı girdiyi veriyoruz. Önbellekteki satır sırası `split_df` ile aynı.

# %%
def kare_yukle(path, size=CACHE_SIZE):
    """Görüntüyü açar, kısa kenarı size yapar ve ortadan size x size kırpar."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        nw, nh = max(size, round(w * s)), max(size, round(h * s))
        im = im.resize((nw, nh), Image.BILINEAR)
        l, t = (nw - size) // 2, (nh - size) // 2
        im = im.crop((l, t, l + size, t + size))
        return np.asarray(im, dtype=np.uint8)

cache_file = ONBELLEK / f"goruntuler_{CACHE_SIZE}.npy"
if not cache_file.exists():
    arr = np.zeros((len(split_df), CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    for i, rel in enumerate(split_df["relpath"]):
        cls, dosya = rel.split("/", 1)
        arr[i] = kare_yukle(DATA_ROOT / cls / dosya)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(split_df)} görüntü hazır")
    np.save(cache_file, arr)
    del arr
arr = np.load(cache_file, mmap_mode="r")    # mmap: diskten parça parça okur, bütün görüntüleri belleğe yüklemez
print("Önbellek:", arr.shape, arr.dtype)

# %%
# Şekil 1: eğitim kümesinden her sınıf için 2 örnek
rng = np.random.RandomState(0)
fig, axes = plt.subplots(2, NUM_CLASSES, figsize=(NUM_CLASSES * 1.05, 2.4))
tr = split_df[split_df["split"] == "train"]
for j, cls in enumerate(CLASSES):
    for i, k in enumerate(rng.choice(tr.index[tr["label"] == cls].values, size=2, replace=False)):
        axes[i, j].imshow(arr[k]); axes[i, j].axis("off")
    axes[0, j].set_title(DISP[j], fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "fig1_samples.png", dpi=200, bbox_inches="tight"); plt.show()

# Şekil 2: her bölünmede sınıf başına görüntü sayısı
t = pd.crosstab(split_df["label"], split_df["split"]).reindex(CLASSES)[["train", "val", "test"]]
ax = t.rename(columns={"train": "Eğitim", "val": "Doğrulama", "test": "Test"}).plot.bar(figsize=(8, 3.2), width=0.8)
ax.set_xticklabels(DISP, rotation=30, ha="right"); ax.set_xlabel(""); ax.set_ylabel("Görüntü sayısı")
ax.bar_label(ax.containers[0], fontsize=6.5)
plt.tight_layout(); plt.savefig(FIG / "fig2_class_distribution.png", dpi=200, bbox_inches="tight"); plt.show()
print(f"En büyük / en küçük sınıf: {t.sum(axis=1).max()} / {t.sum(axis=1).min()} = {t.sum(axis=1).max() / t.sum(axis=1).min():.1f} kat")

# %% [markdown]
# ### 4.1 Normalleştirme istatistikleri ve sınıf ağırlıkları (yalnızca eğitim kümesinden)
# * **Normalleştirme (A modeli):** kanal ortalaması ve standart sapmasını **yalnızca eğitim görüntülerinden** (ortadaki
#   224 × 224 bölge) hesaplıyoruz. Doğrulama veya test görüntülerini kullanmak sızıntı olurdu. B modeli ise ağırlıklarının
#   beklediği ImageNet istatistiklerini kullanıyor.
# * **Sınıf ağırlıkları:** sınıflar dengesiz olduğu için ters frekans ağırlıklarını hesaplıyoruz: $w_c = N / (K \cdot n_c)$.
#   Böylece az örnekli bir sınıftaki hata kayıpta daha çok sayılıyor. Ağırlıklı kaybın kullanılıp kullanılmayacağına A
#   modelinin hiperparametre aramasında doğrulama kümesiyle karar veriliyor.

# %%
train_idx = np.where(split_df["split"].values == "train")[0]
off = (CACHE_SIZE - IMG_SIZE) // 2
s, ss, cnt = np.zeros(3), np.zeros(3), 0
for start in range(0, len(train_idx), 256):
    b = arr[train_idx[start:start + 256], off:off + IMG_SIZE, off:off + IMG_SIZE].astype(np.float64) / 255.0
    s += b.sum(axis=(0, 1, 2)); ss += (b ** 2).sum(axis=(0, 1, 2)); cnt += b.shape[0] * IMG_SIZE * IMG_SIZE
OWN_MEAN = (s / cnt).tolist()
OWN_STD = np.sqrt(ss / cnt - (s / cnt) ** 2).tolist()
print("Eğitim ortalaması:", np.round(OWN_MEAN, 4), "| std:", np.round(OWN_STD, 4))

counts = np.bincount(split_df.loc[train_idx, "label_idx"], minlength=NUM_CLASSES)
class_w = (counts.sum() / (NUM_CLASSES * counts)).tolist()
print(pd.Series(np.round(class_w, 2), index=DISP).to_string())
json.dump({"mean": OWN_MEAN, "std": OWN_STD, "class_weights": class_w}, open(CIKTI / "norm_ve_agirliklar.json", "w"), indent=1)

# %% [markdown]
# ### 4.2 Dataset, dönüşümler ve DataLoader
# * **Eğitim:** `RandomResizedCrop(224, scale=(0.6, 1.0))` + yatay çevirme. Veri artırma yalnızca eğitimde.
# * **Doğrulama ve test:** yalnızca ortadan 224 × 224 kırpma; böylece her epoch'un doğrulama skoru aynı görüntülerle ölçülüyor.
# * **Kullanmadıklarımız:** renk oynaması (gökkuşağı, kum fırtınası ve sisi ayıran ipucu renk) ve dikey çevirme
#   (gökyüzü hep yukarıda).
# * **Normalleştirme:** A için kendi eğitim istatistiklerimiz, B için ImageNet ortalama/std'si.

# %%
def make_transforms(mean, std, train):
    # Önbellekteki görüntüler uint8 tensör (3 x 232 x 232); ConvertImageDtype onları [0, 1] aralığına getirir
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(mean, std)])
    return transforms.Compose([
        transforms.CenterCrop(IMG_SIZE),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean, std)])


class WeatherDataset(Dataset):
    """Önbellekteki görüntülerden (N, 232, 232, 3) seçilen indeksleri döndürür."""
    def __init__(self, indices, transform):
        self.indices = np.asarray(indices)
        self.labels = split_df["label_idx"].values[self.indices]
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(arr[self.indices[i]])).permute(2, 0, 1)   # H x W x C -> C x H x W
        return self.transform(x), int(self.labels[i])


def seed_worker(worker_id):
    # DataLoader işçilerinde de NumPy / random tohumu sabit olsun (veri artırma tekrarlanabilir)
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def make_loaders(mean, std, seed, train_idx=None):
    loaders = {}
    for split in ["train", "val", "test"]:
        idx = np.where(split_df["split"].values == split)[0]
        if split == "train" and train_idx is not None:
            idx = train_idx
        if HIZLI_DENEME:
            idx = idx[::8]
        ds = WeatherDataset(idx, make_transforms(mean, std, train=(split == "train")))
        g = torch.Generator(); g.manual_seed(seed)
        loaders[split] = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=(split == "train"),
                                    num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                                    worker_init_fn=seed_worker, generator=g)
    return loaders

# %%
# Kontrol: veri artırmalı birkaç eğitim görüntüsü (normalleştirmeyi geri alarak çiziyoruz)
x, y = next(iter(make_loaders(OWN_MEAN, OWN_STD, seed=0)["train"]))
x = x[:12] * torch.tensor(OWN_STD).view(1, 3, 1, 1) + torch.tensor(OWN_MEAN).view(1, 3, 1, 1)
fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
for ax, img, lab in zip(axes.flat, x, y):
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1)); ax.set_title(DISP[lab], fontsize=9); ax.axis("off")
plt.suptitle("Veri artırmalı eğitim görüntüleri (A modeli hattı)"); plt.tight_layout(); plt.show()
print("Yığın şekli:", tuple(x.shape))

# %% [markdown]
# ## 5. Metrikler
# Ana metrik **makro-F1**: sınıflar dengesiz olduğu için her sınıfa eşit ağırlık veriyor (doğruluk ise büyük sınıfları
# kayırır). Yanında doğruluk, makro kesinlik, makro duyarlılık ve sınıf bazında duyarlılık da hesaplanıyor.

# %%
def compute_metrics(y_true, y_pred):
    labels = list(range(NUM_CLASSES))
    return {"macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
            "macro_recall": recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
            "per_class_recall": recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist(),
            "per_class_f1": f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist()}

def count_params(model):
    """(eğitilebilir, toplam) parametre sayısı"""
    return (sum(p.numel() for p in model.parameters() if p.requires_grad),
            sum(p.numel() for p in model.parameters()))


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

# %% [markdown]
# ## 6. Temel modeller (yalnızca doğrulama)
# CNN modellerinin basit yöntemlerden gerçekten daha iyi olup olmadığını görmek için iki referans:
# * **Çoğunluk sınıfı:** eğitim kümesinde en sık görülen sınıfı her görüntü için tahmin eder.
# * **Lojistik regresyon:** ortadaki 224 × 224 bölge 32 × 32'ye küçültülüp düzleştirilir (3.072 öznitelik). `StandardScaler`
#   yalnızca eğitim kümesinde fit edilir; `C ∈ {0,001; 0,01; 0,1}` doğrulama makro-F1'ine göre seçilir.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

def small_features(idx, size=32):
    out = np.empty((len(idx), size * size * 3), dtype=np.float32)
    for j, i in enumerate(idx):
        im = Image.fromarray(np.asarray(arr[i, off:off + IMG_SIZE, off:off + IMG_SIZE]))
        out[j] = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32).ravel() / 255.0
    return out

y_all = split_df["label_idx"].values
val_idx = np.where(split_df["split"].values == "val")[0]

majority = np.bincount(y_all[train_idx]).argmax()
m_maj = compute_metrics(y_all[val_idx], np.full(len(val_idx), majority))
print(f"Çoğunluk sınıfı = {CLASSES[majority]}: doğrulama makro-F1 {m_maj['macro_f1']:.3f}, doğruluk {m_maj['accuracy']:.3f}")

Xtr, Xva = small_features(train_idx), small_features(val_idx)
logreg_search, best = [], None
for c in [0.001, 0.01, 0.1]:
    t0 = time.time()
    lr_model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=42))
    lr_model.fit(Xtr, y_all[train_idx])
    m = compute_metrics(y_all[val_idx], lr_model.predict(Xva))
    logreg_search.append({"C": c, "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"], "fit_seconds": time.time() - t0})
    print(f"  LogReg C={c}: doğrulama makro-F1 {m['macro_f1']:.3f}, doğruluk {m['accuracy']:.3f}")
    if best is None or m["macro_f1"] > best[1]["macro_f1"]:
        best = (lr_model, m, logreg_search[-1])
joblib.dump(best[0], CKPT / "logreg.joblib")
n_lr = best[0][-1].coef_.size + best[0][-1].intercept_.size
print("Seçilen C:", best[2]["C"], "| parametre sayısı:", n_lr)
json.dump({"Majority": {"class": CLASSES[majority], "val": m_maj, "params_trainable": 0},
           "LogReg": {"best_C": best[2]["C"], "search": logreg_search, "val": best[1], "params_trainable": int(n_lr),
                      "fit_seconds": best[2]["fit_seconds"]}},
          open(CIKTI / "baselines_val.json", "w"), indent=1)

# %% [markdown]
# **Not (lojistik regresyon):** Sonuçlar ve seçilen C değeri yukarıdaki çıktıda. Temel model yalnızca alt sınır
# olarak kullanılıyor; CNN modellerinin onu açıkça geçmesi gerekiyor.

# %% [markdown]
# ## 7. A modeli: sıfırdan CNN (A1)
# İlk ve en basit sürüm **A1** (proje önerisindeki mimari):
# * 3 evrişim bloğu; her blokta Conv 3×3 (padding 1), ReLU ve MaxPool 2×2. Kanallar 32 → 64 → 128.
# * Global ortalama havuzlama: her öznitelik haritası tek bir sayıya iniyor, böylece son katman küçük kalıyor (128 → 11).
# * Dropout(0,3) ve 11 çıkışlı doğrusal katman.
#
# Ağırlıklar PyTorch'un varsayılan başlatmasıyla rastgele başlıyor; önceden eğitilmiş hiçbir ağırlık kullanılmıyor.

# %%
class WeatherCNN(nn.Module):
    """A modeli: 3 evrişim bloğu (3->32->64->128), her blokta Conv 3x3 + ReLU + MaxPool 2x2;
    sonra global ortalama havuzlama, Dropout(0.3) ve 11 çıkışlı Linear."""
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))

# Her katmandan sonra çıktı şeklini ve parametre sayısını yazdır (A1 başlangıç mimarisi, Rapor 7.2; son sürüm A3 Rapor Tablo 4'te)
model_a = WeatherCNN()
x = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
rows = []
for i, blk in enumerate(model_a.features):
    x = blk(x)
    rows.append({"katman": f"Blok {i + 1}: Conv2d({blk[0].in_channels}, {blk[0].out_channels}, 3, padding=1) + ReLU + MaxPool2d(2)",
                 "çıktı şekli": " × ".join(map(str, x.shape[1:])), "parametre": sum(p.numel() for p in blk.parameters())})
rows.append({"katman": "AdaptiveAvgPool2d(1) + Flatten + Dropout(0.3)", "çıktı şekli": "128", "parametre": 0})
rows.append({"katman": "Linear(128, 11)", "çıktı şekli": "11", "parametre": sum(p.numel() for p in model_a.fc.parameters())})
layer_tbl = pd.DataFrame(rows)
print(layer_tbl.to_string(index=False))
print("Eğitilebilir / toplam parametre:", count_params(model_a))
layer_tbl.to_csv(CIKTI / "A_layer_table.csv", index=False)

# %% [markdown]
# ### 7.1 Uzun eğitimden önce sağlama kontrolü
# 1. **Başlangıç kaybı:** rastgele ağırlıklarla model 11 sınıf arasında kararsız olmalı, yani kayıp
#    $\ln 11 \approx 2{,}40$ civarında çıkmalı.
# 2. **Tek yığın testi:** model tek bir yığını ezberleyebilmeli. Kayıp düşmüyorsa modelde, kayıpta veya optimizer'da
#    hata var demektir.

# %%
set_seed(0)
model = WeatherCNN().to(device)
xb, yb = next(iter(make_loaders(OWN_MEAN, OWN_STD, seed=0)["train"]))
xb, yb = xb.to(device), yb.to(device)
model.eval()
with torch.no_grad():
    print(f"Başlangıç kaybı: {nn.functional.cross_entropy(model(xb), yb).item():.3f}  (beklenen ≈ {math.log(NUM_CLASSES):.3f})")
model.train()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(1, 151):
    loss = nn.functional.cross_entropy(model(xb), yb)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f"adım {step}: tek yığın kaybı {loss.item():.3f}")
del model

# %% [markdown]
# **Sağlama kontrolünün sonucu:** başlangıç kaybı beklenen ln 11 ≈ 2,40 değerine yakın olmalı ve tek yığın kaybı
# düzenli düşmeli (yukarıdaki çıktı). Bu iki koşul sağlanıyorsa model ve eğitim döngüsü doğru çalışıyor demektir.

# %% [markdown]
# ## 8. Eğitim ve değerlendirme döngüsü
# A, B1, B2 ve B3 aynı fonksiyonlarla eğitiliyor; böylece sonuç farkı eğitim kodundan değil modelden geliyor (adil karşılaştırma).
# * `run_epoch`: optimizer verilirse bir epoch eğitir; verilmezse `model.eval()` modunda ve gradyan hesaplamadan
#   değerlendirir. GPU'da karma duyarlık (float16) kullanılır.
# * `fit`: her epoch sonunda doğrulamada ölçer ve doğrulama **makro-F1**'i en iyi olan epoch'un ağırlıklarını saklar
#   (eşitlikte doğrulama kaybı düşük olan). 5 epoch iyileşme olmazsa durur (erken durdurma). Doğrulama makro-F1'i 2 epoch
#   iyileşmezse öğrenme oranı yarıya iner (`ReduceLROnPlateau`).
# * Donmuş BatchNorm katmanları eğitimde de `eval` modunda kalır; böylece ImageNet istatistikleri değişmez (B modeli için).
# * Her eğitimin sonucu `runs/` klasörüne JSON, ağırlıkları `checkpoints/` klasörüne yazılır. Colab bağlantısı koparsa
#   hücreyi yeniden çalıştırmak yeterli: biten eğitimler tekrar yapılmaz, dosyadan okunur.

# %%
def set_frozen_bn_eval(model):
    """Parametreleri donmuş BatchNorm katmanları koşu istatistiklerini güncellemesin."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    """optimizer verilirse bir epoch eğitir, verilmezse değerlendirir. (kayıp, metrikler, y, tahmin, olasılık) döndürür."""
    train = optimizer is not None
    model.train(train)
    if train:
        set_frozen_bn_eval(model)
    total_loss, n, ys, preds, probs = 0.0, 0, [], [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # GPU'da float16 ile ileri geçiş: daha hızlı, daha az bellek
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                out = model(x)
                loss = criterion(out.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                # GradScaler: float16'da çok küçük gradyanların sıfıra yuvarlanmasını önler
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(y); n += len(y)
            ys.append(y.cpu()); preds.append(out.argmax(1).cpu()); probs.append(out.float().softmax(1).detach().cpu())
    y_true, y_pred = torch.cat(ys).numpy(), torch.cat(preds).numpy()
    return total_loss / n, compute_metrics(y_true, y_pred), y_true, y_pred, torch.cat(probs).numpy()


def fit(model, loaders, optimizer, criterion, max_epochs, name, epoch_offset=0):
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    history = []
    best_f1, best_loss, best_epoch, best_state, wait = -1.0, float("inf"), 0, None, 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        te = time.time()
        tr_loss, tr_m, *_ = run_epoch(model, loaders["train"], criterion, optimizer, scaler)
        va_loss, va_m, *_ = run_epoch(model, loaders["val"], criterion)
        # lr doğrulama makro-F1'ine göre azalır (mode="max": büyük olan iyidir)
        sched.step(va_m["macro_f1"])
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": ep + epoch_offset, "train_loss": tr_loss, "train_acc": tr_m["accuracy"],
                        "train_macro_f1": tr_m["macro_f1"], "val_loss": va_loss, "val_acc": va_m["accuracy"],
                        "val_macro_f1": va_m["macro_f1"], "lr": lr, "seconds": time.time() - te})
        # en iyi epoch: doğrulama makro-F1'i en yüksek olan (eşitlikte doğrulama kaybı düşük olan)
        improved = va_m["macro_f1"] > best_f1 or (va_m["macro_f1"] == best_f1 and va_loss < best_loss)
        if improved:
            best_f1, best_loss, best_epoch, wait = va_m["macro_f1"], va_loss, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
        print(f"[{name}] ep {ep + epoch_offset:02d} | eğitim kayıp {tr_loss:.3f} F1 {tr_m['macro_f1']:.3f} | "
              f"doğr. kayıp {va_loss:.3f} F1 {va_m['macro_f1']:.3f} acc {va_m['accuracy']:.3f} | lr {lr:.1e} | "
              f"{time.time() - te:.0f} sn" + ("  *" if improved else ""))
        if wait >= PATIENCE:
            print(f"[{name}] erken durdurma: {PATIENCE} epoch iyileşme yok (en iyi epoch {best_epoch + epoch_offset})")
            break
    model.load_state_dict(best_state)       # en iyi doğrulama epoch'unun ağırlıklarına dön
    return {"history": history, "best_epoch": best_epoch, "epochs_run": len(history),
            "train_seconds": time.time() - t0}


def save_run(res, model):
    torch.save(model.state_dict(), CKPT / f"{res['name']}.pt")
    with open(RUNS / f"{res['name']}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def load_run(name):
    """Bu eğitim daha önce tamamlandıysa sonucunu döndürür, yoksa None."""
    if (RUNS / f"{name}.json").exists() and (CKPT / f"{name}.pt").exists():
        print(f"[{name}] daha önce tamamlanmış, sonuç dosyadan okundu.")
        return json.load(open(RUNS / f"{name}.json", encoding="utf-8"))
    return None


def make_criterion(class_weighted):
    if class_weighted:
        return nn.CrossEntropyLoss(weight=torch.tensor(class_w, dtype=torch.float32, device=device))
    return nn.CrossEntropyLoss()


# %% [markdown]
# ## 9. A1: hiperparametre seçimi (tohum 42, yalnızca doğrulama)
# * **Arama uzayı:** öğrenme oranı {1e-3, 3e-4} × sınıf ağırlıklı kayıp {hayır, evet} = 4 çalıştırma.
# * **Sabit ayarlar:** Adam, ağırlık azaltma 1e-4, yığın 64, en fazla 30 epoch.
# * **Seçim:** doğrulama makro-F1'i en yüksek ayar (eşitlikte doğrulama doğruluğu). Seçilen sınıf ağırlığı kararı B modelinde
#   de aynen kullanılıyor.
#
# Bir çalıştırma T4'te yaklaşık 9 dakika sürüyor (4 çalıştırma ≈ 35 dk).

# %%
def run_a(lr, class_weighted, seed, train_idx=None, name=None):
    name = name or f"A_lr{lr:g}_cw{int(class_weighted)}_seed{seed}"
    res = load_run(name)
    if res is not None:
        return res
    set_seed(seed)
    loaders = make_loaders(OWN_MEAN, OWN_STD, seed, train_idx)
    model = WeatherCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = make_criterion(class_weighted)
    out = fit(model, loaders, optimizer, criterion, EPOCHS_A, name)
    _, va_m, *_ = run_epoch(model, loaders["val"], criterion)       # en iyi epoch'un ağırlıklarıyla
    res = {"name": name, "model": "A", "seed": seed, "hp": {"lr": lr, "class_weighted": class_weighted},
           **out, "val": va_m, "params_trainable": count_params(model)[0], "params_total": count_params(model)[1]}
    save_run(res, model)
    return res

# %%
A_GRID = [(1e-3, False), (1e-3, True), (3e-4, False), (3e-4, True)]
search = []
for lr, cw in A_GRID:
    r = run_a(lr, cw, seed=SEEDS[0])
    search.append({"lr": lr, "class_weighted": cw, "val_macro_f1": r["val"]["macro_f1"], "val_accuracy": r["val"]["accuracy"],
                   "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "train_seconds": r["train_seconds"]})
search = pd.DataFrame(search).sort_values(["val_macro_f1", "val_accuracy"], ascending=False)
print(search.round(4).to_string(index=False))
A_BEST = {"lr": float(search.iloc[0]["lr"]), "class_weighted": bool(search.iloc[0]["class_weighted"])}
print("Seçilen A ayarı:", A_BEST)
json.dump({"best_hp": A_BEST, "search": search.to_dict("records")}, open(CIKTI / "A_selection.json", "w"), indent=1)

# %% [markdown]
# ## 10. A modelini adım adım büyütme (tohum 42, yalnızca doğrulama)
# Değerlendirme ölçütleri A modeli için "basit başla, adım adım büyüt" diyor. A1 en basit sürüm; iki adım daha deniyoruz:
# * **A2** = A1 + BatchNorm (her blokta Conv → BatchNorm → ReLU → MaxPool, evrişimde bias yok).
# * **A3** = A2 + dördüncü blok (256 kanal).
#
# Diğer her şey A1'in seçilen ayarıyla aynı (öğrenme oranı, sınıf ağırlığı, en fazla 30 epoch, aynı veri ve erken durdurma).
# En iyi sürüm doğrulama makro-F1'ine göre seçiliyor. Süre (T4): her eğitim ≈ 9 dk.

# %%
class WeatherCNN2(nn.Module):
    """A2 / A3: her blokta Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2."""
    def __init__(self, channels=(32, 64, 128), num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


A_VARIANTS = {"A2": (32, 64, 128), "A3": (32, 64, 128, 256)}


def build_a(variant):
    return WeatherCNN() if variant == "A1" else WeatherCNN2(A_VARIANTS[variant])


def run_a_var(variant, seed, lr=None):
    lr = lr or A_BEST["lr"]
    if variant == "A1":
        return run_a(lr, A_BEST["class_weighted"], seed)
    name = f"{variant}_lr{lr:g}_cw{int(A_BEST['class_weighted'])}_seed{seed}"
    res = load_run(name)
    if res is not None:
        return res
    set_seed(seed)
    loaders = make_loaders(OWN_MEAN, OWN_STD, seed)
    model = build_a(variant).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = make_criterion(A_BEST["class_weighted"])
    out = fit(model, loaders, optimizer, criterion, EPOCHS_A, name)
    _, va_m, *_ = run_epoch(model, loaders["val"], criterion)
    res = {"name": name, "model": variant, "seed": seed, "hp": {"lr": lr, "class_weighted": A_BEST["class_weighted"], "channels": list(A_VARIANTS[variant])},
           **out, "val": va_m, "params_trainable": count_params(model)[0], "params_total": count_params(model)[1]}
    save_run(res, model)
    return res


for v in ["A1", "A2", "A3"]:
    print(v, "eğitilebilir parametre:", count_params(build_a(v))[0])

# %%
steps = []
for v in ["A1", "A2", "A3"]:
    r = run_a_var(v, SEEDS[0])
    steps.append({"varyant": v, "parametre": r["params_trainable"], "val_macro_f1": r["val"]["macro_f1"],
                  "val_accuracy": r["val"]["accuracy"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                  "dakika": round(r["train_seconds"] / 60, 1)})
steps = pd.DataFrame(steps)
print(steps.round(4).to_string(index=False))
A_VAR = steps.sort_values(["val_macro_f1", "val_accuracy"], ascending=False).iloc[0]["varyant"]
print("Seçilen A sürümü:", A_VAR)

# %% [markdown]
# ### 10.1 Seçilen sürümde öğrenme oranı kontrolü (tohum 42, yalnızca doğrulama)
# A1'in öğrenme oranı Bölüm 9'da arandı. Seçilen sürüm A2 veya A3 ise diğer öğrenme oranını ({1e-3, 3e-4} içinden) bu
# sürümle de bir kez deniyoruz ve doğrulamaya göre daha iyi olanı alıyoruz. Böylece büyütülmüş model eski lr'ye
# bağlı kalmıyor.

# %%
lr_rows = []
lrs = [A_BEST["lr"]] if A_VAR == "A1" else [A_BEST["lr"], 3e-4 if A_BEST["lr"] == 1e-3 else 1e-3]
for lr in lrs:
    r = run_a_var(A_VAR, SEEDS[0], lr=lr)
    lr_rows.append({"lr": lr, "val_macro_f1": r["val"]["macro_f1"], "val_accuracy": r["val"]["accuracy"],
                    "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"]})
lr_tbl = pd.DataFrame(lr_rows).sort_values(["val_macro_f1", "val_accuracy"], ascending=False)
print(lr_tbl.round(4).to_string(index=False))
A_LR = float(lr_tbl.iloc[0]["lr"])
print(f"A'nın son ayarı: {A_VAR}, lr = {A_LR:g}, sınıf ağırlıklı kayıp = {A_BEST['class_weighted']}")

# %% [markdown]
# ### 10.2 Seçilen sürümle 3 tohum ve öğrenme eğrileri
# Tohum 42 yukarıda eğitildiği için dosyadan okunuyor; 123 ve 2026 yeni eğitiliyor. Kesikli çizgi eğitim, düz çizgi
# doğrulama.

# %%
runs_af = [run_a_var(A_VAR, s, lr=A_LR) for s in SEEDS]
f1 = [r["val"]["macro_f1"] for r in runs_af]
m, s = mean_std(f1)
print(A_VAR, "doğrulama makro-F1:", [round(v, 4) for v in f1], f"-> {m:.3f} ± {s:.3f}")
print("En iyi epoch'lar:", [r["best_epoch"] for r in runs_af], "| çalışan:", [r["epochs_run"] for r in runs_af])
print("Süre (dk):", [round(r["train_seconds"] / 60, 1) for r in runs_af])
json.dump({"final_variant": A_VAR, "lr": A_LR, "class_weighted": A_BEST["class_weighted"],
           "channels": None if A_VAR == "A1" else list(A_VARIANTS[A_VAR]),
           "steps": steps.to_dict("records"), "lr_check": lr_tbl.to_dict("records"),
           "runs": [r["name"] for r in runs_af]}, open(CIKTI / "A_final.json", "w"), indent=1)

# Şekil 3c: A1, A2, A3 (tohum 42) ve seçilen sürümün 3 tohumu
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for v, c in zip(["A1", "A2", "A3"], ["#257de0", "#e67e22", "#27ae60"]):
    h = pd.DataFrame(run_a_var(v, SEEDS[0])["history"])
    ax[0].plot(h.epoch, h.train_loss, "--", color=c, alpha=0.7)
    ax[0].plot(h.epoch, h.val_loss, color=c, label=v)
    ax[1].plot(h.epoch, h.train_macro_f1, "--", color=c, alpha=0.7)
    ax[1].plot(h.epoch, h.val_macro_f1, color=c, label=v)
for r in runs_af:
    h = pd.DataFrame(r["history"])
    line, = ax[2].plot(h.epoch, h.train_macro_f1, "--", alpha=0.7)
    ax[2].plot(h.epoch, h.val_macro_f1, color=line.get_color(), label=f"tohum {r['seed']}")
ax[0].set(title="A1 / A2 / A3: kayıp (tohum 42)", xlabel="epoch")
ax[1].set(title="A1 / A2 / A3: makro-F1 (tohum 42)", xlabel="epoch")
ax[2].set(title=f"{A_VAR} (lr {A_LR:g}): makro-F1 (3 tohum)", xlabel="epoch")
ax[0].legend(); ax[1].legend(); ax[2].legend()
plt.tight_layout(); plt.savefig(FIG / "fig3c_A_variants.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ### 10.3 Kısa yorum
# * **Adım adım büyütme işe yaradı** (tohum 42, doğrulama makro-F1): A1 0,688 → A2 (+BatchNorm) 0,749 → A3 (+4. blok) 0,820.
#   BatchNorm öğrenmeyi hızlandırdı (ilk epoch: A1 0,35, A2 0,48); dördüncü blok kapasiteyi artırdı.
# * **lr kontrolü:** A3 ile lr = 3e-4 daha kötü çıktı (0,791), lr = 1e-3'te kalındı.
# * **Seçilen A3, 3 tohum:** doğrulama makro-F1 0,820 / 0,825 / 0,799 → 0,815 ± 0,014. En iyi epoch'lar 29, 27, 27: model
#   30 epoch'a kadar iyileşti; eğitim ve doğrulama eğrileri yakın, aşırı öğrenme yok.
# * A1 aramasında sınıf ağırlıklı kayıp doğrulamada daha iyi çıkmadı (0,667 ve 0,688), bu yüzden ağırlıksız kayıp kullanıldı.

# %% [markdown]
# Not Defteri 1 burada bitiyor. Sırada **Not Defteri 2** var: B modeli (B1, B2, B3), son seçim, test (yalnızca bir
# kez), karşılaştırma tablosu ve hata analizi. Not Defteri 2; `split.csv`, normalleştirme istatistikleri, temel model ve
# A modeli sonuçlarını (`A_final.json`) `WeatherVisionAI_v2_sonuclar` klasöründen okuyor.
