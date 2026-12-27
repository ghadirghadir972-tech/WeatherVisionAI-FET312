# Bu dosya GhadirMAMushtaha_23040301133_HayaKarbouj_24040301041_WeatherVisionAI_FET312_2.ipynb not defterinden dışa aktarıldı (kod hücreleri aynen, Markdown hücreleri yorum olarak).
# Sonuçlar not defterinden üretildi; çalıştırmak için not defterini kullanın (bkz. README).

# %% [markdown]
# # WeatherVision AI — Not Defteri 2: B modeli (MobileNetV2), test, karşılaştırma ve hata analizi
# **FET312 Derin Öğrenme · Final projesi** · Hazırlayan: **Haya Karbouj** (24040301041)
#
# **Ön koşul:** Not Defteri 1 tamamlanmış olmalı. Bölünme, normalleştirme istatistikleri, temel modeller ve A modeli
# sonuçları `WeatherVisionAI_v2_sonuclar` klasöründen okunuyor.
#
# **B modeli:** torchvision MobileNetV2, ImageNet ağırlıkları (`MobileNet_V2_Weights.DEFAULT` = `IMAGENET1K_V2`).
# Aynı ImageNet başlangıç noktasından üç senaryo:
# * **B1 (yalnızca başlık):** bütün `features` donuk, yalnızca yeni başlık (`Linear(1280, 11)`) eğitiliyor; en fazla
#   15 epoch, lr = 1e-3.
# * **B2 (kısmi ince ayar):** en iyi B1 ağırlıklarından başlanıyor, `features[k:]` çözülüyor ve daha küçük bir öğrenme oranıyla
#   en fazla 15 epoch eğitiliyor.
# * **B3 (tam ince ayar):** en iyi B1 ağırlıklarından başlanıyor, bütün katmanlar çözülüyor ve küçük bir öğrenme oranıyla
#   en fazla 15 epoch eğitiliyor.
#
# Önce başlığı eğitmemizin nedeni: rastgele başlatılmış bir başlıkla bütün ağı birden eğitmek, ilk adımlarda önceden
# eğitilmiş katmanlara büyük ve gürültülü gradyanlar gönderir. B'de toplam bütçe ≤ 30 epoch (B1 ≤ 15 + ince ayar ≤ 15),
# yani A ile aynı.
#
# **Sıra:** Bütün ayarlar ve en iyi A / en iyi B seçimi yalnızca doğrulama kümesiyle yapılıyor (Bölüm 4–7). Test kümesi
# **en sonda, bütün modeller için tek bir hücrede ve yalnızca bir kez** kullanılıyor (Bölüm 8).

# %% [markdown]
# ## 0. Kurulum
# Kurulum Not Defteri 1 ile aynı: Colab'da **T4 GPU** seçilmeli. `HIZLI_DENEME = True` yapılırsa her şey 1 epoch ve küçük
# alt kümelerle çalışır (yalnızca kod kontrolü için; sonuçlar ayrı bir klasöre yazılır).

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

# Not Defteri 1'in ürettiği dosyalar
assert (CIKTI / "A_final.json").exists(), "Önce Not Defteri 1'i çalıştırın."
split_df = pd.read_csv(CIKTI / "split.csv")
nw = json.load(open(CIKTI / "norm_ve_agirliklar.json"))
OWN_MEAN, OWN_STD, class_w = nw["mean"], nw["std"], nw["class_weights"]
A_FINAL = json.load(open(CIKTI / "A_final.json"))
print(split_df["split"].value_counts().to_dict())
print("A'nın son ayarı:", {k: A_FINAL[k] for k in ["final_variant", "lr", "class_weighted"]})

# %% [markdown]
# ## 1. Veri ve önbellek
# Not Defteri 1 ile aynı adımlar: veriyi indirme ve 232 × 232 önbellek. Yeni bir Colab oturumunda önbellek birkaç dakikada
# yeniden oluşturuluyor. Bölünme, Not Defteri 1'in kaydettiği `split.csv` dosyasından okunuyor.

# %%
# Veri seti: Kaggle "Weather Image Recognition" (J. Bhathena, CC0)
# Önce kagglehub ile indirmeyi dener; olmazsa Drive'a elle yüklenen ZIP'i açar.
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

# %% [markdown]
# ### 1.1 Dataset, dönüşümler ve DataLoader
# Not Defteri 1 (Bölüm 4.2) ile aynı: eğitimde `RandomResizedCrop(224, scale=(0.6, 1.0))` + yatay çevirme, doğrulama ve
# testte yalnızca merkez kırpma. B modeli ImageNet ortalama/std'si ile normalleştiriliyor, çünkü önceden eğitilmiş
# ağırlıklar bu girdiyi bekliyor.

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

# %% [markdown]
# ### 1.2 Eğitim ve değerlendirme döngüsü
# Not Defteri 1 (Bölüm 8) ile birebir aynı fonksiyonlar; A, B1, B2 ve B3'ün aynı kodla eğitilmesi adil karşılaştırmanın bir parçası.
# * `run_epoch`: optimizer varsa bir epoch eğitir, yoksa değerlendirir.
# * `fit`: doğrulama makro-F1'i en iyi epoch'un ağırlıklarını saklar; 5 epoch iyileşme yoksa durur; doğrulama makro-F1'i
#   2 epoch iyileşmezse `ReduceLROnPlateau` öğrenme oranını yarıya indirir.
# * `set_frozen_bn_eval`: donmuş BatchNorm katmanları eğitimde de `eval` modunda kalır, ImageNet istatistikleri değişmez.
#   B1'de bütün omurga, B2'de `features[:k]` donuk olduğu için bu burada önemli; B3'te hiçbir katman donuk değil.
# * Biten eğitimler `runs/` ve `checkpoints/` klasörlerinden okunur, tekrar yapılmaz.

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
# ### 1.3 A modeli
# A modelinin tanımları Not Defteri 1 ile aynı (A1: `WeatherCNN`, A2 / A3: `WeatherCNN2`). A burada yeniden eğitilmiyor;
# Not Defteri 1'in kaydettiği ağırlıklar yalnızca en sondaki test için yükleniyor.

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



class WeatherCNN2(nn.Module):
    """A2 / A3 (Not Defteri 1, Bölüm 10): Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2."""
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



def build_a(final):
    return WeatherCNN() if final["final_variant"] == "A1" else WeatherCNN2(final["channels"])


def read_run(name):
    return json.load(open(RUNS / f"{name}.json", encoding="utf-8"))


runs_a = [read_run(n) for n in A_FINAL["runs"]]
print(A_FINAL["final_variant"], "doğrulama makro-F1:", [round(r["val"]["macro_f1"], 4) for r in runs_a])

# %% [markdown]
# ## 2. B modeli: MobileNetV2 ve dondurma / çözme
# * Ağırlıklarla gelen ön işlemeyi (`weights.transforms()`) yazdırıp kontrol ediyoruz: 232'ye yeniden boyutlandırma,
#   224 merkez kırpma, ImageNet ortalama/std. Bizim veri hattımız da aynısını yapıyor.
# * Son katman `Linear(1280, 1000)` (ImageNet'in 1.000 sınıfı) yerine `Linear(1280, 11)` oluyor; önündeki `Dropout(0.2)`
#   aynen kalıyor.
# * `features` 19 modülden oluşuyor (0: ilk evrişim, 1–17: ters artık bloklar, 18: 1 × 1 evrişim). `freeze_all` hepsini
#   donduruyor (B1), `unfreeze_from(k)` ise `features[k:]` bölümünü çözüyor (B2; B3'te k = 0). Son bloklar göreve daha özgü öznitelikler
#   öğrendiği için ince ayarı sondaki bloklara yapıyoruz.

# %%
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

weights = MobileNet_V2_Weights.DEFAULT
print(weights.transforms())

def build_mobilenet(pretrained=True):
    model = mobilenet_v2(weights=weights if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)   # 1280 -> 11 (ImageNet'in 1000 sınıflı katmanı yerine)
    return model

def freeze_all(model):
    """B1: tüm features donuk, yalnızca classifier eğitilir."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    return model

def unfreeze_from(model, k):
    """B2: features[k:] ve classifier eğitilir, features[:k] donuk kalır."""
    for i, block in enumerate(model.features):
        for p in block.parameters():
            p.requires_grad = i >= k
    for p in model.classifier.parameters():
        p.requires_grad = True
    return model

# Aşamalara göre eğitilebilir parametre sayısı (Rapor Tablo 5)
rows = [{"aşama": "B1 (yalnızca başlık)", "eğitilen": "classifier",
         "eğitilebilir / toplam": count_params(freeze_all(build_mobilenet()))}]
for k in [14, 10, 0]:
    rows.append({"aşama": f"B3 (tümü)" if k == 0 else f"B2 (features[{k}:] + başlık)", "eğitilen": f"features[{k}:18] + classifier",
                 "eğitilebilir / toplam": count_params(unfreeze_from(build_mobilenet(pretrained=False), k))})
b_tbl = pd.DataFrame(rows)
print(b_tbl.to_string(index=False))
b_tbl.to_csv(CIKTI / "B_param_table.csv", index=False)

# %% [markdown]
# ## 3. B modeli: eğitim fonksiyonları
# * **B1:** omurga donuk; optimizer'a yalnızca eğitilebilir parametreler (başlık) veriliyor.
# * **B2 / B3:** aynı tohumun en iyi B1 ağırlıkları yükleniyor, katmanlar çözülüyor (B2: `features[k:]`, B3: hepsi) ve
#   **yeni bir optimizer** oluşturuluyor. Eski optimizer sonradan çözülen katmanları bilmediği için onları güncellemezdi.
# * Kayıp fonksiyonu A ile aynı (A1 aramasında seçilen sınıf ağırlığı kararı).

# %%
CW = A_FINAL["class_weighted"]
B1_LR = 1e-3

def run_b1(seed, train_idx=None, name=None):
    name = name or f"B1_lr{B1_LR:g}_cw{int(CW)}_seed{seed}"
    res = load_run(name)
    if res is not None:
        return res
    set_seed(seed)
    loaders = make_loaders(IMAGENET_MEAN, IMAGENET_STD, seed, train_idx)
    model = freeze_all(build_mobilenet()).to(device)
    # optimizer'a yalnızca eğitilebilir parametreler (başlık) veriliyor
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=B1_LR, weight_decay=WEIGHT_DECAY)
    criterion = make_criterion(CW)
    out = fit(model, loaders, optimizer, criterion, EPOCHS_B1, name)
    _, va_m, *_ = run_epoch(model, loaders["val"], criterion)
    res = {"name": name, "model": "B1", "seed": seed, "hp": {"lr": B1_LR, "class_weighted": CW}, **out, "val": va_m,
           "params_trainable": count_params(model)[0], "params_total": count_params(model)[1]}
    save_run(res, model)
    return res


def run_b2(lr, k, seed, b1, train_idx=None, name=None):
    """B2 (k > 0) ve B3 (k = 0): en iyi B1 ağırlıklarından başla, features[k:] ve başlığı eğit."""
    kind = "B3" if k == 0 else "B2"
    name = name or (f"B3_lr{lr:g}_cw{int(CW)}_seed{seed}" if k == 0 else f"B2_lr{lr:g}_uf{k}_cw{int(CW)}_seed{seed}")
    res = load_run(name)
    if res is not None:
        return res
    set_seed(seed)
    loaders = make_loaders(IMAGENET_MEAN, IMAGENET_STD, seed, train_idx)
    model = build_mobilenet(pretrained=False)
    model.load_state_dict(torch.load(CKPT / f"{b1['name']}.pt", map_location="cpu"))   # en iyi B1 ağırlıkları
    model = unfreeze_from(model, k).to(device)
    # yeni optimizer: eskisi sonradan çözülen katmanları bilmez
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = make_criterion(CW)
    out = fit(model, loaders, optimizer, criterion, EPOCHS_B3 if k == 0 else EPOCHS_B2, name, epoch_offset=b1["epochs_run"])
    _, va_m, *_ = run_epoch(model, loaders["val"], criterion)
    res = {"name": name, "model": kind, "seed": seed, "hp": {"lr": lr, "unfreeze_from": k, "class_weighted": CW},
           "from_b1": b1["name"], **out, "val": va_m,
           "params_trainable": count_params(model)[0], "params_total": count_params(model)[1],
           "total_epochs_run": b1["epochs_run"] + out["epochs_run"],
           "total_train_seconds": b1["train_seconds"] + out["train_seconds"]}
    save_run(res, model)
    return res

# %% [markdown]
# ## 4. B1 ve B2: hiperparametre seçimi (tohum 42, yalnızca doğrulama)
# * **B1:** tek ayar (lr = 1e-3).
# * **B2:** öğrenme oranı {1e-4, 3e-5} × çözülen bölüm {`features[14:]`, `features[10:]`} = 4 çalıştırma; dördü de aynı B1
#   ağırlıklarından başlıyor. A'da da 4 ayar denendiği için arama bütçeleri eşit.
# * B2'de lr'yi B1'den küçük tutuyoruz ki önceden eğitilmiş öznitelikler büyük adımlarla bozulmasın.
#
# Süre (T4): B1 ≈ 4,5 dk, her B2 ≈ 4–5 dk.

# %%
b1_42 = run_b1(SEEDS[0])
B2_GRID = [(1e-4, 14), (3e-5, 14), (1e-4, 10), (3e-5, 10)]
search = []
for lr, k in B2_GRID:
    r = run_b2(lr, k, SEEDS[0], b1_42)
    search.append({"lr": lr, "unfreeze_from": k, "val_macro_f1": r["val"]["macro_f1"], "val_accuracy": r["val"]["accuracy"],
                   "params_trainable": r["params_trainable"], "best_epoch": r["best_epoch"],
                   "epochs_run": r["epochs_run"], "train_seconds": r["train_seconds"]})
search = pd.DataFrame(search).sort_values(["val_macro_f1", "val_accuracy"], ascending=False)
print("B1 (tohum 42) doğrulama makro-F1:", round(b1_42["val"]["macro_f1"], 4))
print(search.round(4).to_string(index=False))
B_BEST = {"lr": float(search.iloc[0]["lr"]), "unfreeze_from": int(search.iloc[0]["unfreeze_from"])}
print("Seçilen B2 ayarı:", B_BEST)
json.dump({"best_hp": B_BEST, "search": search.to_dict("records"), "b1_seed42_val_macro_f1": b1_42["val"]["macro_f1"]},
          open(CIKTI / "B_selection.json", "w"), indent=1)

# %% [markdown]
# **Not:** Tablodaki `lr` sütunu 4 basamağa yuvarlandığı için 3e-5 değeri `0.0000` olarak görünüyor; bu satırlar
# lr = 3e-5 çalıştırmaları.

# %% [markdown]
# ## 5. B3: öğrenme oranı seçimi (tohum 42, yalnızca doğrulama)
# * **B3:** aynı tohumun en iyi B1 ağırlıklarından başlanıyor, `unfreeze_from(model, 0)` ile `features`'ın tamamı ve başlık
#   eğitilebilir oluyor. Katmanlar çözüldükten sonra **yeni bir optimizer** oluşturuluyor.
# * Öğrenme oranı {1e-4, 3e-5, 1e-5} = 3 çalıştırma; üçü de aynı B1 ağırlıklarından (tohum 42) başlıyor. Küçük oranlar,
#   çünkü bütün önceden eğitilmiş ağırlıklar güncelleniyor; büyük adımlar ImageNet'ten gelen öznitelikleri bozabilir.
#   Bütün katmanlara aynı lr veriliyor (ilk katmanlara daha düşük lr denemedik).
# * Bütçe B2 ile aynı: B1 ≤ 15 + B3 ≤ 15 = en fazla 30 epoch.

# %%
B3_GRID = [1e-4, 3e-5, 1e-5]
search_b3 = []
for lr in B3_GRID:
    r = run_b2(lr, 0, SEEDS[0], b1_42)
    search_b3.append({"lr": f"{lr:g}", "val_macro_f1": r["val"]["macro_f1"], "val_accuracy": r["val"]["accuracy"],
                      "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                      "minutes": round(r["train_seconds"] / 60, 1)})
search_b3 = pd.DataFrame(search_b3).sort_values(["val_macro_f1", "val_accuracy"], ascending=False)
print(search_b3.round(4).to_string(index=False))
B3_LR = float(search_b3.iloc[0]["lr"])
print("Seçilen B3 öğrenme oranı:", B3_LR)
json.dump({"best_lr": B3_LR, "search": search_b3.to_dict("records")}, open(CIKTI / "B3_selection.json", "w"), indent=1)

# %% [markdown]
# ## 6. Seçilen ayarlarla 3 tohum (her tohumda önce B1, sonra B2 ve B3)
# Her tohumda B2 ve B3, aynı tohumun en iyi B1 ağırlıklarından başlıyor. Tohum 42'nin çalıştırmaları aramadakilerin
# aynısı olduğu için dosyadan okunuyor.

# %%
runs_b1, runs_b2, runs_b3 = [], [], []
for seed in SEEDS:
    b1 = run_b1(seed)
    runs_b1.append(b1)
    runs_b2.append(run_b2(B_BEST["lr"], B_BEST["unfreeze_from"], seed, b1))
    runs_b3.append(run_b2(B3_LR, 0, seed, b1))

for nm, rl in [("B1", runs_b1), ("B2", runs_b2), ("B3", runs_b3)]:
    f1 = [r["val"]["macro_f1"] for r in rl]
    m, s = mean_std(f1)
    print(nm, "doğrulama makro-F1:", [round(v, 4) for v in f1], f"-> {m:.3f} ± {s:.3f}",
          "| en iyi epoch:", [r["best_epoch"] for r in rl], "| çalışan:", [r["epochs_run"] for r in rl])

# %% [markdown]
# ## 7. Doğrulama karşılaştırması, öğrenme eğrileri ve son seçim (test henüz kullanılmadı)
# * Tablodaki süre B2 ve B3 için B1 + ince ayar toplamı. Temel modeller deterministik olduğu için tek çalıştırma (SS = 0).
# * Öğrenme eğrileri: kesikli çizgi eğitim, düz çizgi doğrulama. B'de turuncu B1, yeşil B2, mor B3 aşamasıdır; ince ayar
#   eğrileri B1'in durduğu epoch'tan devam eder.
# * Aşırı öğrenme belirtileri (B2 ve B3): son epoch'taki eğitim makro-F1'i ile en iyi doğrulama makro-F1'i arasındaki fark
#   ve doğrulama kaybının en düşük değerinden sonra artıp artmadığı.
# * **Son seçim:** en iyi B senaryosu doğrulama makro-F1 ortalamasına göre seçiliyor ve test hücresinden **önce**
#   `final_selection.json` dosyasına yazılıyor.

# %%
RUNS_ALL = {"A": runs_a, "B1": runs_b1, "B2": runs_b2, "B3": runs_b3}
base = json.load(open(CIKTI / "baselines_val.json"))

rows = []
for k in ["Majority", "LogReg"]:
    rows.append({"model": k, "doğr. makro-F1": round(base[k]["val"]["macro_f1"], 3), "SS": 0.0})
for k, rl in RUNS_ALL.items():
    m, s = mean_std([r["val"]["macro_f1"] for r in rl])
    rows.append({"model": k, "doğr. makro-F1": round(m, 3), "SS": round(s, 3)})
print(pd.DataFrame(rows).to_string(index=False))

# Şekil 3: öğrenme eğrileri
COLORS = {"A": "#257de0", "B1": "#f47230", "B2": "#00b894", "B3": "#8e44ad"}
fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), sharex="col")
for r, a in zip(runs_a, [1.0, 0.65, 0.4]):
    h = pd.DataFrame(r["history"])
    for row, col in [(0, "loss"), (1, "macro_f1")]:
        axes[row, 0].plot(h.epoch, h[f"train_{col}"], "--", color=COLORS["A"], alpha=a)
        axes[row, 0].plot(h.epoch, h[f"val_{col}"], "-", color=COLORS["A"], alpha=a, label=f"tohum {r['seed']}")
for j, runs_ft in [(1, runs_b2), (2, runs_b3)]:
    for r1, r2, a in zip(runs_b1, runs_ft, [1.0, 0.65, 0.4]):
        for r in [r1, r2]:
            h = pd.DataFrame(r["history"])
            for row, col in [(0, "loss"), (1, "macro_f1")]:
                axes[row, j].plot(h.epoch, h[f"train_{col}"], "--", color=COLORS[r["model"]], alpha=a)
                axes[row, j].plot(h.epoch, h[f"val_{col}"], "-", color=COLORS[r["model"]], alpha=a,
                                  label=f"{r['model']} tohum {r['seed']}")
axes[0, 0].set_title(f"A: sıfırdan CNN ({A_FINAL['final_variant']})")
axes[0, 1].set_title("B1 → B2"); axes[0, 2].set_title("B1 → B3")
axes[0, 0].set_ylabel("Kayıp (çapraz entropi)"); axes[1, 0].set_ylabel("Makro-F1")
for j in range(3):
    axes[1, j].set_xlabel("Epoch")
axes[0, 0].legend(fontsize=7); axes[0, 1].legend(fontsize=7, ncol=2); axes[0, 2].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(FIG / "fig3_learning_curves.png", dpi=200, bbox_inches="tight"); plt.show()

# Aşırı öğrenme belirtileri (ince ayar aşaması)
rows = []
for r in runs_b2 + runs_b3:
    h = pd.DataFrame(r["history"])
    rows.append({"model": r["model"], "tohum": r["seed"], "en iyi epoch": r["best_epoch"], "çalışan epoch": r["epochs_run"],
                 "son eğitim F1": round(h.train_macro_f1.iloc[-1], 3), "en iyi doğr. F1": round(r["val"]["macro_f1"], 3),
                 "en düşük doğr. kaybı": round(h.val_loss.min(), 3), "son doğr. kaybı": round(h.val_loss.iloc[-1], 3)})
overfit = pd.DataFrame(rows)
print(overfit.to_string(index=False))
overfit.to_csv(CIKTI / "B_overfitting.csv", index=False)

# Son seçim: yalnızca doğrulamaya göre
val_means = {k: float(mean_std([r["val"]["macro_f1"] for r in RUNS_ALL[k]])[0]) for k in ["B1", "B2", "B3"]}
BEST_B = max(val_means, key=val_means.get)
from datetime import datetime
json.dump({"timestamp": datetime.now().isoformat(timespec="seconds"), "A": A_FINAL["final_variant"],
           "A_lr": A_FINAL["lr"], "B2": B_BEST, "B3_lr": B3_LR, "best_B_by_val": BEST_B,
           "val_means": val_means}, open(CIKTI / "final_selection.json", "w"), indent=1)
print("Doğrulama makro-F1 ortalamaları:", {k: round(float(v), 4) for k, v in val_means.items()})
print("Son seçim (test öncesi): A =", A_FINAL["final_variant"], "| en iyi B =", BEST_B)

# %% [markdown]
# ## 8. Son test değerlendirmesi — YALNIZCA BİR KEZ, EN SONDA
# Bütün ayarlar ve seçimler yukarıda yalnızca doğrulama kümesiyle yapıldı. Bu hücre çoğunluk sınıfı, lojistik regresyon,
# A ve B1, B2, B3'ün 3 tohumunu test kümesinde **tek seferde** değerlendiriyor ve sonuçları tarihle birlikte
# `test_results.json` dosyasına yazıyor. Değerlendirme `model.eval()` ve `torch.no_grad()` ile yapılıyor. Dosya varsa test
# **yeniden yapılmaz**, kayıtlı sonuç okunur.

# %%
import joblib

test_file = CIKTI / "test_results.json"
y_all = split_df["label_idx"].values
train_idx = np.where(split_df["split"].values == "train")[0]
test_idx = np.where(split_df["split"].values == "test")[0]
if HIZLI_DENEME:
    test_idx = test_idx[::8]

if test_file.exists():
    test_res = json.load(open(test_file))
    preds = dict(np.load(CIKTI / "test_predictions.npz"))
    print("Test daha önce yapıldı:", test_res["timestamp"], "— kayıtlı sonuç kullanılıyor.")
else:
    y_test = y_all[test_idx]
    test_res = {"timestamp": datetime.now().isoformat(timespec="seconds"), "n_test": len(test_idx), "models": {}}
    preds = {"cache_idx": test_idx, "y_true": y_test}

    majority = np.bincount(y_all[train_idx]).argmax()
    test_res["models"]["Majority"] = [compute_metrics(y_test, np.full(len(test_idx), majority))]
    off = (CACHE_SIZE - IMG_SIZE) // 2
    X_test = np.stack([np.asarray(Image.fromarray(np.asarray(arr[i, off:off + IMG_SIZE, off:off + IMG_SIZE]))
                                  .resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel() / 255.0 for i in test_idx])
    test_res["models"]["LogReg"] = [compute_metrics(y_test, joblib.load(CKPT / "logreg.joblib").predict(X_test))]

    criterion = nn.CrossEntropyLoss()
    for kind, rl in RUNS_ALL.items():
        mean, std = (OWN_MEAN, OWN_STD) if kind == "A" else (IMAGENET_MEAN, IMAGENET_STD)
        test_res["models"][kind] = []
        for r in rl:
            model = build_a(A_FINAL) if kind == "A" else build_mobilenet(pretrained=False)
            model.load_state_dict(torch.load(CKPT / f"{r['name']}.pt", map_location="cpu"))
            model.to(device)
            model.eval()
            with torch.no_grad():
                _, m, yt, yp, prob = run_epoch(model, make_loaders(mean, std, r["seed"])["test"], criterion)
            assert np.array_equal(yt, y_test)
            test_res["models"][kind].append(m)
            preds[f"{kind}_seed{r['seed']}_pred"] = yp
            preds[f"{kind}_seed{r['seed']}_conf"] = prob.max(1)
    np.savez_compressed(CIKTI / "test_predictions.npz", **preds)
    json.dump(test_res, open(test_file, "w"), indent=1)

print("Tohum bazında test makro-F1:", {k: [round(p["macro_f1"], 3) for p in v] for k, v in test_res["models"].items()})

# %% [markdown]
# ## 9. Karşılaştırma tablosu: temel modeller, A, B1, B2, B3
# Tek tablo: eğitilebilir / toplam parametre, dondurulan katmanlar, epoch sayısı ve süre, doğrulama makro-F1'i ve test
# ölçütleri (makro-F1, doğruluk, makro kesinlik, makro duyarlılık). A, B1, B2 ve B3 için 3 tohumun ortalama ± SS'si.
# ★ = o sütundaki en iyi değer.

# %%
ROW_NAMES = {"Majority": "Temel: çoğunluk sınıfı", "LogReg": "Temel: lojistik regresyon",
             "A": f"A. Sıfırdan CNN ({A_FINAL['final_variant']})", "B1": "B1. Öznitelik çıkarma",
             "B2": "B2. Kısmi ince ayar", "B3": "B3. Tam ince ayar"}
FROZEN = {"Majority": "—", "LogReg": "—", "A": "yok (sıfırdan)", "B1": "features[0:19] (tümü)",
          "B2": f"features[0:{B_BEST['unfreeze_from']}]", "B3": "yok"}
TEST_COLS = {"macro_f1": "test makro-F1", "accuracy": "test doğruluk",
             "macro_precision": "test makro kesinlik", "macro_recall": "test makro duyarlılık"}

def tr_int(n):
    return f"{n:,}".replace(",", ".")      # 2237963 -> 2.237.963

rows = []
for k in ROW_NAMES:
    if k in base:            # temel modeller
        params, epochs = tr_int(base[k]["params_trainable"]), "—"
        minutes, val = base[k].get("fit_seconds", 0) / 60, (base[k]["val"]["macro_f1"], 0.0)
    else:
        rl = RUNS_ALL[k]
        params = f"{tr_int(rl[0]['params_trainable'])} / {tr_int(rl[0]['params_total'])}"
        epochs = f"{np.mean([r.get('total_epochs_run', r['epochs_run']) for r in rl]):.1f}"
        minutes = np.mean([r.get("total_train_seconds", r["train_seconds"]) for r in rl]) / 60
        val = mean_std([r["val"]["macro_f1"] for r in rl])
    row = {"model": ROW_NAMES[k], "eğitilebilir / toplam param.": params, "dondurulan katmanlar": FROZEN[k],
           "epoch (ort.)": epochs, "süre / tohum (dk)": round(minutes, 1), "doğr. makro-F1": val}
    for met, col in TEST_COLS.items():
        row[col] = mean_std([p[met] for p in test_res["models"][k]])
    rows.append(row)
comp = pd.DataFrame(rows)

# her ölçütte en iyi ortalamayı ★ ile işaretle
comp_csv = comp.copy()
for col in ["doğr. makro-F1"] + list(TEST_COLS.values()):
    best = max(v[0] for v in comp[col])
    comp[col] = [f"{v[0]:.3f} ± {v[1]:.3f}" + (" ★" if v[0] == best else "") for v in comp[col]]
    comp_csv[col + " ort"] = [v[0] for v in comp_csv[col]]
    comp_csv[col + " SS"] = [v[1] for v in comp_csv[col]]
    comp_csv = comp_csv.drop(columns=col)
pd.set_option("display.width", 250)
print(comp.to_string(index=False))
comp_csv.to_csv(CIKTI / "comparison_table.csv", index=False)

# %% [markdown]
# ### 9.1 Tablonun yorumu: aktarım öğrenmesi yardımcı oldu mu, hangi senaryo en iyi ve neden?
# * **Evet.** Bütün B senaryoları A3'ü her ölçütte geçti. Testte makro-F1: A3 0,823 ± 0,019, B1 0,891 ± 0,004,
#   B2 0,911 ± 0,004, B3 0,908 ± 0,001. Her tohumda B3 > A3 ve doğrulama farkı (0,102) iki SS'nin toplamından (0,018) çok büyük.
# * **Kazancın büyük kısmı önceden eğitilmiş özniteliklerden:** yalnızca 14.091 parametre eğiten B1 bile A3'ü testte 0,068 puan geçti.
# * **En iyi B (doğrulamaya göre) B3:** 0,9170, B2 ise 0,9166. Fark gürültü düzeyinde; testte de B2 ile B3 standart sapmalar
#   içinde (0,911 ve 0,908). Son blokları çözmek yararlı oldu (B1 → B2: +0,020), bütün ağı çözmek ek kazanç getirmedi: ilk
#   katmanların öznitelikleri zaten genel ve az veriyle 2,24 milyon parametreyi uyarlamak aşırı öğrenmeyi artırıyor
#   (eğitim F1 ≈ 0,99, doğrulama ≈ 0,92).
# * Test sonuçları doğrulamaya yakın (fark −0,009 ile +0,008 arası): seçimler doğrulama kümesine aşırı uymamış.

# %% [markdown]
# ## 10. Hata analizi: en iyi A ve en iyi B (kayıtlı test tahminleri; yeni değerlendirme yok)
# * En iyi B, Bölüm 7'de doğrulamaya göre seçilen senaryo. Karışıklık matrislerinde 3 tohumun tahminleri toplanıyor ve her
#   satır gerçek sınıfın örnek sayısına bölünüyor.
# * Sınıf bazında duyarlılık (A, B1, B2, B3), en sık karışan sınıf çiftleri ve modelin en emin olduğu yanlışlar (tohum 42).

# %%
y = preds["y_true"]
cms = {k: sum(confusion_matrix(y, preds[f"{k}_seed{s}_pred"], labels=range(NUM_CLASSES)) for s in SEEDS)
       for k in ["A", BEST_B]}
recall = {k: np.mean([compute_metrics(y, preds[f"{k}_seed{s}_pred"])["per_class_recall"] for s in SEEDS], axis=0)
          for k in ["A", "B1", "B2", "B3"]}

# Şekil 5: satıra göre normalize edilmiş karışıklık matrisleri
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
titles = {"A": f"A: sıfırdan CNN ({A_FINAL['final_variant']})", BEST_B: f"{BEST_B}: MobileNetV2"}
for ax, k in zip(axes, ["A", BEST_B]):
    cmn = cms[k] / cms[k].sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(DISP, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(DISP, fontsize=7)
    ax.set_xlabel("Tahmin edilen sınıf"); ax.set_ylabel("Gerçek sınıf"); ax.set_title(titles[k])
plt.tight_layout(); plt.savefig(FIG / "fig5_confusion.png", dpi=200, bbox_inches="tight"); plt.show()

# Sınıf bazında duyarlılık (3 tohum ortalaması)
print(pd.DataFrame({k: np.round(v, 2) for k, v in recall.items()}, index=DISP).to_string())

# En sık karışan çiftler (gerçek -> tahmin)
for k in ["A", BEST_B]:
    cm = cms[k].copy(); np.fill_diagonal(cm, 0)
    top = np.dstack(np.unravel_index(np.argsort(-cm, axis=None)[:6], cm.shape))[0]
    print(f"\n{k} en sık karışan çiftler:")
    for i, j in top:
        print(f"   {DISP[i]:>10} -> {DISP[j]:<10} {cm[i, j]:3d} kez (gerçek sınıfın %{100 * cm[i, j] / cms[k][i].sum():.1f})")
    print(f"   en düşük duyarlılık: {[(DISP[i], round(float(recall[k][i]), 2)) for i in np.argsort(recall[k])[:3]]}")


def misclassified_grid(kind, path, seed=SEEDS[0], n=8):
    """Tohum 42 modelinin en yüksek güvenle yaptığı yanlışlar."""
    yp, conf = preds[f"{kind}_seed{seed}_pred"], preds[f"{kind}_seed{seed}_conf"]
    wrong = np.where(yp != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:n]
    fig, axes = plt.subplots(1, n, figsize=(n * 1.7, 2.5))
    for ax, k in zip(axes, wrong):
        ax.imshow(arr[preds["cache_idx"][k]]); ax.axis("off")
        ax.set_title(f"Gerçek: {DISP[y[k]]}\nTahmin: {DISP[yp[k]]} ({conf[k]:.2f})", fontsize=7)
    plt.suptitle(f"{kind} (tohum {seed}): en yüksek güvenle yapılan hatalar", fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.show()

misclassified_grid(BEST_B, FIG / "fig6_misclassified_B.png")
misclassified_grid("A", FIG / "fig6b_misclassified_A.png")
json.dump({"best_B": BEST_B, "A_confusion_sum": cms["A"].tolist(), "B_confusion_sum": cms[BEST_B].tolist(),
           "per_class_recall_mean": {k: v.tolist() for k, v in recall.items()}},
          open(CIKTI / "error_analysis.json", "w"), indent=1)

# %% [markdown]
# ### 10.1 Hata analizinin kısa yorumu
# * İki modelde de en çok **buz ve kar görünümlü sınıflar** karışıyor. A3: Snow → Rime (%15,8), Frost → Glaze (%18,8),
#   Sandstorm → Fog/Smog (%9,8). B3: Rime → Frost (%4,7), Frost → Rime (%9,4), Rime → Glaze (%3,9).
# * En düşük duyarlılık A3'te Frost (0,64) ve Snow (0,67), B3'te Frost (0,82) ve Glaze (0,83). B3 her sınıfta A3'ten
#   yüksek; en büyük fark Snow'da (0,67 → 0,89).
# * B3'ün en emin olduğu hataların hepsi yakın plan buz ya da karla kaplı ağaç görüntüleri; bu sınıfları insan gözüyle
#   ayırmak da zor ve bazı etiketler belirsiz. Bazı görüntülerde filigran var.

# %% [markdown]
# ## 11. Sonuçları paketleme
# Rapor için `WeatherVisionAI_v2_sonuclar` klasöründeki sonuç dosyalarını ve şekilleri tek bir ZIP dosyasında topluyoruz.
# Model ağırlıkları (checkpoint) büyük olduğu için pakete girmiyor.

# %%
import shutil
paket = Path("/content/_paket") if Path("/content").exists() else CIKTI.parent / "_paket"
shutil.rmtree(paket, ignore_errors=True)
shutil.copytree(CIKTI, paket, ignore=shutil.ignore_patterns("checkpoints"))
print(shutil.make_archive(str(CIKTI.parent / (CIKTI.name + "_rapor_icin")), "zip", paket))
