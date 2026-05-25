# GPT-SoVITS 台語 (Hokkien) 語音複製

[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 的台語 (POJ /
白話字) few-shot TTS 分支，S1 為三語模型，主要服務台語，國語靠
embedding transplant 保留，英語很弱。

> 🇬🇧 [English version → TAIWANESE.md](./TAIWANESE.md)

---

## 這是什麼

兩階段神經 TTS。輸入帶聲調符號的 POJ（例如
`Lí hó, lí kin-á-ji̍t kòe liáu hó--bô?`），合成單一參考聲音的台語語音。

- **S1 (GPT)** — autoregressive token 模型：POJ phoneme tokens →
  SoVITS semantic codes。從 `s1v3` 國語 base 出發，vocab 從 732 擴
  到 1033，加入 301 個台語 `tw_*` tokens（聲母 × 韻母 × 韻尾 × 聲調）。
- **S2 (SoVITS v2Pro)** — non-autoregressive vocoder：semantic codes
  + speaker embedding → 32 kHz 音檔。同樣以台語語料 finetune。
- **Sandhi 預處理器** — 在 tokenize 之前，把 citation tone 的 POJ
  套用台語連續變調規則，使模型看到的聲調序列接近說話者實際發音。

## 適合誰

- 想要一個能用的台語 voice cloning baseline，不想從零打 data pipeline
  的研究人員 / 玩家。
- 自己有小型台語錄音 (~15-25 小時)、想 finetune 自己聲音的人。

## 品質預期

這是 **research preview**，不是 production product。

| 語言 | 流利度 | 發音 | 備註 |
|------|--------|------|------|
| 台語 (POJ) | ~80/100 | ~75/100 | 單一訓練說話者；> 60 音節長句偶爾漂移。 |
| 國語 (中文) | 可用 | 可用 | 靠 embedding transplant 從 `s1v3` 保留；語調可能與台語 ref 不一致。 |
| 英文 | 弱 | 弱 | Base 沒真正英文訓練；三語 S1 留 token slots 是給完整性，別期待。 |

單一語句內 code-switching **不支援** — 用 `{tw:...}` / `{zh:...}` 把
不同語言分段標記即可。

評估標準：人耳。ASR-based CER（BreezeASR-26、
linshoufan/whisper-small-nan-tw-pinyin）在 ablation 階段有用，但在
top quality 區段已經和人類感受脫鉤。

---

## 快速開始

### 安裝

```bash
git clone git@github.com:KaedeTai/GPT-SoVITS.git
cd GPT-SoVITS
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
./download_pretrained.sh   # 上游 base pretraineds (BERT、hubert 等)
```

### 下載台語模型

從 HuggingFace [`KaedeTai/gpt-sovits-tw`](https://huggingface.co/KaedeTai/gpt-sovits-tw)：

```bash
hf download KaedeTai/gpt-sovits-tw s1_trilingual.ckpt --local-dir ./models
hf download KaedeTai/gpt-sovits-tw s2_r4_e15.pth      --local-dir ./models
```

### 一行合成

```bash
python -m tw_inference.tts_cli "Lí hó, sè-kài!" -o hello.mp3
```

預設套用 v1 sandhi 預處理 → S1 → S2 → 寫出 `hello.mp3`（32 kHz）。
M1 Max 上每句約 10-30 秒（不含 model 載入）。

本地 Web UI：

```bash
python -m tw_inference.webui
# → http://127.0.0.1:5557/
```

---

## 架構

```
       ┌────────────────┐    ┌────────────────────┐    ┌─────────────┐
POJ ──▶│ Sandhi v1      │──▶ │ TW tokenizer       │──▶ │ S1 (GPT)    │
text   │ preprocessor   │    │ (732 + 301 tw_*)   │    │ trilingual  │
       └────────────────┘    └────────────────────┘    └──────┬──────┘
                                                              │
                          ┌──── reference wav (3-10 s) ───────┤
                          ▼                                   ▼
                  ┌─────────────────┐               ┌──────────────────┐
                  │ speaker emb     │──────────────▶│ S2 (SoVITS v2Pro)│
                  │ (cnhubert + sv) │               │ vocoder          │
                  └─────────────────┘               └────────┬─────────┘
                                                             ▼
                                                       32 kHz wav
```

### 台語專屬設計

**1. Vocabulary 擴張 (732 → 1033 tokens)**

Base `s1v3` 有 732 個 phoneme symbols（國語 pinyin + 少量 ARPA）。
我們把台語 vocab **物理分離**到 `text/symbols2_tw.py` (1033 tokens)，
`text/symbols2.py` 維持 732 不動，保留國語管線。每個台語音節變成單
一 `tw_<initial>_<nucleus>_<coda>_<tone>` token（共 301 個）。
Inference / training 透過 `version="v2ProTw"` 路由到台語 vocab。

**2. Sandhi 預處理器**

POJ 書寫慣例：每個音節寫的是 **citation tone**；但台語說話者實際發
音遵循連續變調規則，句中非末位音節的聲調由位置決定，不是書寫形式。
例如「T7 (中平)」在語句中段常實際發成「T3 (低降)」。

我們的預處理器 (`sandhi_preprocessor.py`) 走過輸入，識別詞 / 短語邊
界（空白、`--` 後綴、標點），把每個非末位音節依照標準台語 sandhi
循環重寫聲調。模型看到的聲調序列就接近實際發音。

**3. 三語 S1：embedding transplant**

直接在 base `s1v3` 上 finetune 台語會 **毀掉國語**（catastrophic
forgetting）。我們的三語 S1 (`arm_A_e15_trilingual.ckpt`) 做法：

1. 從一個 TW finetuned S1 開始（rows 0..731 已被破壞，rows
   732..1032 已訓練好）。
2. **把 rows 0..731 從乾淨的國語 S1 移植回來**。
3. 移植的國語 embeddings 配上已訓練好的 tw_* row weights，國語得以
   保留。

詳見 `tw_train/README.md` 的「Embedding transplant」一節。

---

## 目前模型

| 檔案 | 來源 | 大小 | 說明 |
|------|------|------|------|
| `s1_trilingual.ckpt` | `_s1_trilingual/arm_A_e15_trilingual.ckpt` | 156 MB | S1 GPT — TW (sandhi-trained, e15) + transplanted base ZH/EN embeddings |
| `s2_r4_e15.pth` | `tw_finetune_synthetic/s2_logs_r4/s2_full_15.pth` | 952 MB | S2 SoVITS v2ProTw — full-state ckpt at finetune run r4 epoch 15 |

兩個都在 <https://huggingface.co/KaedeTai/gpt-sovits-tw>。

**參考音檔**：任何 3-10 秒目標說話者的 mono wav 即可。Repo 內含一個
starter (`tw_samples/ref_001.wav` + transcript)，預設 reference text
對應我們的訓練說話者。若換 reference wav，記得對應 transcript 也要
換。

---

## 推論

### CLI

```bash
# 基本
python -m tw_inference.tts_cli "Lí hó."

# 指定輸出檔
python -m tw_inference.tts_cli "Lí hó." -o out.mp3

# 從檔案讀文字
python -m tw_inference.tts_cli -f input.txt -o out.mp3

# 跳過 sandhi (少用 — 給已連變調 POJ 或 debug)
python -m tw_inference.tts_cli "Lí hó." --no-sandhi

# 換 seed 取得變化
python -m tw_inference.tts_cli "Lí hó." --seed 43

# 換 reference 音檔
python -m tw_inference.tts_cli "Lí hó." --ref /path/to/myvoice.wav

# 不自動播放只存檔
python -m tw_inference.tts_cli "Lí hó." --no-play -o out.mp3

# 顯示最近 20 次生成
python -m tw_inference.tts_cli --history
```

生成結果以 `(text, ref, seed, sandhi-flag)` SHA 做 cache，並 copy
（或 symlink）到帶時戳的路徑，保留時序歷史。

### Python API

```python
from tw_inference import tw_synth

mp3 = tw_synth.synthesize(
    "Lí kin-á-ji̍t hó--bô?",
    ref=None,
    seed=42,
    apply_sandhi=True,
    verbose=False,
)
print(mp3)
```

第一次呼叫付 model 載入成本（M1 Max ~10-15 秒）。同一 process 後續
呼叫複用已載入的模型。

### Web UI

```bash
python -m tw_inference.webui
```

啟動本地 Flask app 於 <http://127.0.0.1:5557/>。功能：
- 大型輸入框 → Synthesize → 內嵌播放器 + 下載連結
- 最近 20 次生成側欄
- 設定：seed、ref 音檔選擇器、sandhi 開關
- 與 CLI 共享 cache + history（同一份 `tw_synth.py`）

---

## Sandhi 預處理

`sandhi_preprocessor.py` 實作的台語連續變調循環：

```
T1 → T7        (高平 → 中平)
T2 → T3        (高降 → 低降，模型專屬 default)
T3 → T2        (低降 → 高降)
T4 (-h) → T2   (脫 -h，補 acute)
T4 (-p/-t/-k) → T8
T5 → T7        (升 → 中平，北部用法)
T7 → T3        (中平 → 低降)
T8 (-h) → T3
T8 (-p/-t/-k) → T4
T9 → 不變 (罕見)
```

預設 flag 設定重現 "v1" 組態，即我們最佳 CER eval
（`_eval_r4_e15_sandhi/` = 4.44% POJ-CER 於正則 5 句測試集，13 句
長句測試 ~15%）：

```python
apply_sandhi(poj,
             t2_target=3, t5_target=7,
             citation_t3_remap=False,
             t7_to_t3=False)
```

### 重要 default（歷史備註）

**`t7_to_t3` 預設 `False`**（自 commit
[022b744](../../commit/022b744)）。T7→T3 sandhi 對非末位 T7 音節在
r4 e15 長句上反而扣分（POJ-CER 19.48% → 15.43%；兩句原本崩潰的句
子變回正常）。正則 5 句 byte-identical（裡面沒非末位 T7）。

**`citation_t3_remap` 預設 `False`**（自 commit
[ce197de](../../commit/ce197de)）。先前 `True` 是 "v2" calibration，
在 r4 e17 退步。需要 calibration 的人請顯式傳 `True`。

### Flag 一覽

13 個 flag 都可切換：

```python
apply_sandhi(poj_text,
             t2_target=3, t5_target=7,
             t1_to_t7=True,
             t2_to_target=True,
             t3_to_t2=True,
             t4h_to_t2=True,
             t4ptk_to_t8=True,
             t5_to_target=True,
             t7_to_t3=False,                   # ← 見備註 2
             t8h_to_t3=True,
             t8ptk_to_t4=True,
             phrase_boundary=True,
             enclitic_handling=True,
             citation_t3_remap=False,          # ← 見備註 1
             citation_t3_to=5,
             sandhi_after_double_dash=False)
```

詳細說明見 `sandhi_preprocessor.py`。

---

## 重新訓練

完整流程請看 [`tw_train/README.md`](./tw_train/README.md)。簡述：

### 資料需求
- **15-25 小時** 台語音檔 + POJ transcript。我們用 MoE 臺灣閩南語常
  用詞辭典例句語料 + Common Voice `nan-tw` validated split。
- 音檔：32 kHz mono wav，~3-12 秒每段，響度正規化。
- 標註：帶 diacritics 的 POJ。**關鍵**：標註要與音檔對齊的 sandhi
  形式，不是 citation 形式。Inference 端有 sandhi 預處理，但訓練
  label 要對應實際錄音。

### 兩階段訓練
1. **先 S2** (~24 h on M1 Max) — 完整 SoVITS v2ProTw finetune from
   `s2Gv2Pro.pth`。用 `s2_train_mps.py` 配合指向你資料集的 config。
2. **再 S1** (~12-30 h，視 schedule) — `s1_train_mps_arpa_freeze.py`
   from `s1v3.ckpt`，含 ARPA row freeze patch。可用 cosine
   schedule (`configs/s1_tai_finetune.yaml`) 或 2026-05-24 新增的
   `warmup_const_linear` schedule。
3. **Embedding transplant** (optional，三語推薦) — S1 訓練後，把乾
   淨 base S1 的 rows 0..731 移植回 TW finetuned ckpt。腳本：
   `tw_train/transplant_embeddings.py`（待補）。

### 本 fork 已套用的 patches

- `GPT_SoVITS/AR/modules/lr_schedulers.py` — 移除上游硬編 LR=0.002；
  新增 `WarmupConstThenLinearLRSchedule`。
- `GPT_SoVITS/text/__init__.py`、`symbols2_tw.py` — TW vocab 路由。
- `GPT_SoVITS/module/{attentions,commons,models,modules,core_vq}.py` —
  `.view()` → `.reshape()` for MPS。
- `GPT_SoVITS/module/losses.py` — `.contiguous().float()` 修 MPS
  `kl_loss` backward。
- `GPT_SoVITS/module/data_utils.py`、`process_ckpt.py`、
  `s2_train_mps.py`、`s1_train_mps_arpa_freeze.py` — `v2ProTw` /
  `v2ProPlusTw` version 串接。

---

## 已知限制與未來工作

- **英文很弱。** Base `s1v3` 沒真實英文訓練；三語 S1 留 token slots
  只為完整性。多數英文句子聽起來不對。請勿用於英文場景。
- **長句漂移。** 超過 ~60 音節後，S1 偶爾會崩塌成靜音或重複。
  Inference pipeline (`tts_long.py`) 會在標點切段以緩解，但無法
  根除。
- **不支援 code-switching。** 一句要嘛全 `{tw:...}` 要嘛全 `{zh:...}`，
  混用需分段。
- **單一訓練說話者。** 訓練語料雖多人 (MoE + Common Voice)，但
  inference 端 reference cloning 一次只支援一個說話者。品質取決於
  reference 聲音與語料的接近程度。
- **不支援漢字輸入。** 模型吃 POJ。要打漢字，請先用外部漢字 → POJ
  轉換（MoE 字典是一個選擇）。

### 歡迎社群幫忙的方向

1. 三語模型內 ZH/EN 品質改善（更細緻的 transplant，或 LoRA-style
   保護 ZH 的 finetune）。
2. Multi-speaker reference adaptation（目前一次一個 ref）。
3. Tâi-lô 輸入支援（與 POJ 主要是 notation 轉換）。
4. 漢字輸入 pipeline。
5. 更大的台語語料（影響最大）。

---

## 走過的彎路

> 累積數月才得到的經驗。如果你也從 `s1v3` + 台語語料開始，希望這
> 些能幫你省時間。

**瓶頸是 S1 不是 S2。** 我們花了好幾週重 train S2 的 vocoder hyper-
parameters，後來才發現 S2 從 r4 epoch 8 就夠好了。糟糕的輸出是 AR
模型挑錯 token；vocoder 只是忠實地把錯的 token render 出來。

**Label / 音檔不一致是隱形殺手。** 訓練 label 是 citation tone 而錄
音是自然連變調，模型學到一個矛盾分布。要嘛 (a) 預處理 label 對齊
音檔（我們的做法），要嘛 (b) 訓練 inference-time 的 *反向變調*
（難得多）。ARPA freeze 和 full finetune 都試過；單獨 ARPA freeze
不夠 — label 本身就要改。

**Embedding transplant 真的可行。** 這是三語模型最重要的一招。
TW-only finetune ~15 epoch 後，國語 embedding rows 已退化但可救：
從乾淨 S1 複製 rows 0..731 回 finetuned ckpt，國語幾乎完全恢復，
也不會動到剛 train 好的 TW rows。

**LR scheduler 被上游偷偷硬編。** `lr_schedulers.py` 有一行
`self.lr = lr = self.end_lr = 0.002`，蓋過所有 config 的 LR 設定。
這個 patch 之前每次 run 都實際在 LR=0.002。修掉後啟用真實 cosine
decay (peak 1e-2, end 1e-4, warmup 2000 steps)，品質有實質變化。

**ASR-based CER 會誤導。** BreezeASR-26（MediaTek）和
linshoufan/whisper-small-nan-tw-pinyin 對 *判斷是否爛掉* 有用，但
分不出好與更好。我們有 eval CER 動 1-2 個百分點但人耳分不出來的
case。品質曲線上端請務必用耳朵聽。

**重現性很難。** 同一台機器、同一 seed 42、同一 git SHA、同一權重，
跑出來仍有 audible 差異（MPS 的非決定性）。記錄 seed，但預期 5-10%
spread。

---

## TW-specific 檔案結構

```
GPT-SoVITS/
├── TAIWANESE.md                  ← English 版本
├── TAIWANESE.zh-tw.md            ← 你在這裡
├── sandhi_preprocessor.py        ← POJ 連變調 v1 (13-flag, refactored)
├── tw_inference/                 ← inference glue (CLI + Python API + web UI)
│   ├── README.md
│   ├── tw_synth.py
│   ├── tts_cli.py
│   ├── webui.py
│   └── templates/
├── tw_train/                     ← 訓練流程 + patches
│   └── README.md
├── tw_samples/                   ← 參考音檔 + demo mp3
│   ├── ref_001.wav
│   ├── ref_001.txt
│   └── demo_*.mp3
├── configs/
│   ├── s1_tai.yaml
│   └── s1_tai_finetune.yaml
├── s1_train_mps_arpa_freeze.py
├── s2_train_mps.py
└── GPT_SoVITS/                   ← 上游 library + 我們的 patches
```

---

## 致謝

- **上游**: [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by
  RVC-Boss and contributors。License: MIT。
- **TW 適配**: KaedeTai (本 fork)。MIT。
- **Sandhi 規則**: 台語語言學標準描述；實作為本專案自寫。

## 鳴謝

- **MoE 教育部臺灣閩南語常用詞辭典** 例句語料（多數 TW 訓練音檔來
  自此處）。
- **Common Voice `nan-tw`** (Mozilla, contributors)。
- **BreezeASR-26** (MediaTek) — TW ASR-based eval。
- **linshoufan/whisper-small-nan-tw-pinyin** — POJ ASR (whisper-small
  finetune)。
- 台語語音複製社群先行者的實驗與鼓勵。

---

## 聯絡

- Issues / 討論：本 repo 的 GitHub Issues。
- 上游 GPT-SoVITS 問題請至
  [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)。
