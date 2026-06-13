# GPT-SoVITS 台語 (Hokkien) 語音複製

[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 的台語 (POJ /
白話字) few-shot TTS 分支，S1 為三語模型，主要服務台語，國語靠
embedding transplant 保留，英語很弱。

> 🇬🇧 [English version → TAIWANESE.md](./TAIWANESE.md)

> 📘 **架構深入指南：** 想從第一原理理解 S1、S2、RVQ 碼本與台語詞彙擴充
> 實際如何運作（附本 repo 的 `path:line` 程式碼引用），請看
> [`docs/architecture/index.zh-tw.html`](./docs/architecture/index.zh-tw.html)
> ([English](./docs/architecture/index.html))。

---

## 這是什麼

兩階段神經 TTS。輸入帶聲調符號的 **POJ** 或 **Tâi-lô**（例如
`Lí hó, lí kin-á-ji̍t kòe liáu hó--bô?` 或
`Lí hó, lí kin-á-ji̍t kuè liáu hó--bô?`），合成單一參考聲音的台語語音。

> **2026-06-05 update — Orthography**：模型內部一律 **Tâi-lô**。POJ
> 由所有公開入口（CLI、`tw_synth.synthesize`、Web UI、錄音 sheet、
> eval 檔案）接受，並在 G2P 邊界經 `poj_to_tailo.normalize()` 轉成
> Tâi-lô。normalizer 是 idempotent，所以 Tâi-lô 輸入會原封不動通過。
> 完整規範見 `../ORTHOGRAPHY_CONVENTION.md`。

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

**0. Orthography 正規化（POJ → Tâi-lô）at G2P 入口**

`poj_to_tailo.py` 是唯一的 canonical normalizer。所有「user text →
`tw_*` phoneme tokens」的 code path 都要在 vocab lookup **前**先呼叫
`poj_to_tailo.normalize()`。Wire 位置：

```
sandhi_preprocessor.py           ← 對 input 呼叫 normalize()
GPT_SoVITS/text/__init__.py      ← G2P 入口；呼叫 normalize()
../_lang_router/router.py        ← TW span → normalize() → S1
_s1_r*/scripts/build_manifest.py ← 訓練資料 prep；呼叫 normalize()
```

完整 mapping table（見 `../ORTHOGRAPHY_CONVENTION.md` 取得 rationale 與
範例）：

| POJ | Tâi-lô |
|---|---|
| `chh` | `tsh` |
| `ch`（聲母位置） | `ts` |
| `oa` | `ua` |
| `oe` | `ue` |
| `eng`（韻母） | `ing` |
| `ek`（韻母） | `ik` |
| `o͘`（POJ dotted o） | `oo` |
| `ⁿ`（鼻化超 script） | `nn`（韻尾） |

修改 normalizer 時必須維持 idempotency：
`normalize(normalize(s)) == normalize(s)`。新增規則就在
`poj_to_tailo.py:__main__` 補一條 idempotency test。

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

目前的 default flag 設定為 **sandhi v8.8**,在 v5(詞組內每個單音節
token 都往右連到下一個 bare content token、迭代到不動點、proclitic
例外清單清空)的基礎上,額外加上以下 inference-time 規則:

- **v6 — 專有名詞守衛**:含非首位 Cap segment(`tùi-Tâi-tiong`、
  `kàu-Thô-hn̂g`)或位於 `PROPER_NOUNS` 字典的 token 不向右連。
- **v7 — 語助詞前斷鏈**:下一 token 起頭為 `ê / kàu / tuì / tùi /
  sī / sì / khì / lóng / to / mā / tō / chiū / a̍h / iah / kah /
  kap`,以及程度副詞 `chin / tsin / chiok / tsiok / kài` 之一時斷鏈。
- **v7.2 — NP-aware 抑制**:v3/v4 的代名詞保護只在「輕鏈」(純
  pronoun + 斷鏈語助詞)時才壓住 break;一旦真正的內容名詞(如
  `chhia`)加入,斷鏈語助詞規則恢復。
- **v8 — 手動 `|` 硬斷標記**:使用者在 source POJ 寫的 `|` 視為硬斷,
  不影響聲調(規則引擎無法 tag 的 open-class 內容動詞的逃生口,例如
  `Chit-phiⁿ sī tùi sin-bûn | hoan-e̍k--ê.`)。
- **v8.3 — `NEGATION_HEADS`**:`mài`、`m̄`、`bô`、`bē`、`bōe`
  (POJ/Tâi-lô 雙寫)。當前一個 bare-mono token 是這幾個 negation 之一時,
  單步 UNLESS 例外繞過斷鏈語助詞規則。
- **v8.4 — 已含連字號的多音節詞不向右連**:token 含 `-` 但不是 `--`
  enclitic 時,不向右連,且最後一音節保本調。例:`Ji̍t-pún-uē guá`,
  `uē` 保本調。
- **v8.6 — `siūⁿ`/`siūnn`** 加入 `BREAK_BEFORE_UNLESS_PRONOUN`。
- **v8.7 — `oāⁿ`/`uānn`** 加入 `BREAK_BEFORE_UNLESS_PRONOUN`。
- **v8.8 — pronoun-tail 透傳(本版頭條規則)**:v8.3 的 pronoun 例外
  放寬為「鏈頭 **或** 鏈尾是 pronoun」(原本只看鏈頭)。直覺:pronoun
  是向後透傳的——不管它前面接的是什麼,只要鏈尾還是 pronoun 就放行。
  範例:`Kā goá kóng.` 的鏈 `Kā-goá`,頭 = `Kā`(非 pronoun)但尾 =
  `goá`(pronoun)→ `kóng` 放行 → `Kà-gua-kóng.`。Regression 不破:
  `Mài koh kóng che` 的鏈 `Mài-koh` 尾 = `koh`(非 pronoun)→ 斷鏈;
  `Sin-bûn kóng` 因 v8.4 已含連字號不向右連 → 仍斷。

目前 TW primary **r14 e5** 是訓練在 **v5** 標籤上的;v6/v7/v7.2/v8.x 在
inference 時改變鏈邊界。上面 4.44% POJ-CER 的基準是歷史 "v1" 組態
(純連變調循環、無自動連讀)下量到的。

```python
# r7+ / r14 stack（目前 TW primary: r14 e5 + v8.8 runtime）
apply_sandhi(poj,
             t2_target=1, t5_target=7,     # 教科書純 T1 落地
             citation_t3_remap=False,
             t7_to_t3=True,
             auto_join_subject_pronouns=True,  # v5: 任何單音節 token 都連
             proper_noun_guard=True,           # v6
             break_before_unless_pronoun=True) # v7/v8.x 斷鏈語助詞 + v7.2 NP-aware 抑制 + v8.3 NEGATION_HEADS + v8.8 pronoun-tail 透傳

# r4 系列 stack（fallback ship）
apply_sandhi(poj,
             t2_target=3, t5_target=7,     # 南部 grave T2 落地
             citation_t3_remap=False,
             t7_to_t3=True,
             auto_join_subject_pronouns=True,
             proper_noun_guard=True,
             break_before_unless_pronoun=True)
```

`PROPER_NOUNS` 字典與 `BREAK_BEFORE_PARTICLES` 集合都是
`sandhi_preprocessor.py` 的 module-level 變數,可在第一次 call
`apply_sandhi()` 前 monkey-patch:

```python
import sandhi_preprocessor as S
S.PROPER_NOUNS |= {"Tām-súi", "Sin-tek-koān"}     # 擴充 v6 字典
S.BREAK_BEFORE_PARTICLES -= {"chin", "tsin"}      # 退回 v7 加程度副詞前的版本
```

Driver / router 的 `_t2_for_s1(s1_path)` 會根據檢查點路徑自動選擇
`t2_target=3`（r4 路徑）或 `1`（r7 之後的 r7、r11、r12b、r13、r14）。
完整說明見 `SUCCESS_RECIPES.md` Recipe 18(v5 + per-stack t2 + loop
guard)與 Recipe 19(v6/v7/v7.2/v8.x + r14 e5 作 TW primary)。

### 重要 default（歷史備註）

**`t7_to_t3` 預設 — 目前值：`True`**（2026-06-05 重新打開；先前 default
備份在 `sandhi_preprocessor.py.bak.before-t7-on`）。

歷史：

1. 最初 default：`True`（符合語言學標準連變調循環）。
2. 2026-05-23：改成 `False`，因為非末位 T7 syllable 的 T7→T3 在 r4 e15
   長句上扣分（POJ-CER 19.48% → 15.43%；兩句崩潰句變回正常，
   見 `~/tts/_long_sandhi_ablation/REPORT.md`）。
3. 2026-06-05：r12b/r13 線重新打開回 `True`。r13 整個 corpus 已用
   `t7_to_t3=True` 重新 sandhi，模型預期非末位 T7 位置看到 T3。下游
   case 像 `Bē-lah → Bè-lah`、`tiān-iáⁿ → tiàn-iáⁿ` 只有打開才出得來。
   正則 5 句測試 byte-identical（裡面沒非末位 T7）。

如果**仍在跑 r4 e15** 並在長句上看到退步，請在 call site override：
`apply_sandhi(poj, t7_to_t3=False)`。

**`citation_t3_remap` 預設 `False`**（自 commit
[ce197de](../../commit/ce197de)）。先前 `True` 是 "v2" calibration，
在 r4 e17 退步。需要 calibration 的人請顯式傳 `True`。

### Flag 一覽

13 個 flag 都可切換：

```python
apply_sandhi(poj_text,
             t2_target=3, t5_target=7,        # r4 系列；r7+ 使用 t2_target=1
             t1_to_t7=True,
             t2_to_target=True,
             t3_to_t2=True,
             t4h_to_t2=True,
             t4ptk_to_t8=True,
             t5_to_target=True,
             t7_to_t3=True,                    # ← 見備註 2（2026-06-05 重新打開）
             t8h_to_t3=True,
             t8ptk_to_t4=True,
             phrase_boundary=True,
             enclitic_handling=True,
             citation_t3_remap=False,          # ← 見備註 1
             citation_t3_to=5,
             sandhi_after_double_dash=False,
             # v6/v7/v7.2 runtime flags (2026-06-09)
             auto_join_subject_pronouns=True,  # v5: 單音節 token 向右連
             proper_noun_guard=True,           # v6: PROPER_NOUNS + 非首位 Cap 啟發式
             break_before_unless_pronoun=True) # v7 斷鏈 + v7.2 NP-aware 抑制

# 兩個 module-level 資料給 runtime flag 用:
#   PROPER_NOUNS            : set[str]   — v6 守衛使用
#   BREAK_BEFORE_PARTICLES  : set[str]   — v7 斷鏈 + v7.2 抑制使用
```

詳細說明見 `sandhi_preprocessor.py`。

---

## Sandhi 規則演進 (v1 → v7.2)

| 版本 | 日期           | 規則                                                                                  |
|------|----------------|----------------------------------------------------------------------------------------|
| v1   | 初版           | T2→T1、T3→T2 ……，末位字保持本調；代名詞維持本調                                        |
| v1.1 | 2026-06-05     | T7→T3 提升為預設(`t7_to_t3=True`)                                                       |
| v2   | 2026-06-06 中午| 預處理加進介詞、迭代；同日退回                                                        |
| v3   | 2026-06-06 下午| 代名詞自動連讀：任何有後續字的代名詞往右連                                            |
| v4   | 2026-06-07/08  | 泛化為任何單音節非 PROCLITIC token（含 `khì / beh / ài / kám / mā / ē`）                |
| v5   | 2026-06-09     | `PROCLITIC_STAYS_ALONE = frozenset()` — 任何單音節 token 都連，包含 `Kā / Hō͘ / Tuì / Kah / Kap`(r14 e5 訓練於此標籤) |
| v6   | 2026-06-09     | **專有名詞守衛**。含非首位 Cap segment(`tùi-Tâi-tiong`、`kàu-Thô-hn̂g`)或位於 `PROPER_NOUNS` 字典的 token 不向右連 |
| v7   | 2026-06-09     | **語助詞前斷鏈**。下一 token 起頭為 `ê / kàu / tuì / tùi / sī / sì / khì / lóng / to / mā / tō / chiū / a̍h / iah / kah / kap` + 程度副詞 `chin / tsin / chiok / tsiok / kài` 之一時斷鏈 |
| **v7.2** | **2026-06-09** | **NP-aware 抑制**。代名詞保護只在「輕鏈」(pronoun + 斷鏈語助詞)時才壓住 break;一旦真正的內容名詞加入,斷鏈語助詞規則恢復。讓 `Goá ê chhia chin hó` → 2 個韻律組(NP / VP) |

## S1 生成迴圈守衛 (2026-06-09)

`t2s_model.py:infer_panel_naive` 的 AR 取樣迴圈現在包了六層 guard，
預設開啟（可用 `S1_LOOP_GUARD=0` 關閉）：

- **RUN_MASK** — 連續 6 個相同 token → mask -inf
- **1-gram LOOP_KILL** — 15 個相同 token
- **2-gram cycle** — ≥6 圈
- **3-gram cycle** — ≥5 圈
- **DOMINANCE** — 最後 40 個中單一 token ≥24
- **LOW_DIVERSITY** — 最後 40 個中只有 ≤6 種唯一 token

根本問題：既有的 `repetition_penalty` 用 `scatter_` 而不累加，最近視
窗有重複 index 時後一次寫入會覆蓋前一次寫入，實際懲罰係數遠低於設
定。p5_1 / r12b_male：60 秒迴圈音訊 → 10 秒乾淨。原始檔備份於
`t2s_model.py.bak.before-loop-debug`。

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
2. Multi-speaker reference adaptation（目前一次一個 ref；
   **訓練端** 的「resume from a strong same-domain ckpt + add new
   speaker on top」recipe 已在 r12b 驗證，runtime ref-cloning 仍是
   single-speaker）。
3. ~~Tâi-lô 輸入支援~~ — 2026-06-05 已完成，見
   `../ORTHOGRAPHY_CONVENTION.md` 與 `poj_to_tailo.py`。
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
├── poj_to_tailo.py               ← POJ → Tâi-lô normalizer（idempotent；canonical, 2026-06-05）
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
