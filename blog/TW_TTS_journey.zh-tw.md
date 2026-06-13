# 打造一個台語語音複製模型：六個月的 GPT-SoVITS、變調、以及發現 S1 才是瓶頸

> 一份替低資源聲調語言訓練 TTS 的事後檢討。失敗、死路、MPS bug，以及一個架構上的洞察──它在事後解釋了我為什麼浪費了四個月在 S2 上。寫給兩種讀者：研究台語 / 低資源語言 NLP 的人，以及對非華語的 GPT-SoVITS 應用感興趣的實踐者。

- Repo：<https://github.com/KaedeTai/GPT-SoVITS>
- 權重 + Demo：<https://huggingface.co/KaedeTai/gpt-sovits-tw>
- 完整文件：[`TAIWANESE.zh-tw.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/TAIWANESE.zh-tw.md)

> **架構深入指南。** 這篇是經驗敘事。
> 想看 S1、S2、RVQ 碼本、台語詞彙擴充實際運作的第一原理深入解析（附 `path:line`
> 程式碼引用），請看 [`docs/architecture/index.zh-tw.html`](../docs/architecture/index.zh-tw.html)
> ([English](../docs/architecture/index.html))。

---

## 為什麼做這件事

我是台灣人。從小聽阿嬤講台語、爸媽要瞞著小孩什麼事的時候會切換到台語。我自己卻沒有真正學會它。我在自己母語裡沒有聲音──我能流利使用的是國語跟英文。

最初的計畫很簡單：用 Pe̍h-ōe-jī（POJ，白話字）打字，然後合成出自己的台語語音。文化保存、家族連結、為一個我從來沒有好好學會的語言留下一段錄音。六個月後，我手上拿到的東西是：一個能在同一份 checkpoint 中跑台語跟國語的模型，以及一整本走過每一條死路的研究筆記。

這篇文章就是那本研究筆記。

簡短結論：**在花了好幾個月微調 S2 vocoder 之後，真正的瓶頸其實是 S1 GPT 模型──而揭露這件事的症狀是「音調錯誤」，不是「音質不好」。** 整篇文章後面的一切，都是這個洞察的下游結果。

---

## 最後 ship 的東西

一個兩階段神經 TTS：吃帶聲調符號的 POJ，吐出 32 kHz 的台語語音、單一聲音（我的）。國語透過 embedding 移植拿到；英文很弱──這點我會老實講。

| 語言 | 流暢度 | 發音 | 備註 |
|---|---|---|---|
| 台語 (POJ) | ~80/100 | ~75/100 | 單一訓練說話者；長句（>60 音節）偶爾會飄掉。 |
| 國語 (中文) | 可用 | 可用 | 透過從 `s1v3` base 移植 embedding 保留。 |
| 英文 | 弱 | 弱 | Base 模型本來就沒有真正的英文。別拿去用。 |

Demo：見 repo 裡的 `tw_samples/demo_*.mp3`，或 HuggingFace 頁面。

---

## 一段話講完架構

GPT-SoVITS 是兩階段 TTS。**S1** 是一個小 GPT，把 phoneme tokens 映射到 audio 的「語意 code」（RVQ codebook indices）。**S2** 是一個 SoVITS v2Pro vocoder，把這些語意 code 加上 speaker embedding 轉成 32 kHz 波形。為了台語，我把 S1 詞表從 732 擴到 1033──每個台語音節變成一個原子 `tw_<initial>_<nucleus>_<coda>_<tone>` token（總共 301 個）。在推理時，一個變調預處理器會走過輸入 POJ，把非句尾音節的調號改寫成說話者實際發出來的調。就這樣。文章其餘部分都在講這段話裡每一塊為什麼花了好幾個月才落地。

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

---

## 旅程，依時間順序

### 第一階段：GPT-SoVITS r1 → r4（以 S2 為中心的時期）

起點：拿上游 GPT-SoVITS 的 `s2Gv2Pro.pth` 跟 `s1v3.ckpt`，在台語資料上微調兩者。資料：

- **300 個使用者 wav** ──我自己讀 POJ sheet row 的錄音，大約 25 分鐘。Normalize 到 −23 LUFS。
- **15,704 個 MoE 例句** ──教育部臺灣閩南語常用詞辭典的例句，多人語料，標註乾淨。

詞表：我把台語切到 sibling 檔案 `text/symbols2_tw.py`（1033 tokens──國語 732 symbols 的嚴格 prefix-extension）。透過 `version="v2ProTw"` 路由。前 732 列跟國語詞表**逐 byte 相同**；後面新增的 301 列是台語專屬。這個決定後面很重要──請記住「prefix-extension」這件事。

從 r1 跑到 r4 之間，燒了很多時間在：

- MPS 相容性 patch ──`module/{attentions,commons,models,modules,core_vq}.py` 裡 `.view()` → `.reshape()`、`module/losses.py` 裡加 `.contiguous().float()` 修 KL backward。
- Resume 偵測同時接受 `s2_G_*.pth` 跟 `s2_full_*.pth`。
- DataLoader 強制 `num_workers=0`，因為其他設定在 macOS 上會卡死。

到 r4 epoch 15、推理時開 v1 sandhi 預處理，Breeze-ASR-26 在標準 5 句測試上回報 **4.44% CER**。感覺像撞到天花板。確實是──但不是我想的那個原因。

### 第二階段：F5-TTS 繞路（失敗）

大約兩個月時，我開始懷疑是 GPT-SoVITS 架構本身的問題，想把工作搬到 F5-TTS。F5 是 flow-matching、單階段、character-level 的 DiT 模型。更新、更乾淨、推理更快。如果我能在那邊把台語跑起來，GPT-SoVITS 兩階段的複雜度就全消失了。

我做了五次嘗試（v3 到 v7）。全部失敗。Audit 在 `~/tts/_f5_tts_tw_analysis/ROOT_CAUSE.md`。濃縮版：

**v3 ── 原子音節 token、DiT 解凍。** 加了 2,578 個 `tw:<syllable>` tokens（詞表 2,546 → 5,124），DiT 解凍讓它學。結果：catastrophic forgetting。台語 CER 767%、國語 859%、英文 1061%（>100% 是 deletion + insertion artifacts ──模型在吐垃圾）。

**v4 ── 同樣詞表、DiT 凍結、只訓練新列、LR=2e-6。** Embedding 零位移。輸出跟 baseline byte-identical。凍結的 DiT 學不到怎麼消化新方向。

**v5 ── 對 v4 做 LR sweep。** 最好 76.36% CER。大部分是國語 ASR 量測 Hokkien 輸出的 artifact。

**v6 ── 在 `to_q`/`to_k`/`to_v` 上做 LoRA r=8。** 沒辦法只幫台語而不洩漏到 ZH/EN routing。

**v7 ── 每個字母用 Private-Use-Area codepoint + warm-start embedding + 混合 60/20/20 TW/ZH/EN batches。** 最仔細的一次嘗試。仍然贏不過 r4 e15 + sandhi v1。

**一句話講為什麼失敗：** 新詞表的列在初始化時是隨機高斯，**跟訓練過的 DiT 輸入 manifold 幾乎正交**（cosine similarity ≈ 0.044）。凍結 DiT 等於把正交輸入投影到 ~0。解凍 DiT 就會把 attention/FFN 權重拉去做台語專屬 routing，把原本會說的語言全部忘光。對 character-level 單階段模型而言，至少以我手上的語料規模，沒有中間地帶。

GPT-SoVITS 之所以閃過這個問題，是因為它兩階段：S1 小、容易微調、輸出是離散 token，S2 已經知道怎麼消化。新的台語 token ID 餵進去的，是 S2 *本來就懂的* codebook 空間。F5-TTS-TW 永久關閉。

### 第三階段：MLX 推理移植（成功）

模型訓練在跑的同時，我需要更快的推理迴圈來評估。S2 decoder 是合成時最重的部分。我把它移植到 MLX（Apple 的 array framework）給 Apple Silicon 用：**decode 快 3.1×**，ASR 驗證輸出跟 PyTorch path 等價。

Repo：<https://github.com/KaedeTai/sovits-mlx>。`main` 是推理移植；`training-port` 是後來放棄的 Phase-1+2 prototype。（Profile 顯示 step 時間 >60% 落在 dataloader 跟 net_g forward，不是 MLX 能加速的部分──不值得繼續做。）

這對主要結果不是 load-bearing，但實質上把後續四個月每次評估的迴圈時間都縮短了。

### 第四階段：發現 label / audio 不一致

S2 微調做到一半，我一直被使用者錄音語料的某件事困擾。文字標籤是**本調 POJ**（你在紙上讀的形式），但音檔是自然變調過的（你在句子中實際發出來的形式）。例如：

- 文字標籤：`tńg-khì`（本調 T2 + T3）
- 我實際錄音時念的：`tng3-khì`（變調 T2 → T3 → T2 衍生形式）

模型訓練在這上面，學到的是**有歧義的映射**：從本調 token 序列，到一個跟標籤調值對不起來的 audio 實現。

修法：推理時加變調預處理器。台語變調規則描述得很完整：

```
T1 → T7        (高平 → 中平)
T2 → T3        (高降 → 低降)
T3 → T2        (低降 → 高降)
T4 (-h) → T2   (掉 -h，加銳音)
T4 (-p/-t/-k) → T8
T5 → T7        (升 → 中平，北部慣例)
T7 → T3        (中平 → 低降)
T8 (-h) → T3
T8 (-p/-t/-k) → T4
```

把這套套到每個 phrase 的非句尾音節，把改寫過的 POJ 餵給模型，輸入調值就跟模型在訓練時聽到的對上了。Breeze-ASR-26 CER 從 **8.89% → 4.44%**（標準 5 句測試）。

預處理器在 `~/tts/GPT-SoVITS/sandhi_preprocessor.py`（commit `ce197de` 重構成 13 個可切換 flag）。兩個值得標記的歷史筆記：

- **`t7_to_t3` 預設 `False`**（commit `022b744`）。在非句尾 T7 上套 T7→T3 sandhi，會主動傷害 r4 e15 在長內容上的品質（POJ-CER 19.48% → 15.43%）。5 句測試在兩種設定下 byte-identical，因為裡面沒有非句尾 T7。這就是那種會躲在窄評估集後面的 regression。
- **`citation_t3_remap` 預設 `False`**（同一個 commit）。先前的 `True` 預設是 v2 校準，後來證實在 r4 e17 上是 regression。每一個沒有明確傳 `False` 的呼叫端，都在跑這個 regression。這個 silent bug 跑了好幾週。

### 第五階段：r5 / r6 / r8 大冒險（沒有幫助的 S2 重訓）

變調預處理器移動指標後，我想：要是把變調烤進**訓練標籤**本身，推理時是不是就不用做預處理了？

**r5** 在變調過的語料上重訓 S2。e16 + sandhi v1 的結果 = **4.44% CER**。跟 r4 平手。「推理時跳過 sandhi」的目標也失敗了：g2p tokenizer 對本調 vs 變調 POJ 會產出不同 token，所以你還是需要預處理器。

**r5 e17** 推理時不開 sandhi 崩到 20.23%；e17 *開* sandhi 是 12.76%。原因：繞過 MPS KL backward bug 的 `c_kl=0` 解法造成 word-level drift──完全關掉 KL regularizer 不會漸進式退化，而是會在個別詞上出現選擇性失敗。

**r5 e18+** 在 memory pressure 下存 ckpt 時 I/O 失敗（同一台機器上有另一個 profile task 在跑 batch-size 64）。訓練停了。

**r6** 是在 MLX 上、KL 回復的整個重訓。假設：換 framework 就閃過 MPS bug。整條軌跡落在 14–49% CER 區間。e21 最好 13.97% ── 比 r4 e15 的 4.44% **差三倍以上**。e19 飆到 48.77%（不穩定）。逐句失敗模式跟 r5 一樣。

Debug 過程的副產物：調查 r6 時發現 `convert_full.py` 在 PT→MLX→PT 來回轉換時會掉掉 RVQ codebook EMA buffers（`inited`、`cluster_size`、`embed_avg`）。第一次 forward 會觸發毀滅性的 k-means reinit。修補當作 commit `6671e48` 進 `sovits-mlx` 的 `training-port` branch。

**r8** 在 PyTorch（修了 EMA bug 之後）跟 r4 打成平手。到這時我已經跑完四次完整 S2 重訓，沒有移動主要指標。

我開始懷疑 S2 不是瓶頸。

### 第六階段：頓悟

最後讓我突破的東西是**用耳朵聽**，不是用 ASR 量。我注意到模型在該說 `tng2` 的地方說了 `tng5`（音節 `tńg`，T2，「回」的意思）。音調明顯錯了。然後即時冒出來這串推理：

1. 我剛剛從 r4 e15 權重訓了 r8 e1–e4。S2 權重只動了 0.2%。
2. Audio 還是在念 `tng5` 而不是 `tng2`。
3. S2 vocoder 是忠實地 render S1 給它的東西。
4. **音調來自 S1，不是 S2。**
5. 我從 r4 以來所有 S2 重訓都在追錯變數。

事後想很明顯：vocoder 不知道你要什麼調，它知道 AR 模型選了哪個 semantic code。如果 AR 模型選錯 code，vocoder 就會忠實地產出錯的聲音。

我訓了四個月 S2。我應該要訓 S1 的。

### 第七階段：S1 修法

S1（GPT）整個專案以來都是訓在**本調 POJ 標籤**上。但推理過去兩個月一直餵的是**變調預處理過的 POJ**。Distribution mismatch。S1 之所以產出錯的 tone token，是因為它在訓練時根本沒看過推理時餵的變調輸入。

修法：從上游 `s1v3` base 重訓 S1，標籤改用**變調對齊過的 POJ**。重用既有的 `tw_finetune_synthetic/6-name2semantic.tsv`（audio 沒變 → semantic token 也沒變）── 只換文字標籤。跑 10 個 epoch。

訓練到一半的發現：`~/tts/GPT-SoVITS/GPT_SoVITS/AR/modules/lr_schedulers.py` 裡有一行寫死：

```python
self.lr = lr = self.end_lr = 0.002
```

…它覆寫每一個 yaml 設定的 LR。我先前每一次 S1 跑，不管設定檔寫什麼，實際都在用 LR=0.002 訓練。Patch（`d9ae371`）、加 `WarmupConstThenLinearLRSchedule`、把舊版備份成 `*.bak.before-sched-fix`。

修好 scheduler 之後跑兩臂實驗：

- **Arm A**：peak 0.001（半）+ cosine decay 到 0.0002，15 epoch
- **Arm B**：peak 0.002（跟舊 hardcode 一樣）+ epoch 5 開始 linear decay 到 0.0005，15 epoch

Arm A 的 embedding drift 小得多（4.45 vs 7.83）──模型留得比較靠近 base voice。聽過兩個。耳朵投票 Arm A e15 勝。

但我也聽了原本（修 LR 前）那次訓練的 e2 到 e10 在 5 句測試上的結果。**e6 聽起來最好**；e10 在第 1 句有個 `Lí`→`Lín` 的 regression（單數「你」變複數「你們」）──可能是 late-epoch overfit。訓練 loss / accuracy 到 e10 都還是單調進步，但 loss 曲線沒辦法看到單一音節的詞彙 regression。在品質曲線頂端，耳朵測試壓 loss 曲線。

這是好幾個月以來，第一根聽得到差別的槓桿。

### 第八階段：Embedding 移植

還剩一個問題。Arm A e15 的國語退化了 ──只訓台語把 732 個國語 embedding 列拉離了 base 模型原本的位置。國語輸出聽起來像「台灣腔國語」。能聽，但不是我要的。

讓三語模型 work 的訣竅：**`symbols2_tw.py` 是 `symbols2.py` 的嚴格 prefix-extension**。前 732 列跟上游國語詞表 byte-identical；新加的 301 個台語列接在 index 732..1032。所以 TW S1 的 embedding table 排版，*正好*是國語排版加上後面的新列。

也就是說，移植是乾淨的兩表合併：

```python
# 來自 ~/tts/_s1_trilingual/transplant.py 的偽代碼
base_s1 = load('s1v3.ckpt')              # 732-vocab、乾淨國語
tw_s1   = load('arm_A_e15.ckpt')         # 1033-vocab、台語訓過、國語退化

# 把 base 的 0..731 列複製到 TW ckpt 退化的列上面
for tensor_name in EMBEDDING_TENSORS:    # text_embedding、output projection 等等
    tw_s1.state[tensor_name][:732] = base_s1.state[tensor_name][:732]

save(tw_s1, 'arm_A_e15_trilingual.ckpt')
```

我用標準 5 句台語測試聽結果。**5 個樣本裡有 4 個跟未移植的 arm_A e15 byte-identical** ──台語列沒動，所以台語輸出不變。國語顯著恢復。英文還是 TW 口音的發音，因為 base 本來就沒有強英文。淨結果：**TW + ZH** 在一份 checkpoint 內可上線。

這就是 ship 出去的東西。Production stack：

```
sandhi v1 預處理器（僅 TW）
       │
       ▼
trilingual S1（arm_A e15 + 移植 base 0..731 列）
       │
       ▼
r4 e15 S2（SoVITS v2ProTw）
       │
       ▼
32 kHz 波形
```

---

## 學到的事

大致按重要度排序：

**1. S1 ≠ S2 的重要性。** 任何聲調、發音、詞彙選擇的問題，先懷疑 S1。AR 模型才是在選*哪個* code 要 emit；vocoder 只負責 render。我用最慢的方法學到這件事，花了好幾個月做 S2 重訓。如果你整篇只記一句話，記這句。

**2. Label / audio 不一致是沉默殺手。** 人在說話時自然會變調。用本調文字標籤配變調音檔，會產出有歧義的訓練分布。要嘛預處理標籤對齊音檔（我做了），要嘛預處理推理輸入對齊標籤（我也做了，重複地做，直到 S1 重訓為止）。兩個都不做的模型會跑得意外地好──然後在窄而難 debug 的地方失敗。

**3. 對低資源跨語言擴展而言，「兩階段 + 離散 token」勝過「單階段 + character-level」。** F5-TTS-TW 從 v3 到 v7 都撞同一面牆：新詞表列跟預訓 DiT 的輸入 manifold 正交。凍 DiT → 正交輸入被投到零。解凍 DiT → 在原本的語言上 catastrophic forgetting。GPT-SoVITS 閃過這個是因為 S1 小、好重訓，而且 S2 消化的是 S1 可以擴展、不用 renormalize 整個模型的 token 空間。

**4. 上游代碼可能是壞的。** 這個專案兩個例子：(a) LR scheduler 寫死 0.002，沉默地覆寫每個設定；(b) MPS `loss_kl.backward()` 的 view-stride bug。兩個都花了好幾週才發現。不要相信上游訓練腳本「就照 README 寫的那樣 work」，沒實際 instrument 過不能信。

**5. ASR-based CER 在品質曲線頂端會誤導你。** Breeze-ASR-26 在 1–2 個百分點的 CER 差距上會給雜訊，人耳根本聽不出差別。更糟的是 Breeze 的訓練資料是 Taigi-aware 的（4.44% 主要數字有一部分是國語翻譯選詞的雜訊──沒 vs 嗎、去 vs 家 ──不是發音聽錯）。用 ASR *識別垃圾*。用耳朵 *分辨「好」跟「很好」*。

**6. Embedding 移植被低估。** 對退化過的 base 做跨語言恢復時，權重手術常常比重訓有效。這次移植 work 是因為當初 prefix-extension 的詞表設計──那是好幾個月前為了別的理由做的決定，事後變成整個專案最有價值的架構選擇。

**7. 聽模型講話。** 我差一點 ship 新 S1 的 e10 而不是 e6，因為訓練 loss 一直在進步。耳朵抓到單音節上的單→複數 regression，是 loss 曲線看不到的。

---

## 架構備註：為什麼 GPT-SoVITS 贏、F5-TTS 輸（對我而言）

這值得一個段落，因為這是整個專案在架構上 load-bearing 的洞察。

**F5-TTS** 是 character-level、單階段、flow-matching。Text encoder 是小 ConvNeXt；主體是 DiT。Audio 在以 text embedding 為條件的單一連續 flow 中 denoise。設計漂亮。詞表是一個 character 平表（漢字 + ASCII + 一些 specials）。

**GPT-SoVITS** 是兩階段。S1 是一個吐離散 token 的小 GPT（RVQ codebook indices）。S2 是一個吃 token + speaker embedding 的非自回歸 vocoder。文字詞表是 phoneme-level：每個音節是一個原子 token。

對於用小語料加新語言，GPT-SoVITS 的這個拆解寬容得多：

- **小 S1、大 S2。** S1 微調快，是新詞表列唯一需要「落地」的地方。大 vocoder S2 在 S1 重訓時可以幾乎不動。
- **離散中介表示。** S1 吐 codebook index。S2 已經會講 codebook-index。給 S1 加新 phoneme 輸入，不需要 S2 學任何新的連續方向。
- **每音節原子 token。** 一個台語音節 = 一列。沒有「拆成字母讓模型自己學音韻學」── 音韻學就烤進 tokenization 裡。

F5-TTS 反過來把所有東西融進一個 DiT，要它在一次 pass 裡同時處理文字編碼、音韻學、prosody、聲學。新詞表列必須乾淨地融入一個 DiT 已經為特定方向 routing 過的連續 embedding 空間。沒有這個整合 ──而且沒有龐大的重訓資料來驅動它── 新列對網路其餘部分就是*雜訊*。

如果你的目標是低資源跨語言擴展，選兩階段、離散 token 的架構。如果你的目標是最高品質的單一語言合成，F5-TTS 大概比較好。不同工具、不同工作。

---

## 變調：那些 load-bearing 的語言學

給非台語讀者的背景：台語是聲調語言。每個音節有本調（T1–T8，T4 因為塞音尾再切）。當音節組成 phrase 時，非句尾音節會*變調* ──表面調由位置決定，不是由書寫系統記錄的本調決定。

```
                     [phrase]
                   ┌─────────────┐
   Lí   tsia̍h-pá--bē?
   T2   T8h  T2 T7        ← 本調（寫的）
   T1   T3   T2 T7        ← 表面調（講的）
        ↑   ↑
        非句尾 → 套變調
```

標準台語變調 cycle（`sandhi_preprocessor.py` v1 出貨的這套）：

```
T1 → T7        (高平 → 中平)
T2 → T3        (高降 → 低降)
T3 → T2        (低降 → 高降)
T4h → T2       (掉 -h，加銳音)
T4ptk → T8
T5 → T7        (升 → 中平，北部)
T7 → T3        (預設關，見下)
T8h → T3
T8ptk → T4
```

預處理器走過輸入、識別詞跟 phrase 邊界（whitespace、`--` enclitic、標點），把每個非句尾音節的調改寫。每個 phrase 的句尾音節保留本調。

**哪些規則 load-bearing。** 我在標準 5 句測試上把 13 個 flag 全跑了 ablation（結果在 `~/tts/_eval_methodology/`）。最重要的發現：

- **`phrase_boundary`** load-bearing。關掉 → 災難性 18.41% CER。如果你跨 phrase 邊界做變調，模型沒辦法回復 phrase 結構。
- **`citation_t3_remap=True`** 是長期 regression（比 canonical baseline +4.44pp CER）。現在預設 `False`。
- **`t7_to_t3=True`** 傷長內容品質（在 13 句測試上，關掉 POJ-CER 從 19.48% → 15.43%）。現在預設 `False`。5 句測試在兩種設定下 byte-identical ──窄評估集會漏掉真實 regression。
- **沒有任何 flag 組合在 canonical eval 上贏過 v1 baseline**。v1 在 local optimum。

完整開啟的預設（會 byte-exactly 重現 4.44% CER）：

```python
apply_sandhi(poj,
             t2_target=3, t5_target=7,
             citation_t3_remap=False,
             t7_to_t3=False)
```

---

## 現況跟誠實的限制

能用的：

- 短到中等內容的台語（POJ）合成 ──單一聲音、我的聲音。主觀 ~80/100 流暢、~75/100 發音。樣本品質見 `tw_samples/demo_01_li_tsiah_pa_be.mp3` 到 `demo_05_toh_sia_li.mp3`。
- Embedding 移植之後的國語合成。比起專門的國語模型有掉品質，但能用。

不能用的：

- **長句（>60 音節）** 會飄。S1 偶爾崩成靜音或重複。推理 pipeline 在標點處切（`tts_long.py`）能緩解但不能消除。真實長內容 POJ-CER **19.5%**，不是 4.44% 主要數字。
- **英文** 弱。Base `s1v3` 本來就沒有真正的英文。Trilingual S1 留 token 槽是為了完整，不是為了能力。
- **單句子內的 code-switching** 不支援。請用 `{tw:...}` / `{zh:...}` markup 一段一段切語言。
- **推理時單一訓練說話者**。台語語料是多人；reference voice cloning 是每次呼叫一個 ref。

為什麼我覺得這個天花板目前是結構性的：

25 分鐘使用者語料 + 15.7k 多人 MoE 語料就是資料上限。加更多我自己的聲音可能可以把流暢/發音推到 88/85。低於 ~15 小時的單人資料，模型只能靠多人 base 拿 prosody，prosody 永遠落不太準。

---

## 接下來

大致依優先序：

1. **更多使用者錄音。** 推到 50–60 分鐘自己的聲音。目標 88/85。
2. **英文走 language router。** Pipeline 切分：漢字片段路由到真正的國語模型、英文拉丁片段路由到真正的英文模型、POJ 路由到這個模型。不要一個模型做三件事。
3. **MLX S1 移植** 拿更快的推理。S2 已經快 3.1×；S1 現在是慢的那一段。
4. **漢字輸入** 跟 POJ 並存。外部漢字轉 POJ 工具（MoE 字典是一個選項）。
5. **更好的長內容穩定性。** S1 長序列崩潰是主要的品質懸崖。

任何一個我都很樂意接受社群幫忙。Repo 開放。

---

## 資源

- GitHub：<https://github.com/KaedeTai/GPT-SoVITS>
- HuggingFace 權重 + demo：<https://huggingface.co/KaedeTai/gpt-sovits-tw>
- 完整文件：[`TAIWANESE.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/TAIWANESE.md)（英文）/ [`TAIWANESE.zh-tw.md`](https://github.com/KaedeTai/GPT-SoVITS/blob/main/TAIWANESE.zh-tw.md)（繁體中文）
- Audio demos：
  - `tw_samples/demo_01_li_tsiah_pa_be.mp3` ── *Lí tsia̍h-pá--bē?*（你吃飽了沒）
  - `tw_samples/demo_02_kin_a_jit_thinn_khi.mp3` ── *Kin-á-ji̍t thinn-khì tsiok hó.*（今天天氣很好）
  - `tw_samples/demo_03_gua_beh_tng_khi_ah.mp3` ── *Guá beh tńg-khì--ah.*（我要回家了）
  - `tw_samples/demo_04_li_khi_to_ui.mp3` ── *Lí khì tó-uī?*（你去哪裡）
  - `tw_samples/demo_05_toh_sia_li.mp3` ── *To̍h-siā lí.*（謝謝你）
- 相關：[`KaedeTai/sovits-mlx`](https://github.com/KaedeTai/sovits-mlx) ── MLX 推理移植（Apple Silicon 上 decode 快 3.1×）。

---

## 致謝

- **上游**：[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by RVC-Boss 與貢獻者。License：MIT。
- **教育部臺灣閩南語常用詞辭典** ── 大部分台語訓練音檔的來源。
- **Common Voice `nan-tw`**（Mozilla、貢獻者）。
- **BreezeASR-26**（MediaTek）跟 **linshoufan/whisper-small-nan-tw-pinyin** ── ablation 評估用的台語 ASR。
- 台語語音複製社群之前的實驗跟鼓勵。

如果你在替低資源聲調語言做 TTS，這篇文章裡有任何東西替你省下一個月的死路，那寫下這份筆記的目的就達到了。Issues / 問題：GitHub。
