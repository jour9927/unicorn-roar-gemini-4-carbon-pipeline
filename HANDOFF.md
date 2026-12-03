# 獨角獸那麼叫 (@unicorn-roar) 無人值守雙軌產線 — 交接文件 (HANDOFF)

## 1. 專案目標與目前狀態（V5 全片貼齊 43 支參考片穩定版）
本專案為 YouTube 頻道 **「獨角獸那麼叫」(`https://www.youtube.com/@unicorn-roar`)** 基於 **26 支真實正片＋17 支真實 Shorts（共 43 支完整參考片、8,721 句 `.zh.vtt` 字幕）** 逐幀與聲學全方位對齊之無人值守雙軌影音產線，一鍵自動完成：
1. **雙引擎自動選題雷達**（`food_labeling` / `consumer_pricing` / `wage_labor_stats` / `industry_policy` / `macro_housing_policy` 五大敏感支柱；結合即時爭議新聞獵取、22 組深水區制度矛盾種子庫，以及原頻道 300+ 支歷史片單＋本機 `runs/` 已產集數雙重去重）
2. **多源公開資訊與法規爬蟲**（依五大支柱自動對接食藥署／農業部／主計總處／公平會／內政部／央行／審計部與跨國法規，自動附上頂部清晰不壓字之 `accessed:YYYYMMDD` 來源列與 YouTube 說明欄完整來源網址）
3. **六幕式深度文案產稿＋五層法律防彈衣（主引擎：`Gemini 4 Hydrogen` / `gemini-4-hydrogen-high`）**
   - 依據 25 支參考長片＋7 支參考 Short（共 110,956 字，含「法律避險與雙假設留白」五大類語氣庫）蒸餾之 `assets/script_distillation/distilled_playbook.json` 撰寫，封殺 AI 過渡水詞與突兀英文句
   - 內建台灣《刑法》第 310／311 條可受公評之事口播避險護欄（疑問句與雙向假設留白、對事不對人、去政黨站隊、價差算術成本邊界）與單集專案級律師免責聲明生成器（`build_episode_legal_shield`）
   - 正片規格：約 `4,000–4,400` 中文字／50–60 幕／`12–14` 分鐘（`1920x1080@30fps`）
   - 對應導流 Short 規格：約 `600–850` 中文字／6–8 幕／`1.8–2.3` 分鐘（`1080x1920@30fps`）
4. **PyTorch 頻道主本人聲音克隆配音（`F5-TTS` V5 聲學與氣口貼齊版）**
   - 台灣語境正音層：`src/unicorn_roar/voice/tw_pronunciation.py`（數字／西元年／持續年數／百分比／破音字「急著／調合油／硬拗／過份／樂色／鋪光」／外文縮寫全數轉為地道台灣國語口語，畫面字幕保留清晰繁中與阿拉伯數字）
   - `htdemucs` 母帶分離四組純人聲聲紋錨點：`assets/voice_clone/reference_pack/`（含 `18ms` 尾音淡出＋`260ms` 絕對零靜音隔離＋句首滲音自動切除器，零句首「呃」雜音；標點感知自然氣口，問嘆句留 `230ms`、跨幕留 `220–360ms`）
   - `ITU-R BS.1770 -13.0 LUFS` 響度鎖定＋`3.8kHz` 廣播電容麥克風清晰度 EQ（頻譜質心對齊原片 `~1605 Hz`）
5. **對標 8,721 句原片 `.zh.vtt` 之詞界保護＋空白連句字幕器**
   - `src/unicorn_roar/voice/subtitle_segmenter.py`（`rjieba` 分詞＋數字／日期／英文原子鎖定＋相鄰短句空白連排＋保留 `?`/`!`，零時間軸漂移；正片 `56px` 半透明炭灰緊湊底框／黑板 `46px` 無框白字，Short `58px` 粗黑描邊雙行均衡大字）
6. **滿版真實版型演示＋絲滑鏡位群組節奏＋純淨輕撥弦混音**
   - `src/unicorn_roar/visuals/chrome_cards.py`：滿版白底新聞網頁（`1.8x` 欄寬放大＋紅底線）與純黑底白條新聞裁切卡交替、純白底 `law.moj.gov.tw` 綠字 `第 X 條` 雙欄法規或 `.gov.tw` 官方統計澄清頁、黑框公開資料核對表＋`#E50914` 紅框聚焦（廢除圓角 PPT 簡報卡）、`30px` 清晰主題專屬台灣網友滾動留言牆（零跨題污染）
   - `src/unicorn_roar/visuals/video_broll.py` + `src/unicorn_roar/composer/video_composer.py`：五大支柱專屬商業 HD 實拍 B-Roll 嚴格過濾庫＋`2.0–4.2s` 連續視覺鏡位群組（消除 `<1s` 碎閃跳針與 `>8s` 畫面乾凍，證據展示後自動切回實拍 B-Roll 承接評論，每分鐘 `~20 刀` 貼齊原片 `2.42s` 中位鏡長）
   - 混音：`-13.0 LUFS` 人聲＋純淨 `16s` 無小提琴搶戲之輕撥弦襯底（`clean_pluck_loop_bgm.wav`，正片 `-31.5 dB`／Short `-25.0 dB`）＋開場真實 `Huh?!` 梗音（零合成器電子點擊音）

---

## 2. 儲存庫、設備節點與嚴格隔離規範（必讀！B850M 主控優先架構）
- **主控與全產線節點 `b850`（B850M 優先執行所有重活、輕活、產稿 `agy` CLI、配音、產圖、合成與上傳）**：
  - Tailscale IP：`100.100.230.119`（帳號 `alan-eagle`，Ubuntu Linux，NVIDIA GeForce RTX 5070 Ti 16GB）
  - 主控倉庫路徑：`/home/alan-eagle/unicorn-roar-gemini4carbon`
  - 獨立隔離環境：`.venv`（主產線＋F5-TTS＋SDXL＋Playwright Chromium＋NVENC）、`.venv_cosy3`（Brand 2 刺蝟不買單 `Fun-CosyVoice3-0.5B-2512`）
  - 原生 `agy` CLI：`/home/alan-eagle/.local/bin/agy`（已授權免重登，由主控直接呼叫 `Gemini 4 Hydrogen`；從 `alan-hub` 執行 `./scripts/b850_agy.sh` 或 `unicorn-roar` 皆會自動轉派至 `b850`）
  - 上傳憑證位置：`b850:~/.config/unicorn-roar/env` 與 `b850:~/unicorn-roar-gemini4carbon/.env`（`chmod 600`，含 `FIVERR_TG_BOT_TOKEN`／`TELEGRAM_BOT_TOKEN`／`TELEGRAM_CHAT_ID=542571922`，免重授權）
- **本機 `alan-hub`（Apple M3 Pro，macOS — 僅保留 `git push` 與自動常駐同步）**：
  - 路徑：`/Users/alan_dingchaoliao/Downloads/獨角獸那麼叫`
  - 職責：透過 LaunchAgent `com.unicornroar.b850-sync`（`scripts/sync_b850_hub.sh`）每 120 秒自動與 `b850` 雙向安全同步並執行 `git push origin main`，**不再在本機執行重活、輕活、`agy` 產稿或影片上傳**（若在本機誤觸 `unicorn-roar run`、`run_unattended_daemon.sh` 或 `send_to_telegram.py`，將自動轉派至 `b850` 執行）。
- **GitHub 遠端倉庫**：`https://github.com/jour9927/unicorn-roar-gemini-4-carbon-pipeline`（分支：`main`，統一由 `alan-hub` 推送；在 `b850` 開發完可直接執行 `./scripts/hub_git_push.sh "commit message"` 觸發 `alan-hub` 同步與 `git push`）
- **選配次要算力溢位節點（Colab RTX PRO 6000 96GB）**：設定檔已同步至 `b850:~/unicorn-roar-gemini4carbon/config/runtime_endpoints.json`；系統預設 `UNICORN_COMPUTE_PRIORITY=b850_first`，永遠優先使用 `b850` 本地 RTX 5070 Ti 執行，僅在 `b850` GPU VRAM 暫時被其他並行任務佔滿時才自動溢位備援。
- **Telegram 成片投遞**：`scripts/send_to_telegram.py`（直接於 `b850` 讀取已遷移憑證並上傳至頻道主 `chat_id = 542571922` / `@Oscarlam2016`；**切勿對該 Bot 呼叫 `getUpdates` 以免干擾其他正在運行的 Agent**；驗證憑證請使用 `--verify-only` 呼叫唯讀 `/getMe`）
- **嚴格隔離鐵律**：
  1. **嚴禁讀取或參考本機或 `b850` 任何其他專案資料夾／其他 Repo**。
  2. 本機、`b850`、`alan-fw` 及瀏覽器可能有其他 Session 正在執行工作，**嚴禁殺死、修改或干擾非本專案之背景程序與 GPU 任務**。
  3. 所有日常開發、產稿（`agy` CLI）、配音、產圖、合成與上傳均以 **`b850` 主控優先**；`alan-hub` 專責 `git push` 與隨時同步。

---

## 3. 常用操作指令速查（B850M 主控優先）

```bash
# ===== 在 B850M 主控上直接執行（推薦） =====
cd /home/alan-eagle/unicorn-roar-gemini4carbon

# 1. 無人值守一鍵產出新集數＋自動上傳 Telegram＋觸發 alan-hub 同步與 git push
.venv/bin/unicorn-roar run --pillar macro_housing_policy --scale 0.95 --run-id ep08_auto_run --upload --sync-hub
# Brand 2（刺蝟不買單 / Fun-CosyVoice3）：
.venv/bin/unicorn-roar run --brand hedgehog_audit --scale 0.90 --run-id hh_ep01 --upload --sync-hub

# 2. 直接在 B850M 驗證或推送成片至 Telegram (chat_id=542571922)
.venv/bin/python scripts/send_to_telegram.py --verify-only
.venv/bin/python scripts/send_to_telegram.py --run-dir runs/ep08_auto_run

# 3. 在 B850M 執行自動化單元與整合測試（共 14 項核心驗證）
.venv/bin/python -c '
import tempfile
from pathlib import Path
import tests.test_pipeline_components as t
for name in sorted(n for n in dir(t) if n.startswith("test_")):
    fn = getattr(t, name)
    if fn.__code__.co_argcount == 1:
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
    else:
        fn()
    print("PASS:", name)
print("ALL_UNIT_TESTS_PASSED")
'

# 4. 在 B850M 開發完成後，一鍵同步回 alan-hub 並由 alan-hub 執行 git push origin main
./scripts/hub_git_push.sh "feat: your commit message"

# ===== 若從 Alan Hub 操作（自動轉派至 B850M，本機僅負責 git push 同步） =====
cd /Users/alan_dingchaoliao/Downloads/獨角獸那麼叫
./scripts/b850_agy.sh --model gemini-4-hydrogen-high -p "測試 B850M agy CLI"
./scripts/run_unattended_daemon.sh --pillar food_labeling --upload --sync-hub
./scripts/sync_b850_hub.sh --push
```

---

## 4. 最新基準驗證集與後續可選擴充方向
- **最新完修基準集**：`runs/v3_hydrogen_ep06_food_labeling/`
  - 正片：《瓶身寫義大利橄欖油，翻過來竟是調合油？特級初榨跟精煉果渣油價差數倍，這樣也算合規？食藥署品名標示到底在護誰？》（`750.2s` / 12.50 分鐘 / 57 幕 / 4,302 字）
  - Short：《瓶身寫義大利橄欖油翻過來竟是調合油？特級初榨跟果渣油差在哪？ #橄欖油 #食藥署 #獨角獸那麼叫》（`117.08s` / 8 幕 / 606 字）
  - 已驗證送達 Telegram（訊息 `#1477`、`#1478`、`#1479`）
- **頻道主現階段決策**：保留目前 V4 視覺版型與配音設定（已單獨完成字幕斷句修復與無效撞片去重）；未來若頻道主主動提出需要進階調整，可參考：
  - 自動產出其他支柱（`consumer_pricing`、`wage_labor_stats`、`industry_policy`）全新無人值守集數
  - 串接排程定時任務（`scripts/run_unattended_daemon.sh`）或 YouTube Data API 自動上傳草稿＋自動封面縮圖（Thumbnail）生成
