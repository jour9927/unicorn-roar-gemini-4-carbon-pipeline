"""Automated unit & integration tests for V2 獨角獸那麼叫 (@unicorn-roar) pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from unicorn_roar.composer.video_composer import _render_short_header_banner
from unicorn_roar.discovery.topic_radar import discover_and_select_topic
from unicorn_roar.discovery.web_crawler import SourceCitation
from unicorn_roar.scriptwriter.distiller import (
    SIX_ACT_SCHEMA,
    load_distilled_playbook,
    retrieve_act_exemplars,
)
from unicorn_roar.scriptwriter.generator import KineticLine, SceneSpec
from unicorn_roar.visuals.chrome_cards import ChromeEvidenceRenderer
from unicorn_roar.visuals.image_gen import render_kinetic_black_beats


def test_source_citation_watermark_format() -> None:
    cite = SourceCitation(
        source_id="S1",
        publisher="衛生福利部食藥署",
        title="果蔬汁品名及標示規定問答集 - 食藥署",
        url="https://www.fda.gov.tw/example",
        published_date="2026-10-01",
        accessed_date="20261125",
        excerpt="原汁含有率達百分之十以上者始得標示為果蔬汁。",
        paragraphs=["依食品安全衛生管理法第22條規定，原汁含有率達百分之十以上者始得標示為果蔬汁。"],
    )
    wm = cite.onscreen_watermark
    assert "衛生福利部食藥署" in wm
    assert "accessed:20261125" in wm


def test_v2_chrome_renderer_and_kinetic_beats(tmp_path: Path) -> None:
    cite = SourceCitation(
        source_id="S1",
        publisher="農業部漁業署",
        title="臺灣鯛品名標示管理規範函釋",
        url="https://www.fa.gov.tw/example",
        published_date="2026-04-07",
        accessed_date="20261125",
        excerpt="倘產品實際投入原料確實為臺灣鯛（吳郭魚），品名標示僅見鯛魚字樣，恐有易生誤解之虞。",
        paragraphs=[
            "近期民眾反映市售便當及餐飲通路將吳郭魚標示為鯛魚販售，引發消費資訊混淆。",
            "倘產品實際投入原料確實為臺灣鯛（吳郭魚），品名標示僅見鯛魚字樣，恐有易生誤解之虞，應依食品安全衛生管理法第28條辦理。",
        ],
    )
    with ChromeEvidenceRenderer() as cr:
        doc_beats = cr.render_two_beat_evidence(
            template_kind="official_gov_doc",
            heading=cite.title,
            paragraphs=cite.paragraphs,
            quote="實際投入原料確實為臺灣鯛（吳郭魚）",
            citation=cite,
            width=1920,
            height=1080,
            out_prefix=tmp_path / "gov_doc",
        )
        assert len(doc_beats) == 3
        assert all(p.exists() and p.stat().st_size > 25_000 for p in doc_beats)

        cmt_beats = cr.render_comment_wall_beats(
            comments=[
                {"user": "@tw_foodie", "time": "2小時前", "text": "原來便當店的鯛魚一直是吳郭魚！", "likes": 512},
                {"user": "@keelung_fish", "time": "3小時前", "text": "真鯛跟吳郭魚價差好幾倍耶", "likes": 318},
            ],
            width=1920,
            height=1080,
            out_prefix=tmp_path / "cmts",
        )
        assert len(cmt_beats) == 3

    kin_scene = SceneSpec(
        scene_id="L03",
        scene_mode="kinetic_black",
        narration="中位數乘上三分之二直接貫破地板。",
        kinetic_lines=[
            KineticLine(text="你: 3萬 排名50/100", highlight="3萬", highlight_color="yellow"),
            KineticLine(text="他: 3百萬 排名1/100", highlight="3百萬", highlight_color="red"),
        ],
    )
    k_beats = render_kinetic_black_beats(kin_scene, 1920, 1080, tmp_path / "kin")
    assert len(k_beats) == 3

    hdr = _render_short_header_banner(1080, 350, "台灣沒有麵包", "只有狠活", "red")
    assert hdr.size == (1080, 350)


def test_distilled_playbook_and_breath_cutter() -> None:
    import importlib.util

    pb = load_distilled_playbook()
    assert pb["empirical_metrics"]["long_episode_count"] >= 20
    exs = retrieve_act_exemplars(pb, "food_labeling", SIX_ACT_SCHEMA[0]["act_id"])
    assert len(exs) == 2

    spec = importlib.util.spec_from_file_location(
        "rtx_eng", Path(__file__).resolve().parents[1] / "scripts/rtx6000_gpu_engine.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    sr = 24000
    tone = 0.25 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32)
    long_sil = np.zeros(int(0.6 * sr), dtype=np.float32)
    combined = np.concatenate([tone, long_sil, tone])
    trimmed = mod.tight_cut_breaths(combined, sr)
    assert len(trimmed) < len(combined) - int(0.45 * sr)


def test_taiwan_tts_pronunciation_normalizer() -> None:
    from unicorn_roar.voice.tw_pronunciation import normalize_text_for_taiwan_tts

    raw = (
        "你先別急著生氣啊！明明2010年就規定，直到2027年才上路，2026年7月檢方起訴「蒙特樂」，拿580公升芥花油混20公升橄欖油，"
        "純度僅3.3%卻標100%純油，不法獲利3,760萬元！從民國102年到現在整整拖了17年，"
        "依據聯合國Codex與Yahoo新聞報導，顯著違反調合油標示！"
    )
    norm = normalize_text_for_taiwan_tts(raw)
    assert "急着生气" in norm
    assert "显著" in norm
    assert "调和油" in norm
    assert "二零一零年" in norm
    assert "二零二七年" in norm
    assert "两千零" not in norm
    assert "二零二六年七月" in norm
    assert "五百八十公升" in norm
    assert "百分之三点三" in norm
    assert "百分之百" in norm
    assert "三千七百六十万元" in norm
    assert "一百零二年" in norm
    assert "十七年" in norm
    assert "一七年" not in norm
    assert "联合国食品法典" in norm
    assert "雅虎新闻" in norm


def test_linguistic_subtitle_segmenter_no_broken_words() -> None:
    from unicorn_roar.voice.subtitle_segmenter import split_subtitle_phrases

    cases = [
        "2026年7月檢方起訴「蒙特樂」，他們拿580公升芥花油只混20公升橄欖油！",
        "這就是為什麼制度漏洞一路拖到2026年8月14日才想補破網，食藥署端出「6類橄欖油標示新制」草案！",
        "依據聯合國Codex標準與食藥署規範，連愛之味、泰山、寶素齋都曾因標示不合格被點名。",
        "靠這套混充比例直接撈走3760萬元遭到檢方起訴，違法的乾脆混充96.7%直接撈3760萬！",
    ]
    joined_all = []
    for raw in cases:
        cues = split_subtitle_phrases(raw, max_chars=15)
        joined_all.extend(cues)
        for c in cues:
            assert "「" not in c and "」" not in c
            assert len(c) >= 3

    # Verify zero broken words/numbers/English tokens
    forbidden_fragments = ("芥花", "026年", "760萬", "Code", "x標準", "6類橄", "泰山")
    for cue in joined_all:
        assert cue not in forbidden_fragments
        assert not cue.endswith("芥花")
        assert not cue.startswith("026")
        assert not cue.startswith("760")
        assert not cue.endswith("Code")


def test_v4_five_pillar_topic_radar_and_local_run_dedup(tmp_path: Path) -> None:
    import json
    from unicorn_roar.discovery import topic_radar as tr

    assert len(tr.ALL_PILLARS) == 5
    assert "macro_housing_policy" in tr.ALL_PILLARS

    existing = tr._load_existing_channel_titles()
    assert len(existing) >= 250

    # Simulate a local run directory where olive oil (`橄欖油/調合油`) was already produced
    ep_dir = tmp_path / "ep_prev_olive"
    ep_dir.mkdir(parents=True)
    (ep_dir / "03_episode_blueprint.json").write_text(
        json.dumps(
            {
                "topic": "瓶身寫義大利橄欖油，翻過來竟是調合油？特級初榨跟精煉果渣油價差數倍，食藥署品名規範到底在護誰？",
                "long_video": {"title": "瓶身寫義大利橄欖油，翻過來竟是調合油？"},
                "short_video": {"title": "加一點橄欖油就能叫橄欖調合油？"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    local_topics = tr._load_local_produced_topics(runs_dir=tmp_path)
    assert any("橄欖油" in t for t in local_topics)

    # Monkeypatch network calls for deterministic fast unit test of dedup & 5-pillar ranking
    orig_gnews = tr.crawl_google_news_tw
    orig_yahoo = tr.crawl_yahoo_tw_news_fulltext
    try:
        tr.crawl_google_news_tw = lambda q, max_items=5: [
            {"title": f"{q[:12]} 引發標示與制度爭議 食藥署回應", "excerpt": "食藥署 主計總處 內政部 標示 法規"}
        ]
        tr.crawl_yahoo_tw_news_fulltext = lambda q, max_items=4: []

        winner_food, cands_food = tr.discover_and_select_topic(
            pillar_filter="food_labeling",
            runs_dir=tmp_path,
        )
        assert len(cands_food) >= 6
        # Previously produced olive oil seed must be heavily penalized and NOT win #1 again
        assert "義大利橄欖油" not in winner_food.proposed_title

        winner_macro, cands_macro = tr.discover_and_select_topic(
            pillar_filter="macro_housing_policy",
            runs_dir=tmp_path,
        )
        assert winner_macro.pillar == "macro_housing_policy"
        assert len(cands_macro) >= 4
    finally:
        tr.crawl_google_news_tw = orig_gnews
        tr.crawl_yahoo_tw_news_fulltext = orig_yahoo


def test_spoken_legal_guardrails_and_distilled_shield_gems() -> None:
    from unicorn_roar.discovery.web_crawler import ResearchDossier
    from unicorn_roar.scriptwriter.generator import enforce_spoken_legal_guardrails

    pb = load_distilled_playbook()
    shield_gems = pb["rhetorical_gems"].get("法律避險與雙假設留白", [])
    assert len(shield_gems) >= 10
    macro_exs = retrieve_act_exemplars(pb, "macro_housing_policy", SIX_ACT_SCHEMA[0]["act_id"])
    assert len(macro_exs) == 2

    # Case 1: No judicial indictment in dossier -> strip unhedged criminal/fraud accusations
    civil_dossier = ResearchDossier(
        topic="手搖飲厚乳標示爭議",
        category="food_labeling",
        crawled_at="2026-11-30T00:00:00",
        search_queries=["手搖飲 乳品 標示"],
        citations=[
            SourceCitation(
                source_id="S1",
                publisher="中央社 CNA",
                title="連鎖手搖飲乳品標示新制上路 須揭露乳源種類",
                url="https://www.cna.com.tw/example",
                published_date="2026-11-01",
                accessed_date="20261130",
                excerpt="食藥署公告現場調製飲料應標示鮮乳或奶精。",
                paragraphs=["食藥署公告現場調製飲料應明確標示使用鮮乳、保久乳或奶精粉。"],
            )
        ],
    )
    raw_risky = "這家飲料店根本是詐騙集團，蓄意詐欺消費者，絕對是違法犯罪的惡意詐騙！"
    safe_nar = enforce_spoken_legal_guardrails(raw_risky, civil_dossier)
    assert "詐騙集團" not in safe_nar
    assert "蓄意詐欺" not in safe_nar
    assert "絕對是違法犯罪" not in safe_nar
    assert "惡意詐騙" not in safe_nar
    assert "主管機關" in safe_nar


def test_episode_custom_legal_shield_and_description() -> None:
    from unicorn_roar.discovery.web_crawler import ResearchDossier
    from unicorn_roar.scriptwriter.generator import (
        CommentItem,
        EpisodeBlueprint,
        LongVideoSpec,
        ShortVideoSpec,
        format_youtube_descriptions,
    )

    dossier = ResearchDossier(
        topic="房子還沒蓋好、連包租代管都算進政績達標？拆解台灣「社會住宅達成數」的統計話術",
        category="macro_housing_policy",
        crawled_at="2026-11-30T00:00:00",
        search_queries=["社會住宅 包租代管 內政部"],
        citations=[
            SourceCitation(
                source_id="S1",
                publisher="內政部國土管理署",
                title="社會住宅興辦進度統計表",
                url="https://pip.moi.gov.tw/example",
                published_date="2026-11-15",
                accessed_date="20261130",
                excerpt="直接興建含規劃中、興建中與已完工及包租代管合計數。",
                paragraphs=["社會住宅興辦進度包含既有、新完工、興建中、已決標待開工及包租代管媒合戶數。"],
            )
        ],
    )
    bp = EpisodeBlueprint(
        topic=dossier.topic,
        pillar="macro_housing_policy",
        long_cjk_chars=4100,
        short_cjk_chars=650,
        long_video=LongVideoSpec(
            title="還沒開工就算社宅達標？拆解台灣病與統計灌水背後的居住真相！",
            seo_tags=["社會住宅", "包租代管", "房價", "獨角獸那麼叫"],
            scenes=[
                SceneSpec(
                    scene_id="L01",
                    scene_mode="kinetic_black",
                    narration="官方喊社宅達標，難道把規劃中跟包租代管一起灌水就能解決高房價與台灣病嗎？",
                    kinetic_lines=[KineticLine(text="已完工占比 < 35%", highlight="35%", highlight_color="red")],
                ),
                SceneSpec(
                    scene_id="L02",
                    scene_mode="netizen_comments",
                    narration="翻開新聞底下的留言，租屋族看到這種統計話術全都氣炸了！",
                    comments=[CommentItem(user="@taipei_renter", time="1天前", text="連還沒動工都算達標XD", likes=410)],
                ),
            ],
        ),
        short_video=ShortVideoSpec(
            title="還沒完工就算社宅達標？ #社會住宅 #房價 #獨角獸那麼叫",
            top_hook_line1="還沒開工就算社宅達標？",
            top_hook_line2="看懂統計灌水真相！",
            hook_line2_color="red",
            scenes=[],
        ),
    )
    long_desc, short_desc = format_youtube_descriptions(bp, dossier)
    assert "【內容性質、用語定義、資料口徑與評論範圍說明】" in long_desc
    assert "「灌水」" in long_desc
    assert "「台灣病」" in long_desc
    assert "內政部" in long_desc and "中央銀行" in long_desc
    assert "相關價差不代表全數為特定業者之淨利" in long_desc
    assert "個別網友留言僅代表該留言者個人觀點" in long_desc
    assert "不作任何政黨選邊" in long_desc
    assert "accessed:20261130" in long_desc
    assert "【評論範圍與來源說明】" in short_desc


def test_reference_aligned_roast_and_voice_style_routing() -> None:
    from unicorn_roar.discovery.web_crawler import ResearchDossier
    from unicorn_roar.scriptwriter.generator import _sanitize_scene_list, _strip_ai_cliches

    pb = load_distilled_playbook()
    roast_gems = pb["rhetorical_gems"].get("毒舌開嗆與撕破遮羞布", [])
    assert len(roast_gems) >= 12
    joined_roasts = " ".join(roast_gems)
    assert "韭菜" in joined_roasts
    assert any(k in joined_roasts for k in ("無敵星星", "呆丸難波灣", "掌握定義權", "反手一巴掌"))

    # Newscaster fluff & weak marketer Short CTA stripping
    cleaned_line = _strip_ai_cliches("根據自由健康網與UDN的報導，這套標準拖了十年。馬上點下方關聯正片看完整拆解！")
    assert "根據自由健康網" not in cleaned_line
    assert "點下方關聯正片" not in cleaned_line
    assert "遮羞布" in cleaned_line

    # Verify voice_style routing fixes the old 55/57 flat `narrative_explain` bug
    dossier = ResearchDossier(
        topic="測試冷面毒舌聲紋分流",
        category="food_labeling",
        crawled_at="2026-11-30T00:00:00",
        search_queries=["測試"],
        citations=[
            SourceCitation(
                source_id="S1",
                publisher="食藥署",
                title="標示規定公告",
                url="https://www.fda.gov.tw/test",
                published_date="2026-11-01",
                accessed_date="20261130",
                excerpt="規定內容節錄。",
                paragraphs=["完整規定內容段落說明。"],
            )
        ],
    )
    lazy_llm_scenes = [
        {"scene_mode": "ai_scene", "voice_style": "narrative_explain", "narration": "蒲燒鯛魚漲5元你生氣嗎？你先別急著生氣啊，它真的是鯛魚嗎？"},
        {"scene_mode": "official_gov_doc", "voice_style": "narrative_explain", "narration": "好吧認真來說，食藥署公告明確規定原汁含有率達百分之十以上即可標示果蔬汁。"},
        {"scene_mode": "netizen_comments", "voice_style": "narrative_explain", "narration": "翻開新聞底下的留言，消費者發現自己當了盤子直接炸鍋了。"},
        {"scene_mode": "product_comparison", "voice_style": "narrative_explain", "narration": "你們這些護航說大家都知道那是行銷名稱的人，回答我！誰在跟你行銷名稱！"},
        {"scene_mode": "kinetic_black", "voice_style": "narrative_explain", "narration": "那問題來了，為什麼同樣走完加工流程，美國只加8元、台灣卻要加28元？"},
    ]
    routed = _sanitize_scene_list(lazy_llm_scenes, "L", dossier, is_short=False)
    styles = [s["voice_style"] for s in routed]
    assert styles[0] == "hook_question"
    assert styles[1] == "narrative_explain"
    assert styles[2] == "satire_punch"
    assert styles[3] == "satire_punch"
    assert styles[4] == "hook_question"


def test_v5_full_reference_alignment_and_zero_clutter(tmp_path: Path) -> None:
    from unicorn_roar.composer.video_composer import _group_subs_into_visual_blocks
    from unicorn_roar.visuals.chrome_cards import (
        _build_moj_or_gov_html,
        _build_tall_youtube_comments_html,
    )
    from unicorn_roar.visuals.video_broll import PILLAR_VIDEO_SLUGS, _is_safe_editorial_slug
    from unicorn_roar.voice.subtitle_segmenter import split_subtitle_phrases
    from unicorn_roar.voice.tw_pronunciation import normalize_text_for_taiwan_tts

    # 1. Verify 5-pillar B-roll & forbidden romance/irrelevant slug guard
    assert "macro_housing_policy" in PILLAR_VIDEO_SLUGS
    assert _is_safe_editorial_slug("apartment")
    assert not _is_safe_editorial_slug("bedroom")
    assert not _is_safe_editorial_slug("romantic-couple")

    # 2. Verify zero cross-topic olive oil comments or food-safety law leaks on housing topics
    housing_cite = SourceCitation(
        source_id="S1",
        publisher="內政部國土管理署",
        title="包租代管社會住宅依法就是社宅 住宅法第19條明定",
        url="https://www.nlma.gov.tw/example",
        published_date="2026-08-11",
        accessed_date="20261201",
        excerpt="住宅法第19條明定政府可以承租民間住宅並透過轉租及代為管理方式提供租賃服務。",
        paragraphs=["有關民間團體表示包租代管不等於社會住宅一事，內政部國土管理署表示住宅法第19條明定政府可承租民間住宅。"],
    )
    gov_html = _build_moj_or_gov_html(
        housing_cite.title,
        housing_cite.paragraphs,
        "住宅法第19條明定",
        housing_cite,
        1920,
        1080,
    )
    assert "食品安全衛生管理法" not in gov_html
    assert "住宅法" in gov_html and "第 19 條" in gov_html

    cmt_html = _build_tall_youtube_comments_html(
        [{"user": "@taipei_renter", "time": "1天前", "text": "還沒開工也算進達成數真的太狂", "likes": 320}],
        1920,
        1980,
    )
    assert "橄欖油" not in cmt_html and "芥花油" not in cmt_html

    # 3. Verify 8,721-cue VTT subtitle pairing (` ` space join + `?`/`!` retention)
    cues = split_subtitle_phrases("蒲燒鯛魚漲5元，你生氣嗎？油價漲，塑膠漲，那不是鯛魚！", max_chars=18)
    assert any("?" in c for c in cues)
    assert any("!" in c for c in cues)
    assert any(" " in c for c in cues)

    # 4. Verify Taiwan Mandarin `硬拗 -> 硬凹` & `Look at my eyes` removal
    norm = normalize_text_for_taiwan_tts("有人搬住宅法第19條硬拗，回答我！Look at my eyes！人均GDP創新高！")
    assert "硬凹" in norm
    assert "look" not in norm.lower()
    assert "G D P" in norm

    # 5. Verify visual shot block grouper prevents <1.0s jarring flashes and >4.5s freezes
    mock_subs = [
        {"start": 0.0, "end": 0.9, "text": "你沒聽錯!"},
        {"start": 0.9, "end": 2.4, "text": "直接興辦社宅目標"},
        {"start": 2.4, "end": 4.8, "text": "竟從13萬戶砍到3萬戶"},
        {"start": 4.8, "end": 7.1, "text": "一口氣縮減約77%"},
    ]
    blocks = _group_subs_into_visual_blocks(mock_subs, reserve_second_cue_for_meme=False)
    assert len(blocks) == 3
    assert all(1.5 <= sum(x["end"] - x["start"] for x in b) <= 4.9 for b in blocks)

    # 6. Verify semantic Yellow/Red key-number subtitle spans & thousands-comma protection
    from unicorn_roar.composer.video_composer import segment_subtitle_color_spans

    spans_1 = segment_subtitle_color_spans("2026年8月民團才痛批13萬戶砍剩3萬")
    by_txt = dict(spans_1)
    assert "2026年8月民團才痛批" in by_txt and by_txt["2026年8月民團才痛批"] == "white"
    assert by_txt.get("13萬戶") == "yellow"
    assert by_txt.get("3萬") == "red"

    spans_2 = segment_subtitle_color_spans("第19條硬拗包租代管就是社宅")
    assert all(c == "white" for _, c in spans_2)

    comma_cues = split_subtitle_phrases("總統上任後新指示的49處也僅1萬4,517戶！", max_chars=18)
    assert any("1萬4,517戶" in c for c in comma_cues)


def test_multi_brand_hedgehog_audit_isolation_and_overlay(tmp_path: Path) -> None:
    import json
    from PIL import Image
    from unicorn_roar.composer.video_composer import (
        _load_scaled_corner_watermark,
        _stamp_corner_logo,
    )
    from unicorn_roar.config import (
        DEFAULT_BRAND,
        get_brand_runs_dir,
        get_corner_watermark_spec,
        get_voice_pack_dir,
        load_channel_profile,
        resolve_brand_id,
        set_active_brand,
    )
    from unicorn_roar.discovery import topic_radar as tr
    from unicorn_roar.scriptwriter.generator import (
        BASE_SYSTEM_PROMPT,
        _build_brand_system_prompt,
        _rebrand_text_if_needed,
    )

    try:
        # 1. Verify Brand 1 (`unicorn_roar`) remains 100% untouched default
        set_active_brand(DEFAULT_BRAND)
        p1 = load_channel_profile()
        assert p1["channel"]["name"] == "獨角獸那麼叫"
        assert p1["channel"]["handle"] == "@unicorn-roar"
        assert get_voice_pack_dir().name == "reference_pack"
        assert get_brand_runs_dir().name == "runs"
        assert get_corner_watermark_spec() is None
        assert _build_brand_system_prompt("獨角獸那麼叫", "@unicorn-roar") == BASE_SYSTEM_PROMPT

        # 2. Verify Brand 2 (`hedgehog_audit` / aliases) config, assets & voice pack
        assert resolve_brand_id("brand2") == "hedgehog_audit"
        assert resolve_brand_id("刺蝟不買單") == "hedgehog_audit"
        set_active_brand("hedgehog_audit")
        p2 = load_channel_profile()
        assert p2["channel"]["name"] == "刺蝟不買單"
        assert p2["channel"]["handle"] == "@hedgehog-audit"
        assert get_brand_runs_dir().name == "hedgehog_audit"

        vp2 = get_voice_pack_dir()
        manifest2 = json.loads((vp2 / "voice_manifest.json").read_text(encoding="utf-8"))
        roles2 = {a["role"] for a in manifest2["anchors"]}
        assert roles2 == {"hook_question", "narrative_explain", "satire_punch", "short_energetic"}
        for a in manifest2["anchors"]:
            assert (vp2 / a["file"]).exists() and (vp2 / a["file"]).stat().st_size > 80_000
        assert (vp2 / "clean_pluck_loop_bgm.wav").exists()
        assert not (vp2 / "hybrid_5050_dit_delta.pt").exists()
        assert (vp2 / "hedgehog_cosy3_spk2info.pt").exists() and (vp2 / "hedgehog_cosy3_spk2info.pt").stat().st_size > 10_000
        assert (vp2 / "cosy3_llm_tw5050_lora.pt").exists() and (vp2 / "cosy3_llm_tw5050_lora.pt").stat().st_size > 5_000_000
        assert (vp2 / "cosy3_flow_5050_delta.pt").exists() and (vp2 / "cosy3_flow_5050_delta.pt").stat().st_size > 50_000
        assert (vp2 / "prompt_hybrid_5050_24k.wav").exists()
        rep5050 = json.loads((vp2 / "training_5050_report.json").read_text(encoding="utf-8"))
        assert rep5050["fusion_ratio"] == {"zhou_zhenyu_iPU0cse9sSE": 0.5, "liu_birong_-a8gYaC-oVc": 0.5}
        assert rep5050.get("taiwan_accent_sft") is True
        assert rep5050.get("zero_mainland_rl_llm") is True
        assert rep5050["zero_htdemucs"] is True
        assert rep5050["zero_phase_vocoder"] is True
        assert rep5050["smoke_test_44k_audit"]["hnr_db"] >= 1.6
        assert 1550.0 <= rep5050["smoke_test_44k_audit"]["centroid_hz"] <= 2600.0

        # 3. Verify Brand 2 visual assets & corner watermark overlay on Long (1920x1080) & Short (1080x1920)
        wm_spec = get_corner_watermark_spec()
        assert wm_spec is not None
        av_im = Image.open(vp2.parent / "logo_avatar_800x800.png")
        bn_im = Image.open(vp2.parent / "youtube_banner_2560x1440.png")
        assert av_im.size == (800, 800)
        assert bn_im.size == (2560, 1440)

        long_wm = _load_scaled_corner_watermark(wm_spec, is_short=False)
        short_wm = _load_scaled_corner_watermark(wm_spec, is_short=True)
        assert long_wm is not None and short_wm is not None
        test_canvas = Image.new("RGBA", (1920, 1080), (255, 255, 255, 255))
        _stamp_corner_logo(test_canvas, long_wm)
        # Top-right region should now differ from pure white
        crop_tr = test_canvas.crop((1800, 20, 1895, 110))
        assert crop_tr.getextrema() != ((255, 255), (255, 255), (255, 255), (255, 255))

        # 4. Verify Scriptwriter brand substitution & zero Brand-1 leak
        sys2 = _build_brand_system_prompt("刺蝟不買單", "@hedgehog-audit")
        assert "刺蝟不買單 (@hedgehog-audit)" in sys2
        assert "獨角獸那麼叫" not in sys2
        assert (
            _rebrand_text_if_needed("翻開真相 #獨角獸那麼叫 @unicorn-roar", "刺蝟不買單", "@hedgehog-audit")
            == "翻開真相 #刺蝟不買單 @hedgehog-audit"
        )

        # 5. Verify Cross-Brand Topic Deduplication (Brand 1 root `runs/ep_a` + Brand 2 `runs/hedgehog_audit/ep_b`)
        b1_ep = tmp_path / "ep_b1"
        b2_ep = tmp_path / "hedgehog_audit" / "ep_b2"
        b1_ep.mkdir(parents=True)
        b2_ep.mkdir(parents=True)
        (b1_ep / "03_episode_blueprint.json").write_text(
            json.dumps({"topic": "第一品牌已做過之鮮乳標示議題"}, ensure_ascii=False), encoding="utf-8"
        )
        (b2_ep / "03_episode_blueprint.json").write_text(
            json.dumps({"topic": "第二品牌已做過之服務費定價議題"}, ensure_ascii=False), encoding="utf-8"
        )
        all_topics = tr._load_local_produced_topics(runs_dir=tmp_path)
        assert any("鮮乳標示" in t for t in all_topics)
        assert any("服務費定價" in t for t in all_topics)
    finally:
        set_active_brand(DEFAULT_BRAND)


def test_cosy_vs_f5_rule_decoupling() -> None:
    import importlib.util
    import torch
    from unicorn_roar.config import get_voice_pack_dir
    from unicorn_roar.voice.tw_pronunciation import (
        normalize_text_for_cosy,
        normalize_text_for_taiwan_tts,
    )

    sample = (
        "先別急著生氣，當垃圾標示被曝光、官方扮演這角色還拿人均GDP跟CPI硬拗，"
        "2026年不法獲利3,760萬元，它真的合規嗎？"
    )
    cosy_norm = normalize_text_for_cosy(sample, use_pinyin_hotfix=True)
    f5_norm = normalize_text_for_taiwan_tts(sample)

    # CosyVoice3 uses native `[pinyin]` tokens & intact BPE acronyms (zero F5 spaced letters / homophone chars)
    assert "[l][è][s][è]" in cosy_norm and "乐色" not in cosy_norm
    assert "[j][iǎo]色" in cosy_norm and "脚色" not in cosy_norm
    assert "[p][ù]光" in cosy_norm and "铺光" not in cosy_norm
    assert "GDP" in cosy_norm and "G D P" not in cosy_norm
    assert "CPI" in cosy_norm and "C P I" not in cosy_norm
    assert "二零二六年" in cosy_norm and "三千七百六十万元" in cosy_norm
    assert cosy_norm.endswith("？")

    # Legacy F5 path retains spaced-letter & homophone workarounds for Brand 1 compatibility
    assert "G D P" in f5_norm and "乐色" in f5_norm and "铺光" in f5_norm

    # CosyVoice3 sentence splitter preserves mid-sentence commas instead of chopping & turning commas into periods
    spec = importlib.util.spec_from_file_location(
        "rtx_eng_cosy", Path(__file__).resolve().parents[1] / "scripts/rtx6000_gpu_engine.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    long_comma_sent = (
        "我們不看公關口號，也不替任何人站隊，直接把主管機關公告的法規條文，"
        "還有原始統計細項一筆一筆攤開來核對，看看這中間到底差了多少倍？"
    )
    cosy_sents = mod.split_into_cosy_sentences(long_comma_sent)
    f5_sents = mod.split_into_full_sentences(long_comma_sent)
    assert len(cosy_sents) == 1 and cosy_sents[0].endswith("？")
    assert len(f5_sents) >= 2

    # Verify Brand 2 spk2info contains all 4 role-conditioned 50:50 speaker entries
    vp2 = get_voice_pack_dir("hedgehog_audit")
    spk_blob = torch.load(str(vp2 / "hedgehog_cosy3_spk2info.pt"), map_location="cpu", weights_only=False)
    for role_k in (
        "hedgehog_5050",
        "hedgehog_5050:hook_question",
        "hedgehog_5050:narrative_explain",
        "hedgehog_5050:satire_punch",
        "hedgehog_5050:short_energetic",
    ):
        assert role_k in spk_blob


def test_b850_primary_controller_routing_and_env(tmp_path: Path) -> None:
    import os
    from unicorn_roar.config import (
        get_compute_priority,
        is_b850_host,
        load_channel_profile,
        load_project_env,
    )
    from unicorn_roar.scriptwriter.generator import _should_route_agy_to_b850

    for bid in ("unicorn_roar", "hedgehog_audit"):
        cc = load_channel_profile(bid)["compute_cluster"]
        assert cc["primary_controller"] == "b850"
        assert cc["primary_gpu"] == "b850_rtx_5070_ti"
        assert cc["git_push_mirror"] == "alan_hub"
        assert cc["tailscale_nodes"]["b850"]["upload_enabled"] is True
        assert cc["tailscale_nodes"]["alan_hub"]["role"] == "git_push_sync_only"

    old_prio = os.environ.pop("UNICORN_COMPUTE_PRIORITY", None)
    old_b850 = os.environ.pop("UNICORN_IS_B850", None)
    old_f_agy = os.environ.pop("UNICORN_FORCE_LOCAL_AGY", None)
    try:
        assert get_compute_priority() == "b850_first"
        os.environ["UNICORN_IS_B850"] = "1"
        assert is_b850_host() is True
        assert _should_route_agy_to_b850() is False
        os.environ["UNICORN_IS_B850"] = "0"
        assert is_b850_host() is False
        assert _should_route_agy_to_b850() is True
        os.environ["UNICORN_FORCE_LOCAL_AGY"] = "1"
        assert _should_route_agy_to_b850() is False
    finally:
        for k, v in (
            ("UNICORN_COMPUTE_PRIORITY", old_prio),
            ("UNICORN_IS_B850", old_b850),
            ("UNICORN_FORCE_LOCAL_AGY", old_f_agy),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    sample_env = tmp_path / "sample.env"
    sample_env.write_text('export UNICORN_TEST_VAR="hello_b850"\n', encoding="utf-8")
    os.environ.pop("UNICORN_TEST_VAR", None)
    try:
        loaded = load_project_env(extra_paths=[sample_env])
        assert loaded.get("UNICORN_TEST_VAR") == "hello_b850"
        assert os.environ.get("UNICORN_TEST_VAR") == "hello_b850"
        assert str(Path.home() / ".local" / "bin") in os.environ.get("PATH", "").split(os.pathsep)
    finally:
        os.environ.pop("UNICORN_TEST_VAR", None)


def test_cross_platform_chrome_and_video_encoder() -> None:
    from unicorn_roar.composer.video_composer import _video_encoder_args
    from unicorn_roar.visuals.chrome_cards import _resolve_chrome_executable

    chrome = _resolve_chrome_executable()
    assert chrome is None or Path(chrome).is_file()
    enc = _video_encoder_args()
    assert "-c:v" in enc
    codec = enc[enc.index("-c:v") + 1]
    assert codec in ("h264_videotoolbox", "h264_nvenc", "libx264")


def test_youtube_multi_brand_scheduler_and_dry_run(tmp_path: Path) -> None:
    import datetime as dt
    import json
    import os
    from zoneinfo import ZoneInfo

    from unicorn_roar.delivery.youtube_uploader import (
        SchedulePolicy,
        compute_next_episode_slots,
        get_brand_youtube_settings,
        inject_long_url_into_short_description,
        install_client_secret,
        plan_or_upload_episodes,
        sanitize_youtube_description,
        sanitize_youtube_tags,
        sanitize_youtube_title,
        save_schedule_ledger,
    )

    old_yt_dir = os.environ.get("UNICORN_YT_CONFIG_DIR")
    os.environ["UNICORN_YT_CONFIG_DIR"] = str(tmp_path / "yt_cfg")
    try:
        # 1. Verify strict per-brand credential & schedule isolation
        s_u = get_brand_youtube_settings("unicorn_roar")
        s_h = get_brand_youtube_settings("hedgehog_audit")
        assert s_u.config_dir != s_h.config_dir
        assert s_u.config_dir.name == "unicorn_roar"
        assert s_h.config_dir.name == "hedgehog_audit"
        assert s_u.expected_handle == "@unicorn-roar"
        assert s_h.expected_handle == "@hedgehog-audit"
        assert s_h.schedule.timezone == "Asia/Taipei"
        assert s_h.schedule.interval_days == 7
        assert s_h.schedule.preferred_weekday == 4
        assert s_h.schedule.max_scheduled_buffer == 3
        assert (s_h.schedule.long_hour, s_h.schedule.short_hour) == (19, 21)
        assert s_h.upload_captions is True

        # 2. Verify metadata sanitization & Short->Long cross-link injection
        assert "<" not in sanitize_youtube_title("測試<標題>" + "A" * 120)
        assert len(sanitize_youtube_title("A" * 150)) == 100
        assert len(sanitize_youtube_description("B" * 6000)) == 5000
        tags = sanitize_youtube_tags(["#刺蝟不買單", "刺蝟不買單", "標示<違規>", "物價"])
        assert tags == ["刺蝟不買單", "標示違規", "物價"]
        linked = inject_long_url_into_short_description("▶ 完整拆解：《測試》\n\n說明", "abc123XYZ00")
        assert "https://youtu.be/abc123XYZ00" in linked
        assert "#Shorts" in linked

        # 3. Verify Asia/Taipei daily 19:00/21:00 scheduler respects lead time & occupied slots
        tz = ZoneInfo("Asia/Taipei")
        pol = SchedulePolicy(timezone="Asia/Taipei", interval_days=1, long_hour=19, long_minute=0, short_hour=21, short_minute=0)
        now_early = dt.datetime(2026, 12, 6, 15, 30, tzinfo=tz)
        l1, s1 = compute_next_episode_slots(pol, now=now_early)
        assert l1 == dt.datetime(2026, 12, 6, 19, 0, tzinfo=tz)
        assert s1 == dt.datetime(2026, 12, 6, 21, 0, tzinfo=tz)

        now_late = dt.datetime(2026, 12, 6, 18, 45, tzinfo=tz)
        l2, s2 = compute_next_episode_slots(pol, now=now_late)
        assert l2 == dt.datetime(2026, 12, 7, 19, 0, tzinfo=tz)
        assert s2 == dt.datetime(2026, 12, 7, 21, 0, tzinfo=tz)

        l3, s3 = compute_next_episode_slots(pol, now=now_early, occupied_publish_times=[l1, s1])
        assert l3 == dt.datetime(2026, 12, 7, 19, 0, tzinfo=tz)
        assert s3 == dt.datetime(2026, 12, 7, 21, 0, tzinfo=tz)

        # Verify reference-aligned weekly Friday cadence (interval_days=7, preferred_weekday=4)
        pol_wk = SchedulePolicy(
            timezone="Asia/Taipei",
            interval_days=7,
            long_hour=19,
            long_minute=0,
            short_hour=21,
            short_minute=0,
            preferred_weekday=4,
        )
        # 2026-12-15 is Tuesday -> snaps to Friday 2026-12-18 19:00
        wk1_l, wk1_s = compute_next_episode_slots(pol_wk, now=dt.datetime(2026, 12, 15, 20, 0, tzinfo=tz))
        assert wk1_l == dt.datetime(2026, 12, 18, 19, 0, tzinfo=tz) and wk1_l.weekday() == 4
        assert wk1_s == dt.datetime(2026, 12, 18, 21, 0, tzinfo=tz)
        # Next episode after Friday 2026-12-18 -> Friday 2026-12-25 19:00
        wk2_l, _ = compute_next_episode_slots(
            pol_wk,
            now=dt.datetime(2026, 12, 15, 20, 0, tzinfo=tz),
            occupied_publish_times=[wk1_l, wk1_s],
        )
        assert wk2_l == dt.datetime(2026, 12, 25, 19, 0, tzinfo=tz) and wk2_l.weekday() == 4

        # 4. Verify client_secret.json validation & installation
        fake_secret = tmp_path / "client_secret_test.json"
        fake_secret.write_text(
            json.dumps(
                {
                    "installed": {
                        "client_id": "1234567890-test.apps.googleusercontent.com",
                        "project_id": "hedgehog-yt-test",
                        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                        "token_uri": "https://oauth2.googleapis.com/token",
                        "client_secret": "GOCSPX-fake-secret",
                    }
                }
            ),
            encoding="utf-8",
        )
        inst = install_client_secret("hedgehog_audit", fake_secret)
        assert inst["ok"] is True
        assert s_h.client_secret_path.is_file()
        assert not s_u.client_secret_path.exists()

        # 5. Verify multi-episode dry-run scheduling + ledger idempotency
        ep_dirs: list[Path] = []
        for idx in (1, 2):
            ep = tmp_path / f"hh_ep0{idx}"
            (ep / "output").mkdir(parents=True)
            (ep / "output/long_episode_1080p.mp4").write_bytes(b"\x00" * 200_000)
            (ep / "output/short_promo_1080x1920.mp4").write_bytes(b"\x00" * 150_000)
            (ep / "output/long_episode.zh-TW.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\n測試\n", encoding="utf-8")
            (ep / "output/short_promo.zh-TW.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\n短片\n", encoding="utf-8")
            (ep / "output/youtube_long_description.txt").write_text(f"正片說明 {idx}", encoding="utf-8")
            (ep / "output/youtube_short_description.txt").write_text(f"▶ 完整正片：《第{idx}集》\n短片說明", encoding="utf-8")
            (ep / "06_run_summary.json").write_text(
                json.dumps(
                    {
                        "brand": "hedgehog_audit",
                        "run_id": f"hh_ep0{idx}",
                        "long_title": f"刺蝟第{idx}集正片標題",
                        "short_title": f"刺蝟第{idx}集短片 #刺蝟不買單",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (ep / "03_episode_blueprint.json").write_text(
                json.dumps({"long_video": {"seo_tags": ["物價", "刺蝟不買單"]}}, ensure_ascii=False),
                encoding="utf-8",
            )
            ep_dirs.append(ep)

        # Simulate ep01 already uploaded on Friday 2027-01-08 -> ep02 should auto-schedule Friday 2027-01-15 (+7d)
        save_schedule_ledger(
            s_h,
            {
                "episodes": {
                    "hh_ep01": {
                        "long": {
                            "video_id": "ALREADY_LONG_1",
                            "publish_at_taipei": "2027-01-08T19:00:00+08:00",
                        },
                        "short": {
                            "video_id": "ALREADY_SHORT_1",
                            "publish_at_taipei": "2027-01-08T21:00:00+08:00",
                        },
                    }
                }
            },
        )
        plan = plan_or_upload_episodes(ep_dirs, brand="hedgehog_audit", dry_run=True)
        assert plan["ok"] is True
        assert plan["episodes"][0]["tracks"]["long"]["action"] == "skip_already_uploaded"
        assert plan["episodes"][0]["tracks"]["short"]["action"] == "skip_already_uploaded"
        assert plan["episodes"][1]["tracks"]["long"]["action"] == "upload"
        assert plan["episodes"][1]["tracks"]["long"]["publish_at_taipei"] == "2027-01-15T19:00:00+08:00"
        assert plan["episodes"][1]["tracks"]["short"]["publish_at_taipei"] == "2027-01-15T21:00:00+08:00"
        assert plan["episodes"][1]["tracks"]["long"]["srt_path"].endswith("long_episode.zh-TW.srt")
        assert plan["episodes"][1]["tracks"]["long"]["thumbnail_path"].endswith("long_thumbnail_1280x720.jpg")

        # 6. Verify unpublished inventory freshness buffer guard
        from unicorn_roar.delivery.youtube_uploader import count_unpublished_buffer_episodes

        buf1 = count_unpublished_buffer_episodes("hedgehog_audit", now=dt.datetime(2026, 12, 15, 20, 0, tzinfo=tz))
        assert buf1["buffered_episodes"] == 1 and buf1["should_produce"] is True
        buf_capped = count_unpublished_buffer_episodes(
            "hedgehog_audit",
            now=dt.datetime(2026, 12, 15, 20, 0, tzinfo=tz),
            max_buffer_override=1,
        )
        assert buf_capped["should_produce"] is False
    finally:
        if old_yt_dir is None:
            os.environ.pop("UNICORN_YT_CONFIG_DIR", None)
        else:
            os.environ["UNICORN_YT_CONFIG_DIR"] = old_yt_dir


def test_thumbnail_generator_and_quota_protected_upload_queue(tmp_path: Path) -> None:
    import datetime as dt
    import json
    import os
    from zoneinfo import ZoneInfo

    from PIL import Image

    from unicorn_roar.delivery.upload_queue import (
        drain_upload_queue,
        enqueue_episode_upload,
        get_queue_status,
        retry_failed_items,
    )
    from unicorn_roar.delivery.youtube_uploader import (
        QUOTA_VIDEO_INSERT,
        QuotaExceededError,
        get_brand_youtube_settings,
        load_quota_usage,
        record_quota_usage,
    )
    from unicorn_roar.visuals.thumbnail_gen import (
        MAX_THUMB_BYTES,
        extract_thumbnail_copy,
        generate_episode_thumbnail,
    )

    old_yt_dir = os.environ.get("UNICORN_YT_CONFIG_DIR")
    os.environ["UNICORN_YT_CONFIG_DIR"] = str(tmp_path / "yt_q_cfg")
    try:
        # 1. Verify high-CTR thumbnail copy distillation & 1280x720 JPEG generation (< 2MB)
        copy = extract_thumbnail_copy(
            long_title="撒300億補貼租客，房租還創新高？租屋黑市沒透明，納稅錢進了誰口袋？",
            pillar="macro_housing_policy",
            top_hook_line1="撒300億救租客？",
            top_hook_line2="租金房價竟創新高！",
        )
        assert copy["pillar_badge"] == "居住經濟拆解"
        assert copy["stat_chip"] == "300億"
        assert copy["line1"] == "撒300億救租客？"
        assert copy["line2"] == "租金房價竟創新高！"

        ep1 = tmp_path / "prod_ep01"
        (ep1 / "output").mkdir(parents=True)
        (ep1 / "visuals").mkdir(parents=True)
        # Create a vivid non-flat mock AI hero visual
        hero = Image.new("RGB", (1344, 768), (35, 65, 110))
        for x in range(0, 1344, 24):
            for y in range(0, 768, 24):
                hero.putpixel((x, y), (220, 180, 70))
        hero.save(ep1 / "visuals" / "L01.png")
        (ep1 / "output/long_episode_1080p.mp4").write_bytes(b"\x00" * 200_000)
        (ep1 / "output/short_promo_1080x1920.mp4").write_bytes(b"\x00" * 150_000)
        (ep1 / "output/long_episode.zh-TW.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\n測試\n", encoding="utf-8")
        (ep1 / "output/short_promo.zh-TW.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\n短片\n", encoding="utf-8")
        (ep1 / "06_run_summary.json").write_text(
            json.dumps(
                {
                    "brand": "hedgehog_audit",
                    "run_id": "prod_ep01",
                    "long_title": "撒300億補貼租客，房租還創新高？納稅錢進了誰口袋？",
                    "short_title": "撒300億租金補貼房租創新高？ #租金補貼 #刺蝟不買單",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (ep1 / "03_episode_blueprint.json").write_text(
            json.dumps(
                {
                    "pillar": "macro_housing_policy",
                    "long_video": {"seo_tags": ["租金補貼", "房價"]},
                    "short_video": {
                        "top_hook_line1": "撒300億救租客？",
                        "top_hook_line2": "租金房價竟創新高！",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        thumb = generate_episode_thumbnail(ep1, brand="hedgehog_audit", force=True)
        assert thumb.is_file()
        assert 10_000 < thumb.stat().st_size <= MAX_THUMB_BYTES
        with Image.open(thumb) as im:
            assert im.size == (1280, 720)
            assert im.format == "JPEG"

        # 2. Verify Pacific Time daily quota ledger & reset rollover
        s_h = get_brand_youtube_settings("hedgehog_audit")
        pt_tz = ZoneInfo("America/Los_Angeles")
        t_day1 = dt.datetime(2026, 12, 6, 10, 0, tzinfo=pt_tz)
        t_day2 = dt.datetime(2026, 12, 7, 0, 10, tzinfo=pt_tz)
        q0 = load_quota_usage(s_h, now=t_day1)
        assert q0["used_units"] == 0 and q0["limit_units"] == 9000
        q1 = record_quota_usage(s_h, QUOTA_VIDEO_INSERT, "test_long", now=t_day1)
        assert q1["used_units"] == 1600 and q1["remaining_units"] == 7400
        q_next_day = load_quota_usage(s_h, now=t_day2)
        assert q_next_day["used_units"] == 0 and q_next_day["remaining_units"] == 9000

        # 3. Verify quota-protected queue lifecycle: quota_deferred -> retry_wait -> completed
        enq = enqueue_episode_upload(ep1, brand="hedgehog_audit")
        assert enq["action"] == "enqueued"
        assert enq["item"]["thumbnail_path"].endswith("long_thumbnail_1280x720.jpg")

        # Simulate daily quota hit -> cleanly defers to reset timestamp
        def _fake_quota_hit(**_kwargs):
            raise QuotaExceededError(
                "quota full",
                reset_at_taipei="2030-01-07T16:05:00+08:00",
                used_units=9000,
                limit_units=9000,
            )

        t_now = dt.datetime(2030, 1, 6, 20, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        d1 = drain_upload_queue("hedgehog_audit", notify_telegram=False, now=t_now, uploader_fn=_fake_quota_hit)
        assert len(d1["deferred"]) == 1 and d1["deferred"][0]["status"] == "quota_deferred"
        # Before reset time -> skipped_not_due
        d_early = drain_upload_queue(
            "hedgehog_audit",
            notify_telegram=False,
            now=dt.datetime(2030, 1, 7, 10, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            uploader_fn=_fake_quota_hit,
        )
        assert d_early["skipped_not_due"] == 1 and not d_early["processed"]

        # Simulate transient network flake after reset -> retry_wait with backoff
        def _fake_transient(**_kwargs):
            raise OSError("temporary reset by peer")

        t_after_reset = dt.datetime(2030, 1, 7, 16, 10, tzinfo=ZoneInfo("Asia/Taipei"))
        d2 = drain_upload_queue("hedgehog_audit", notify_telegram=False, now=t_after_reset, uploader_fn=_fake_transient)
        assert len(d2["deferred"]) == 1 and d2["deferred"][0]["status"] == "retry_wait"

        # Reset & succeed -> completed
        retry_failed_items("hedgehog_audit")

        def _fake_success(**_kwargs):
            return {
                "ok": True,
                "quota": load_quota_usage(s_h),
                "episodes": [
                    {
                        "run_id": "prod_ep01",
                        "tracks": {
                            "long": {
                                "video_id": "VID_LONG_OK",
                                "url": "https://youtu.be/VID_LONG_OK",
                                "publish_at_taipei": "2026-12-08T19:00:00+08:00",
                                "thumbnail_status": "uploaded",
                                "caption_status": "uploaded",
                            },
                            "short": {
                                "video_id": "VID_SHORT_OK",
                                "url": "https://youtu.be/VID_SHORT_OK",
                                "publish_at_taipei": "2026-12-08T21:00:00+08:00",
                                "caption_status": "uploaded",
                            },
                        },
                    }
                ],
            }

        d3 = drain_upload_queue(
            "hedgehog_audit",
            notify_telegram=False,
            now=dt.datetime(2030, 1, 7, 17, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            uploader_fn=_fake_success,
        )
        assert d3["ok"] is True and len(d3["processed"]) == 1
        st = get_queue_status("hedgehog_audit")
        assert st["counts"].get("completed") == 1
    finally:
        if old_yt_dir is None:
            os.environ.pop("UNICORN_YT_CONFIG_DIR", None)
        else:
            os.environ["UNICORN_YT_CONFIG_DIR"] = old_yt_dir


def test_thumbnail_anti_homogenization_archetypes_and_grading(tmp_path: Path) -> None:
    import json
    from PIL import Image, ImageStat

    from unicorn_roar.discovery.topic_radar import TopicCandidate
    from unicorn_roar.discovery.web_crawler import ResearchDossier
    from unicorn_roar.scriptwriter.distiller import load_distilled_playbook
    from unicorn_roar.scriptwriter.generator import _build_six_act_passes
    from unicorn_roar.visuals.thumbnail_gen import (
        COVER_ARCHETYPES,
        _build_fullbleed_photo_backdrop,
        generate_episode_thumbnail,
        select_episode_cover_plan,
    )

    assert len(COVER_ARCHETYPES) >= 6

    # 1. Verify 3 consecutive episodes in the SAME pillar never collide on archetype or subject_key,
    #    and legacy warm-wood-bokeh / wheel-cake prompts are automatically upgraded.
    chosen_archetypes: list[str] = []
    chosen_subjects: list[str] = []
    chosen_polarities: list[str] = []
    sample_specs = [
        (
            "ep_m1",
            "macro_housing_policy",
            "撒300億補貼租客，房租還創新高？租屋黑市沒透明，納稅錢進了誰口袋？",
            "撒300億救租客",
            "房租卻飆破歷史新高?",
            "Real Taiwanese daytime urban architectural photo, lower-half concrete apartment buildings, wooden counter",
        ),
        (
            "ep_m2",
            "macro_housing_policy",
            "人均GDP超車日韓，薪水購買力卻原地踏步？經濟學人點名的臺灣病誰買單？",
            "人均產值超車日韓",
            "薪水購買力卻倒退嚕?",
            "Candid real-world Taiwanese close-up of concrete apartment buildings in lower 55 percent of frame",
        ),
        (
            "ep_m3",
            "wage_labor_stats",
            "2026勞動新制喊守護勞工不停歇？一邊喊缺工快倒閉，一邊開底薪請不到人？",
            "開底薪哭喊請不到人?",
            "亂說! 缺的是錢不是工!",
            "Real Taiwanese street food photo, lower-half close-up of wheel-cake pastries on wooden counter",
        ),
    ]
    for run_name, pillar, title, l1, l2, legacy_prompt in sample_specs:
        ep_dir = tmp_path / run_name
        (ep_dir / "visuals").mkdir(parents=True)
        (ep_dir / "output").mkdir(parents=True)
        bg = Image.new("RGB", (1344, 768), (50, 110, 175))
        for x in range(0, 1344, 32):
            for y in range(0, 768, 32):
                bg.putpixel((x, y), (210, 80, 60))
        bg.save(ep_dir / "visuals" / "L01.png")
        (ep_dir / "03_episode_blueprint.json").write_text(
            json.dumps(
                {
                    "pillar": pillar,
                    "long_video": {
                        "title": title,
                        "thumbnail_line1": l1,
                        "thumbnail_line2": l2,
                        "thumbnail_image_prompt": legacy_prompt,
                    },
                    "short_video": {"top_hook_line1": l1, "top_hook_line2": l2},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out_jpg = generate_episode_thumbnail(ep_dir, force=True)
        assert out_jpg.is_file()
        meta = json.loads((ep_dir / "output" / "thumbnail_meta.json").read_text(encoding="utf-8"))
        assert "wheel-cake" not in meta["hero_prompt"].lower()
        assert "wooden counter" not in meta["hero_prompt"].lower()
        chosen_archetypes.append(meta["archetype"])
        chosen_subjects.append(meta["subject_key"])
        chosen_polarities.append(meta["color_polarity"])

    assert len(set(chosen_archetypes)) == 3, f"Expected 3 distinct archetypes, got {chosen_archetypes}"
    assert len(set(chosen_subjects)) == 3, f"Expected 3 distinct subjects, got {chosen_subjects}"
    assert "white_top" in chosen_polarities and "yellow_top" in chosen_polarities

    # 2. Verify dark_moody preserves dramatic dark shadow levels & cool_fluorescent shifts cool (B > R)
    dark_src = Image.new("RGB", (1280, 720), (58, 62, 70))
    graded_dark = _build_fullbleed_photo_backdrop(dark_src, color_grade="dark_moody").convert("RGB")
    st_dark = ImageStat.Stat(graded_dark)
    lum_dark = 0.299 * st_dark.mean[0] + 0.587 * st_dark.mean[1] + 0.114 * st_dark.mean[2]
    assert lum_dark < 82.0, f"dark_moody should preserve dark ambience, got lum={lum_dark}"

    gray_src = Image.new("RGB", (1280, 720), (140, 140, 140))
    graded_cool = _build_fullbleed_photo_backdrop(gray_src, color_grade="cool_fluorescent").convert("RGB")
    st_cool = ImageStat.Stat(graded_cool)
    assert st_cool.mean[2] > st_cool.mean[0] + 12.0, f"cool_fluorescent must shift cool, got {st_cool.mean}"

    # 3. Verify Pass 8 showrunner prompt injects rotated archetype & bans warm-wood-table monotony
    cand = TopicCandidate(
        pillar="macro_housing_policy",
        proposed_title="人均GDP超車日韓，薪水購買力卻原地踏步？",
        short_hook_question="人均超車日韓為何薪水原地踏步？",
        core_contradiction="出口帳面產值創新高 vs 實質購買力與房價所得比惡化",
        search_queries=["人均GDP 台灣病 購買力"],
        novelty_score=95.0,
    )
    dossier = ResearchDossier(
        topic=cand.proposed_title,
        category=cand.pillar,
        crawled_at="2026-12-15T00:00:00",
        search_queries=cand.search_queries,
        citations=[],
    )
    passes = _build_six_act_passes(cand, dossier, load_distilled_playbook())
    critic_pass = next(p for p in passes if p["id"] == "showrunner_critic_pass")
    assert "thumbnail_style" in critic_pass["user"]
    assert "禁止暖黃木桌商業擺拍" in critic_pass["user"]
    assert "no license plate" in critic_pass["user"]

    # 4. Verify anti-gibberish negative prompts, pure camera suffix (no retail-store venue leak on kitchen),
    #    bowl+coin semantic-bleed auto-upgrade, clause-aware trimming, and Phase 5 batch thumb_hero spec.
    from unicorn_roar.scriptwriter.generator import EpisodeBlueprint, LongVideoSpec, SceneSpec, ShortVideoSpec
    from unicorn_roar.visuals.thumbnail_gen import _trim_prompt_clauses, build_thumb_hero_sdxl_spec

    for arch in COVER_ARCHETYPES.values():
        assert "license plate" in arch.negative_prompt
        assert "bottle label" in arch.negative_prompt
        assert "jar sticker" in arch.negative_prompt
    assert "Taiwanese store" not in COVER_ARCHETYPES["cool_retail_shelf"].camera_suffix

    bleed_plan = select_episode_cover_plan(
        None,
        long_title="一邊喊缺工快倒閉，一邊開底薪請不到人？",
        pillar="wage_labor_stats",
        custom_prompt="Cool 6000K close-up of commercial kitchen counter with stacked metal prep bowls and coins",
        preferred_style="cool_retail_shelf",
    )
    assert "coins" not in bleed_plan["prompt"].lower()

    trimmed = _trim_prompt_clauses(
        "Unmanned Taiwanese restaurant stainless-steel counter in lower two-thirds of frame, "
        "silver call bell and folded black chef apron, idle stainless soup pots, "
        "extra trailing clause beyond thirty eight words that should drop cleanly at comma boundary without cutting mid phrase",
        max_words=26,
    )
    assert trimmed.endswith("soup pots")

    bp_mock = EpisodeBlueprint(
        topic="手搖飲漲價拆解",
        pillar="consumer_pricing",
        long_video=LongVideoSpec(
            title="50嵐年底全面漲、得正連熱飲都變貴？原物料跌的時候裝沒事？",
            thumbnail_style="candid_hands_action",
            thumbnail_line1="手搖飲連熱飲都要漲?",
            thumbnail_line2="答: 原料跌價通通裝沒事",
            scenes=[SceneSpec(scene_id="L01", scene_mode="ai_scene", narration="測試", image_prompt="boba cup")],
        ),
        short_video=ShortVideoSpec(
            title="手搖飲漲價？ #刺蝟不買單",
            top_hook_line1="手搖飲全面漲？",
            top_hook_line2="原料跌卻裝沒事！",
            scenes=[],
        ),
    )
    hero_spec = build_thumb_hero_sdxl_spec(bp_mock, tmp_path / "ep_hero_batch")
    assert hero_spec["id"] == "thumb_hero"
    assert (hero_spec["width"], hero_spec["height"]) == (1344, 768)
    assert "bottle label" in hero_spec["negative_prompt"]
    assert "lower two-thirds" in hero_spec["prompt"]








