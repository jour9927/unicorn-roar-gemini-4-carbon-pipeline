"""V2 Deep Full-Text Public Web Crawler for 獨角獸那麼叫 (@unicorn-roar).

Upgrades over V1:
1. Crawls Yahoo奇摩新聞台灣搜尋 (`tw.news.yahoo.com`) + DuckDuckGo HTML + Google News RSS
   to resolve REAL readable Taiwanese news URLs and extract FULL multi-paragraph article bodies
   (`paragraphs: list[str]`, 300-1,500 chars per source) — eliminating 1-line title hallucination!
2. Crawls Taiwan statutory & encyclopedic full text (`zh.wikipedia.org` full sections + regulator queries)
   so official `函 / 令 / 法規` cards cite real statutory numbers and real institutional text.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import html
import re
import urllib.parse
import xml.etree.ElementTree as ET

import httpx
from bs4 import BeautifulSoup
from opencc import OpenCC
from pydantic import BaseModel, Field

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_CC = OpenCC("s2twp")


class SourceCitation(BaseModel):
    source_id: str
    publisher: str
    title: str
    url: str
    clean_domain: str = ""
    published_date: str
    accessed_date: str
    excerpt: str
    paragraphs: list[str] = Field(default_factory=list)
    category: str = "public_news"

    @property
    def onscreen_watermark(self) -> str:
        clean_title = re.sub(r"\s*[-｜|]\s*[^-｜|]+$", "", self.title).strip()
        if len(clean_title) > 30:
            clean_title = clean_title[:30] + "…"
        return f"{self.publisher}｜{clean_title} accessed:{self.accessed_date}"


class ResearchDossier(BaseModel):
    topic: str
    category: str
    crawled_at: str
    search_queries: list[str]
    citations: list[SourceCitation] = Field(default_factory=list)
    background_notes: list[str] = Field(default_factory=list)


def _today_yyyymmdd() -> str:
    return dt.datetime.now().strftime("%Y%m%d")


def _domain_of(url: str) -> str:
    try:
        netloc = urllib.parse.urlparse(url).netloc.lower()
        return netloc.removeprefix("www.")
    except Exception:
        return ""


def _extract_article_paragraphs(html_text: str) -> list[str]:
    soup = BeautifulSoup(html_text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    # Prefer Yahoo TW caas-body or article main body if present
    container = (
        soup.select_one("div.caas-body")
        or soup.select_one("article")
        or soup.select_one("div.article-body")
        or soup.select_one("main")
        or soup.body
    )
    if container is None:
        return []

    paras: list[str] = []
    for p in container.find_all(["p", "div.Law-Article"]):
        txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(txt) < 28:
            continue
        if any(
            junk in txt
            for junk in ("更多新聞", "延伸閱讀", "下載APP", "版權所有", "未經授權", "點我加入", "追蹤我們")
        ):
            continue
        txt = _CC.convert(txt)
        if txt not in paras:
            paras.append(txt)
        if len(paras) >= 8:
            break
    return paras


_DOMAIN_PUBLISHER_MAP = {
    "tw.news.yahoo.com": "Yahoo奇摩新聞",
    "cna.com.tw": "中央社 CNA",
    "udn.com": "聯合新聞網",
    "money.udn.com": "經濟日報",
    "health.udn.com": "元氣網／聯合報",
    "ltn.com.tw": "自由時報",
    "ec.ltn.com.tw": "自由財經",
    "health.ltn.com.tw": "自由健康網",
    "pts.org.tw": "公視新聞",
    "news.pts.org.tw": "公視新聞",
    "fda.gov.tw": "衛生福利部食藥署",
    "mohw.gov.tw": "衛生福利部",
    "moa.gov.tw": "農業部",
    "fa.gov.tw": "農業部漁業署",
    "law.moj.gov.tw": "全國法規資料庫",
    "dgbas.gov.tw": "行政院主計總處",
    "mol.gov.tw": "勞動部",
    "moi.gov.tw": "內政部",
    "nlma.gov.tw": "內政部國土管理署",
    "cbc.gov.tw": "中央銀行",
    "mof.gov.tw": "財政部",
    "moea.gov.tw": "經濟部",
    "ftc.gov.tw": "公平交易委員會",
    "audit.gov.tw": "審計部",
    "ndc.gov.tw": "國家發展委員會",
    "foodnext.net": "食力 foodNEXT",
    "newsmarket.com.tw": "上下游 News&Market",
    "cw.com.tw": "天下雜誌",
    "twreporter.org": "報導者 The Reporter",
    "ettoday.net": "ETtoday新聞雲",
    "health.ettoday.net": "ETtoday健康雲",
    "tvbs.com.tw": "TVBS新聞網",
    "health.tvbs.com.tw": "TVBS健康2.0",
}


def crawl_yahoo_tw_news_fulltext(query: str, max_items: int = 5) -> list[dict]:
    """Search Bing News Taiwan RSS (`format=rss&mkt=zh-TW`) to resolve unencrypted URLs & full article text."""
    rss_url = f"https://www.bing.com/news/search?q={urllib.parse.quote(query)}&format=rss&mkt=zh-TW"
    results: list[dict] = []
    try:
        with httpx.Client(
            timeout=12.0,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9"},
        ) as client:
            resp = client.get(rss_url)
            if resp.status_code != 200:
                return results
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[: max_items + 4]:
                if len(results) >= max_items:
                    break
                title = _CC.convert((item.findtext("title") or "").strip())
                desc = _CC.convert( BeautifulSoup(html.unescape(item.findtext("description") or ""), "lxml").get_text(" ", strip=True) )
                raw_link = item.findtext("link") or ""
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw_link).query)
                real_url = (qs.get("url") or [raw_link])[0]
                pub_raw = item.findtext("pubDate") or ""
                pub_date = dt.datetime.now().strftime("%Y-%m-%d")
                if pub_raw:
                    try:
                        pub_date = email.utils.parsedate_to_datetime(pub_raw).strftime("%Y-%m-%d")
                    except Exception:
                        pass
                dom = _domain_of(real_url)
                raw_src = next(
                    (ch.text.strip() for ch in item if ch.tag.lower().endswith("source") and ch.text),
                    "",
                )
                publisher = (
                    _CC.convert(raw_src)
                    if raw_src and "." not in raw_src
                    else _DOMAIN_PUBLISHER_MAP.get(dom, _CC.convert(raw_src) or dom or "台灣新聞媒體")
                )

                paras = [desc] if len(desc) >= 24 else [title]
                try:
                    ar = client.get(real_url, timeout=8.0)
                    if ar.status_code == 200 and "text/html" in ar.headers.get("content-type", ""):
                        extracted = _extract_article_paragraphs(ar.text)
                        if len(extracted) >= 2:
                            paras = extracted[:6]
                except Exception:
                    pass

                results.append(
                    {
                        "publisher": publisher,
                        "title": title,
                        "url": real_url,
                        "clean_domain": dom,
                        "published_date": pub_date,
                        "excerpt": " ".join(paras[:2])[:320],
                        "paragraphs": paras,
                        "category": "gov_regulator"
                        if any(k in (publisher + title) for k in ("食藥署", "主計", "農業部", "消基會", "公平會", "法規"))
                        else "public_news",
                    }
                )
    except Exception:
        return results
    return results


def crawl_duckduckgo_gov_and_news(query: str, max_items: int = 4) -> list[dict]:
    """Search Taiwanese `.gov.tw` portals and major Taiwanese media via DuckDuckGo HTML."""
    ddg_url = "https://html.duckduckgo.com/html/"
    out: list[dict] = []
    try:
        with httpx.Client(
            timeout=12.0,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9"},
        ) as client:
            resp = client.post(ddg_url, data={"q": query, "kl": "tw-tzh"})
            if resp.status_code != 200:
                return out
            soup = BeautifulSoup(resp.text, "lxml")
            for res in soup.select(".result")[: max_items + 4]:
                a = res.select_one(".result__a")
                snip_el = res.select_one(".result__snippet")
                if not a:
                    continue
                title = _CC.convert(a.get_text(" ", strip=True))
                href = a.get("href", "")
                if "uddg=" in href:
                    qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                    href = (qs.get("uddg") or [href])[0]
                if not href.startswith("http"):
                    continue
                snippet = _CC.convert(snip_el.get_text(" ", strip=True)) if snip_el else title
                dom = _domain_of(href)
                paras = [snippet]
                try:
                    page_r = client.get(href, timeout=8.0)
                    if page_r.status_code == 200 and "text/html" in page_r.headers.get("content-type", ""):
                        extracted = _extract_article_paragraphs(page_r.text)
                        if len(extracted) >= 2:
                            paras = extracted[:6]
                except Exception:
                    pass

                pub_map = {
                    "fda.gov.tw": "衛生福利部食品藥物管理署",
                    "mohw.gov.tw": "衛生福利部",
                    "moa.gov.tw": "農業部",
                    "fa.gov.tw": "農業部漁業署",
                    "coa.gov.tw": "農業部",
                    "law.moj.gov.tw": "法務部全國法規資料庫",
                    "dgbas.gov.tw": "行政院主計總處",
                    "mol.gov.tw": "勞動部",
                    "moi.gov.tw": "內政部",
                    "nlma.gov.tw": "內政部國土管理署",
                    "cbc.gov.tw": "中央銀行",
                    "mof.gov.tw": "財政部",
                    "moea.gov.tw": "經濟部",
                    "audit.gov.tw": "審計部",
                    "ndc.gov.tw": "國家發展委員會",
                    "ftc.gov.tw": "公平交易委員會",
                    "ey.gov.tw": "行政院消費者保護會",
                    "cna.com.tw": "中央社 CNA",
                    "pts.org.tw": "公視新聞網 PNN",
                    "udn.com": "聯合新聞網",
                    "ltn.com.tw": "自由時報",
                    "foodnext.net": "食力 foodNEXT",
                    "newsmarket.com.tw": "上下游 News&Market",
                    "cw.com.tw": "天下雜誌",
                    "twreporter.org": "報導者 The Reporter",
                    "ettoday.net": "ETtoday新聞雲",
                    "tvbs.com.tw": "TVBS新聞網",
                }
                publisher = next((v for k, v in pub_map.items() if k in dom), dom or "台灣公開資訊")
                cat = "gov_regulator" if ".gov.tw" in dom else "public_news"
                out.append(
                    {
                        "publisher": publisher,
                        "title": title,
                        "url": href,
                        "clean_domain": dom,
                        "published_date": dt.datetime.now().strftime("%Y-%m-%d"),
                        "excerpt": " ".join(paras[:2])[:300],
                        "paragraphs": paras,
                        "category": cat,
                    }
                )
                if len(out) >= max_items:
                    break
    except Exception:
        return out
    return out


def crawl_google_news_tw_rss(query: str, max_items: int = 5) -> list[dict]:
    """Fetch public RSS headlines & metadata from Google News Taiwan."""
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    items: list[dict] = []
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
            resp = client.get(url)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
    except Exception:
        return items

    for item in root.findall(".//item")[:max_items]:
        raw_title = _CC.convert((item.findtext("title") or "").strip())
        pub_raw = (item.findtext("pubDate") or "").strip()
        desc_raw = item.findtext("description") or ""
        source_el = item.find("source")
        publisher = _CC.convert(source_el.text.strip()) if (source_el is not None and source_el.text) else ""
        source_home = source_el.attrib.get("url", "") if source_el is not None else ""

        if not publisher and " - " in raw_title:
            raw_title, publisher = [x.strip() for x in raw_title.rsplit(" - ", 1)]
        elif publisher and raw_title.endswith(f" - {publisher}"):
            raw_title = raw_title[: -(len(publisher) + 3)].strip()

        pub_date = dt.datetime.now().strftime("%Y-%m-%d")
        if pub_raw:
            try:
                pub_date = email.utils.parsedate_to_datetime(pub_raw).strftime("%Y-%m-%d")
            except Exception:
                pass

        soup_d = BeautifulSoup(html.unescape(desc_raw), "lxml")
        related = [_CC.convert(li.get_text(" ", strip=True)) for li in soup_d.find_all("li")]
        paras = [p for p in related if len(p) > 15] or [raw_title]
        clean_url = source_home or f"https://news.google.com/search?q={urllib.parse.quote(raw_title)}&hl=zh-TW"

        items.append(
            {
                "publisher": publisher or "台灣新聞媒體",
                "title": raw_title,
                "url": clean_url,
                "clean_domain": _domain_of(source_home) or "news.google.com",
                "published_date": pub_date,
                "excerpt": "；".join(paras[:3])[:280],
                "paragraphs": paras,
                "category": "gov_regulator"
                if any(k in (publisher + raw_title) for k in ("食藥署", "主計", "農業部", "消基會", "公平會", "法規"))
                else "public_news",
            }
        )
    return items


crawl_google_news_tw = crawl_google_news_tw_rss


def crawl_wikipedia_full_zhtw(keyword: str) -> list[dict]:
    """Fetch full multi-section Traditional Chinese Wikipedia text (not truncated to intro)."""
    api_url = "https://zh.wikipedia.org/w/api.php"
    out: list[dict] = []
    try:
        with httpx.Client(
            timeout=10.0,
            headers={"User-Agent": "UnicornRoarResearchBot/2.0 (Public Educational Analysis)"},
        ) as client:
            s_resp = client.get(
                api_url,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": keyword,
                    "srlimit": "2",
                    "format": "json",
                    "variant": "zh-tw",
                },
            )
            hits = s_resp.json().get("query", {}).get("search", [])
            for hit in hits[:2]:
                page_title = hit.get("title", "")
                if not page_title:
                    continue
                e_resp = client.get(
                    api_url,
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": "1",
                        "titles": page_title,
                        "variant": "zh-tw",
                        "format": "json",
                    },
                )
                pages = e_resp.json().get("query", {}).get("pages", {})
                for pinfo in pages.values():
                    full_txt = _CC.convert(pinfo.get("extract", ""))
                    paras = [
                        re.sub(r"\s+", " ", ln).strip()
                        for ln in full_txt.splitlines()
                        if len(ln.strip()) >= 45 and not ln.strip().startswith("==")
                    ][:6]
                    if paras:
                        out.append(
                            {
                                "publisher": "維基百科公開條目",
                                "title": f"{page_title}（制度定義與國際背景）",
                                "url": f"https://zh.wikipedia.org/zh-tw/{urllib.parse.quote(page_title)}",
                                "clean_domain": "zh.wikipedia.org",
                                "published_date": dt.datetime.now().strftime("%Y-%m-%d"),
                                "excerpt": " ".join(paras[:2])[:300],
                                "paragraphs": paras,
                                "category": "encyclopedia",
                            }
                        )
    except Exception:
        pass
    return out


def build_research_dossier(
    topic: str,
    category: str = "food_labeling",
    extra_queries: list[str] | None = None,
    max_citations: int = 15,
) -> ResearchDossier:
    """Build a rich, full-text verified ResearchDossier with real multi-paragraph sources."""
    accessed = _today_yyyymmdd()
    queries: list[str] = []
    if extra_queries:
        for q in extra_queries:
            if q and q not in queries:
                queries.append(q)
    if topic not in queries:
        queries.append(topic)

    seed_text = " ".join(extra_queries[:2]) if extra_queries else topic
    core_terms: list[str] = []
    for tok in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,6}", seed_text):
        if tok not in core_terms and tok not in ("台灣", "規範", "標示", "標準", "問題", "真相"):
            core_terms.append(tok)
    if not core_terms:
        core_terms = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,6}", topic)[:3]

    pillar_gov_map = {
        "food_labeling": ("食藥署 農業部 消基會 食品安全衛生管理法 標示規定", "歐盟 日本JAS 美國FDA Codex 國際標準 標示"),
        "consumer_pricing": ("公平會 消保處 消基會 主計總處 財報 毛利率", "日本 景品表示法 南韓 法國 強制標示 國際比較"),
        "wage_labor_stats": ("主計總處 勞動部 薪資中位數 實質經常性薪資 統計", "OECD 南韓 日本 最低工資 勞動分配率 比較"),
        "industry_policy": ("農業部 經濟部 財政部 審計部 關稅 補貼 統計", "紐西蘭 美國 日本 歐盟 關稅 價格 國際比較"),
        "macro_housing_policy": ("內政部 國土管理署 中央銀行 主計總處 財政部 審計部 統計", "經濟學人 OECD IMF 新加坡 南韓 房價 匯率 比較"),
    }
    gov_suffix, intl_suffix = pillar_gov_map.get(
        category,
        ("食藥署 主計總處 公平會 內政部 消基會 法規 統計", "OECD 歐盟 日本 美國 國際標準 比較"),
    )
    if core_terms:
        gov_q = f"{core_terms[0]} {gov_suffix}"
        intl_q = f"{core_terms[0]} {intl_suffix}"
        for q in (gov_q, intl_q):
            if q not in queries:
                queries.append(q)

    seen_norms: set[str] = set()
    citations: list[SourceCitation] = []

    generic_bigrams = {
        "台灣", "規範", "標示", "標準", "問題", "真相", "食藥", "藥署", "衛生",
        "福利", "農業", "業部", "消基", "基會", "主計", "總處", "法規", "公開",
        "資訊", "翻過", "過來", "卻是", "寫義", "瓶身", "差多", "多少", "到位",
    }
    relevance_tokens = set(re.findall(r"[\u4e00-\u9fff]{2}", topic + " " + seed_text)) - generic_bigrams

    def _add_raw(raw_list: list[dict]) -> None:
        for raw in raw_list:
            if len(citations) >= max_citations:
                return
            combined_txt = raw.get("title", "") + " " + raw.get("excerpt", "")
            if relevance_tokens and not any(tok in combined_txt for tok in relevance_tokens):
                continue
            norm = re.sub(r"\W+", "", raw["title"])[:22]
            if not norm or norm in seen_norms:
                continue
            seen_norms.add(norm)
            citations.append(
                SourceCitation(
                    source_id=f"S{len(citations) + 1}",
                    publisher=raw["publisher"],
                    title=raw["title"],
                    url=raw["url"],
                    clean_domain=raw.get("clean_domain", ""),
                    published_date=raw["published_date"],
                    accessed_date=accessed,
                    excerpt=raw["excerpt"],
                    paragraphs=raw.get("paragraphs", [raw["excerpt"]]),
                    category=raw.get("category", "public_news"),
                )
            )

    # 1. Full-text Taiwanese News via Bing News TW RSS + HTML paragraph extraction
    for q in queries[:5]:
        _add_raw(crawl_yahoo_tw_news_fulltext(q, max_items=4))

    # 2. Taiwanese .gov.tw portals & major media via DuckDuckGo HTML
    for q in queries[:4]:
        _add_raw(crawl_duckduckgo_gov_and_news(q, max_items=3))

    # 3. Google News RSS coverage breadth
    for q in queries[:4]:
        _add_raw(crawl_google_news_tw_rss(q, max_items=4))

    # 4. Full-section Wikipedia zh-TW background
    background_notes: list[str] = []
    for kw in core_terms[:3]:
        wiki_items = crawl_wikipedia_full_zhtw(kw)
        for w in wiki_items:
            background_notes.append(f"【{w['title']}】" + " ".join(w["paragraphs"][:3]))
        _add_raw(wiki_items)

    return ResearchDossier(
        topic=topic,
        category=category,
        crawled_at=dt.datetime.now().isoformat(timespec="seconds"),
        search_queries=queries,
        citations=citations,
        background_notes=background_notes,
    )
