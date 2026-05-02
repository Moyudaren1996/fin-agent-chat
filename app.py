"""
🏦 Enhanced Financial Agent — Interactive Chat
Powered by SEC EDGAR + FRED + yfinance + akshare + DeepSeek
"""
import streamlit as st
import json
import time
from openai import OpenAI

# ============================================================
# Configuration
# ============================================================

# Load API keys from Streamlit secrets or fallback
def get_api_key():
    try:
        return st.secrets["DEEPSEEK_API_KEY"]
    except Exception:
        import os
        return os.environ.get("DEEPSEEK_API_KEY", "sk-ae3782b368ee49f4a7af8d196e0a0837")

def get_fred_key():
    try:
        return st.secrets["FRED_API_KEY"]
    except Exception:
        import os
        return os.environ.get("FRED_API_KEY", "2a377618f30dd96705cd321102ea10df")

API_KEY = get_api_key()
FRED_API_KEY = get_fred_key()
API_BASE_URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-chat"
SEC_EDGAR_USER_AGENT = "FinAgent research@finagent.app"
MAX_ITERATIONS = 10
MAX_TOOL_OUTPUT_CHARS = 3000
TEMPERATURE = 0.1

SYSTEM_PROMPT = """你是一位专业的金融分析师。请根据用户的问题，使用可用的工具获取准确数据，然后给出精确的答案。

## 核心工作流程
1. **获取数据**：使用工具获取数据，不要凭记忆回答数值问题
2. **交叉验证**：对于关键数值，尝试用至少两个不同的信息源进行验证
   - 先用金融数据工具查询，再用web搜索确认
   - 如果两个来源的数据不一致，以官方来源（SEC filing、年报原文、FRED）为准
3. **给出答案**：确认数据可靠后，给出最终答案

## 重要规则
- 如果问题要求特定格式（如保留几位小数、特定单位），请严格遵守
- 最终回答要简洁明确，直接给出数值答案
- Facebook已更名为Meta，旧ticker FB已改为META
- 美股历史财务数据优先使用SEC EDGAR（最权威）
- 宏观经济数据优先使用FRED（美国）
- 最多调用6-8次工具后必须给出答案"""

# ============================================================
# Tools (imported inline to avoid path issues on Streamlit Cloud)
# ============================================================

from duckduckgo_search import DDGS

def web_search(query: str, max_results: int = 5) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return json.dumps({"results": [], "message": "No results found"})
        return json.dumps([{"title": r.get("title",""), "body": r.get("body",""), "href": r.get("href","")} for r in results], ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})

def yf_get_stock_price(ticker: str, date: str) -> str:
    try:
        import yfinance as yf
        from datetime import datetime, timedelta
        stock = yf.Ticker(ticker)
        target = datetime.strptime(date, "%Y-%m-%d")
        start = (target - timedelta(days=5)).strftime("%Y-%m-%d")
        end = (target + timedelta(days=5)).strftime("%Y-%m-%d")
        hist = stock.history(start=start, end=end, auto_adjust=False)
        if hist.empty:
            return json.dumps({"error": f"No data for {ticker} around {date}"})
        hist.index = hist.index.tz_localize(None)
        closest_idx = hist.index[hist.index <= target]
        if closest_idx.empty:
            closest_idx = hist.index
        row = hist.loc[closest_idx[-1]]
        return json.dumps({"ticker": ticker, "date": str(closest_idx[-1].date()), "open": round(float(row["Open"]),2), "high": round(float(row["High"]),2), "low": round(float(row["Low"]),2), "close": round(float(row["Close"]),2), "volume": int(row["Volume"])})
    except Exception as e:
        return json.dumps({"error": str(e)})

def yf_get_financials(ticker: str, statement: str = "income", period: str = "annual") -> str:
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        if statement == "income":
            df = stock.financials if period == "annual" else stock.quarterly_financials
        elif statement == "balance":
            df = stock.balance_sheet if period == "annual" else stock.quarterly_balance_sheet
        elif statement == "cashflow":
            df = stock.cashflow if period == "annual" else stock.quarterly_cashflow
        else:
            return json.dumps({"error": f"Unknown statement: {statement}"})
        if df is None or df.empty:
            return json.dumps({"error": f"No {statement} data for {ticker}"})
        result = {}
        for col in df.columns[:4]:
            period_key = str(col.date()) if hasattr(col, "date") else str(col)
            result[period_key] = {str(k): float(v) for k, v in df[col].items() if v is not None and str(v) != "nan"}
        return json.dumps({"ticker": ticker, "statement": statement, "data": result}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})

def yf_get_history(ticker: str, start: str, end: str) -> str:
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        hist = stock.history(start=start, end=end, auto_adjust=False)
        if hist.empty:
            return json.dumps({"error": f"No history for {ticker}"})
        records = [{"date": str(idx.date()), "open": round(float(row["Open"]),4), "close": round(float(row["Close"]),4), "high": round(float(row["High"]),4), "low": round(float(row["Low"]),4), "volume": int(row["Volume"])} for idx, row in hist.iterrows()]
        if len(records) > 60:
            records = records[:30] + [{"...": f"({len(records)-60} rows omitted)"}] + records[-30:]
        return json.dumps({"ticker": ticker, "data": records})
    except Exception as e:
        return json.dumps({"error": str(e)})

def yf_get_company_info(ticker: str) -> str:
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        keys = ["shortName","marketCap","trailingPE","totalRevenue","profitMargins","returnOnEquity","totalDebt","sharesOutstanding","trailingEps"]
        return json.dumps({"ticker": ticker, "info": {k: info[k] for k in keys if k in info and info[k] is not None}})
    except Exception as e:
        return json.dumps({"error": str(e)})

def ak_get_stock_price(symbol: str, start_date: str, end_date: str) -> str:
    try:
        import akshare as ak
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date, end_date=end_date, adjust="")
        if df is None or df.empty:
            return json.dumps({"error": f"No data for {symbol}"})
        records = [{"日期": str(row.get("日期","")), "收盘": float(row.get("收盘",0)), "涨跌幅": float(row.get("涨跌幅",0))} for _, row in df.iterrows()]
        if len(records) > 60:
            records = records[:30] + [{"...": "truncated"}] + records[-30:]
        return json.dumps({"symbol": symbol, "data": records}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})

def ak_get_financial_report(symbol: str, report_type: str = "profit") -> str:
    try:
        import akshare as ak
        mapping = {"profit": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}
        df = ak.stock_financial_report_sina(stock=symbol, symbol=mapping.get(report_type, "利润表"))
        if df is None or df.empty:
            return json.dumps({"error": f"No report for {symbol}"})
        return json.dumps({"symbol": symbol, "data": df.head(4).to_dict(orient="records")}, ensure_ascii=False, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})

# SEC EDGAR XBRL
_CIK_CACHE = {}
def _get_cik(ticker: str) -> str:
    if ticker.upper() in _CIK_CACHE:
        return _CIK_CACHE[ticker.upper()]
    try:
        import requests
        resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers={"User-Agent": SEC_EDGAR_USER_AGENT}, timeout=10)
        for entry in resp.json().values():
            _CIK_CACHE[entry.get("ticker","").upper()] = str(entry.get("cik_str",""))
        return _CIK_CACHE.get(ticker.upper(), "")
    except:
        return ""

def sec_edgar_xbrl_query(ticker: str, concept: str, start_year: int = 2010, end_year: int = 2025) -> str:
    try:
        import requests
        cik = _get_cik(ticker)
        if not cik:
            return json.dumps({"error": f"CIK not found for {ticker}"})
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
        resp = requests.get(url, headers={"User-Agent": SEC_EDGAR_USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return json.dumps({"error": f"SEC EDGAR returned {resp.status_code}"})
        facts = resp.json().get("facts", {})
        found = None
        for ns in ["us-gaap", "ifrs-full", "dei"]:
            if concept in facts.get(ns, {}):
                found = facts[ns][concept]
                break
            for key in facts.get(ns, {}):
                if key.lower() == concept.lower():
                    found = facts[ns][key]
                    concept = key
                    break
            if found: break
        if not found:
            available = list(facts.get("us-gaap", {}).keys())[:30]
            return json.dumps({"error": f"Concept '{concept}' not found", "available": available})
        entries = found.get("units", {}).get("USD", []) or found.get("units", {}).get("USD/shares", []) or found.get("units", {}).get("shares", [])
        results, seen = [], set()
        for e in entries:
            end_date = e.get("end", "")
            year = int(end_date[:4]) if len(end_date) >= 4 else 0
            if start_year <= year <= end_year and e.get("form","") in ("10-K","10-Q","10-K/A","10-Q/A"):
                key = f"{end_date}_{e.get('form')}"
                if key not in seen:
                    seen.add(key)
                    results.append({"end_date": end_date, "value": e.get("val"), "form": e.get("form"), "fiscal_year": e.get("fy"), "fiscal_period": e.get("fp")})
        results.sort(key=lambda x: x["end_date"])
        return json.dumps({"ticker": ticker, "concept": concept, "source": "SEC EDGAR XBRL", "results": results[-15:]})
    except Exception as e:
        return json.dumps({"error": str(e)})

def fred_get_series(series_id: str, start_date: str = "2010-01-01", end_date: str = "2025-12-31") -> str:
    try:
        import requests
        if not FRED_API_KEY:
            return json.dumps({"error": "FRED_API_KEY not configured"})
        resp = requests.get("https://api.stlouisfed.org/fred/series/observations", params={"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json", "observation_start": start_date, "observation_end": end_date}, timeout=15)
        if resp.status_code != 200:
            return json.dumps({"error": f"FRED returned {resp.status_code}"})
        obs = resp.json().get("observations", [])
        data = [{"date": o["date"], "value": float(o["value"]) if o["value"] != "." else None} for o in obs[-20:]]
        return json.dumps({"series_id": series_id, "source": "FRED", "data": data})
    except Exception as e:
        return json.dumps({"error": str(e)})

# ============================================================
# Tool Schemas & Dispatch
# ============================================================

TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "web_search", "description": "Search the web for information.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer", "default": 5}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "yf_get_stock_price", "description": "Get stock price for a date.", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}, "date": {"type": "string"}}, "required": ["ticker", "date"]}}},
    {"type": "function", "function": {"name": "yf_get_financials", "description": "Get financial statements (income/balance/cashflow).", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}, "statement": {"type": "string", "enum": ["income","balance","cashflow"]}, "period": {"type": "string", "enum": ["annual","quarterly"]}}, "required": ["ticker","statement"]}}},
    {"type": "function", "function": {"name": "yf_get_history", "description": "Get historical OHLCV data for a date range.", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}, "required": ["ticker","start","end"]}}},
    {"type": "function", "function": {"name": "yf_get_company_info", "description": "Get company metrics (PE, market cap, etc).", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "ak_get_stock_price", "description": "Get Chinese A-share stock prices (unadjusted).", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}, "start_date": {"type": "string"}, "end_date": {"type": "string"}}, "required": ["symbol","start_date","end_date"]}}},
    {"type": "function", "function": {"name": "ak_get_financial_report", "description": "Get Chinese company financial reports.", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}, "report_type": {"type": "string", "enum": ["profit","balance","cashflow"]}}, "required": ["symbol","report_type"]}}},
    {"type": "function", "function": {"name": "sec_edgar_xbrl_query", "description": "Query SEC EDGAR XBRL for OFFICIAL US company financial data. Covers all historical years. Use for stockholders equity, revenue, net income, assets, etc.", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}, "concept": {"type": "string", "description": "XBRL concept: Revenues, NetIncomeLoss, StockholdersEquity, Assets, OperatingIncomeLoss, RetainedEarningsAccumulatedDeficit, Goodwill, etc."}, "start_year": {"type": "integer", "default": 2010}, "end_year": {"type": "integer", "default": 2025}}, "required": ["ticker","concept"]}}},
    {"type": "function", "function": {"name": "fred_get_series", "description": "Get FRED economic data (GDP, rates, CPI, unemployment, etc).", "parameters": {"type": "object", "properties": {"series_id": {"type": "string", "description": "FRED series: GDP, FEDFUNDS, UNRATE, CPIAUCSL, DGS10, M2SL, M2V, A191RL1Q225SBEA"}, "start_date": {"type": "string"}, "end_date": {"type": "string"}}, "required": ["series_id"]}}},
]

DISPATCH = {
    "web_search": lambda a: web_search(a["query"], a.get("max_results", 5)),
    "yf_get_stock_price": lambda a: yf_get_stock_price(a["ticker"], a["date"]),
    "yf_get_financials": lambda a: yf_get_financials(a["ticker"], a["statement"], a.get("period","annual")),
    "yf_get_history": lambda a: yf_get_history(a["ticker"], a["start"], a["end"]),
    "yf_get_company_info": lambda a: yf_get_company_info(a["ticker"]),
    "ak_get_stock_price": lambda a: ak_get_stock_price(a["symbol"], a["start_date"], a["end_date"]),
    "ak_get_financial_report": lambda a: ak_get_financial_report(a["symbol"], a.get("report_type","profit")),
    "sec_edgar_xbrl_query": lambda a: sec_edgar_xbrl_query(a["ticker"], a["concept"], a.get("start_year",2010), a.get("end_year",2025)),
    "fred_get_series": lambda a: fred_get_series(a["series_id"], a.get("start_date","2010-01-01"), a.get("end_date","2025-12-31")),
}

# ============================================================
# Agent Loop (returns trajectory)
# ============================================================

def run_agent_with_trajectory(question: str) -> dict:
    """Run the agent and return answer + full trajectory."""
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trajectory = []

    for iteration in range(MAX_ITERATIONS):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOL_SCHEMAS,
                tool_choice="auto", temperature=TEMPERATURE, max_tokens=4096,
            )
            msg = response.choices[0].message
            reasoning = getattr(msg, 'reasoning_content', None)

            if msg.tool_calls:
                assistant_msg = {"role": "assistant", "content": msg.content or "", "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in msg.tool_calls]}
                if reasoning:
                    assistant_msg["reasoning_content"] = reasoning
                messages.append(assistant_msg)

                for tc in msg.tool_calls:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments)
                    except:
                        args = {}

                    result = DISPATCH.get(name, lambda a: json.dumps({"error": "Unknown tool"}))(args)
                    if len(result) > MAX_TOOL_OUTPUT_CHARS:
                        result = result[:MAX_TOOL_OUTPUT_CHARS] + "\n...[truncated]"

                    trajectory.append({
                        "iteration": iteration + 1,
                        "tool": name,
                        "args": args,
                        "result": result[:500],  # Preview for display
                    })
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            else:
                return {"answer": msg.content or "", "trajectory": trajectory, "iterations": iteration + 1}

        except Exception as e:
            trajectory.append({"iteration": iteration + 1, "tool": "ERROR", "args": {}, "result": str(e)[:200]})
            if "429" in str(e):
                time.sleep(5)
                continue
            break
        time.sleep(0.5)

    # Force final answer
    try:
        messages.append({"role": "user", "content": "Based on all data gathered, provide your final answer NOW. Be concise."})
        response = client.chat.completions.create(model=MODEL, messages=messages, temperature=TEMPERATURE, max_tokens=2048)
        answer = response.choices[0].message.content or ""
        if "<tool_call>" in answer:
            answer = answer.split("<tool_call>")[0].strip() or "Unable to determine answer."
        return {"answer": answer, "trajectory": trajectory, "iterations": MAX_ITERATIONS}
    except:
        return {"answer": "Error: unable to generate answer.", "trajectory": trajectory, "iterations": MAX_ITERATIONS}

# ============================================================
# Streamlit UI
# ============================================================

st.set_page_config(page_title="Financial Agent", page_icon="🏦", layout="centered")

st.title("🏦 金融分析 Agent")
st.caption("Powered by SEC EDGAR + FRED + yfinance · 交叉验证 · DeepSeek")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trajectory"):
            with st.expander(f"🔍 推理过程 ({len(msg['trajectory'])} 步工具调用)", expanded=False):
                for step in msg["trajectory"]:
                    tool_icon = {"web_search": "🌐", "sec_edgar_xbrl_query": "📋", "fred_get_series": "📊", "yf_get_stock_price": "📈", "yf_get_financials": "📑", "yf_get_history": "📉", "ak_get_stock_price": "🇨🇳", "ak_get_financial_report": "🇨🇳", "yf_get_company_info": "🏢"}.get(step["tool"], "🔧")

                    args_str = json.dumps(step["args"], ensure_ascii=False)
                    if len(args_str) > 80:
                        args_str = args_str[:80] + "..."

                    st.markdown(f"**[{step['iteration']}] {tool_icon} `{step['tool']}`**")
                    st.code(args_str, language="json")

                    result_preview = step["result"][:200]
                    if len(step["result"]) > 200:
                        result_preview += "..."
                    st.markdown(f"<small style='color:gray'>{result_preview}</small>", unsafe_allow_html=True)
                    st.divider()

# Chat input
if prompt := st.chat_input("问个金融问题... 例如：NVIDIA FY2022 retained earnings 是多少？"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 分析中... 正在调用金融数据工具"):
            result = run_agent_with_trajectory(prompt)

        st.markdown(result["answer"])

        if result["trajectory"]:
            with st.expander(f"🔍 推理过程 ({len(result['trajectory'])} 步工具调用)", expanded=False):
                for step in result["trajectory"]:
                    tool_icon = {"web_search": "🌐", "sec_edgar_xbrl_query": "📋", "fred_get_series": "📊", "yf_get_stock_price": "📈", "yf_get_financials": "📑", "yf_get_history": "📉", "ak_get_stock_price": "🇨🇳", "ak_get_financial_report": "🇨🇳", "yf_get_company_info": "🏢"}.get(step["tool"], "🔧")

                    args_str = json.dumps(step["args"], ensure_ascii=False)
                    if len(args_str) > 80:
                        args_str = args_str[:80] + "..."

                    st.markdown(f"**[{step['iteration']}] {tool_icon} `{step['tool']}`**")
                    st.code(args_str, language="json")

                    result_preview = step["result"][:200]
                    if len(step["result"]) > 200:
                        result_preview += "..."
                    st.markdown(f"<small style='color:gray'>{result_preview}</small>", unsafe_allow_html=True)
                    st.divider()

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "trajectory": result["trajectory"],
    })

# Sidebar info
with st.sidebar:
    st.markdown("## 📊 工具能力")
    st.markdown("""
    - 📋 **SEC EDGAR** — 美股官方 Filing 数据 (10-K/10-Q)
    - 📊 **FRED** — 美联储经济数据 (GDP, 利率, CPI...)
    - 📈 **yfinance** — 全球股价 & 财报
    - 🇨🇳 **akshare** — A股行情 & 财报
    - 🌐 **Web Search** — 补充搜索验证
    """)
    st.divider()
    st.markdown("## 💡 试试问")
    st.markdown("""
    - NVIDIA FY2022 的 retained earnings 是多少？
    - QUALCOMM 2016年9月的 stockholders equity？
    - 2022年9月美国联邦基金利率是多少？
    - 贵州茅台2024年员工总数？
    - Tesla 2024年最大单日跌幅是哪天？
    """)
    st.divider()
    st.caption("Model: DeepSeek · Agent Loop with cross-verification")
