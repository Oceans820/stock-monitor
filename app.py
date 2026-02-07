import streamlit as st
import tushare as ts
import pandas as pd
import akshare as ak
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from snownlp import SnowNLP
import json
import os
import re
from openai import OpenAI

# 导入回测引擎
try:
    from stock_monitor.backtest import BacktestEngine, ma_cross_strategy
except ImportError:
    # Handle case where run from root
    from backtest import BacktestEngine, ma_cross_strategy

# 设置页面配置
st.set_page_config(
    page_title="股票全维检测系统",
    page_icon="📈",
    layout="wide"
)

# --- 股票池管理 ---
STOCK_POOL_FILE = "stock_pool.json"
STRATEGY_HISTORY_FILE = "strategy_history.json"

def load_stock_pool():
    if os.path.exists(STOCK_POOL_FILE):
        try:
            with open(STOCK_POOL_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_to_stock_pool(code, name):
    pool = load_stock_pool()
    pool[code] = {"name": name, "last_viewed": datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    with open(STOCK_POOL_FILE, 'w', encoding='utf-8') as f:
        json.dump(pool, f, ensure_ascii=False, indent=4)

def delete_from_pool(code):
    pool = load_stock_pool()
    if code in pool:
        del pool[code]
        with open(STOCK_POOL_FILE, 'w', encoding='utf-8') as f:
            json.dump(pool, f, ensure_ascii=False, indent=4)

# --- 策略历史管理 ---
def load_strategy_history():
    if os.path.exists(STRATEGY_HISTORY_FILE):
        try:
            with open(STRATEGY_HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []

def save_strategy_history(record):
    """
    record: {
        "timestamp": str,
        "stock_code": str,
        "strategy_desc": str,
        "metrics": dict
    }
    """
    history = load_strategy_history()
    # 插入到开头
    history.insert(0, record)
    # 限制保留最近50条
    if len(history) > 50:
        history = history[:50]
    
    with open(STRATEGY_HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=4)


# --- 工具函数 ---

def get_sentiment_score(text):
    """简单计算中文情感得分 (0-1), 0.5为中性"""
    if not text or not isinstance(text, str):
        return 0.5
    s = SnowNLP(text)
    return s.sentiments

def get_money_flow_analysis(pro, stock_code, start_date, end_date):
    """获取资金流向数据"""
    try:
        df_flow = pro.moneyflow(ts_code=stock_code, start_date=start_date, end_date=end_date)
        if df_flow is None or df_flow.empty:
            return None
        df_flow['trade_date'] = pd.to_datetime(df_flow['trade_date'])
        return df_flow.sort_values('trade_date')
    except Exception:
        return None

def get_industry_info(pro, stock_code):
    """获取行业信息和基本面"""
    try:
        df_basic = pro.stock_basic(ts_code=stock_code, fields='ts_code,symbol,name,industry,market,list_date')
        if df_basic is None or df_basic.empty:
            return None, None
        
        stock_info = df_basic.iloc[0]
        industry = stock_info['industry']
        
        # 获取同行业数据
        df_industry = pro.stock_basic(industry=industry, fields='ts_code,name,market')
        return stock_info, df_industry
    except Exception:
        return None, None

def get_daily_basic(pro, stock_code, trade_date):
    """获取每日指标（PE/PB/市值等）"""
    try:
        # 尝试获取最近一个交易日的数据
        df = pro.daily_basic(ts_code=stock_code, trade_date=trade_date, fields='ts_code,trade_date,close,pe,pb,total_mv,circ_mv')
        return df
    except Exception:
        return None

def get_historical_valuation(pro, stock_code, start_date, end_date):
    """获取历史估值数据 (PE/PB)"""
    try:
        df = pro.daily_basic(ts_code=stock_code, start_date=start_date, end_date=end_date, fields='trade_date,pe,pb')
        if df is None or df.empty:
            return None
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        return df.sort_values('trade_date')
    except Exception:
        return None

def get_growth_data(pro, stock_code):
    """获取成长性指标 (季度增速)"""
    try:
        # 获取最近6个季度的财务指标
        # netprofit_yoy: 归母净利润同比增长率(%)
        # q_netprofit_yoy: 单季度归母净利润同比增长率(%)
        # dt_netprofit_yoy: 扣非净利润同比增长率(%)
        start_date = (datetime.now() - timedelta(days=700)).strftime('%Y%m%d')
        df = pro.fina_indicator(ts_code=stock_code, start_date=start_date, fields='ts_code,end_date,netprofit_yoy,q_netprofit_yoy,dt_netprofit_yoy')
        
        if df is None or df.empty:
            return None
            
        df['end_date'] = pd.to_datetime(df['end_date'])
        return df.sort_values('end_date')
    except Exception:
        return None

def get_report_data(pro, stock_code):
    """获取券商研报数据 (优先使用 AkShare)"""
    # 1. 尝试 AkShare (东方财富)
    try:
        symbol = stock_code.split('.')[0]
        df_ak = ak.stock_research_report_em(symbol=symbol)
        if df_ak is not None and not df_ak.empty:
            # 统一列名以匹配后续逻辑
            df_ak = df_ak.rename(columns={
                '报告名称': 'report_title',
                '机构': 'org_name',
                '日期': 'report_date',
                '东财评级': 'rate'
            })
            df_ak['report_date'] = pd.to_datetime(df_ak['report_date']).dt.strftime('%Y%m%d')
            # AkShare 数据通常不包含目标价，设为 NaN
            df_ak['price_max'] = None
            df_ak['price_min'] = None
            df_ak['author_name'] = ""
            return df_ak.head(50) # 返回最新的50条
    except Exception as e:
        print(f"AkShare report error: {e}")

    # 2. 尝试 Tushare
    try:
        start_date = (datetime.now() - timedelta(days=180)).strftime('%Y%m%d')
        df = pro.report_rc(ts_code=stock_code, start_date=start_date, fields='ts_code,report_date,report_title,report_type,classify,org_name,author_name,quarter,rate,price_max,price_min,price_avg')
        if df is None or df.empty:
            return None
        return df.sort_values('report_date', ascending=False)
    except Exception:
        return None

def get_stock_news(pro, stock_code, start_date, end_date):
    """获取新闻数据 (优先使用 AkShare)"""
    # 1. 尝试 AkShare (东方财富个股新闻)
    try:
        symbol = stock_code.split('.')[0]
        df_ak = ak.stock_news_em(symbol=symbol)
        if df_ak is not None and not df_ak.empty:
            # 筛选日期范围
            df_ak['发布时间'] = pd.to_datetime(df_ak['发布时间'])
            mask = (df_ak['发布时间'] >= pd.to_datetime(start_date)) & (df_ak['发布时间'] <= pd.to_datetime(end_date) + timedelta(days=1))
            df_ak = df_ak.loc[mask]
            
            if not df_ak.empty:
                # 统一列名
                df_ak = df_ak.rename(columns={
                    '新闻标题': 'title',
                    '新闻内容': 'content',
                    '发布时间': 'datetime',
                    '文章来源': 'channels'
                })
                df_ak['datetime'] = df_ak['datetime'].dt.strftime('%Y-%m-%d %H:%M:%S')
                return df_ak
    except Exception as e:
        print(f"AkShare news error: {e}")

    # 2. 尝试 Tushare
    try:
        # 扩大搜索范围并尝试多种来源
        news_start_date = start_date
        # 尝试获取新浪财经新闻
        news_df = pro.news(src='sina', start_date=news_start_date, end_date=end_date)
        if news_df is None or news_df.empty:
                news_df = pro.news(src='eastmoney', start_date=news_start_date, end_date=end_date)
        return news_df
    except:
        return None

# --- 侧边栏配置 ---
st.sidebar.title("设置")
st.sidebar.markdown("请先获取 [Tushare Token](https://tushare.pro/user/token)")

if 'tushare_token' not in st.session_state:
    st.session_state.tushare_token = ''

if 'deepseek_key' not in st.session_state:
    st.session_state.deepseek_key = ''

# 侧边栏：股票池
st.sidebar.markdown("---")
st.sidebar.subheader("🏊 我的股票池")
stock_pool = load_stock_pool()

if stock_pool:
    # 按最后浏览时间倒序
    sorted_pool = sorted(stock_pool.items(), key=lambda x: x[1].get('last_viewed', ''), reverse=True)
    
    for code, info in sorted_pool:
        col_btn, col_del = st.sidebar.columns([0.8, 0.2])
        if col_btn.button(f"{info['name']} ({code})", key=f"btn_{code}"):
            st.session_state.stock_code_input = code
            st.rerun()
        if col_del.button("❌", key=f"del_{code}"):
            delete_from_pool(code)
            st.rerun()
else:
    st.sidebar.caption("暂无记录，搜索后自动添加。")

token_input = st.sidebar.text_input(
    "输入 Tushare Token",
    value=st.session_state.tushare_token,
    type="password",
    help="请输入您的 Tushare Pro API Token"
)

if token_input:
    st.session_state.tushare_token = token_input

# DeepSeek Key
deepseek_input = st.sidebar.text_input(
    "输入 DeepSeek API Key",
    value=st.session_state.deepseek_key,
    type="password",
    help="用于 AI 策略生成 (api.deepseek.com)"
)
if deepseek_input:
    st.session_state.deepseek_key = deepseek_input

# --- 主界面 ---
st.title("📈 股票全维检测与分析系统")
st.markdown("集成 **行情、资金流、行业地位、舆情情感、政策风向** 的多维分析工具。")

if not st.session_state.tushare_token:
    st.warning("⚠️ 请先在左侧侧边栏输入 Tushare Token 才能继续使用。")
    st.stop()

# 初始化 API
try:
    pro = ts.pro_api(st.session_state.tushare_token)
except Exception as e:
    st.error(f"Tushare Token 初始化失败: {e}")
    st.stop()

# 股票代码格式化函数
def format_stock_code(code):
    """
    格式化股票代码，自动添加交易所后缀
    6开头的股票添加.SH，0、3开头的添加.SZ
    """
    code = code.strip()
    if not code:
        return code
    
    # 如果已经包含后缀，直接返回
    if code.endswith('.SH') or code.endswith('.SZ'):
        return code
    
    # 去除可能的前缀或其他字符，只保留数字
    code = re.sub(r'[^0-9]', '', code)
    
    # 根据代码规则添加后缀
    if len(code) == 6:
        if code.startswith('6') or code.startswith('900') or code.startswith('688'):
            return f"{code}.SH"
        elif code.startswith('0') or code.startswith('3'):
            return f"{code}.SZ"
    return code

# 输入区域
with st.container():
    col1, col2, col3 = st.columns(3)
    with col1:
        # 使用 key 绑定 session_state，并设置默认值
        if 'stock_code_input' not in st.session_state:
            st.session_state.stock_code_input = "000001.SZ"
        
        # 输入框
        input_code = st.text_input(
            "股票代码", 
            placeholder="例如: 000001.SZ 或 000001", 
            key="stock_code_input"
        )
        
        # 格式化输入的股票代码
        stock_code = format_stock_code(input_code)
        
        # 显示格式化后的代码（如果有变化）
        if input_code and stock_code != input_code:
            st.caption(f"📝 已格式化: {stock_code}")
        
        # 示例股票
        st.caption("💡 示例: 000001 (平安银行), 600519 (贵州茅台), 300750 (宁德时代)")
    
    with col2:
        end_date_default = datetime.now()
        start_date_default = end_date_default - timedelta(days=365)
        start_date = st.date_input("开始日期", value=start_date_default)
    
    with col3:
        end_date = st.date_input("结束日期", value=end_date_default)

# 自动检索股票基本信息 (名称、行业等)
if stock_code and len(stock_code) >= 9:
    try:
        # 优先使用 Tushare 获取基础信息
        df_basic = pro.stock_basic(ts_code=stock_code, fields='ts_code,symbol,name,industry,area,market,list_date')
        if df_basic is not None and not df_basic.empty:
            info = df_basic.iloc[0]
            st.info(f"🔔 **已识别**: {info['name']} ({info['ts_code']}) | 🏭 **行业**: {info['industry']} | 📍 **地区**: {info['area']} | 🏢 **板块**: {info['market']}")
            # 自动加入股票池
            save_to_stock_pool(info['ts_code'], info['name'])
        else:
            # Tushare 失败则尝试 AkShare
            try:
                symbol = stock_code.split('.')[0]
                df_ak_info = ak.stock_individual_info_em(symbol=symbol)
                if df_ak_info is not None:
                    name_row = df_ak_info[df_ak_info['item'] == '股票简称']
                    industry_row = df_ak_info[df_ak_info['item'] == '行业']
                    
                    name = name_row['value'].values[0] if not name_row.empty else "未知"
                    industry = industry_row['value'].values[0] if not industry_row.empty else "未知"
                    
                    st.info(f"🔔 **已识别**: {name} ({stock_code}) | 🏭 **行业**: {industry}")
                    # 自动加入股票池
                    save_to_stock_pool(stock_code, name)
            except:
                st.warning("未找到该股票代码对应的信息，请检查代码是否正确。")
    except Exception as e:
        pass # 忽略自动检索的错误，不阻断主流程

start_date_str = start_date.strftime('%Y%m%d')
end_date_str = end_date.strftime('%Y%m%d')

# 封装数据获取函数以利用缓存
@st.cache_data(ttl=3600)
def fetch_all_data(stock_code, start_date_str, end_date_str, tushare_token):
    """获取所有需要的数据，利用缓存避免重复请求"""
    data = {}
    try:
        # 在函数内部创建pro对象，避免缓存导致的认证问题
        pro = ts.pro_api(tushare_token)
        
        # 1. 基础行情
        df = pro.daily(ts_code=stock_code, start_date=start_date_str, end_date=end_date_str)
        if df is None or df.empty:
            return None
        df['trade_date'] = pd.to_datetime(df['trade_date'])
        df = df.sort_values('trade_date')
        
        # 计算均线
        df['MA5'] = df['close'].rolling(window=5).mean()
        df['MA10'] = df['close'].rolling(window=10).mean()
        df['MA20'] = df['close'].rolling(window=20).mean()
        # 计算BIAS指标
        df['BIAS5'] = (df['close'] - df['close'].rolling(window=5).mean()) / df['close'].rolling(window=5).mean() * 100
        df['BIAS6'] = (df['close'] - df['close'].rolling(window=6).mean()) / df['close'].rolling(window=6).mean() * 100
        df['BIAS12'] = (df['close'] - df['close'].rolling(window=12).mean()) / df['close'].rolling(window=12).mean() * 100
        df['BIAS24'] = (df['close'] - df['close'].rolling(window=24).mean()) / df['close'].rolling(window=24).mean() * 100
        # 计算RSI指标
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI14'] = 100 - (100 / (1 + rs))
        data['daily'] = df

        # 2. 资金流向
        data['flow'] = get_money_flow_analysis(pro, stock_code, start_date_str, end_date_str)

        # 3. 行业信息
        data['info'], data['industry_peers'] = get_industry_info(pro, stock_code)

        # 4. 最新每日指标
        latest_date_str = df['trade_date'].iloc[-1].strftime('%Y%m%d')
        data['daily_basic'] = get_daily_basic(pro, stock_code, latest_date_str)
        
        # 5. 历史估值
        data['valuation'] = get_historical_valuation(pro, stock_code, start_date_str, end_date_str)

        # 6. 新闻
        news_start_date = (pd.to_datetime(end_date_str) - timedelta(days=60)).strftime('%Y%m%d')
        data['news'] = get_stock_news(pro, stock_code, news_start_date, end_date_str)

        # 7. 研报
        data['report'] = get_report_data(pro, stock_code)
        
        # 8. 成长性
        data['growth'] = get_growth_data(pro, stock_code)

        return data
    except Exception as e:
        st.error(f"数据获取出错: {e}")
        return None

if st.button("开始全维检测", type="primary"):
    st.session_state.analysis_triggered = True
    st.session_state.current_stock = stock_code
    st.session_state.current_start_date = start_date_str
    st.session_state.current_end_date = end_date_str

if st.session_state.get('analysis_triggered', False):
    # 使用 session 中保存的参数，防止用户修改输入框但未点击按钮导致的不一致
    target_stock = st.session_state.get('current_stock', stock_code)
    target_start = st.session_state.get('current_start_date', start_date_str)
    target_end = st.session_state.get('current_end_date', end_date_str)

    with st.spinner('正在进行深度数据挖掘与分析...'):
        data_bundle = fetch_all_data(target_stock, target_start, target_end, st.session_state.tushare_token)
        
        if data_bundle is None:
            st.error(f"未找到股票 {target_stock} 的数据或获取失败。")
            # 不停止，允许用户重试
        else:
            # 解包数据
            df = data_bundle['daily']
            df_flow = data_bundle['flow']
            stock_info = data_bundle['info']
            df_industry_peers = data_bundle['industry_peers']
            df_daily_basic = data_bundle['daily_basic']
            df_valuation = data_bundle['valuation']
            news_df = data_bundle['news']
            df_report = data_bundle['report']
            df_growth = data_bundle['growth']

            # --- 页面布局：Tabs ---
            tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(["📊 核心行情 & 趋势", "💰 资金流向与博弈", "🏢 行业地位 & 基本面", "📰 舆情与情感分析", "📜 政策风向与解读", "📑 研报与机构评级", "🤖 智能策略回测", "🔄 批量回测与选股"])

            # === Tab 1: 核心行情 ===
            with tab1:
                st.subheader("股价走势与技术指标")
                
                # K线图
                fig = go.Figure()
                fig.add_trace(go.Candlestick(
                    x=df['trade_date'], open=df['open'], high=df['high'],
                    low=df['low'], close=df['close'], name='K线'
                ))
                fig.add_trace(go.Scatter(x=df['trade_date'], y=df['MA5'], mode='lines', name='MA5', line=dict(color='orange', width=1)))
                fig.add_trace(go.Scatter(x=df['trade_date'], y=df['MA10'], mode='lines', name='MA10', line=dict(color='blue', width=1)))
                fig.add_trace(go.Scatter(x=df['trade_date'], y=df['MA20'], mode='lines', name='MA20', line=dict(color='purple', width=1)))
                fig.update_layout(xaxis_rangeslider_visible=False, height=500, margin=dict(l=0, r=0, t=30, b=0))
                st.plotly_chart(fig, use_container_width=True)
                
                # 显示BIAS指标
                st.markdown("#### 📊 BIAS指标 (乖离率)")
                fig_bias = go.Figure()
                fig_bias.add_trace(go.Scatter(x=df['trade_date'], y=df['BIAS5'], mode='lines', name='BIAS5', line=dict(color='purple', width=1.5)))
                fig_bias.add_trace(go.Scatter(x=df['trade_date'], y=df['BIAS6'], mode='lines', name='BIAS6', line=dict(color='green', width=1.5)))
                fig_bias.add_trace(go.Scatter(x=df['trade_date'], y=df['BIAS12'], mode='lines', name='BIAS12', line=dict(color='red', width=1.5)))
                fig_bias.add_trace(go.Scatter(x=df['trade_date'], y=df['BIAS24'], mode='lines', name='BIAS24', line=dict(color='blue', width=1.5)))
                fig_bias.add_hline(y=0, line=dict(color='gray', width=1, dash='dash'), name='零线')
                fig_bias.update_layout(title='5日、6日、12日、24日乖离率', height=400, yaxis_title='BIAS值 (%)', margin=dict(l=0, r=0, t=30, b=0))
                st.plotly_chart(fig_bias, use_container_width=True)

                # 基础指标
                latest = df.iloc[-1]
                cols = st.columns(4)
                cols[0].metric("最新收盘", f"{latest['close']:.2f}", f"{latest['pct_chg']:.2f}%")
                cols[1].metric("成交量 (手)", f"{latest['vol']:.0f}")
                cols[2].metric("成交额 (千元)", f"{latest['amount']:.0f}")
                cols[3].metric("换手率 (若有)", f"{latest.get('turnover_rate', 'N/A')}")

            # === Tab 2: 资金流向 ===
            with tab2:
                st.subheader("资金博弈分析")
                if df_flow is not None:
                    # 合并价格数据用于相关性分析
                    df_merge = pd.merge(df, df_flow, on='trade_date', suffixes=('', '_flow'))
                    
                    # 1. 资金净流入趋势图
                    st.markdown("**近一年各类资金净流入趋势**")
                    fig_flow = go.Figure()
                    fig_flow.add_trace(go.Bar(x=df_flow['trade_date'], y=df_flow['buy_sm_vol'] - df_flow['sell_sm_vol'], name='散户净流入 (小单)', marker_color='green'))
                    fig_flow.add_trace(go.Bar(x=df_flow['trade_date'], y=df_flow['buy_md_vol'] - df_flow['sell_md_vol'], name='中户净流入 (中单)', marker_color='blue'))
                    fig_flow.add_trace(go.Bar(x=df_flow['trade_date'], y=df_flow['buy_lg_vol'] - df_flow['sell_lg_vol'], name='主力净流入 (大单)', marker_color='orange'))
                    fig_flow.add_trace(go.Bar(x=df_flow['trade_date'], y=df_flow['buy_elg_vol'] - df_flow['sell_elg_vol'], name='超大单净流入', marker_color='red'))
                    fig_flow.update_layout(barmode='relative', title='各类资金净流量 (手)', height=400)
                    st.plotly_chart(fig_flow, use_container_width=True)

                    # 2. 资金影响力分析 (相关性)
                    st.markdown("#### 🕵️ 谁在主导股价？ (历史资金-涨跌幅相关性)")
                    
                    # 计算净流量
                    df_merge['net_sm'] = df_merge['buy_sm_vol'] - df_merge['sell_sm_vol']
                    df_merge['net_md'] = df_merge['buy_md_vol'] - df_merge['sell_md_vol']
                    df_merge['net_lg'] = df_merge['buy_lg_vol'] - df_merge['sell_lg_vol']
                    df_merge['net_elg'] = df_merge['buy_elg_vol'] - df_merge['sell_elg_vol']
                    
                    correlations = {
                        "散户 (小单)": df_merge['pct_chg'].corr(df_merge['net_sm']),
                        "中户 (中单)": df_merge['pct_chg'].corr(df_merge['net_md']),
                        "主力 (大单)": df_merge['pct_chg'].corr(df_merge['net_lg']),
                        "超大资金 (超大单)": df_merge['pct_chg'].corr(df_merge['net_elg']),
                    }
                    
                    # 找出最大相关性
                    max_corr_type = max(correlations, key=correlations.get)
                    max_corr_val = correlations[max_corr_type]
                    
                    c1, c2 = st.columns([1, 1])
                    with c1:
                        st.dataframe(pd.DataFrame(list(correlations.items()), columns=['资金类型', '与涨跌幅相关系数']).sort_values('与涨跌幅相关系数', ascending=False), hide_index=True)
                    with c2:
                        st.info(f"💡 **分析结论**：历史数据显示，**{max_corr_type}** 的净流入与股价涨跌幅正相关性最高 (系数 {max_corr_val:.3f})。\n\n这意味着该类型资金的动向对股价影响最大，请重点关注。")

                else:
                    st.warning("暂无资金流向数据 (可能需要更高权限或该股票无数据)。")

            # === Tab 3: 行业与基本面 ===
            with tab3:
                st.subheader("行业地位与基本面概览")
                if stock_info is not None and df_daily_basic is not None and not df_daily_basic.empty:
                    basic_data = df_daily_basic.iloc[0]
                    
                    st.markdown(f"**所属行业**: {stock_info['industry']} | **上市日期**: {stock_info['list_date']}")
                    
                    # 基本面指标
                    m1, m2, m3, m4 = st.columns(4)
                    pe_value = f"{basic_data['pe']:.2f}" if pd.notna(basic_data['pe']) else "N/A"
                    pb_value = f"{basic_data['pb']:.2f}" if pd.notna(basic_data['pb']) else "N/A"
                    total_mv_value = f"{basic_data['total_mv']:.2f}" if pd.notna(basic_data['total_mv']) else "N/A"
                    circ_mv_value = f"{basic_data['circ_mv']:.2f}" if pd.notna(basic_data['circ_mv']) else "N/A"
                    m1.metric("市盈率 (PE)", pe_value)
                    m2.metric("市净率 (PB)", pb_value)
                    m3.metric("总市值 (万)", total_mv_value)
                    m4.metric("流通市值 (万)", circ_mv_value)
                    
                    st.divider()
                    
                    # 历史估值曲线 (PE/PB)
                    st.subheader("📉 历史估值走势 (PE & PB)")
                    if df_valuation is not None and not df_valuation.empty:
                        # PE Curve
                        fig_pe = px.line(df_valuation, x='trade_date', y='pe', title=f'{stock_code} 历史市盈率 (PE) 走势')
                        fig_pe.update_traces(line_color='purple')
                        fig_pe.update_layout(height=350, yaxis_title="PE (倍)")
                        st.plotly_chart(fig_pe, use_container_width=True)
                        
                        # PB Curve
                        fig_pb = px.line(df_valuation, x='trade_date', y='pb', title=f'{stock_code} 历史市净率 (PB) 走势')
                        fig_pb.update_traces(line_color='green')
                        fig_pb.update_layout(height=350, yaxis_title="PB (倍)")
                        st.plotly_chart(fig_pb, use_container_width=True)
                        
                        # 估值分位提示 (简单计算)
                        curr_pe = basic_data['pe']
                        pe_min, pe_max = df_valuation['pe'].min(), df_valuation['pe'].max()
                        
                        # 处理None值
                        if curr_pe is not None and pe_min is not None and pe_max is not None:
                            pe_percentile = (curr_pe - pe_min) / (pe_max - pe_min) * 100 if pe_max != pe_min else 0
                            pe_str = f"{curr_pe:.2f}"
                            percentile_str = f"{pe_percentile:.1f}"
                        else:
                            pe_str = "N/A"
                            percentile_str = "N/A"
                        
                        st.info(f"💡 **估值点评**: 当前 PE 为 {pe_str}，处于近一年 {percentile_str}% 分位点（0%为最低，100%为最高）。")
                    else:
                        st.warning("暂无历史估值数据。")

                    st.divider()
                    st.subheader("💎 估值与成长匹配度 (PEG模型)")
                    st.markdown("> **PEG = 市盈率 / 净利润增速**。 彼得·林奇认为：PEG < 1 表示低估，PEG > 1 表示高估。高PE如果伴随高增长，PEG可能仍较低，值得投资。")

                    df_growth = get_growth_data(pro, stock_code)
                    if df_growth is not None and not df_growth.empty:
                        # 取最新一期财报数据
                        latest_growth = df_growth.iloc[-1]
                        g_rate = latest_growth['netprofit_yoy'] # 累计归母净利润同比增长率
                        q_g_rate = latest_growth['q_netprofit_yoy'] # 单季度同比增长率
                        
                        pe_ttm = basic_data['pe'] # 使用当前PE (严谨应为PE-TTM，此处近似)
                        
                        # 计算 PEG
                        if pe_ttm is not None and g_rate is not None and g_rate > 0:
                            peg = pe_ttm / g_rate
                        else:
                            peg = None # 无意义或数据缺失

                        # 1. 指标展示
                        c1, c2, c3 = st.columns(3)
                        
                        # 处理PE的None值
                        pe_display = f"{pe_ttm:.2f}" if pe_ttm is not None else "N/A"
                        c1.metric("当前 PE", pe_display)
                        
                        # 处理g_rate的None值
                        g_rate_display = f"{g_rate:.2f}%" if g_rate is not None else "N/A"
                        q_g_rate_display = f"{q_g_rate:.2f}%" if q_g_rate is not None else "N/A"
                        c2.metric("净利润增速 (YoY)", g_rate_display, delta=f"单季: {q_g_rate_display}")
                        
                        # 处理PEG的None值
                        if peg is not None:
                            peg_display = f"{peg:.2f}"
                        elif pe_ttm is None or g_rate is None:
                            peg_display = "N/A (数据缺失)"
                        else:
                            peg_display = "N/A (负增长)"
                        c3.metric("PEG 指标", peg_display)

                        # 2. 结论判定
                        if peg is not None:
                            if peg < 0.8:
                                st.success(f"🚀 **极具性价比 (PEG < 0.8)**: 当前高增长足以支撑估值，可能是被低估的成长股。")
                            elif 0.8 <= peg <= 1.2:
                                st.info(f"⚖️ **估值合理 (0.8 - 1.2)**: 股价反映了其成长性，定价公允。")
                            elif 1.2 < peg <= 2.0:
                                st.warning(f"⚠️ **略有高估 (1.2 - 2.0)**: 需要更高的未来增速来消化当前估值。")
                            else:
                                st.error(f"💸 **显著高估/泡沫 (PEG > 2.0)**: 除非有爆发性预期，否则透支严重。")
                        else:
                            st.warning("📉 **业绩下滑**: 净利润负增长，PEG失效。需警惕基本面恶化风险。")

                        # 3. 成长趋势图
                        st.markdown("#### 📊 近期业绩增速趋势")
                        fig_g = px.bar(df_growth, x='end_date', y=['netprofit_yoy', 'q_netprofit_yoy'], 
                                     barmode='group', title='归母净利润同比增速 (%)')
                        fig_g.update_layout(height=300, xaxis_title="财报日期", yaxis_title="增速 (%)")
                        # 重命名图例
                        new_names = {'netprofit_yoy': '累计增速', 'q_netprofit_yoy': '单季增速'}
                        fig_g.for_each_trace(lambda t: t.update(name = new_names[t.name]))
                        
                        st.plotly_chart(fig_g, use_container_width=True)

                    else:
                        st.warning("无法获取财务成长性数据。")

                    st.divider()
                    st.markdown("#### 行业内对比 (示例)")
                    st.caption("注：此处仅展示简单的行业PE对比，完整行业排行需拉取全行业数据，耗时较长，暂展示当前个股数据。")
                    # 实际生产中这里应该拉取同行业所有股票的 daily_basic 并排序，但考虑到速度和流量限制，这里做简化提示
                    
                else:
                    st.warning("无法获取基本面或行业数据。")

            # === Tab 4: 舆情与情感 ===
            with tab4:
                st.subheader("📰 新闻舆情与情绪指数")
                
                if news_df is not None and not news_df.empty:
                    # 简单过滤：标题包含股票名或代码（非严谨，仅作演示）
                    stock_name = stock_info['name'] if stock_info is not None else ""
                    relevant_news = news_df[news_df['title'].str.contains(stock_name) | news_df['content'].str.contains(stock_name)]
                    
                    if relevant_news.empty:
                            # 如果没有特定新闻，展示大盘/宏观新闻的前几条
                        st.info(f"近30天未找到包含 '{stock_name}' 的专属新闻，以下展示市场热门资讯供参考：")
                        display_news = news_df.head(10)
                    else:
                        st.success(f"找到 {len(relevant_news)} 条相关新闻/舆情：")
                        display_news = relevant_news
                    
                    # 计算情绪指数
                    sentiments = []
                    for txt in display_news['title']:
                        sentiments.append(get_sentiment_score(txt))
                    
                    avg_sentiment = sum(sentiments) / len(sentiments) if sentiments else 0.5
                    
                    # 情绪仪表盘
                    st.markdown("#### 🌡️ 当前舆情情绪指数")
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = avg_sentiment * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "情绪指数 (0-100)"},
                        gauge = {
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 40], 'color': "lightgray"},
                                {'range': [40, 60], 'color': "gray"},
                                {'range': [60, 100], 'color': "lightblue"}],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 50}}))
                    fig_gauge.update_layout(height=300)
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    if avg_sentiment > 0.6:
                        st.caption("当前情绪偏向 **积极/乐观** 😊")
                    elif avg_sentiment < 0.4:
                        st.caption("当前情绪偏向 **消极/悲观** 😟")
                    else:
                        st.caption("当前情绪 **中性/平稳** 😐")

                    # 展示新闻列表
                    st.markdown("#### 最新资讯列表")
                    for idx, row in display_news.iterrows():
                        with st.expander(f"{row['datetime']} - {row['title']}"):
                            st.write(row['content'])
                            st.caption(f"来源: {row['channels']}")
                else:
                    st.info("暂无近期新闻数据 (可能是网络或权限问题)。")

            # === Tab 5: 政策风向 ===
            with tab5:
                st.subheader("📜 宏观政策与行业导向")
                st.markdown("基于近期新闻数据，筛选与 **宏观政策** 及 **本行业** 相关的政策动态。")
                
                if news_df is not None and not news_df.empty:
                    # 1. 定义关键词
                    macro_keywords = ['党中央', '国务院', '发改委', '央行', '证监会', '财政部', '政策', '规划', '指导意见', '十四五', '降准', '降息']
                    industry_name = stock_info['industry'] if stock_info is not None else ""
                    
                    # 2. 筛选宏观政策
                    macro_news = news_df[news_df['title'].str.contains('|'.join(macro_keywords)) | news_df['content'].str.contains('|'.join(macro_keywords))]
                    
                    # 3. 筛选行业政策
                    industry_news = pd.DataFrame()
                    if industry_name:
                        industry_news = news_df[news_df['title'].str.contains(industry_name) & (news_df['title'].str.contains('政策') | news_df['title'].str.contains('规划') | news_df['title'].str.contains('支持'))]

                    col_p1, col_p2 = st.columns(2)
                    
                    with col_p1:
                        st.markdown(f"#### 🏛️ 宏观政策动态 (近30天 {len(macro_news)} 条)")
                        if not macro_news.empty:
                            for idx, row in macro_news.head(10).iterrows():
                                # 简单情感分析
                                s_score = get_sentiment_score(row['title'])
                                icon = "🟢" if s_score > 0.6 else ("🔴" if s_score < 0.4 else "⚪")
                                st.markdown(f"{icon} **{row['datetime'][5:16]}**: {row['title']}")
                        else:
                            st.info("近期未检测到显著宏观政策新闻。")

                    with col_p2:
                        st.markdown(f"#### 🏭 行业政策 ({industry_name})")
                        if not industry_news.empty:
                            for idx, row in industry_news.head(10).iterrows():
                                s_score = get_sentiment_score(row['title'])
                                icon = "🟢" if s_score > 0.6 else ("🔴" if s_score < 0.4 else "⚪")
                                st.markdown(f"{icon} **{row['datetime'][5:16]}**: {row['title']}")
                        else:
                            st.info(f"近期未检测到 '{industry_name}' 相关的显著行业政策。")
                            if industry_name:
                                st.caption("建议关注更长周期的行业规划或发改委专项文件。")
                    
                    st.divider()
                    st.caption("注：🟢 代表偏利好/积极，🔴 代表偏利空/监管/消极，⚪ 代表中性。分析基于 NLP 情感计算，仅供参考。")
                
                else:
                    st.warning("无法获取新闻数据进行政策分析。")

            # === Tab 6: 研报与机构评级 ===
            with tab6:
                st.subheader("📑 机构研报与评级预测")
                st.markdown("汇总近期券商发布的研报及目标价预测。")
                
                if df_report is not None and not df_report.empty:
                    # 1. 评级分布统计
                    st.markdown("#### 📊 机构评级分布")
                    if 'rate' in df_report.columns:
                        rate_counts = df_report['rate'].value_counts()
                        fig_rate = px.pie(values=rate_counts.values, names=rate_counts.index, title='近期机构评级占比')
                        fig_rate.update_layout(height=350)
                        st.plotly_chart(fig_rate, use_container_width=True)
                    
                    # 2. 目标价预测
                    st.markdown("#### 🎯 目标价预测 (部分研报)")
                    # 筛选出有目标价的研报
                    df_target = df_report.dropna(subset=['price_max', 'price_min'])
                    if not df_target.empty:
                        # 简单清洗，确保数值型
                        df_target = df_target[df_target['price_max'] > 0]
                        if not df_target.empty:
                            fig_target = go.Figure()
                            # 当前价参考线
                            current_price = df.iloc[-1]['close']
                            fig_target.add_hline(y=current_price, line_dash="dash", line_color="red", annotation_text=f"当前价: {current_price}")
                            
                            fig_target.add_trace(go.Scatter(
                                x=df_target['report_date'], 
                                y=df_target['price_max'],
                                mode='markers',
                                name='最高目标价',
                                marker=dict(color='green', size=10)
                            ))
                            fig_target.add_trace(go.Scatter(
                                x=df_target['report_date'], 
                                y=df_target['price_min'],
                                mode='markers',
                                name='最低目标价',
                                marker=dict(color='orange', size=8)
                            ))
                            
                            fig_target.update_layout(title="近期研报目标价预测", xaxis_title="发布日期", yaxis_title="价格 (元)", height=400)
                            st.plotly_chart(fig_target, use_container_width=True)
                        else:
                            st.info("近期研报未提供具体目标价预测。")
                    else:
                        st.info("近期研报未包含目标价区间数据。")

                    # 3. 研报列表
                    st.markdown("#### 📄 最新研报列表")
                    display_cols = ['report_date', 'org_name', 'author_name', 'report_title', 'rate']
                    # 确保列存在
                    valid_cols = [c for c in display_cols if c in df_report.columns]
                    st.dataframe(df_report[valid_cols].head(20), use_container_width=True)
                    
                else:
                    st.warning("暂无近期研报数据 (可能是权限限制或该股近期无研报)。")

            # === Tab 7: 智能策略回测 ===
            with tab7:
                st.subheader("🤖 AI 策略回测实验室 (DeepSeek 驱动)")
                st.markdown("描述您的交易策略，AI 将自动编写代码并进行历史回测。")
                
                # 1. 策略描述输入
                strategy_input = st.text_area("💬 描述您的策略 (支持复杂逻辑)", 
                                            value="当5日均线上穿20日均线，且RSI小于70时买入；5日均线下穿20日均线时卖出。", 
                                            height=80)
                
                c1, c2 = st.columns(2)
                initial_capital = c1.number_input("初始资金", value=100000, step=10000)
                use_ai = c2.checkbox("启用 DeepSeek 深度生成", value=True, help="需要输入 API Key")

                if st.button("🚀 开始 AI 回测"):
                    strategy_code = None
                    engine_df = df.copy()

                    # A. AI 生成模式
                    if use_ai:
                        if not st.session_state.deepseek_key:
                            st.error("❌ 请先在左侧侧边栏输入 DeepSeek API Key")
                        else:
                            with st.spinner("🤖 DeepSeek 正在思考并编写策略代码..."):
                                # 重新组织 try-except 块，确保结构正确
                                try:
                                    # 创建 OpenAI 客户端
                                    client = OpenAI(
                                        api_key=st.session_state.deepseek_key, 
                                        base_url="https://api.deepseek.com"
                                    )
                                    
                                    # 构建提示词
                                    prompt = f"""
                                    你是一个量化交易策略生成器。请将用户的自然语言策略翻译成 Python 代码。
                                    
                                    用户策略: "{strategy_input}"
                                    
                                    数据说明:
                                    - 变量 `curr` 是当前行数据 (Series)
                                    - 变量 `prev` 是上一行数据 (Series)
                                    - 变量 `history` 是截止到当前的 DataFrame
                                    - 数据列包括: open, high, low, close, vol, amount
                                    - 你可以在代码中计算指标，例如 'MA5', 'MA20', 'RSI' 等。
                                    
                                    要求:
                                    1. 返回一个名为 `strategy(curr, prev, history)` 的函数。
                                    2. 函数返回 1 (买入), -1 (卖出), 0 (持有)。
                                    3. 如果需要计算技术指标（如 MA, RSI, MACD），请在函数内部或辅助函数中计算，但尽量复用 DataFrame 列。
                                    4. **重要**: 如果策略需要用到 MA5, MA20 等指标，请在生成的代码注释中说明需要预先计算哪些列。
                                    5. 仅返回 Python 代码块，不要Markdown格式，不要解释。
                                    
                                    示例输出:
                                    def strategy(curr, prev, history):
                                        if curr['MA5'] > curr['MA20'] and prev['MA5'] <= prev['MA20']:
                                            return 1
                                        elif curr['MA5'] < curr['MA20'] and prev['MA5'] >= prev['MA20']:
                                            return -1
                                        return 0
                                    """
                                    
                                    # 调用 DeepSeek API
                                    response = client.chat.completions.create(
                                        model="deepseek-chat",
                                        messages=[{"role": "user", "content": prompt}],
                                        stream=False
                                    )
                                    
                                    # 获取生成的代码
                                    ai_code = response.choices[0].message.content
                                    
                                    # 清洗代码
                                    ai_code = ai_code.replace("```python", "").replace("```", "").strip()
                                    st.code(ai_code, language='python')
                                    st.caption("AI 生成的策略代码")
                                    
                                    # 动态预计算指标
                                    for w in [5, 10, 20, 30, 60, 120, 250]:
                                        ma_col = f'MA{w}'
                                        if ma_col in ai_code or str(w) in strategy_input:
                                            engine_df[ma_col] = engine_df['close'].rolling(window=w).mean()
                                    
                                    # 动态预计算BIAS指标
                                    for w in [5, 6, 10, 12, 20, 24, 30, 60]:
                                        bias_col = f'BIAS{w}'
                                        if bias_col in ai_code or f'BIAS{w}' in strategy_input:
                                            engine_df[bias_col] = (engine_df['close'] - engine_df['close'].rolling(window=w).mean()) / engine_df['close'].rolling(window=w).mean() * 100
                                    
                                    # 计算 RSI 指标（同时支持 RSI 和 RSI_14 命名）
                                    if 'RSI' in ai_code or 'RSI' in strategy_input.upper():
                                        delta = engine_df['close'].diff()
                                        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                                        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                                        rs = gain / loss
                                        rsi_value = 100 - (100 / (1 + rs))
                                        engine_df['RSI'] = rsi_value
                                        engine_df['RSI_14'] = rsi_value

                                    # 填充缺失值
                                    engine_df.fillna(method='bfill', inplace=True)
                                    
                                    # 动态执行代码
                                    local_scope = {}
                                    exec(ai_code, globals(), local_scope)
                                    strategy_func = local_scope.get('strategy')
                                    
                                    if not strategy_func:
                                        st.error("AI 未生成有效的 strategy 函数。")
                                        st.stop()
                                except Exception as e:
                                    error_msg = str(e)
                                    if "Authentication Fails" in error_msg or "invalid_request_error" in error_msg:
                                        st.error(f"❌ DeepSeek API Key 认证失败: 请检查您的 API Key 是否正确")
                                        st.info("提示: 请确保您在 DeepSeek 官网 (api.deepseek.com) 获取了有效的 API Key，并且没有过期")
                                    else:
                                        st.error(f"AI 生成或执行失败: {e}")
                                    st.stop()
                    
                    # B. 规则匹配模式 (无 Key 或未勾选)
                    else:
                        if use_ai:
                            st.warning("⚠️ 未检测到 DeepSeek API Key，已自动降级为关键词匹配模式。")
                        
                        # 简单解析逻辑 (伪AI)
                        s_ma_short = 5
                        s_ma_long = 20
                        if "5日" in strategy_input: s_ma_short = 5
                        if "10日" in strategy_input: s_ma_short = 10 if "5日" not in strategy_input else 5
                        if "20日" in strategy_input: s_ma_long = 20
                        if "30日" in strategy_input: s_ma_long = 30
                        if "60日" in strategy_input: s_ma_long = 60
                        
                        engine_df[f'MA{s_ma_short}'] = engine_df['close'].rolling(window=s_ma_short).mean()
                        engine_df[f'MA{s_ma_long}'] = engine_df['close'].rolling(window=s_ma_long).mean()
                        engine_df.fillna(method='bfill', inplace=True)
                        
                        strategy_func = ma_cross_strategy(s_ma_short, s_ma_long)
                        st.info(f"使用默认双均线策略: MA{s_ma_short} x MA{s_ma_long}")

                    # 运行回测
                    engine = BacktestEngine(engine_df, initial_capital=initial_capital)
                    equity_df = engine.run_strategy(strategy_func)
                    metrics = engine.get_metrics()
                    
                    if metrics:
                        # 展示结果
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("最终权益", f"{metrics['final_equity']:.2f}")
                        
                        ret_color = "normal"
                        if metrics['total_return'] > 0: ret_color = "off" # Streamlit metric delta handles color
                        m2.metric("总收益率", f"{metrics['total_return']*100:.2f}%", delta_color=ret_color)
                        
                        m3.metric("最大回撤", f"{metrics['max_drawdown']*100:.2f}%")
                        m4.metric("胜率", f"{metrics['win_rate']*100:.2f}%", f"交易次数: {metrics['trade_count']}")
                        
                        # 绘制权益曲线
                        st.subheader("📈 账户权益曲线")
                        fig_eq = px.line(equity_df, x='date', y='equity', title='资金曲线')
                        fig_eq.update_traces(line_color='red')
                        st.plotly_chart(fig_eq, use_container_width=True)
                        
                        # 交易信号标记
                        st.subheader("🔍 买卖信号复盘")
                        fig_trade = go.Figure()
                        fig_trade.add_trace(go.Scatter(x=engine_df['trade_date'], y=engine_df['close'], name='股价', line=dict(color='gray', width=1)))
                        
                        # 尝试绘制均线 (如果有)
                        for col in engine_df.columns:
                            if col.startswith('MA'):
                                fig_trade.add_trace(go.Scatter(x=engine_df['trade_date'], y=engine_df[col], name=col, line=dict(width=1)))

                        # 标记买卖点
                        buys = [p for p in engine.positions if p['type'] == 'buy']
                        sells = [p for p in engine.positions if p['type'] == 'sell']
                        
                        if buys:
                            fig_trade.add_trace(go.Scatter(
                                x=[p['date'] for p in buys], 
                                y=[p['price'] for p in buys],
                                mode='markers', name='买入', marker=dict(symbol='triangle-up', size=12, color='red')
                            ))
                        if sells:
                            fig_trade.add_trace(go.Scatter(
                                x=[p['date'] for p in sells], 
                                y=[p['price'] for p in sells],
                                mode='markers', name='卖出', marker=dict(symbol='triangle-down', size=12, color='green')
                            ))
                            
                        fig_trade.update_layout(height=500, title="K线与买卖点标记")
                        st.plotly_chart(fig_trade, use_container_width=True)
                        
                        # 新增：详细交易记录
                        st.subheader("📋 详细交易流水")
                        # 使用流水账模式，明确每一笔是买入还是卖出
                        trans_log = engine.get_transaction_log()
                        
                        if not trans_log.empty:
                            display_log = trans_log.copy()
                            display_log['日期'] = display_log['日期'].dt.strftime('%Y-%m-%d')
                            display_log['价格'] = display_log['价格'].map('{:.2f}'.format)
                            display_log['成交金额'] = display_log['成交金额'].map('{:.2f}'.format)
                            display_log['佣金'] = display_log['佣金'].map('{:.2f}'.format)
                            
                            # 格式化单笔盈亏：0显示为-，非0显示带符号数值
                            display_log['单笔盈亏'] = display_log['单笔盈亏'].apply(lambda x: f"{x:+.2f}" if abs(x) > 0.001 else "-")
                            
                            display_log['账户余额'] = display_log['账户余额'].map('{:.2f}'.format)

                            # 使用 st.dataframe 并利用 pandas styler 或 column_config 进行高亮
                            # 简单起见，我们直接展示，操作栏已经很明确
                            st.dataframe(
                                display_log,
                                use_container_width=True,
                                hide_index=True,
                                column_config={
                                    "操作": st.column_config.TextColumn(
                                        "操作类型",
                                        help="买入 或 卖出",
                                        validate="^(买入|卖出)$"
                                    ),
                                    "单笔盈亏": st.column_config.TextColumn(
                                        "单笔盈亏",
                                        help="卖出时的已实现盈亏（扣除佣金）"
                                    )
                                }
                            )
                        else:
                            st.info("无交易记录。")

                        # 获取所属行业信息
                        industry = "未知"
                        try:
                            df_basic = pro.stock_basic(ts_code=stock_code, fields='industry')
                            if df_basic is not None and not df_basic.empty:
                                industry = df_basic.iloc[0]['industry']
                            else:
                                # 尝试从akshare获取
                                symbol = stock_code.split('.')[0]
                                df_ak_info = ak.stock_individual_info_em(symbol=symbol)
                                if df_ak_info is not None:
                                    industry_row = df_ak_info[df_ak_info['item'] == '行业']
                                    if not industry_row.empty:
                                        industry = industry_row['value'].values[0]
                        except:
                            pass
                        
                        # 获取股票名称
                        stock_name = "未知"
                        try:
                            df_basic = pro.stock_basic(ts_code=stock_code, fields='name')
                            if df_basic is not None and not df_basic.empty:
                                stock_name = df_basic.iloc[0]['name']
                        except:
                            pass
                        
                        # 保存策略历史
                        record = {
                            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            "stock_code": stock_code,
                            "stock_name": stock_name,
                            "industry": industry,
                            "strategy_desc": strategy_input[:50] + "..." if len(strategy_input) > 50 else strategy_input,
                            "total_return": metrics['total_return'],
                            "max_drawdown": metrics['max_drawdown'],
                            "win_rate": metrics['win_rate'],
                            "trade_count": metrics['trade_count']
                        }
                        save_strategy_history(record)
                        st.success("✅ 策略回测记录已保存！")

                    else:
                        st.warning("回测未产生交易或数据不足。")


                # --- 策略历史汇总 ---
                st.divider()
                st.subheader("📜 策略回测历史")
                history = load_strategy_history()
                if history:
                    hist_df = pd.DataFrame(history)
                    # 格式化显示
                    hist_df['total_return'] = hist_df['total_return'].apply(lambda x: f"{x*100:.2f}%")
                    hist_df['max_drawdown'] = hist_df['max_drawdown'].apply(lambda x: f"{x*100:.2f}%")
                    hist_df['win_rate'] = hist_df['win_rate'].apply(lambda x: f"{x*100:.2f}%")
                    
                        # 确保历史记录中包含industry字段
                    if 'industry' not in hist_df.columns:
                        hist_df['industry'] = '未知'
                    
                    # 确保历史记录中包含stock_name字段
                    if 'stock_name' not in hist_df.columns:
                        hist_df['stock_name'] = '未知'
                    
                    st.dataframe(
                        hist_df[['timestamp', 'stock_code', 'stock_name', 'industry', 'strategy_desc', 'total_return', 'max_drawdown', 'win_rate', 'trade_count']],
                        column_config={
                            "timestamp": "回测时间",
                            "stock_code": "股票代码",
                            "stock_name": "股票名称",
                            "industry": "所属行业",
                            "strategy_desc": "策略描述",
                            "total_return": "总收益率",
                            "max_drawdown": "最大回撤",
                            "win_rate": "胜率",
                            "trade_count": "交易次数"
                        },
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("暂无回测记录。运行一次回测后将在此处显示记录。")


            with tab8:
                st.subheader("🔄 批量回测与选股")
                st.markdown("基于给定策略，批量回测股票池中的股票并筛选出可买入的标的。")
                
                # --- 策略输入 ---                
                strategy_input = st.text_area("💬 描述您的交易策略", 
                                            value="当5日均线上穿20日均线，且RSI小于70时买入；5日均线下穿20日均线时卖出。", 
                                            height=80, 
                                            key="batch_strategy_input")
                
                # --- 回测参数设置 ---                
                c1, c2, c3 = st.columns(3)
                initial_capital = c1.number_input("初始资金", value=100000, step=10000, key="batch_initial_capital")
                use_ai = c2.checkbox("启用 DeepSeek 深度生成", value=True, help="需要输入 API Key", key="batch_use_ai")
                max_stocks = c3.number_input("最大回测股票数", value=20, min_value=1, max_value=100, step=1, key="batch_max_stocks")
                
                # --- 股票池显示 ---                
                stock_pool = load_stock_pool()
                if stock_pool:
                    st.markdown(f"#### 📋 当前股票池 ({len(stock_pool)} 只)")
                    pool_df = pd.DataFrame([{"code": k, "name": v["name"], "last_viewed": v.get("last_viewed", "N/A")} for k, v in stock_pool.items()])
                    st.dataframe(pool_df, use_container_width=True, hide_index=True)
                else:
                    st.warning("⚠️ 股票池为空，请先在其他标签页添加股票到股票池。")
                
                # --- 批量回测执行 ---                
                if st.button("🚀 开始批量回测"):
                    if not stock_pool:
                        st.error("❌ 股票池为空，请先添加股票")
                    elif use_ai and not st.session_state.deepseek_key:
                        st.error("❌ 请先在左侧侧边栏输入 DeepSeek API Key")
                    else:
                        with st.spinner(f"🤖 正在批量回测 {min(len(stock_pool), max_stocks)} 只股票..."):
                            try:
                                # 加载股票池并限制数量
                                stock_list = list(stock_pool.items())[:max_stocks]
                                results = []
                                buy_signals = []
                                
                                for stock_code, stock_info in stock_list:
                                    st.markdown(f"\n📊 正在处理: {stock_info['name']} ({stock_code})")
                                    
                                    # 获取股票历史数据
                                    try:
                                        # 使用最近一年的数据
                                        end_date = datetime.now()
                                        start_date = end_date - timedelta(days=365)
                                        start_date_str = start_date.strftime('%Y%m%d')
                                        end_date_str = end_date.strftime('%Y%m%d')
                                        
                                        # 获取数据
                                        data_bundle = fetch_all_data(stock_code, start_date_str, end_date_str, st.session_state.tushare_token)
                                        if data_bundle is None:
                                            st.warning(f"⚠️ 无法获取 {stock_code} 的数据，跳过")
                                            continue
                                        
                                        df = data_bundle['daily']
                                        if df.empty:
                                            st.warning(f"⚠️ {stock_code} 数据为空，跳过")
                                            continue
                                        
                                        # 计算必要的技术指标
                                        engine_df = df.copy()
                                        engine_df = engine_df.sort_values('trade_date')
                                        
                                        # 计算MA
                                        if 'MA5' not in engine_df.columns:
                                            engine_df['MA5'] = engine_df['close'].rolling(window=5).mean()
                                        if 'MA10' not in engine_df.columns:
                                            engine_df['MA10'] = engine_df['close'].rolling(window=10).mean()
                                        if 'MA20' not in engine_df.columns:
                                            engine_df['MA20'] = engine_df['close'].rolling(window=20).mean()
                                        if 'MA30' not in engine_df.columns:
                                            engine_df['MA30'] = engine_df['close'].rolling(window=30).mean()
                                        
                                        # 计算RSI
                                        if 'RSI' not in engine_df.columns or 'RSI_14' not in engine_df.columns:
                                            delta = engine_df['close'].diff()
                                            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                                            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                                            rs = gain / loss
                                            rsi_value = 100 - (100 / (1 + rs))
                                            engine_df['RSI'] = rsi_value
                                            engine_df['RSI_14'] = rsi_value
                                        
                                        # 计算MACD
                                        if 'MACD' not in engine_df.columns:
                                            exp1 = engine_df['close'].ewm(span=12, adjust=False).mean()
                                            exp2 = engine_df['close'].ewm(span=26, adjust=False).mean()
                                            macd = exp1 - exp2
                                            signal = macd.ewm(span=9, adjust=False).mean()
                                            engine_df['MACD'] = macd
                                            engine_df['MACD_signal'] = signal
                                            engine_df['MACD_hist'] = macd - signal
                                        
                                        # 生成策略函数
                                        strategy_func = None
                                        if use_ai:
                                            # 使用DeepSeek生成策略代码
                                            client = OpenAI(
                                                api_key=st.session_state.deepseek_key, 
                                                base_url="https://api.deepseek.com"
                                            )
                                            
                                            prompt = f"""
                                            你是一个量化交易策略生成器。请将用户的自然语言策略翻译成 Python 代码。
                                            
                                            用户策略: "{strategy_input}"
                                            
                                            数据说明:
                                            - 变量 `curr` 是当前行数据 (Series)
                                            - 变量 `prev` 是上一行数据 (Series)
                                            - 变量 `history` 是截止到当前的 DataFrame
                                            - 数据列包括: open, high, low, close, vol, amount, MA5, MA10, MA20, MA30, RSI, RSI_14, MACD, MACD_signal, MACD_hist
                                            
                                            要求:
                                            1. 返回一个名为 `strategy(curr, prev, history)` 的函数。
                                            2. 函数返回 1 (买入), -1 (卖出), 0 (持有)。
                                            3. 仅返回 Python 代码块，不要Markdown格式，不要解释。
                                            4. 代码必须简洁，直接使用数据列中的指标。
                                            
                                            示例输出:
                                            def strategy(curr, prev, history):
                                                if curr['MA5'] > curr['MA20'] and prev['MA5'] <= prev['MA20']:
                                                    return 1
                                                elif curr['MA5'] < curr['MA20'] and prev['MA5'] >= prev['MA20']:
                                                    return -1
                                                return 0
                                            """
                                            
                                            response = client.chat.completions.create(
                                                model="deepseek-chat",
                                                messages=[{"role": "user", "content": prompt}],
                                                temperature=0.1
                                            )
                                            
                                            strategy_code = response.choices[0].message.content.strip()
                                            # 提取函数部分
                                            if "def strategy(" in strategy_code:
                                                # 执行代码以定义策略函数
                                                exec(strategy_code, globals())
                                                strategy_func = globals().get('strategy')
                                            else:
                                                st.error(f"❌ 无法解析 {stock_code} 的策略代码")
                                                continue
                                        else:
                                            # 使用简单的均线交叉策略作为默认
                                            def strategy(curr, prev, history):
                                                if curr['MA5'] > curr['MA20'] and prev['MA5'] <= prev['MA20']:
                                                    return 1
                                                elif curr['MA5'] < curr['MA20'] and prev['MA5'] >= prev['MA20']:
                                                    return -1
                                                return 0
                                            strategy_func = strategy
                                        
                                        if not strategy_func:
                                            st.error(f"❌ 无法生成 {stock_code} 的策略函数")
                                            continue
                                        
                                        # 运行回测
                                        engine = BacktestEngine(engine_df, initial_capital)
                                        equity_df = engine.run_strategy(strategy_func)
                                        
                                        if equity_df is not None and not equity_df.empty:
                                            # 计算回测指标
                                            total_return = (equity_df['equity'].iloc[-1] / initial_capital) - 1
                                            max_drawdown = engine.calculate_max_drawdown()
                                            trade_count = len(engine.positions) // 2  # 每2个positions为一次完整交易
                                            
                                            # 检查最后一个信号是否为买入信号
                                            last_signal = 0
                                            if len(engine.positions) > 0:
                                                last_trade = engine.positions[-1]
                                                if last_trade['type'] == 'buy':
                                                    last_signal = 1
                                                elif last_trade['type'] == 'sell':
                                                    last_signal = -1
                                            
                                            # 保存结果
                                            results.append({
                                                "code": stock_code,
                                                "name": stock_info['name'],
                                                "total_return": total_return,
                                                "max_drawdown": max_drawdown,
                                                "trade_count": trade_count,
                                                "last_signal": last_signal
                                            })
                                            
                                            # 筛选可买入的股票
                                            if last_signal == 1:
                                                buy_signals.append({
                                                    "code": stock_code,
                                                    "name": stock_info['name'],
                                                    "total_return": total_return,
                                                    "max_drawdown": max_drawdown
                                                })
                                            
                                        else:
                                            st.warning(f"⚠️ {stock_code} 回测无结果")
                                            
                                    except Exception as e:
                                        st.error(f"❌ 处理 {stock_code} 时出错: {str(e)}")
                                        continue
                                
                                # --- 回测结果展示 ---                
                                if results:
                                    st.markdown("\n" + "="*80)
                                    st.subheader("📊 批量回测结果")
                                    
                                    # 结果表格
                                    results_df = pd.DataFrame(results)
                                    results_df['total_return'] = results_df['total_return'].apply(lambda x: f"{x*100:.2f}%")
                                    results_df['max_drawdown'] = results_df['max_drawdown'].apply(lambda x: f"{x*100:.2f}%")
                                    results_df['last_signal'] = results_df['last_signal'].map({1: "买入", -1: "卖出", 0: "持有"})
                                    
                                    st.dataframe(
                                        results_df[['code', 'name', 'total_return', 'max_drawdown', 'trade_count', 'last_signal']],
                                        use_container_width=True,
                                        hide_index=True
                                    )
                                    
                                    # --- 可买入股票筛选 ---                
                                    if buy_signals:
                                        st.markdown("\n" + "="*80)
                                        st.subheader("✅ 可买入股票 (基于策略信号)")
                                        
                                        buy_df = pd.DataFrame(buy_signals)
                                        buy_df['total_return'] = buy_df['total_return'].apply(lambda x: f"{x*100:.2f}%")
                                        buy_df['max_drawdown'] = buy_df['max_drawdown'].apply(lambda x: f"{x*100:.2f}%")
                                        
                                        # 按收益率排序
                                        buy_df['return_num'] = buy_df['total_return'].apply(lambda x: float(x.replace('%', '')))
                                        buy_df = buy_df.sort_values('return_num', ascending=False).drop('return_num', axis=1)
                                        
                                        st.dataframe(
                                            buy_df[['code', 'name', 'total_return', 'max_drawdown']],
                                            use_container_width=True,
                                            hide_index=True
                                        )
                                        
                                        st.success(f"🎉 共筛选出 {len(buy_signals)} 只可买入股票！")
                                    else:
                                        st.info("📭 暂无符合买入条件的股票。")
                                else:
                                    st.error("❌ 批量回测未产生任何结果。")
                                
                            except Exception as e:
                                st.error(f"❌ 批量回测执行出错: {str(e)}")



