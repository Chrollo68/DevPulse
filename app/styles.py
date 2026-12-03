"""Shared visual theme for the research dashboard."""

import streamlit as st


def apply_styles():
    st.markdown(
        """
        <style>
        :root {
            --bg: #0b1020;
            --panel: #121a2b;
            --panel-raised: #172238;
            --border: rgba(148, 163, 184, .16);
            --muted: #9aa8bd;
            --text: #e7edf7;
            --purple: #a78bfa;
            --blue: #60a5fa;
            --cyan: #22d3ee;
        }
        html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
        .stApp { background: radial-gradient(ellipse at 12% 0%, #17213a 0%, var(--bg) 42%); color: var(--text); }
        [data-testid="stHeader"] { background: rgba(11, 16, 32, .82); }
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
        .main .block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }
        .top-brand-bar {
            display: flex; align-items: center; justify-content: space-between;
            flex-wrap: wrap; gap: 12px; padding: 6px 2px 14px;
        }
        .top-brand-title {
            font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
            font-size: 1.45rem; font-weight: 700; letter-spacing: -.025em;
            color: #f3f6fc; margin: 2px 0 0;
        }
        .top-brand-badge {
            background: rgba(167, 139, 250, .12); border: 1px solid rgba(167, 139, 250, .28);
            color: #d8c8ff; border-radius: 999px; padding: 6px 14px;
            font-size: .8rem; font-weight: 600; letter-spacing: .02em;
        }
        .stTabs [data-baseweb="tab-list"] {
            background: rgba(18, 26, 43, .88);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 6px;
            gap: 4px;
            overflow-x: auto;
            scrollbar-width: none;
            backdrop-filter: blur(10px);
            margin-bottom: 18px;
        }
        .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
        .stTabs [data-baseweb="tab"] {
            height: 40px;
            padding: 0 15px;
            border-radius: 10px;
            color: var(--muted);
            font-family: 'DM Sans', 'Segoe UI', sans-serif;
            font-weight: 600;
            font-size: .89rem;
            white-space: nowrap;
            transition: color .2s ease, background-color .2s ease, transform .15s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #f3f6fc;
            background: rgba(148, 163, 184, .10);
        }
        .stTabs [aria-selected="true"] {
            color: #ffffff !important;
            background: linear-gradient(120deg, rgba(167, 139, 250, .20), rgba(34, 211, 238, .10)) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background: linear-gradient(90deg, var(--purple), var(--cyan)) !important;
            height: 3px !important;
            border-radius: 999px;
            transition: all .28s cubic-bezier(.4, 0, .2, 1) !important;
        }
        .stTabs [data-baseweb="tab-border"] { display: none !important; }
        .stTabs [data-baseweb="tab-panel"] {
            animation: tabFadeIn .22s ease-out;
            padding-top: 4px;
        }
        @keyframes tabFadeIn {
            from { opacity: 0; transform: translateY(4px); }
            to { opacity: 1; transform: translateY(0); }
        }
        h1, h2, h3 { font-family: 'Space Grotesk', 'Segoe UI', sans-serif !important; letter-spacing: -.025em; color: #f3f6fc; }
        h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; }
        p, label, .stCaption { color: var(--text); }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(23, 34, 56, .96), rgba(17, 26, 43, .92));
            border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px;
        }
        [data-testid="stMetricLabel"] { color: var(--muted) !important; }
        [data-testid="stMetricValue"] { color: #f7f9fd !important; font-family: 'Space Grotesk', 'Segoe UI', sans-serif; }
        div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stDataFrame"] {
            border-color: var(--border) !important; border-radius: 14px;
        }
        div[data-testid="stAlert"] { border-radius: 12px; }
        .hero {
            background: linear-gradient(120deg, rgba(124, 92, 255, .16), rgba(34, 211, 238, .07) 58%, rgba(18, 26, 43, .7));
            border: 1px solid rgba(167, 139, 250, .25); border-radius: 22px;
            padding: clamp(24px, 4vw, 42px); margin: 4px 0 24px;
        }
        .eyebrow { color: var(--cyan); text-transform: uppercase; letter-spacing: .14em; font-weight: 700; font-size: .73rem; }
        .hero h1 { margin: 10px 0 12px; }
        .hero p { color: #c4cde0; max-width: 860px; line-height: 1.65; }
        .section-kicker { color: var(--purple); font-size: .75rem; text-transform: uppercase; font-weight: 700; letter-spacing: .12em; margin-bottom: 4px; }
        .surface {
            background: rgba(18, 26, 43, .78); border: 1px solid var(--border);
            border-radius: 16px; padding: 18px 20px; margin: 8px 0 16px;
        }
        .notice {
            background: rgba(96, 165, 250, .08); border: 1px solid rgba(96, 165, 250, .28);
            border-left: 4px solid var(--blue); border-radius: 12px; padding: 14px 17px;
            color: #d7e4f8; line-height: 1.55; margin: 12px 0 20px;
        }
        .notice.warning { background: rgba(167, 139, 250, .08); border-color: rgba(167, 139, 250, .28); border-left-color: var(--purple); }
        .small-muted { color: var(--muted); font-size: .88rem; line-height: 1.55; }
        .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
            border-radius: 10px; border: 1px solid rgba(167, 139, 250, .45);
            background: linear-gradient(100deg, #7255d9, #5269cc); color: white; font-weight: 600;
        }
        .stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--cyan); color: white; }
        </style>
        """,
        unsafe_allow_html=True,
    )
