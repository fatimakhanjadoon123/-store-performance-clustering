"""
store_clustering_app.py
===============================================================
Store Performance Clustering — Enterprise Analytics Edition
===============================================================
An enterprise-grade AI/ML desktop dashboard that groups retail
stores using K-Means clustering based on sales performance and
business metrics, styled after modern BI products (Power BI /
Tableau class visual language).

Author : Fatima Shafiq
Tech   : PyQt5 + Scikit-learn + Matplotlib
Algo   : K-Means, feature scaling, elbow method, silhouette score

HOW TO RUN
    pip install PyQt5 scikit-learn pandas matplotlib numpy openpyxl
    python generate_sample_data.py      (creates store_data.csv)
    python store_clustering_app.py

NOTE ON SCOPE
    A few items from enterprise BI suites (live SQL database
    connections, interactive geographic maps, PowerPoint export)
    are shown as clearly-labeled placeholders/demo panels rather
    than fully wired up — they would normally require external
    services or heavy extra libraries. Everything else (import,
    clustering, visualization, summary, feature importance,
    forecasting heuristics, CSV/Excel/PDF/PNG export) is fully
    functional.
===============================================================
"""

import sys
import os
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QFileDialog, QTableWidget, QTableWidgetItem,
    QSpinBox, QGroupBox, QFormLayout, QMessageBox, QHeaderView,
    QFrame, QTabWidget, QGraphicsDropShadowEffect, QGraphicsOpacityEffect, QTextEdit, QListWidget,
    QProgressBar, QScrollArea, QSlider, QComboBox, QCheckBox, QStatusBar,
    QSizePolicy, QLineEdit, QSplitter, QToolButton
)
from PyQt5.QtCore import Qt, QTimer, QSize, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QFont, QColor, QPixmap

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

# ===============================================================
# BRAND / DESIGN TOKENS
# ===============================================================
NAVY = "#0F172A"
NAVY_LIGHT = "#1E293B"
SLATE = "#334155"
YELLOW = "#F4B400"
YELLOW_DARK = "#C98F00"
WHITE = "#FFFFFF"
BG_LIGHT = "#F1F5F9"
BG_DARK = "#0B1220"

CHART_PALETTE = ["#F4B400", "#2E86AB", "#16A085", "#8E44AD", "#E67E22", "#27AE60"]
TIER_NAMES = ["Top Performer", "Strong", "Average", "Needs Attention", "Underperforming", "Critical"]
RISK_BY_TIER = {
    "Top Performer": "Low", "Strong": "Low", "Average": "Medium",
    "Needs Attention": "Medium", "Underperforming": "High", "Critical": "High",
}
ACTION_BY_TIER = {
    "Top Performer": "Scale up: replicate this store's mix in similar markets; prioritize inventory.",
    "Strong": "Maintain momentum: modest marketing investment, monitor for growth signals.",
    "Average": "Optimize: review staffing efficiency and basket-size promotions.",
    "Needs Attention": "Diagnose: audit foot-traffic drivers and local competition.",
    "Underperforming": "Intervene: consider staff retraining, layout refresh, or targeted promos.",
    "Critical": "Escalate: full operational review; evaluate relocation or closure.",
}

ALL_FEATURES = [
    "Monthly_Sales_K", "Foot_Traffic", "Avg_Basket_Size",
    "Return_Rate_Pct", "Employee_Count", "Store_Size_Sqft",
]
REQUIRED_MINIMUM = ["Monthly_Sales_K", "Foot_Traffic"]
APP_VERSION = "v3.0.0 Enterprise"


def make_shadow(blur=20, y=4, alpha=40):
    eff = QGraphicsDropShadowEffect()
    eff.setBlurRadius(blur)
    eff.setOffset(0, y)
    eff.setColor(QColor(0, 0, 0, alpha))
    return eff


def human_filesize(num_bytes):
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def style_ax(ax, title=None):
    """Apply a consistent, premium look to every matplotlib chart:
    clean spines, light dashed grid, bold title, readable tick labels."""
    ax.set_facecolor("#FFFFFF")
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY, pad=10)


def style_legend(ax, **kwargs):
    leg = ax.legend(fontsize=8.5, frameon=True, fancybox=True, framealpha=0.95,
                     edgecolor="#E2E8F0", **kwargs)
    if leg:
        leg.get_frame().set_linewidth(0.8)
    return leg


def fuzzy_match_columns(df_columns):
    """Small helper for 'Auto-detect Schema' — matches loosely-named
    columns (case/space/underscore-insensitive) to canonical names."""
    def norm(s):
        return str(s).lower().replace(" ", "").replace("_", "").replace("-", "")
    normalized_targets = {norm(t): t for t in ALL_FEATURES}
    matches = {}
    for col in df_columns:
        n = norm(col)
        if n in normalized_targets:
            matches[col] = normalized_targets[n]
    return matches


# ===============================================================
# REUSABLE UI COMPONENTS
# ===============================================================
class KpiCard(QFrame):
    """Premium metric card: colored icon badge, big value, title, and a
    small trend chip — with a tinted background and left accent border
    matching the card's theme color. Trend is a simple illustrative
    indicator (not a real historical sparkline, since the dataset is a
    single snapshot in time rather than a time series)."""

    def __init__(self, icon, title, color=YELLOW):
        super().__init__()
        self.setObjectName("KpiCard")
        self.setGraphicsEffect(make_shadow(blur=22, y=5, alpha=35))
        self.setMinimumHeight(122)
        self._color = color

        tint = QColor(color)
        tint.setAlpha(18)
        self.setStyleSheet(
            f"#KpiCard {{ border-left: 4px solid {color}; "
            f"background-color: rgba({tint.red()},{tint.green()},{tint.blue()},22); }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        icon_badge = QLabel(icon)
        icon_badge.setFixedSize(38, 38)
        icon_badge.setAlignment(Qt.AlignCenter)
        icon_badge.setStyleSheet(
            f"font-size: 17px; border-radius: 10px; background-color: {color}; "
            f"color: white;"
        )
        top_row.addWidget(icon_badge)
        top_row.addStretch()
        self.trend_label = QLabel("")
        self.trend_label.setObjectName("TrendChip")
        top_row.addWidget(self.trend_label)
        layout.addLayout(top_row)

        self.value_label = QLabel("--")
        self.value_label.setStyleSheet(
            f"font-size: 27px; font-weight: 800; color: {color}; background: transparent; "
            f"font-family: 'Segoe UI', 'Inter', sans-serif;"
        )
        layout.addWidget(self.value_label)

        self.title_label = QLabel(title.upper())
        self.title_label.setStyleSheet(
            "font-size: 10.5px; color: #64748B; font-weight: 700; "
            "background: transparent; letter-spacing: 0.8px;"
        )
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)

    def set_value(self, value, trend_text="", trend_positive=True):
        self.value_label.setText(str(value))
        if trend_text:
            color = "#16A34A" if trend_positive else "#DC2626"
            bg = "#DCFCE7" if trend_positive else "#FEE2E2"
            arrow = "▲" if trend_positive else "▼"
            self.trend_label.setStyleSheet(
                f"color:{color}; background:{bg}; border-radius:9px; padding:3px 8px; "
                f"font-size:10px; font-weight:800;"
            )
            self.trend_label.setText(f"{arrow} {trend_text}")


class InsightCard(QFrame):
    """AI-assistant style card used in the Cluster Summary tab —
    icon + label header, colored accent, and a body of readable text."""

    def __init__(self, icon, label, color):
        super().__init__()
        self.setObjectName("InsightCard")
        self.setGraphicsEffect(make_shadow(blur=18, y=4, alpha=30))
        self.setMinimumHeight(140)
        tint = QColor(color)
        self.setStyleSheet(
            f"#InsightCard {{ border-top: 4px solid {color}; "
            f"background-color: rgba({tint.red()},{tint.green()},{tint.blue()},18); }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        header = QHBoxLayout()
        icon_lbl = QLabel(icon)
        icon_lbl.setStyleSheet("font-size: 16px; background: transparent;")
        header.addWidget(icon_lbl)
        title_lbl = QLabel(label.upper())
        title_lbl.setStyleSheet(f"font-size: 10.5px; font-weight: 800; color: {color}; "
                                 f"letter-spacing: 0.6px; background: transparent;")
        header.addWidget(title_lbl)
        header.addStretch()
        layout.addLayout(header)

        self.body_label = QLabel("Run clustering to populate this insight.")
        self.body_label.setWordWrap(True)
        self.body_label.setStyleSheet("font-size: 12px; color: #1E293B; background: transparent;")
        layout.addWidget(self.body_label)
        layout.addStretch()

    def set_text(self, text):
        self.body_label.setText(text)


class DragDropArea(QFrame):
    """A large drag-and-drop target for CSV / Excel / JSON files."""

    def __init__(self, on_file_dropped):
        super().__init__()
        self.on_file_dropped = on_file_dropped
        self.setObjectName("DragDropArea")
        self.setAcceptDrops(True)
        self.setMinimumHeight(150)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        icon = QLabel("📥")
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet("font-size: 34px; background: transparent; border: none;")
        layout.addWidget(icon)

        text = QLabel("Drag & drop file here")
        text.setAlignment(Qt.AlignCenter)
        text.setStyleSheet("font-weight: 700; color: #475569; background: transparent; border: none;")
        layout.addWidget(text)

        sub = QLabel("or click Browse below ")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent; border: none;")
        layout.addWidget(sub)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setProperty("dragging", True)
            self.style().unpolish(self)
            self.style().polish(self)

    def dragLeaveEvent(self, event):
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event):
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            self.on_file_dropped(path)


# ===============================================================
# MAIN WINDOW
# ===============================================================
class StoreClusteringApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df = None
        self.result_df = None
        self.dark_mode = False
        self.recent_files = []          # list of (name, path)
        self.last_analysis_time = None
        self.last_analysis_duration = None
        self.elbow_data = None          # (k_values, silhouette_scores)
        self.feature_checkboxes = {}

        self.setWindowTitle("Store Performance Clustering — Enterprise Analytics  |  Fatima Shafiq")
        self.showMaximized()
        self.setMinimumWidth(1180)          
        self.setMinimumHeight(700)         

        self._build_ui()
        self._apply_theme()

    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_nav_bar())

        body = QSplitter(Qt.Horizontal)
        body.setHandleWidth(2)
        root.addWidget(body, stretch=1)

        # ---- Sidebar (scrollable): Import + Clustering Config ----
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFixedWidth(320)
        sidebar_content = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_content)
        sidebar_layout.setContentsMargins(14, 14, 14, 14)
        sidebar_layout.setSpacing(14)
        sidebar_layout.addWidget(self._build_import_panel())
        sidebar_layout.addWidget(self._build_clustering_panel())
        sidebar_layout.addStretch()
        sidebar_scroll.setWidget(sidebar_content)
        body.addWidget(sidebar_scroll)

        # ---- Main area: KPI row + Tabs ----
        main_area = QWidget()
        main_layout = QVBoxLayout(main_area)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(14)
        main_layout.addWidget(self._build_kpi_row())

        self.tabs = QTabWidget()
        self.tabs.setGraphicsEffect(make_shadow(blur=14, alpha=25))
        main_layout.addWidget(self.tabs, stretch=1)

        self.tabs.addTab(self._build_data_tab(), "🗂  Store Data")
        self.tabs.addTab(self._build_visualization_tab(), "📈  Cluster Visualization")
        self.tabs.addTab(self._build_summary_tab(), "📊  Cluster Summary")
        self.tabs.addTab(self._build_feature_importance_tab(), "🎯  Feature Importance")
        self.tabs.addTab(self._build_forecast_tab(), "🔮  Forecast & Insights")
        self.tabs.addTab(self._build_reports_tab(), "📑  Reports")

        body.addWidget(main_area)
        body.setSizes([380, 1120])

        self._build_status_bar()

    # ------------------------------------------------------------------
    # NAV BAR
    # ------------------------------------------------------------------
    def _build_nav_bar(self):
        nav = QFrame()
        nav.setObjectName("NavBar")
        nav.setFixedHeight(72)
        layout = QHBoxLayout(nav)
        layout.setContentsMargins(20, 8, 20, 8)

        logo = QLabel("🏬")
        logo.setObjectName("LogoBadge")
        logo.setFixedSize(42, 42)
        logo.setAlignment(Qt.AlignCenter)
        layout.addWidget(logo)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title = QLabel("Store Performance Clustering")
        title.setObjectName("NavTitle")
        subtitle = QLabel("AI-powered retail segmentation and performance intelligence")
        subtitle.setObjectName("NavSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        layout.addLayout(title_box)

        layout.addStretch()

        self.theme_btn = QToolButton()
        self.theme_btn.setText("🌙  Dark")
        self.theme_btn.setObjectName("NavIconBtn")
        self.theme_btn.clicked.connect(self.toggle_theme)
        layout.addWidget(self.theme_btn)

        notif_btn = QToolButton()
        notif_btn.setText("🔔")
        notif_btn.setObjectName("NavIconBtn")
        notif_btn.clicked.connect(
            lambda: QMessageBox.information(self, "Notifications", "You're all caught up — no new notifications.")
        )
        layout.addWidget(notif_btn)

        user_box = QHBoxLayout()
        avatar = QLabel("FS")
        avatar.setObjectName("UserAvatar")
        avatar.setFixedSize(34, 34)
        avatar.setAlignment(Qt.AlignCenter)
        user_box.addWidget(avatar)
        user_name = QLabel("Fatima Shafiq\n<span style='color:#94A3B8; font-size:10px;'>Mtech-AI26084</span>")
        user_name.setObjectName("NavUserName")
        user_name.setTextFormat(Qt.RichText)
        user_box.addWidget(user_name)
        layout.addLayout(user_box)

        return nav

    # ------------------------------------------------------------------
    # SMART DATA IMPORT PANEL
    # ------------------------------------------------------------------
    def _build_import_panel(self):
        box = QGroupBox("📂  Smart Data Import")
        box.setGraphicsEffect(make_shadow())
        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(4, 10, 4, 4)
        box.setLayout(layout)

        self.drop_area = DragDropArea(self._load_file)
        layout.addWidget(self.drop_area)

        browse_btn = QPushButton("📁  Browse Files")
        browse_btn.setObjectName("PrimaryCTA")
        browse_btn.setMinimumHeight(38)
        browse_btn.clicked.connect(self._browse_file)
        layout.addWidget(browse_btn)

        self.upload_progress = QProgressBar()
        self.upload_progress.setValue(0)
        self.upload_progress.setTextVisible(False)
        self.upload_progress.setFixedHeight(6)
        layout.addWidget(self.upload_progress)

        self.file_info_label = QLabel("No file loaded yet.")
        self.file_info_label.setObjectName("MutedLabel")
        self.file_info_label.setWordWrap(True)
        layout.addWidget(self.file_info_label)

        self.validation_label = QLabel("")
        self.validation_label.setWordWrap(True)
        layout.addWidget(self.validation_label)

        schema_btn = QPushButton("🧬 Auto-detect Schema")
        schema_btn.setObjectName("SecondaryBtn")
        schema_btn.setMinimumHeight(36)
        schema_btn.clicked.connect(self._auto_detect_schema)
        layout.addWidget(schema_btn)

        preview_label = QLabel("🕓  RECENT UPLOADS")
        preview_label.setObjectName("SectionLabel")
        layout.addWidget(preview_label)
        self.recent_list = QListWidget()
        self.recent_list.setFixedHeight(90)
        layout.addWidget(self.recent_list)

        return box

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Store Data File", "",
            "Data Files (*.csv *.xlsx *.xls *.json);;CSV (*.csv);;Excel (*.xlsx *.xls);;JSON (*.json)"
        )
        if path:
            self._load_file(path)

    def _simulate_progress(self):
        self.upload_progress.setValue(0)
        steps = [15, 35, 55, 75, 100]
        for i, v in enumerate(steps):
            QTimer.singleShot(i * 60, lambda val=v: self.upload_progress.setValue(val))

    def _load_file(self, path):
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "File Not Found", "The selected file could not be found.")
            return
        ext = os.path.splitext(path)[1].lower()
        try:
            self._simulate_progress()
            if ext == ".csv":
                df = pd.read_csv(path)
            elif ext in (".xlsx", ".xls"):
                df = pd.read_excel(path)
            elif ext == ".json":
                df = pd.read_json(path)
            else:
                QMessageBox.critical(self, "Unsupported File", f"File type '{ext}' is not supported.\nUse CSV, Excel, or JSON.")
                return
        except Exception as e:
            QMessageBox.critical(self, "Error Reading File", str(e))
            return

        self.df = df
        size_bytes = os.path.getsize(path)
        file_name = os.path.basename(path)

        self.file_info_label.setText(
            f"<b>{file_name}</b><br>"
            f"{len(df)} rows &nbsp;•&nbsp; {len(df.columns)} columns &nbsp;•&nbsp; {human_filesize(size_bytes)}"
        )
        self.file_info_label.setTextFormat(Qt.RichText)

        missing = [c for c in ALL_FEATURES if c not in df.columns]
        if not missing:
            self.validation_label.setText("✅  All required columns detected — ready to cluster.")
            self.validation_label.setStyleSheet("color:#16A34A; font-weight:700; background:#DCFCE7; border-radius:6px; padding:6px;")
            self.run_btn.setEnabled(True)
        else:
            missing_minimum = [c for c in REQUIRED_MINIMUM if c not in df.columns]
            if missing_minimum:
                self.validation_label.setText(f"❌  Missing critical columns: {', '.join(missing_minimum)}")
                self.validation_label.setStyleSheet("color:#DC2626; font-weight:700; background:#FEE2E2; border-radius:6px; padding:6px;")
                self.run_btn.setEnabled(False)
            else:
                self.validation_label.setText(f"⚠️  Missing optional columns: {', '.join(missing)} (clustering will use available features)")
                self.validation_label.setStyleSheet("color:#B45309; font-weight:700; background:#FEF3C7; border-radius:6px; padding:6px;")
                self.run_btn.setEnabled(True)

        # Recent uploads
        self.recent_files.insert(0, (file_name, path))
        self.recent_files = self.recent_files[:5]
        self.recent_list.clear()
        for name, _ in self.recent_files:
            self.recent_list.addItem(f"📄  {name}")

        # Refresh feature checklist to only show available columns
        self._refresh_feature_checklist()
        self._populate_table(self.table, df)
        self.kpi_stores.set_value(len(df), "Loaded", True)
        if "Monthly_Sales_K" in df.columns:
            self.kpi_sales.set_value(f"{df['Monthly_Sales_K'].mean():.0f}K")
        self.status_dataset.setText(f"📦  Dataset: {file_name} ({len(df)} rows)")

    def _auto_detect_schema(self):
        if self.df is None:
            QMessageBox.information(self, "Auto-detect Schema", "Load a file first.")
            return
        matches = fuzzy_match_columns(self.df.columns)
        if not matches or all(k == v for k, v in matches.items()):
            already_ok = all(f in self.df.columns for f in ALL_FEATURES)
            msg = "All columns already match the expected schema." if already_ok else \
                  "No confident column matches found. Please rename columns manually."
            QMessageBox.information(self, "Auto-detect Schema", msg)
            return
        rename_map = {k: v for k, v in matches.items() if k != v}
        if rename_map:
            self.df = self.df.rename(columns=rename_map)
            self._populate_table(self.table, self.df)
            details = "\n".join([f"  {k}  →  {v}" for k, v in rename_map.items()])
            QMessageBox.information(self, "Auto-detect Schema", f"Mapped columns:\n{details}")
            self._refresh_feature_checklist()

    # ------------------------------------------------------------------
    # CLUSTERING CONFIGURATION PANEL
    # ------------------------------------------------------------------
    def _build_clustering_panel(self):
        box = QGroupBox("🤖  Clustering")
        box.setGraphicsEffect(make_shadow())
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(4, 10, 4, 4)
        box.setLayout(layout)

        # --- k slider + spinbox ---
        k_row = QHBoxLayout()
        k_label = QLabel("🎚  NUMBER OF CLUSTERS (K)")
        k_label.setObjectName("SectionLabel")
        k_row.addWidget(k_label)
        k_row.addStretch()
        self.k_value_label = QLabel("3")
        self.k_value_label.setStyleSheet(f"font-weight:800; font-size: 14px; color:{YELLOW_DARK};")
        k_row.addWidget(self.k_value_label)
        layout.addLayout(k_row)

        self.k_slider = QSlider(Qt.Horizontal)
        self.k_slider.setRange(2, 10)
        self.k_slider.setValue(3)
        self.k_slider.valueChanged.connect(lambda v: self.k_value_label.setText(str(v)))
        layout.addWidget(self.k_slider)

        auto_k_btn = QPushButton("🧭  Auto-detect Optimal K ")
        auto_k_btn.setObjectName("SecondaryBtn")
        auto_k_btn.setMinimumHeight(36)
        auto_k_btn.clicked.connect(self._auto_detect_k)
        layout.addWidget(auto_k_btn)

        # --- feature checklist ---
        feat_label = QLabel("📌  FEATURES TO CLUSTER ON")
        feat_label.setObjectName("SectionLabel")
        layout.addWidget(feat_label)
        self.feature_checklist_container = QVBoxLayout()
        self.feature_checklist_container.setSpacing(6)
        layout.addLayout(self.feature_checklist_container)
        self._refresh_feature_checklist()

        # --- scaling method ---
        scale_label = QLabel("⚙️  MODEL PARAMETERS")
        scale_label.setObjectName("SectionLabel")
        layout.addWidget(scale_label)
        form = QFormLayout()
        form.setSpacing(8)
        self.scaler_combo = QComboBox()
        self.scaler_combo.addItems(["Standard Scaler", "Min-Max Scaler", "Robust Scaler", "None"])
        form.addRow("Scaling Method", self.scaler_combo)

        self.random_state_spin = QSpinBox()
        self.random_state_spin.setRange(0, 9999)
        self.random_state_spin.setValue(42)
        form.addRow("Random State", self.random_state_spin)
        layout.addLayout(form)

        # --- action buttons ---
        self.run_btn = QPushButton("▶  Run Clustering")
        self.run_btn.setObjectName("PrimaryCTA")
        self.run_btn.setMinimumHeight(42)
        self.run_btn.clicked.connect(self.run_clustering)
        self.run_btn.setEnabled(False)
        layout.addWidget(self.run_btn)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        reset_btn = QPushButton("↺  Reset")
        reset_btn.setObjectName("SecondaryBtn")
        reset_btn.setMinimumHeight(34)
        reset_btn.clicked.connect(self.reset_analysis)
        btn_row.addWidget(reset_btn)

        save_cfg_btn = QPushButton("💾  Save Config")
        save_cfg_btn.setObjectName("SecondaryBtn")
        save_cfg_btn.clicked.connect(self.save_configuration)
        btn_row.addWidget(save_cfg_btn)
        layout.addLayout(btn_row)

        return box

    def _refresh_feature_checklist(self):
        # Clear existing checkboxes
        while self.feature_checklist_container.count():
            item = self.feature_checklist_container.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self.feature_checkboxes = {}

        available = list(self.df.columns) if self.df is not None else ALL_FEATURES
        for feat in ALL_FEATURES:
            enabled = feat in available
            cb = QCheckBox(feat.replace("_", " "))
            cb.setChecked(enabled)
            cb.setEnabled(enabled)
            self.feature_checkboxes[feat] = cb
            self.feature_checklist_container.addWidget(cb)

    def _selected_features(self):
        return [f for f, cb in self.feature_checkboxes.items() if cb.isChecked() and cb.isEnabled()]

    def _get_scaler(self):
        choice = self.scaler_combo.currentText()
        if choice == "Standard Scaler":
            return StandardScaler()
        if choice == "Min-Max Scaler":
            return MinMaxScaler()
        if choice == "Robust Scaler":
            return RobustScaler()
        return None

    def _auto_detect_k(self):
        if self.df is None:
            QMessageBox.information(self, "Auto-detect K", "Load a file first.")
            return
        features = self._selected_features()
        if len(features) < 2:
            QMessageBox.warning(self, "Auto-detect K", "Select at least 2 features first.")
            return
        X = self.df[features].dropna().values
        scaler = self._get_scaler()
        X_scaled = scaler.fit_transform(X) if scaler else X

        k_values = list(range(2, min(11, len(X_scaled))))
        scores = []
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=self.random_state_spin.value(), n_init=10)
            labels = km.fit_predict(X_scaled)
            try:
                scores.append(silhouette_score(X_scaled, labels))
            except Exception:
                scores.append(0)
        self.elbow_data = (k_values, scores)
        best_k = k_values[int(np.argmax(scores))]
        self.k_slider.setValue(best_k)
        self._draw_elbow_chart()
        QMessageBox.information(
            self, "Auto-detect Optimal K",
            f"Best k = {best_k}  (silhouette = {max(scores):.3f})\nSlider updated automatically."
        )

    def reset_analysis(self):
        self.result_df = None
        self.export_btn_group_enable(False)
        self.status_label_reset()
        self.kpi_clusters.set_value("--")
        self.kpi_silhouette.set_value("--")
        self.kpi_top_cluster.set_value("--")
        self.kpi_revenue_conc.set_value("--")
        if self.df is not None:
            self._populate_table(self.table, self.df)
        self.figure_scatter.clear(); self.canvas_scatter.draw()
        self.figure_elbow.clear(); self.canvas_elbow.draw()
        self.figure_size.clear(); self.canvas_size.draw()
        self.figure_revenue.clear(); self.canvas_revenue.draw()
        self.figure_importance.clear(); self.canvas_importance.draw()
        self.figure_forecast.clear(); self.canvas_forecast.draw()
        self.summary_table.setRowCount(0)
        self.insights_panel.setText("Run clustering to generate AI insights.")
        for card in (self.card_best_cluster, self.card_worst_cluster,
                     self.card_recommendation, self.card_business_insight):
            card.set_text("Run clustering to populate this insight.")

    def save_configuration(self):
        config = {
            "k": self.k_slider.value(),
            "features": self._selected_features(),
            "scaler": self.scaler_combo.currentText(),
            "random_state": self.random_state_spin.value(),
        }
        path, _ = QFileDialog.getSaveFileName(self, "Save Configuration", "clustering_config.json", "JSON Files (*.json)")
        if not path:
            return
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
        QMessageBox.information(self, "Saved", f"Configuration saved to:\n{path}")

    # ------------------------------------------------------------------
    # KPI ROW
    # ------------------------------------------------------------------
    def _build_kpi_row(self):
        container = QFrame()
        self.kpi_row_container = container
        grid = QGridLayout(container)
        grid.setSpacing(14)

        self.kpi_stores = KpiCard("🏪", "Total Stores", "#2E86AB")
        self.kpi_sales = KpiCard("💰", "Avg Monthly Sales", "#27AE60")
        self.kpi_clusters = KpiCard("🧩", "Clusters Identified", YELLOW_DARK)
        self.kpi_silhouette = KpiCard("⭐", "Silhouette Score", "#8E44AD")
        self.kpi_top_cluster = KpiCard("🏆", "Top Performing Cluster", "#E67E22")
        self.kpi_revenue_conc = KpiCard("📊", "Revenue Concentration %", "#16A085")

        cards = [self.kpi_stores, self.kpi_sales, self.kpi_clusters,
                 self.kpi_silhouette, self.kpi_top_cluster, self.kpi_revenue_conc]
        for i, card in enumerate(cards):
            grid.addWidget(card, i // 3, i % 3)
        return container

    # ------------------------------------------------------------------
    # STATUS BAR (FOOTER)
    # ------------------------------------------------------------------
    def _build_status_bar(self):
        bar = QStatusBar()
        bar.setFixedHeight(32)
        self.setStatusBar(bar)

        self.status_dataset = QLabel("📦  Dataset: Not loaded")
        self.status_last_run = QLabel("🕒  Last Analysis: --")
        self.status_duration = QLabel("⏱  Duration: --")
        self.status_model = QLabel("🧠  Model: Not run")
        self.status_version = QLabel(f"🏷  {APP_VERSION}")

        def separator():
            sep = QFrame()
            sep.setFrameShape(QFrame.VLine)
            sep.setFixedHeight(14)
            sep.setStyleSheet("color: #CBD5E1;")
            return sep

        chips = [self.status_dataset, self.status_last_run, self.status_duration, self.status_model]
        for i, w in enumerate(chips):
            w.setObjectName("StatusChip")
            bar.addWidget(w)
            if i < len(chips) - 1:
                bar.addWidget(separator())
        self.status_version.setObjectName("StatusChip")
        bar.addPermanentWidget(self.status_version)

    def status_label_reset(self):
        self.status_last_run.setText("🕒  Last Analysis: --")
        self.status_duration.setText("⏱  Duration: --")
        self.status_model.setText("🧠  Model: Not run")

    def export_btn_group_enable(self, enabled):
        for btn in getattr(self, "_export_buttons", []):
            btn.setEnabled(enabled)

    # ------------------------------------------------------------------
    # TAB 1 — STORE DATA
    # ------------------------------------------------------------------
    def _build_data_tab(self):
        frame = QFrame()
        layout = QVBoxLayout(frame)

        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("All stores, color-coded by cluster once clustering has run:"))
        top_row.addStretch()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("🔍 Search by Store ID or Name...")
        self.search_box.setFixedWidth(260)
        self.search_box.textChanged.connect(self._filter_table)
        top_row.addWidget(self.search_box)
        layout.addLayout(top_row)

        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        return frame

    def _filter_table(self, text):
        text = text.lower().strip()
        for row in range(self.table.rowCount()):
            match = False
            for col in range(self.table.columnCount()):
                item = self.table.item(row, col)
                if item and text in item.text().lower():
                    match = True
                    break
            self.table.setRowHidden(row, not match and bool(text))

    # ------------------------------------------------------------------
    # TAB 2 — CLUSTER VISUALIZATION
    # ------------------------------------------------------------------
    def _build_visualization_tab(self):
        outer = QScrollArea()
        outer.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setSpacing(14)

        def chart_card(title):
            card = QFrame()
            card.setObjectName("ChartCard")
            card.setGraphicsEffect(make_shadow(blur=12, alpha=25))
            v = QVBoxLayout(card)
            lbl = QLabel(title)
            lbl.setObjectName("CardTitle")
            v.addWidget(lbl)
            fig = Figure(figsize=(5, 3.6))
            canvas = FigureCanvas(fig)
            v.addWidget(canvas)
            return card, fig, canvas

        card, self.figure_scatter, self.canvas_scatter = chart_card("Cluster Scatter Plot — Sales vs Foot Traffic")
        grid.addWidget(card, 0, 0)

        card, self.figure_elbow, self.canvas_elbow = chart_card("Elbow Curve — Silhouette Score by k")
        grid.addWidget(card, 0, 1)

        card, self.figure_size, self.canvas_size = chart_card("Cluster Size Distribution")
        grid.addWidget(card, 1, 0)

        card, self.figure_revenue, self.canvas_revenue = chart_card("Revenue Contribution by Cluster")
        grid.addWidget(card, 1, 1)

        # Geographic placeholder (clearly labeled demo)
        geo_card = QFrame()
        geo_card.setObjectName("ChartCard")
        geo_card.setGraphicsEffect(make_shadow(blur=12, alpha=25))
        geo_layout = QVBoxLayout(geo_card)
        geo_title = QLabel("Geographic Distribution")
        geo_title.setObjectName("CardTitle")
        geo_layout.addWidget(geo_title)
        if_region_note = QLabel(
            "🗺  Interactive map view is a placeholder in this build — real map rendering would need "
            "geospatial libraries (folium/geopandas) and per-store coordinates. Shown below instead: "
            "regional store distribution from the 'Region' column, if present."
        )
        if_region_note.setWordWrap(True)
        if_region_note.setObjectName("MutedLabel")
        geo_layout.addWidget(if_region_note)
        self.figure_region = Figure(figsize=(5, 3.2))
        self.canvas_region = FigureCanvas(self.figure_region)
        geo_layout.addWidget(self.canvas_region)
        grid.addWidget(geo_card, 2, 0, 1, 2)

        outer.setWidget(content)
        return outer

    # ------------------------------------------------------------------
    # TAB 3 — CLUSTER SUMMARY
    # ------------------------------------------------------------------
    def _build_summary_tab(self):
        outer = QScrollArea()
        outer.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(14)

        # ---- AI-style insight cards ----
        card_row = QGridLayout()
        card_row.setSpacing(14)
        self.card_best_cluster = InsightCard("🏆", "Best Cluster", "#16A34A")
        self.card_worst_cluster = InsightCard("⚠️", "Worst Cluster", "#DC2626")
        self.card_recommendation = InsightCard("💡", "Recommendation", "#2E86AB")
        self.card_business_insight = InsightCard("🤖", "Business Insight", YELLOW_DARK)
        card_row.addWidget(self.card_best_cluster, 0, 0)
        card_row.addWidget(self.card_worst_cluster, 0, 1)
        card_row.addWidget(self.card_recommendation, 1, 0)
        card_row.addWidget(self.card_business_insight, 1, 1)
        layout.addLayout(card_row)

        layout.addWidget(QLabel("Cluster profiles — averages, growth outlook, risk level, and recommended action:"))
        self.summary_table = QTableWidget()
        self.summary_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary_table.setAlternatingRowColors(True)
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.summary_table.setMinimumHeight(220)
        layout.addWidget(self.summary_table)

        # Kept for PDF export text extraction (hidden from view, holds the
        # same insight text as the four cards above, in plain-text form).
        self.insights_panel = QTextEdit()
        self.insights_panel.setVisible(False)

        outer.setWidget(content)
        return outer

    # ------------------------------------------------------------------
    # TAB 4 — FEATURE IMPORTANCE
    # ------------------------------------------------------------------
    def _build_feature_importance_tab(self):
        frame = QFrame()
        layout = QVBoxLayout(frame)
        note = QLabel(
            "Importance here is measured as the between-cluster vs. within-cluster variance ratio "
            "for each feature (an ANOVA-style F-ratio) — features with a higher ratio separate the "
            "clusters more strongly."
        )
        note.setWordWrap(True)
        note.setObjectName("MutedLabel")
        layout.addWidget(note)
        self.figure_importance = Figure(figsize=(7, 4.5))
        self.canvas_importance = FigureCanvas(self.figure_importance)
        layout.addWidget(self.canvas_importance)
        return frame

    # ------------------------------------------------------------------
    # TAB 5 — FORECAST & INSIGHTS
    # ------------------------------------------------------------------
    def _build_forecast_tab(self):
        outer = QScrollArea()
        outer.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)

        note = QLabel(
            "⚠️  Illustrative projection: since the dataset is a single snapshot (not a real time "
            "series), this forecast applies a simple assumed growth rate per performance tier to "
            "show the shape of a projection — not a trained forecasting model."
        )
        note.setWordWrap(True)
        note.setObjectName("MutedLabel")
        layout.addWidget(note)

        self.figure_forecast = Figure(figsize=(7, 3.6))
        self.canvas_forecast = FigureCanvas(self.figure_forecast)
        layout.addWidget(self.canvas_forecast)

        split = QHBoxLayout()

        invest_box = QGroupBox("🚀  Recommended for Investment")
        invest_layout = QVBoxLayout()
        invest_box.setLayout(invest_layout)
        self.invest_list = QListWidget()
        invest_layout.addWidget(self.invest_list)
        split.addWidget(invest_box)

        risk_box = QGroupBox("⚠️  Recommended for Intervention")
        risk_layout = QVBoxLayout()
        risk_box.setLayout(risk_layout)
        self.risk_list = QListWidget()
        risk_layout.addWidget(self.risk_list)
        split.addWidget(risk_box)

        layout.addLayout(split)
        outer.setWidget(content)
        return outer

    # ------------------------------------------------------------------
    # TAB 6 — REPORTS
    # ------------------------------------------------------------------
    def _build_reports_tab(self):
        frame = QFrame()
        layout = QVBoxLayout(frame)
        layout.setAlignment(Qt.AlignTop)

        layout.addWidget(QLabel("Export your clustering results and dashboard views:"))

        grid = QGridLayout()
        grid.setSpacing(14)

        self._export_buttons = []

        def make_export_btn(text, handler):
            btn = QPushButton(text)
            btn.setObjectName("SecondaryBtn")
            btn.clicked.connect(handler)
            btn.setEnabled(False)
            btn.setMinimumHeight(46)
            self._export_buttons.append(btn)
            return btn

        grid.addWidget(make_export_btn("📊  Export to Excel", self.export_excel), 0, 0)
        grid.addWidget(make_export_btn("📄  Export to CSV", self.export_csv), 0, 1)
        grid.addWidget(make_export_btn("🧾  Export to PDF Report", self.export_pdf), 1, 0)
        grid.addWidget(make_export_btn("🖼️  Export Dashboard as PNG", self.export_png), 1, 1)
        grid.addWidget(make_export_btn("🖨️  Print Report", self.print_report), 2, 0)

        layout.addLayout(grid)
        layout.addStretch()
        return frame

    # ------------------------------------------------------------------
    # THEME
    # ------------------------------------------------------------------
    def toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self.theme_btn.setText("☀️  Light" if self.dark_mode else "🌙  Dark")
        self._apply_theme()

    def _apply_theme(self):
        bg = BG_DARK if self.dark_mode else BG_LIGHT
        card_bg = "#111C33" if self.dark_mode else WHITE
        text_color = "#E2E8F0" if self.dark_mode else "#1E293B"
        muted = "#94A3B8" if self.dark_mode else "#64748B"
        border = "#1E293B" if self.dark_mode else "#E2E8F0"
        table_alt = "#0F1A2E" if self.dark_mode else "#F8FAFC"

        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {bg}; }}
            QWidget {{ color: {text_color}; }}
            #NavBar {{
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {NAVY}, stop:1 {NAVY_LIGHT});
            }}
            #LogoBadge {{
                background-color: {YELLOW}; border-radius: 10px; font-size: 20px;
            }}
            #NavTitle {{ font-size: 17px; font-weight: 800; color: white; padding-left: 12px; }}
            #NavSubtitle {{ font-size: 10px; color: #94A3B8; padding-left: 12px; }}
            #NavIconBtn {{
                background: rgba(255,255,255,0.08); color: white; border-radius: 8px;
                padding: 6px 12px; font-weight: 600; border: none; margin-left: 6px;
            }}
            #NavIconBtn:hover {{ background: rgba(255,255,255,0.18); }}
            #UserAvatar {{
                background-color: {YELLOW}; color: {NAVY}; border-radius: 17px; font-weight: 800; margin-left: 10px;
            }}
            #NavUserName {{ color: white; font-size: 11px; font-weight: 700; padding-left: 8px; }}

            QGroupBox {{
                font-weight: 700; border: 1px solid {border}; border-radius: 14px;
                margin-top: 10px; padding: 14px; background-color: {card_bg};
                color: {text_color};
            }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; }}

            QPushButton {{
                background-color: {SLATE}; color: white; padding: 9px 14px;
                border-radius: 10px; font-weight: 700; border: none;
                 text-align: left; font-size: 11px;
            }}
            QPushButton:hover {{ background-color: #475569; }}
            QPushButton:disabled {{ background-color: #94A3B8; color: #E2E8F0; }}
            #PrimaryCTA {{ background-color: {YELLOW}; color: {NAVY}; font-size: 13px; padding: 12px; }}
            #PrimaryCTA:hover {{ background-color: {YELLOW_DARK}; color: white; }}
            #SecondaryBtn {{ background-color: {card_bg}; color: {text_color}; border: 1px solid {border}; }}
            #SecondaryBtn:hover {{ background-color: {border}; }}

            #KpiCard, #ChartCard {{ background-color: {card_bg}; border-radius: 14px; border: 1px solid {border}; }}
            #CardTitle {{ font-weight: 700; font-size: 12px; color: {muted}; padding-bottom: 4px; }}
            #SectionLabel {{ font-weight: 700; font-size: 11px; color: {muted}; margin-top: 6px; }}
            #MutedLabel {{ color: {muted}; font-size: 11px; }}
            #DragDropArea {{
                border: 2px dashed #94A3B8; border-radius: 12px; background-color: {bg};
            }}
            #DragDropArea[dragging="true"] {{ border-color: {YELLOW}; background-color: #FFFBEB; }}

            QTabWidget::pane {{ border: 1px solid {border}; background: {card_bg}; border-radius: 12px; top: -1px; }}
            QTabBar::tab {{
                background: transparent; color: {muted}; padding: 10px 16px;
                margin-right: 2px; font-weight: 700; border-bottom: 3px solid transparent;
            }}
            QTabBar::tab:selected {{ color: {YELLOW_DARK}; border-bottom: 3px solid {YELLOW}; }}
            QTabBar::tab:hover {{ color: {text_color}; }}

            QTableWidget {{
                background-color: {card_bg}; border: 1px solid {border};
                border-radius: 8px; gridline-color: {border}; alternate-background-color: {table_alt};
            }}
            QHeaderView::section {{
                background-color: {NAVY}; color: white; padding: 8px;
                font-weight: 700; border: none;
            }}
            QListWidget {{ background-color: {card_bg}; border: 1px solid {border}; border-radius: 8px; }}
            QLineEdit, QComboBox, QSpinBox {{
                background-color: {card_bg}; border: 1px solid {border}; border-radius: 8px;
                padding: 6px 10px; color: {text_color};
            }}
            QProgressBar {{ border: none; background: {border}; border-radius: 3px; }}
            QProgressBar::chunk {{ background-color: {YELLOW}; border-radius: 3px; }}
            QTextEdit {{ border: none; font-size: 12px; background: transparent; }}
            #StatusChip {{ color: {muted}; font-size: 10px; padding: 2px 10px; font-weight: 600; }}
            QStatusBar {{ background-color: {card_bg}; border-top: 1px solid {border}; }}
            QSlider::groove:horizontal {{ height: 6px; background: {border}; border-radius: 3px; }}
            QSlider::handle:horizontal {{
                background: {YELLOW}; width: 16px; margin: -6px 0; border-radius: 8px;
            }}
        """)

    # ------------------------------------------------------------------
    # CORE CLUSTERING LOGIC
    # ------------------------------------------------------------------
    def run_clustering(self):
        if self.df is None:
            return
        features = self._selected_features()
        if len(features) < 2:
            QMessageBox.warning(self, "Run Clustering", "Select at least 2 features to cluster on.")
            return

        # ---- Loading state ----
        self.run_btn.setText("⏳   Processing...")
        self.run_btn.setEnabled(False)
        self.upload_progress.setRange(0, 0)   # indeterminate "busy" animation
        self.status_model.setText("🧠  Model: Running K-Means...")
        QApplication.processEvents()

        start_time = time.time()
        k = self.k_slider.value()

        work_df = self.df.dropna(subset=features).copy()
        X = work_df[features].values

        scaler = self._get_scaler()
        X_scaled = scaler.fit_transform(X) if scaler else X

        kmeans = KMeans(n_clusters=k, random_state=self.random_state_spin.value(), n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        try:
            sil_score = silhouette_score(X_scaled, labels)
        except Exception:
            sil_score = float("nan")

        work_df["Cluster"] = labels
        sales_col = "Monthly_Sales_K" if "Monthly_Sales_K" in features else features[0]
        cluster_rank = (
            work_df.groupby("Cluster")[sales_col].mean().sort_values(ascending=False).index.tolist()
        )
        rank_to_tier = {cid: TIER_NAMES[i] for i, cid in enumerate(cluster_rank)}
        work_df["Performance_Tier"] = work_df["Cluster"].map(rank_to_tier)
        work_df["Risk_Level"] = work_df["Performance_Tier"].map(RISK_BY_TIER)
        work_df["Recommended_Action"] = work_df["Performance_Tier"].map(ACTION_BY_TIER)

        self.result_df = work_df
        self._active_features = features
        duration_ms = (time.time() - start_time) * 1000

        # ---- KPIs ----
        self.kpi_clusters.set_value(k)
        self.kpi_silhouette.set_value(f"{sil_score:.3f}", "Good" if sil_score > 0.5 else "Fair", sil_score > 0.5)
        top_tier_name = rank_to_tier[cluster_rank[0]]
        self.kpi_top_cluster.set_value(top_tier_name)
        if sales_col in work_df.columns:
            total_sales = work_df[sales_col].sum()
            top_cluster_sales = work_df[work_df["Cluster"] == cluster_rank[0]][sales_col].sum()
            revenue_conc = (top_cluster_sales / total_sales * 100) if total_sales else 0
            self.kpi_revenue_conc.set_value(f"{revenue_conc:.1f}%")
        else:
            revenue_conc = None

        # ---- status bar ----
        now_str = datetime.now().strftime("%H:%M:%S")
        self.status_last_run.setText(f"🕒  Last Analysis: {now_str}")
        self.status_duration.setText(f"⏱  Duration: {duration_ms:.0f} ms")
        self.status_model.setText(f"🧠  Model: K-Means (k={k}, ready)")

        # ---- populate everything ----
        self._populate_table(self.table, work_df, highlight=True)
        self._populate_summary(work_df, sales_col)
        self._draw_scatter(work_df, features)
        self._draw_elbow_chart()
        self._draw_cluster_size(work_df)
        self._draw_revenue_contribution(work_df, sales_col)
        self._draw_region_chart(work_df)
        self._draw_feature_importance(work_df, features)
        self._draw_forecast(work_df, sales_col, cluster_rank, rank_to_tier)
        self._generate_insights(work_df, sales_col, cluster_rank, rank_to_tier, sil_score)
        self._populate_forecast_lists(work_df, sales_col)

        self.export_btn_group_enable(True)
        self.tabs.setCurrentIndex(0)

        # ---- Restore controls + finish loading animation ----
        self.run_btn.setText("▶  Run Clustering")
        self.run_btn.setEnabled(True)
        self.upload_progress.setRange(0, 100)
        self.upload_progress.setValue(100)

        # ---- Fade-in the freshly updated KPI row ----
    

    def _fade_in(self, widget, duration=420):
        effect = QGraphicsOpacityEffect(widget)
        widget.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", widget)
        anim.setDuration(duration)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start(QPropertyAnimation.DeleteWhenStopped)
        widget._fade_anim = anim  # keep a reference so it isn't garbage-collected mid-animation

    # ------------------------------------------------------------------
    # TABLE POPULATION
    # ------------------------------------------------------------------
    def _populate_table(self, table, df, highlight=False):
        table.setSortingEnabled(False)
        table.clear()
        table.setRowCount(len(df))
        table.setColumnCount(len(df.columns))
        table.setHorizontalHeaderLabels([str(c) for c in df.columns])

        for row_idx, (_, row) in enumerate(df.iterrows()):
            for col_idx, col_name in enumerate(df.columns):
                value = row[col_name]
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                if highlight and "Cluster" in df.columns:
                    cluster_id = int(row["Cluster"])
                    color = CHART_PALETTE[cluster_id % len(CHART_PALETTE)]
                    item.setBackground(QColor(color).lighter(178))
                table.setItem(row_idx, col_idx, item)
        table.setSortingEnabled(True)

    def _populate_summary(self, df, sales_col):
        agg_cols = [c for c in self._active_features]
        summary = df.groupby(["Cluster", "Performance_Tier"])[agg_cols].mean().round(1)
        summary["Store_Count"] = df.groupby("Cluster").size().values
        summary = summary.reset_index()
        summary["Risk_Level"] = summary["Performance_Tier"].map(RISK_BY_TIER)
        summary["Recommended_Action"] = summary["Performance_Tier"].map(ACTION_BY_TIER)

        self.summary_table.clear()
        self.summary_table.setRowCount(len(summary))
        self.summary_table.setColumnCount(len(summary.columns))
        self.summary_table.setHorizontalHeaderLabels([str(c) for c in summary.columns])

        for row_idx, (_, row) in enumerate(summary.iterrows()):
            for col_idx, col_name in enumerate(summary.columns):
                item = QTableWidgetItem(str(row[col_name]))
                item.setTextAlignment(Qt.AlignCenter)
                cluster_id = int(row["Cluster"])
                color = CHART_PALETTE[cluster_id % len(CHART_PALETTE)]
                item.setBackground(QColor(color).lighter(178))
                self.summary_table.setItem(row_idx, col_idx, item)

    def _generate_insights(self, df, sales_col, cluster_rank, rank_to_tier, sil_score):
        top_cluster = cluster_rank[0]
        bottom_cluster = cluster_rank[-1]
        top_tier = rank_to_tier[top_cluster]
        bottom_tier = rank_to_tier[bottom_cluster]

        top_avg = df[df["Cluster"] == top_cluster][sales_col].mean()
        overall_avg = df[sales_col].mean()
        bottom_avg = df[df["Cluster"] == bottom_cluster][sales_col].mean()
        top_count = (df["Cluster"] == top_cluster).sum()
        bottom_count = (df["Cluster"] == bottom_cluster).sum()

        pct_above = ((top_avg - overall_avg) / overall_avg * 100) if overall_avg else 0
        pct_below = ((overall_avg - bottom_avg) / overall_avg * 100) if overall_avg else 0

        sizes = df["Cluster"].value_counts()
        largest = sizes.idxmax()

        # ---- Card 1: Best Cluster ----
        self.card_best_cluster.set_text(
            f"'{top_tier}' — {top_count} stores\n"
            f"Avg {sales_col.replace('_',' ')}: {top_avg:.1f}  ({pct_above:.0f}% above network average)"
        )

        # ---- Card 2: Worst Cluster ----
        self.card_worst_cluster.set_text(
            f"'{bottom_tier}' — {bottom_count} stores\n"
            f"Avg {sales_col.replace('_',' ')}: {bottom_avg:.1f}  ({pct_below:.0f}% below network average)"
        )

        # ---- Card 3: Recommendation ----
        self.card_recommendation.set_text(
            f"For '{top_tier}': {ACTION_BY_TIER[top_tier]}\n\n"
            f"For '{bottom_tier}': {ACTION_BY_TIER[bottom_tier]}"
        )

        # ---- Card 4: Business Insight ----
        quality = "well-separated" if sil_score > 0.5 else "moderately overlapping"
        self.card_business_insight.set_text(
            f"Clustering quality (silhouette): {sil_score:.3f} — {quality} groupings.\n"
            f"Largest segment: '{rank_to_tier[largest]}' at {sizes.max()} stores "
            f"({sizes.max() / len(df) * 100:.0f}% of the network)."
        )

        # Plain-text mirror used by the PDF report exporter
        self.insights_panel.setText(
            f"Best Cluster: {self.card_best_cluster.body_label.text()}\n\n"
            f"Worst Cluster: {self.card_worst_cluster.body_label.text()}\n\n"
            f"Recommendation: {self.card_recommendation.body_label.text()}\n\n"
            f"Business Insight: {self.card_business_insight.body_label.text()}"
        )

    # ------------------------------------------------------------------
    # CHARTS
    # ------------------------------------------------------------------
    def _draw_scatter(self, df, features):
        self.figure_scatter.clear()
        ax = self.figure_scatter.add_subplot(111)
        x_col = "Monthly_Sales_K" if "Monthly_Sales_K" in features else features[0]
        y_col = "Foot_Traffic" if "Foot_Traffic" in features else (features[1] if len(features) > 1 else features[0])

        for cluster_id in sorted(df["Cluster"].unique()):
            subset = df[df["Cluster"] == cluster_id]
            tier = subset["Performance_Tier"].iloc[0]
            ax.scatter(subset[x_col], subset[y_col], label=tier, s=70, alpha=0.88,
                       color=CHART_PALETTE[cluster_id % len(CHART_PALETTE)],
                       edgecolors="white", linewidths=0.8, zorder=3)
        ax.set_xlabel(x_col.replace("_", " "), fontsize=9.5, color="#334155")
        ax.set_ylabel(y_col.replace("_", " "), fontsize=9.5, color="#334155")
        style_ax(ax, "Store Segments by Sales & Traffic")
        style_legend(ax, loc="best")
        self.figure_scatter.tight_layout()
        self.canvas_scatter.draw()

    def _draw_elbow_chart(self):
        self.figure_elbow.clear()
        ax = self.figure_elbow.add_subplot(111)
        if self.elbow_data:
            k_values, scores = self.elbow_data
            ax.plot(k_values, scores, marker="o", color=YELLOW_DARK, linewidth=2.4,
                    markersize=7, markerfacecolor=YELLOW, markeredgecolor="white", zorder=3)
            ax.fill_between(k_values, scores, min(scores) - 0.02, color=YELLOW, alpha=0.12)
            best_idx = int(np.argmax(scores))
            ax.scatter([k_values[best_idx]], [scores[best_idx]], s=140, facecolor="none",
                       edgecolor=NAVY, linewidths=2, zorder=4, label=f"Best k = {k_values[best_idx]}")
            ax.set_xlabel("k (number of clusters)", fontsize=9.5, color="#334155")
            ax.set_ylabel("Silhouette Score", fontsize=9.5, color="#334155")
            style_ax(ax, "Optimal Cluster Count (Elbow / Silhouette)")
            style_legend(ax, loc="best")
        else:
            style_ax(ax)
            ax.text(0.5, 0.5, "Click 'Auto-detect Optimal K'\nin the sidebar to generate this chart",
                    ha="center", va="center", fontsize=10, color="#94A3B8", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
        self.figure_elbow.tight_layout()
        self.canvas_elbow.draw()

    def _draw_cluster_size(self, df):
        self.figure_size.clear()
        ax = self.figure_size.add_subplot(111)
        ax.set_title(
    "Cluster Size Distribution\nStore Count per Performance Tier",
    fontsize=14,
    fontweight="bold",
    pad=20
)
        counts = df.groupby("Performance_Tier").size().sort_values(ascending=False)
        colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(counts))]
        bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
        for bar, val in zip(bars, counts.values):
            ax.annotate(str(val), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)
        ax.set_ylabel("Number of Stores", fontsize=9.5, color="#334155")
        ax.tick_params(axis="x", rotation=18, labelsize=8.5)
        style_ax(ax, "Store Count per Performance Tier")
        self.figure_size.tight_layout()
        self.canvas_size.draw()

    def _draw_revenue_contribution(self, df, sales_col):
        self.figure_revenue.clear()
        ax = self.figure_revenue.add_subplot(111)
        if sales_col in df.columns:
            contrib = df.groupby("Performance_Tier")[sales_col].sum().sort_values(ascending=False)
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(contrib))]
            wedges, texts, autotexts = ax.pie(
                contrib.values, labels=contrib.index, autopct="%1.0f%%", colors=colors,
                textprops={"fontsize": 8.5, "color": "#334155"},
                wedgeprops={"edgecolor": "white", "linewidth": 2},
                pctdistance=0.8, startangle=90,
            )
            for at in autotexts:
                at.set_color("white"); at.set_fontweight("bold")
            centre_circle = Circle((0, 0), 0.45, fc="white")
            ax.add_artist(centre_circle)
            ax.set_title("Revenue Contribution by Cluster", fontsize=11, fontweight="bold", color=NAVY, pad=10)
        self.figure_revenue.tight_layout()
        self.canvas_revenue.draw()

    def _draw_region_chart(self, df):
        self.figure_region.clear()
        ax = self.figure_region.add_subplot(111)
        if "Region" in df.columns:
            counts = df["Region"].value_counts()
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(counts))]
            ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
            ax.set_ylabel("Number of Stores", fontsize=9.5, color="#334155")
            style_ax(ax, "Regional Store Distribution")
        else:
            style_ax(ax)
            ax.text(0.5, 0.5, "No 'Region' column found in this dataset",
                    ha="center", va="center", fontsize=10, color="#94A3B8", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
        self.figure_region.tight_layout()
        self.canvas_region.draw()

    def _draw_feature_importance(self, df, features):
        self.figure_importance.clear()
        ax = self.figure_importance.add_subplot(111)
        ratios = []
        for feat in features:
            overall_var = df[feat].var()
            within_var = df.groupby("Cluster")[feat].var().mean()
            ratio = (overall_var / within_var) if within_var and within_var > 0 else 0
            ratios.append(ratio)
        order = np.argsort(ratios)[::-1]
        sorted_feats = [features[i].replace("_", " ") for i in order]
        sorted_ratios = [ratios[i] for i in order]
        colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(sorted_feats))]
        bars = ax.barh(sorted_feats, sorted_ratios, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
        for bar, val in zip(bars, sorted_ratios):
            ax.annotate(f"{val:.2f}", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        ha="left", va="center", fontsize=8.5, fontweight="bold", color=NAVY,
                        xytext=(4, 0), textcoords="offset points")
        ax.set_xlabel("Relative Importance (variance ratio)", fontsize=9.5, color="#334155")
        ax.invert_yaxis()
        style_ax(ax, "Which Features Drive the Clustering")
        self.figure_importance.tight_layout()
        self.canvas_importance.draw()

    def _draw_forecast(self, df, sales_col, cluster_rank, rank_to_tier):
        self.figure_forecast.clear()
        ax = self.figure_forecast.add_subplot(111)
        months = list(range(0, 7))
        growth_by_tier = {
            "Top Performer": 0.04, "Strong": 0.025, "Average": 0.01,
            "Needs Attention": -0.005, "Underperforming": -0.02, "Critical": -0.04,
        }
        for cid in cluster_rank:
            tier = rank_to_tier[cid]
            base = df[df["Cluster"] == cid][sales_col].mean() if sales_col in df.columns else 0
            rate = growth_by_tier.get(tier, 0)
            projection = [base * ((1 + rate) ** m) for m in months]
            color = CHART_PALETTE[cid % len(CHART_PALETTE)]
            ax.plot(months, projection, marker="o", label=tier, color=color, linewidth=2.4,
                    markersize=6, markerfacecolor="white", markeredgewidth=1.8, zorder=3)
            ax.fill_between(months, projection, alpha=0.08, color=color)
        ax.set_xlabel("Months Ahead (illustrative)", fontsize=9.5, color="#334155")
        ax.set_ylabel(f"Projected {sales_col.replace('_',' ')}", fontsize=9.5, color="#334155")
        style_ax(ax, "6-Month Illustrative Sales Projection by Tier")
        style_legend(ax, loc="upper left", ncol=2)
        self.figure_forecast.tight_layout()
        self.canvas_forecast.draw()

    def _populate_forecast_lists(self, df, sales_col):
        self.invest_list.clear()
        self.risk_list.clear()

        id_col = "Store_Name" if "Store_Name" in df.columns else ("Store_ID" if "Store_ID" in df.columns else df.columns[0])

        top_tier_df = df[df["Performance_Tier"] == "Top Performer"]
        if top_tier_df.empty:
            top_tier_df = df.sort_values(sales_col, ascending=False) if sales_col in df.columns else df
        for _, row in top_tier_df.head(8).iterrows():
            self.invest_list.addItem(f"⭐  {row[id_col]}")

        risk_df = df[df["Risk_Level"] == "High"]
        if risk_df.empty:
            risk_df = df.sort_values(sales_col, ascending=True) if sales_col in df.columns else df
        for _, row in risk_df.head(8).iterrows():
            self.risk_list.addItem(f"⚠️  {row[id_col]}")

    # ------------------------------------------------------------------
    # EXPORTS
    # ------------------------------------------------------------------
    def export_excel(self):
        if self.result_df is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export to Excel", "clustered_stores.xlsx", "Excel Files (*.xlsx)")
        if not path:
            return
        try:
            self.result_df.to_excel(path, index=False, engine="openpyxl")
            QMessageBox.information(self, "Exported", f"Excel report saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))

    def export_csv(self):
        if self.result_df is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export to CSV", "clustered_stores.csv", "CSV Files (*.csv)")
        if not path:
            return
        self.result_df.to_csv(path, index=False)
        QMessageBox.information(self, "Exported", f"CSV saved to:\n{path}")

    def export_pdf(self):
        if self.result_df is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export PDF Report", "cluster_report.pdf", "PDF Files (*.pdf)")
        if not path:
            return
        try:
            with PdfPages(path) as pdf:
                # ---- Cover page: navy header band + KPI strip + insights ----
                fig = Figure(figsize=(8.27, 11.69))
                # Navy header band
                header_ax = fig.add_axes([0, 0.90, 1, 0.10])
                header_ax.axis("off")
                header_ax.add_patch(FancyBboxPatch(
                    (0, 0), 1, 1, boxstyle="square,pad=0", transform=header_ax.transAxes,
                    facecolor=NAVY, edgecolor="none"))
                header_ax.text(0.05, 0.62, "Store Performance Clustering", fontsize=18, fontweight="bold",
                               color="white", transform=header_ax.transAxes, va="center")
                header_ax.text(0.05, 0.22, "AI-Powered Retail Segmentation — Analysis Report",
                               fontsize=10, color="#CBD5E1", transform=header_ax.transAxes, va="center")
                header_ax.add_patch(Rectangle(
                    (0.93, 0.3), 0.045, 0.4, transform=header_ax.transAxes, facecolor=YELLOW, edgecolor="none"))

                body_ax = fig.add_axes([0.06, 0.06, 0.88, 0.80])
                body_ax.axis("off")

                meta_lines = [
                    f"Prepared by:  Fatima Shafiq  (Mtech-AI26084)",
                    f"Generated:  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
                    f"Total Stores:  {len(self.result_df)}      Clusters:  {self.result_df['Cluster'].nunique()}",
                ]
                body_ax.text(0, 0.98, "\n".join(meta_lines), va="top", fontsize=10, color="#334155")

                body_ax.text(0, 0.82, "AI-GENERATED INSIGHTS", fontsize=12, fontweight="bold", color=NAVY)
                body_ax.add_line(Line2D([0, 0.25], [0.805, 0.805], color=YELLOW, linewidth=2.5))

                insight_text = self.insights_panel.toPlainText()
                body_ax.text(0, 0.76, insight_text, va="top", fontsize=9.5, color="#1E293B", wrap=True,
                             linespacing=1.7)

                fig.text(0.5, 0.02, "Store Performance Clustering — Enterprise Analytics Edition   |   Page 1",
                         ha="center", fontsize=8, color="#94A3B8")
                pdf.savefig(fig)
                fig.clear()

                # ---- Chart pages ----
                chart_pages = [
                    (self.figure_scatter, "Cluster Visualization"),
                    (self.figure_size, "Cluster Size Distribution"),
                    (self.figure_revenue, "Revenue Contribution"),
                    (self.figure_importance, "Feature Importance"),
                    (self.figure_forecast, "Forecast & Insights"),
                ]
                page_num = 2
                for fig_obj, page_title in chart_pages:
                    if fig_obj.get_axes():
                        fig_obj.suptitle(page_title, fontsize=13, fontweight="bold", color=NAVY, y=1.02)
                        fig_obj.text(0.5, -0.02,
                                     f"Store Performance Clustering — Enterprise Analytics Edition   |   Page {page_num}",
                                     ha="center", fontsize=7.5, color="#94A3B8")
                        pdf.savefig(fig_obj, bbox_inches="tight")
                        page_num += 1
            QMessageBox.information(self, "Exported", f"Corporate PDF report saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))

    def export_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Dashboard as PNG", "dashboard.png", "PNG Files (*.png)")
        if not path:
            return
        pixmap = self.tabs.grab()
        pixmap.save(path, "PNG")
        QMessageBox.information(self, "Exported", f"Dashboard snapshot saved to:\n{path}")

    def print_report(self):
        try:
            from PyQt5.QtPrintSupport import QPrinter, QPrintDialog
            from PyQt5.QtGui import QPainter
            printer = QPrinter(QPrinter.HighResolution)
            dialog = QPrintDialog(printer, self)
            if dialog.exec_() == QPrintDialog.Accepted:
                painter = QPainter(printer)
                pixmap = self.tabs.grab()
                painter.drawPixmap(0, 0, pixmap)
                painter.end()
        except Exception as e:
            QMessageBox.critical(self, "Print Failed", str(e))


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = StoreClusteringApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
