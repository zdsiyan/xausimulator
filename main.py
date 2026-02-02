import os
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import random
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ===================== 1. 核心配置 =====================
USE_REAL_DATA = False # 是否使用真实数据
REAL_DATA_CSV = "env/xauusd_202601_1h.csv" # 真实数据文件路径

INIT_PRICE = 2050.0
HOUR_K_COUNT = 50
BB_PERIOD = 20
BB_STD = 2
RSI_PERIOD = 14
POINT_VALUE = 10
REFRESH_INTERVAL = 2000
INIT_CAPITAL = 1000.0
MARGIN_PER_001LOT = 10.0
LIQUIDATION_RATIO = 0.2
LIQUIDATION_THRESHOLD = INIT_CAPITAL * LIQUIDATION_RATIO

# ===================== 2. 真实数据加载 =====================
def load_real_xauusd_data(csv_path, init_k_count=HOUR_K_COUNT):
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
        required_cols = ['time', 'open', 'high', 'low', 'close', 'volume']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV缺少必要列：{required_cols}")
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values('time').reset_index(drop=True)
        df[['open', 'high', 'low', 'close', 'volume']] = df[['open', 'high', 'low', 'close', 'volume']].fillna(method='ffill')
        df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].round(2)
        df['volume'] = df['volume'].astype(int)
        init_df = df.head(init_k_count).copy()
        full_df = df.copy()
        print(f"✅ 真实数据加载成功：共{len(full_df)}根1H K线 | 初始化显示{len(init_df)}根")
        return init_df, full_df
    except Exception as e:
        messagebox.showerror("数据加载失败", str(e))
        raise SystemExit(1)

# ===================== 3. 模拟器类（核心升级：多空双向交易） =====================
class XAUUSDSimulator:
    def __init__(self):
        self.use_real_data = USE_REAL_DATA
        self.real_data_full = None
        self.current_k_index = HOUR_K_COUNT - 1
        self.times = []
        self.open_prices = []
        self.high_prices = []
        self.low_prices = []
        self.close_prices = []
        self.volumes = []

        # 加载数据
        if self.use_real_data:
            init_df, full_df = load_real_xauusd_data(REAL_DATA_CSV)
            self.real_data_full = full_df
            self.times = init_df['time'].tolist()
            self.open_prices = init_df['open'].tolist()
            self.high_prices = init_df['high'].tolist()
            self.low_prices = init_df['low'].tolist()
            self.close_prices = init_df['close'].tolist()
            self.volumes = init_df['volume'].tolist()
        else:
            self.times = [datetime.now() - timedelta(hours=i) for i in range(HOUR_K_COUNT)][::-1]
            self.open_prices = self._generate_price_series(INIT_PRICE, HOUR_K_COUNT)
            self.high_prices = [o + random.uniform(5, 20) for o in self.open_prices]
            self.low_prices = [o - random.uniform(5, 20) for o in self.open_prices]
            self.close_prices = [self._get_close(o, h, l) for o, h, l in zip(self.open_prices, self.high_prices, self.low_prices)]
            self.volumes = [random.randint(1000, 5000) if c >= o else random.randint(500, 3000) for c, o in zip(self.close_prices, self.open_prices)]

        # 多空双向交易变量（核心新增）
        self.long_position = 0.0    # 多单持仓手数（正数）
        self.long_avg_price = 0.0   # 多单平均开仓价
        self.short_position = 0.0   # 空单持仓手数（正数）
        self.short_avg_price = 0.0  # 空单平均开仓价
        self.long_profit = 0.0      # 多单实时浮盈
        self.short_profit = 0.0     # 空单实时浮盈
        self.total_profit = 0.0     # 总浮盈

        # 资金管理变量
        self.initial_capital = INIT_CAPITAL
        self.current_capital = INIT_CAPITAL
        self.margin_used = 0.0      # 总占用保证金（多空累加）
        self.available_fund = self.current_capital - self.margin_used

    # 模拟数据生成
    def _generate_price_series(self, start, count):
        prices = [start]
        for _ in range(count-1):
            change = random.uniform(-15, 15)
            prices.append(round(prices[-1] + change, 2))
        return prices
    def _get_close(self, open_p, high_p, low_p):
        return round(random.uniform(min(open_p, low_p + 2), max(open_p, high_p - 2)), 2)

    # 指标计算（不变）
    def calc_bollinger_bands(self):
        closes = np.array(self.close_prices)
        n = BB_PERIOD
        middle = np.convolve(closes, np.ones(n)/n, mode='valid')
        pad_left = (len(closes) - len(middle)) // 2
        pad_right = len(closes) - len(middle) - pad_left
        middle = np.pad(middle, (pad_left, pad_right), 'edge')
        std = np.array([np.std(closes[max(0, i-n+1):i+1]) for i in range(len(closes))])
        upper = middle + BB_STD * std
        lower = middle - BB_STD * std
        return upper, middle, lower
    def calc_rsi(self):
        closes = np.array(self.close_prices)
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.convolve(gains, np.ones(RSI_PERIOD)/RSI_PERIOD, mode='same')
        avg_loss = np.convolve(losses, np.ones(RSI_PERIOD)/RSI_PERIOD, mode='same')
        avg_loss[avg_loss == 0] = 0.001
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        rsi = np.pad(rsi, (1, 0), 'constant', constant_values=50)
        return rsi

    # K线更新（不变）
    def update_kline(self):
        if self.use_real_data:
            self.current_k_index += 1
            if self.current_k_index >= len(self.real_data_full):
                messagebox.showinfo("数据播放完成", "✅ 2025年1月真实数据已全部播放完毕！")
                return
            next_k = self.real_data_full.iloc[self.current_k_index]
            self.times.append(next_k['time'])
            self.open_prices.append(next_k['open'])
            self.high_prices.append(next_k['high'])
            self.low_prices.append(next_k['low'])
            self.close_prices.append(next_k['close'])
            self.volumes.append(next_k['volume'])
            self.times = self.times[-HOUR_K_COUNT:]
            self.open_prices = self.open_prices[-HOUR_K_COUNT:]
            self.high_prices = self.high_prices[-HOUR_K_COUNT:]
            self.low_prices = self.low_prices[-HOUR_K_COUNT:]
            self.close_prices = self.close_prices[-HOUR_K_COUNT:]
            self.volumes = self.volumes[-HOUR_K_COUNT:]
        else:
            last_open = self.open_prices[-1]
            new_open = round(last_open + random.uniform(-15, 15), 2)
            new_high = round(new_open + random.uniform(5, 20), 2)
            new_low = round(new_open - random.uniform(5, 20), 2)
            new_close = self._get_close(new_open, new_high, new_low)
            new_volume = random.randint(1000, 5000) if new_close >= new_open else random.randint(500, 3000)
            new_time = self.times[-1] + timedelta(hours=1)
            self.times.append(new_time)
            self.open_prices.append(new_open)
            self.high_prices.append(new_high)
            self.low_prices.append(new_low)
            self.close_prices.append(new_close)
            self.volumes.append(new_volume)
            self.times = self.times[-HOUR_K_COUNT:]
            self.open_prices = self.open_prices[-HOUR_K_COUNT:]
            self.high_prices = self.high_prices[-HOUR_K_COUNT:]
            self.low_prices = self.low_prices[-HOUR_K_COUNT:]
            self.close_prices = self.close_prices[-HOUR_K_COUNT:]
            self.volumes = self.volumes[-HOUR_K_COUNT:]

        # 更新多空浮盈
        self._update_profit()
        # 爆仓检查
        self._check_liquidation()

    # 核心新增：多空浮盈计算
    def _update_profit(self):
        current_price = self.close_prices[-1]
        # 多单浮盈：（最新价 - 多单均价）× 手数 × 点值
        if self.long_position > 0:
            self.long_profit = round((current_price - self.long_avg_price) * self.long_position * POINT_VALUE, 2)
        else:
            self.long_profit = 0.0
        # 空单浮盈：（空单均价 - 最新价）× 手数 × 点值
        if self.short_position > 0:
            self.short_profit = round((self.short_avg_price - current_price) * self.short_position * POINT_VALUE, 2)
        else:
            self.short_profit = 0.0
        # 总浮盈
        self.total_profit = round(self.long_profit + self.short_profit, 2)
        # 更新可用资金
        self.available_fund = round(self.current_capital - self.margin_used + self.total_profit, 2)

    # 爆仓检查（不变，基于总净资产）
    def _check_liquidation(self):
        remaining_fund = round(self.current_capital + self.total_profit, 2)
        if remaining_fund <= LIQUIDATION_THRESHOLD and (self.long_position > 0 or self.short_position > 0):
            # 平掉所有持仓
            self.close_all()
            messagebox.showerror("爆仓提醒", f"浮亏过大触发爆仓！\n剩余本金：{self.current_capital} 美金\n本次爆仓亏损：{abs(self.total_profit)} 美金\n已自动全部平仓！")

    # 核心新增：多单开仓/追加
    def open_long(self, lot):
        current_price = self.close_prices[-1]
        required_margin = round(lot / 0.01 * MARGIN_PER_001LOT, 2)
        if self.available_fund < required_margin:
            messagebox.showerror("资金不足", f"可用资金不足，无法开多！\n所需保证金：{required_margin} 美金\n可用资金：{self.available_fund} 美金")
            return
        if self.long_position == 0:
            # 首次开多
            self.long_position = lot
            self.long_avg_price = current_price
        else:
            # 追加多单，加权平均
            total_hand = self.long_position + lot
            total_cost = self.long_position * self.long_avg_price + lot * current_price
            self.long_avg_price = round(total_cost / total_hand, 2)
            self.long_position = total_hand
        # 更新保证金
        self.margin_used = round(self.margin_used + required_margin, 2)
        self.available_fund = round(self.current_capital - self.margin_used + self.total_profit, 2)
        # 立即更新浮盈
        self._update_profit()
        messagebox.showinfo("开多成功", f"买入{lot}手多单 | 总多仓：{self.long_position}手\n多单均价：{self.long_avg_price} | 累计保证金：{self.margin_used} 美金")

    # 核心新增：空单开仓/追加
    def open_short(self, lot):
        current_price = self.close_prices[-1]
        required_margin = round(lot / 0.01 * MARGIN_PER_001LOT, 2)
        if self.available_fund < required_margin:
            messagebox.showerror("资金不足", f"可用资金不足，无法开空！\n所需保证金：{required_margin} 美金\n可用资金：{self.available_fund} 美金")
            return
        if self.short_position == 0:
            # 首次开空
            self.short_position = lot
            self.short_avg_price = current_price
        else:
            # 追加空单，加权平均
            total_hand = self.short_position + lot
            total_cost = self.short_position * self.short_avg_price + lot * current_price
            self.short_avg_price = round(total_cost / total_hand, 2)
            self.short_position = total_hand
        # 更新保证金
        self.margin_used = round(self.margin_used + required_margin, 2)
        self.available_fund = round(self.current_capital - self.margin_used + self.total_profit, 2)
        # 立即更新浮盈
        self._update_profit()
        messagebox.showinfo("开空成功", f"卖出{lot}手空单 | 总空仓：{self.short_position}手\n空单均价：{self.short_avg_price} | 累计保证金：{self.margin_used} 美金")

    # 核心新增：一键平多单
    def close_long(self):
        if self.long_position == 0:
            messagebox.showwarning("提示", "无多单可平！")
            return
        # 计算多单平仓盈亏
        final_profit = self.long_profit
        self.current_capital = round(self.current_capital + final_profit, 2)
        # 释放多单保证金
        released_margin = round(self.long_position / 0.01 * MARGIN_PER_001LOT, 2)
        self.margin_used = round(self.margin_used - released_margin, 2)
        # 重置多单变量
        self.long_position = 0.0
        self.long_avg_price = 0.0
        self.long_profit = 0.0
        # 更新总浮盈和可用资金
        self.total_profit = round(self.long_profit + self.short_profit, 2)
        self.available_fund = round(self.current_capital - self.margin_used + self.total_profit, 2)
        # 弹窗提示
        if final_profit >= 0:
            messagebox.showinfo("平多成功（盈利）", f"平掉所有多单！\n多单盈亏：+{final_profit} 美金\n当前本金：{self.current_capital} 美金")
        else:
            messagebox.showinfo("平多成功（亏损）", f"平掉所有多单！\n多单盈亏：{final_profit} 美金\n当前本金：{self.current_capital} 美金")

    # 核心新增：一键平空单
    def close_short(self):
        if self.short_position == 0:
            messagebox.showwarning("提示", "无空单可平！")
            return
        # 计算空单平仓盈亏
        final_profit = self.short_profit
        self.current_capital = round(self.current_capital + final_profit, 2)
        # 释放空单保证金
        released_margin = round(self.short_position / 0.01 * MARGIN_PER_001LOT, 2)
        self.margin_used = round(self.margin_used - released_margin, 2)
        # 重置空单变量
        self.short_position = 0.0
        self.short_avg_price = 0.0
        self.short_profit = 0.0
        # 更新总浮盈和可用资金
        self.total_profit = round(self.long_profit + self.short_profit, 2)
        self.available_fund = round(self.current_capital - self.margin_used + self.total_profit, 2)
        # 弹窗提示
        if final_profit >= 0:
            messagebox.showinfo("平空成功（盈利）", f"平掉所有空单！\n空单盈亏：+{final_profit} 美金\n当前本金：{self.current_capital} 美金")
        else:
            messagebox.showinfo("平空成功（亏损）", f"平掉所有空单！\n空单盈亏：{final_profit} 美金\n当前本金：{self.current_capital} 美金")

    # 一键平仓（平所有多空仓，原有功能升级）
    def close_all(self):
        if self.long_position == 0 and self.short_position == 0:
            messagebox.showwarning("提示", "无持仓可平！")
            return
        # 计算总盈亏
        final_profit = self.total_profit
        self.current_capital = round(self.current_capital + final_profit, 2)
        # 重置所有持仓和保证金
        self.long_position = 0.0
        self.long_avg_price = 0.0
        self.short_position = 0.0
        self.short_avg_price = 0.0
        self.long_profit = 0.0
        self.short_profit = 0.0
        self.total_profit = 0.0
        self.margin_used = 0.0
        self.available_fund = self.current_capital
        # 弹窗提示
        if final_profit >= 0:
            messagebox.showinfo("平仓成功（盈利）", f"平掉所有多空单！\n总盈亏：+{final_profit} 美金\n当前本金：{self.current_capital} 美金")
        else:
            messagebox.showinfo("平仓成功（亏损）", f"平掉所有多空单！\n总盈亏：{final_profit} 美金\n当前本金：{self.current_capital} 美金")

# ===================== 4. UI类（升级：多空按钮布局+状态显示） =====================
class TradingUI:
    def __init__(self, root):
        # 中文乱码修复
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'WenQuanYi Zen Hei']
        plt.rcParams['axes.unicode_minus'] = False

        self.root = root
        self.root.title(f"XAUUSD 双向模拟交易器 | {'【2025年1月真实数据】' if USE_REAL_DATA else '【模拟数据】'}（1000刀本金+爆仓）")
        self.root.geometry("1400x900")  # 加高窗口适配新按钮

        self.sim = XAUUSDSimulator()

        # 绘图布局
        self.fig = plt.figure(figsize=(14, 7))
        self.ax1 = self.fig.add_subplot(2, 2, (1,2))
        self.ax2 = self.fig.add_subplot(2, 2, 3)
        self.ax3 = self.fig.add_subplot(2, 2, 4)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().grid(row=0, column=0, columnspan=6, padx=10, pady=10)

        # 按钮布局（三行：多单、空单、平仓）
        # 第一行：多单按钮
        ttk.Button(root, text="买0.01手（多）", command=lambda: self.sim.open_long(0.01), width=15).grid(row=1, column=0, padx=5, pady=5)
        ttk.Button(root, text="买0.02手（多）", command=lambda: self.sim.open_long(0.02), width=15).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(root, text="买0.03手（多）", command=lambda: self.sim.open_long(0.03), width=15).grid(row=1, column=2, padx=5, pady=5)
        # 第二行：空单按钮
        ttk.Button(root, text="空0.01手（空）", command=lambda: self.sim.open_short(0.01), width=15).grid(row=2, column=0, padx=5, pady=5)
        ttk.Button(root, text="空0.02手（空）", command=lambda: self.sim.open_short(0.02), width=15).grid(row=2, column=1, padx=5, pady=5)
        ttk.Button(root, text="空0.03手（空）", command=lambda: self.sim.open_short(0.03), width=15).grid(row=2, column=2, padx=5, pady=5)
        # 第三行：平仓按钮
        ttk.Button(root, text="一键平多单", command=self.sim.close_long, width=15, style="Accent.TButton").grid(row=3, column=0, padx=5, pady=5)
        ttk.Button(root, text="一键平空单", command=self.sim.close_short, width=15, style="Accent.TButton").grid(row=3, column=1, padx=5, pady=5)
        ttk.Button(root, text="一键平仓", command=self.sim.close_all, width=15, style="Accent.TButton").grid(row=3, column=2, padx=5, pady=5)

        # 状态显示（升级：多空分开显示）
        self.status_label1 = ttk.Label(root, text=self._get_capital_text(), font=("Arial", 11))
        self.status_label1.grid(row=4, column=0, columnspan=6, pady=2, sticky='w')
        self.status_label2 = ttk.Label(root, text=self._get_trade_text(), font=("Arial", 11))
        self.status_label2.grid(row=5, column=0, columnspan=6, pady=2, sticky='w')

        # 初始化绘图+刷新
        self.update_chart()
        self.root.after(REFRESH_INTERVAL, self.refresh_all)

    def _get_capital_text(self):
        return (f"【资金信息】初始本金：{self.sim.initial_capital} 美金 | 当前本金：{self.sim.current_capital} 美金 "
                f"| 可用资金：{self.sim.available_fund} 美金 | 已用保证金：{self.sim.margin_used} 美金 "
                f"| 爆仓阈值：{LIQUIDATION_THRESHOLD} 美金")
    def _get_trade_text(self):
        long_pl = f"多单浮盈：+{self.sim.long_profit} 美金" if self.sim.long_profit >= 0 else f"多单浮亏：{self.sim.long_profit} 美金"
        short_pl = f"空单浮盈：+{self.sim.short_profit} 美金" if self.sim.short_profit >= 0 else f"空单浮亏：{self.sim.short_profit} 美金"
        total_pl = f"总浮盈：+{self.sim.total_profit} 美金" if self.sim.total_profit >= 0 else f"总浮亏：{self.sim.total_profit} 美金"
        return (f"【交易信息】多单持仓：{self.sim.long_position}手 | 空单持仓：{self.sim.short_position}手 "
                f"| 多单均价：{self.sim.long_avg_price if self.sim.long_position>0 else '-'} | 空单均价：{self.sim.short_avg_price if self.sim.short_position>0 else '-'} "
                f"| {long_pl} | {short_pl} | {total_pl} | 最新价：{self.sim.close_prices[-1]}")

    def update_chart(self):
        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()
        times = self.sim.times
        opens, highs, lows, closes = self.sim.open_prices, self.sim.high_prices, self.sim.low_prices, self.sim.close_prices
        volumes = self.sim.volumes
        upper, middle, lower = self.sim.calc_bollinger_bands()
        rsi = self.sim.calc_rsi()

        # K线+布林带
        self.ax1.plot(times, middle, 'b-', label='布林中轨(SMA20)', linewidth=1.2)
        self.ax1.plot(times, upper, 'r--', label='布林上轨(+2σ)', linewidth=1)
        self.ax1.plot(times, lower, 'g--', label='布林下轨(-2σ)', linewidth=1)
        for i in range(len(times)):
            color = 'green' if closes[i] >= opens[i] else 'red'
            self.ax1.vlines(times[i], lows[i], highs[i], color=color, linewidth=1)
            self.ax1.vlines(times[i], opens[i], closes[i], color=color, linewidth=3)
        self.ax1.set_title(f"XAUUSD 1H K线+标准布林带 | {'真实数据' if USE_REAL_DATA else '模拟数据'}", fontsize=12)
        self.ax1.legend(fontsize=9)
        self.ax1.tick_params(axis='x', rotation=45)

        # RSI
        self.ax2.plot(times, rsi, 'purple', label='RSI(14)', linewidth=1.5)
        self.ax2.axhline(70, color='red', linestyle='--', linewidth=1, label='超买线(70)')
        self.ax2.axhline(30, color='green', linestyle='--', linewidth=1, label='超卖线(30)')
        self.ax2.set_title("RSI指标（超买/超卖）", fontsize=12)
        self.ax2.legend(fontsize=9)
        self.ax2.tick_params(axis='x', rotation=45)

        # 成交量
        colors = ['green' if c >= o else 'red' for c, o in zip(closes, opens)]
        self.ax3.bar(times, volumes, color=colors, alpha=0.6, width=0.03)
        self.ax3.set_title("成交量（涨绿跌红）", fontsize=12)
        self.ax3.tick_params(axis='x', rotation=45)

        # 布局刷新
        self.fig.tight_layout()
        self.canvas.draw()
        self.status_label1.config(text=self._get_capital_text())
        self.status_label2.config(text=self._get_trade_text())

    def refresh_all(self):
        self.sim.update_kline()
        self.update_chart()
        self.root.after(REFRESH_INTERVAL, self.refresh_all)

# ===================== 5. 启动程序 =====================
if __name__ == "__main__":
    root = tk.Tk()
    app = TradingUI(root)
    root.mainloop()