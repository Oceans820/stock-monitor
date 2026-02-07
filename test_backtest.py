import pandas as pd
import numpy as np
from backtest import BacktestEngine, ma_cross_strategy

# 创建示例数据
dates = pd.date_range('2020-01-01', '2020-03-31', freq='B')

# 根据dates长度生成价格数据
n = len(dates)
prices = np.sin(np.arange(n) * 0.1) * 20 + 100

# 创建DataFrame
df = pd.DataFrame({
    'trade_date': dates,
    'open': prices,
    'high': prices * 1.02,
    'low': prices * 0.98,
    'close': prices,
    'vol': np.random.randint(100000, 1000000, n),
    'amount': prices * np.random.randint(100000, 1000000, n)
})

# 计算移动平均线
df['MA5'] = df['close'].rolling(window=5).mean()
df['MA20'] = df['close'].rolling(window=20).mean()

# 打印数据信息
print("示例数据预览:")
print(df.head())
print("\n")

# 创建回测引擎实例
engine = BacktestEngine(df, initial_capital=100000, commission_rate=0.0003)

# 使用MA金叉死叉策略
strategy = ma_cross_strategy(short_window=5, long_window=20)

# 运行策略
equity_curve = engine.run_strategy(strategy)

# 打印回测结果
print("回测结果:")
print(equity_curve.tail())
print("\n")

# 获取性能指标
metrics = engine.get_metrics()
print("性能指标:")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")
print("\n")

# 获取交易记录
print("交易记录:")
trade_log = engine.get_trade_log()
print(trade_log)
print("\n")

# 获取交易流水
print("交易流水:")
transaction_log = engine.get_transaction_log()
print(transaction_log)