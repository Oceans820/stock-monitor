
import pandas as pd
import numpy as np

class BacktestEngine:
    def __init__(self, df, initial_capital=100000, commission_rate=0.0003):
        self.df = df.copy()
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.positions = [] # list of dicts: {'date', 'type', 'price', 'size', 'commission', 'balance'}
        self.current_position = 0 # current shares held
        self.cash = initial_capital
        self.equity_curve = []
        
    def run_strategy(self, signal_func):
        """
        signal_func: function(row, prev_row) -> 1 (buy), -1 (sell), 0 (hold)
        """
        self.df = self.df.sort_values('trade_date').reset_index(drop=True)
        
        # Pre-calculate signals to avoid slow row iteration if possible, 
        # but for flexibility we might iterate or vectorise.
        # Let's iterate for simplicity and clarity in "AI" logic simulation.
        
        for i in range(1, len(self.df)):
            curr_row = self.df.iloc[i]
            prev_row = self.df.iloc[i-1]
            
            signal = signal_func(curr_row, prev_row, self.df.iloc[:i+1])
            
            price = curr_row['close']
            date = curr_row['trade_date']
            
            if signal == 1 and self.current_position == 0:
                # Buy All
                size = int(self.cash / (price * (1 + self.commission_rate)) / 100) * 100
                if size > 0:
                    cost = size * price
                    comm = cost * self.commission_rate
                    self.cash -= (cost + comm)
                    self.current_position = size
                    self.positions.append({
                        'date': date, 'type': 'buy', 'price': price, 'size': size, 
                        'commission': comm, 'balance': self.cash
                    })
            
            elif signal == -1 and self.current_position > 0:
                # Sell All
                revenue = self.current_position * price
                comm = revenue * self.commission_rate
                self.cash += (revenue - comm)
                self.positions.append({
                    'date': date, 'type': 'sell', 'price': price, 'size': self.current_position, 
                    'commission': comm, 'balance': self.cash
                })
                self.current_position = 0
            
            # Record daily equity
            equity = self.cash + (self.current_position * price)
            self.equity_curve.append({'date': date, 'equity': equity})
            
        return pd.DataFrame(self.equity_curve)

    def calculate_max_drawdown(self):
        """计算最大回撤"""
        if not self.equity_curve:
            return 0
            
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df['cummax'] = equity_df['equity'].cummax()
        equity_df['drawdown'] = (equity_df['equity'] - equity_df['cummax']) / equity_df['cummax']
        return equity_df['drawdown'].min()

    def get_metrics(self):
        if not self.equity_curve:
            return {}
            
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df['returns'] = equity_df['equity'].pct_change()
        
        total_return = (equity_df['equity'].iloc[-1] - self.initial_capital) / self.initial_capital
        annual_return = 0 # To be implemented if needed
        
        # Max Drawdown
        max_drawdown = self.calculate_max_drawdown()
        
        # Win Rate
        trades = []
        buy_price = 0
        for p in self.positions:
            if p['type'] == 'buy':
                buy_price = p['price']
            elif p['type'] == 'sell':
                trades.append(p['price'] - buy_price)
        
        win_rate = (len([t for t in trades if t > 0]) / len(trades)) if trades else 0
        
        return {
            'total_return': total_return,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'trade_count': len(trades),
            'final_equity': equity_df['equity'].iloc[-1]
        }

    def get_trade_log(self):
        """生成详细交易记录表"""
        trades = []
        temp_buy = None
        
        for p in self.positions:
            if p['type'] == 'buy':
                temp_buy = p
            elif p['type'] == 'sell' and temp_buy:
                # 形成完整交易闭环
                revenue = p['price'] * p['size']
                cost = temp_buy['price'] * temp_buy['size']
                total_comm = p['commission'] + temp_buy['commission']
                
                profit = revenue - cost - total_comm
                profit_rate = profit / cost if cost > 0 else 0
                
                trades.append({
                    "买入日期": temp_buy['date'],
                    "买入价格": temp_buy['price'],
                    "卖出日期": p['date'],
                    "卖出价格": p['price'],
                    "交易数量": p['size'],
                    "总佣金": total_comm,
                    "净收益": profit,
                    "收益率": profit_rate
                })
                temp_buy = None
                
        return pd.DataFrame(trades)

    def get_transaction_log(self):
        """生成流水账式的交易记录"""
        logs = []
        last_buy = None # 暂存上一次买入信息用于计算卖出盈亏

        for p in self.positions:
            # 计算交易金额（现金流）
            amount = p['price'] * p['size']
            profit = 0 # 默认盈亏为0
            
            if p['type'] == 'buy':
                last_buy = p
                # 买入操作本身不产生已实现盈亏
            elif p['type'] == 'sell':
                if last_buy:
                    # 计算盈亏：(卖出收入 - 卖出佣金) - (买入成本 + 买入佣金)
                    # 收入 = 卖出价 * 数量
                    # 成本 = 买入价 * 数量
                    revenue = amount
                    cost = last_buy['price'] * p['size']
                    
                    # 简单处理：假设全仓进出，扣除双边佣金
                    # 如果只是部分卖出，应该按比例扣除买入佣金
                    # 当前策略是全仓，所以直接相加佣金
                    total_comm = p['commission'] + last_buy['commission']
                    
                    profit = revenue - cost - total_comm
                
                # 卖出后重置（对应全仓卖出逻辑）
                last_buy = None
            
            logs.append({
                "日期": p['date'],
                "操作": "买入" if p['type'] == 'buy' else "卖出",
                "价格": p['price'],
                "数量": p['size'],
                "成交金额": amount,
                "佣金": p['commission'],
                "单笔盈亏": profit,
                "账户余额": p['balance']
            })
        return pd.DataFrame(logs)

def ma_cross_strategy(short_window=5, long_window=20):
    def strategy(curr, prev, history):
        # Check if MA columns exist
        if f'MA{short_window}' not in curr or f'MA{long_window}' not in curr:
            return 0
            
        # Golden Cross: Short MA crosses above Long MA
        if prev[f'MA{short_window}'] <= prev[f'MA{long_window}'] and \
           curr[f'MA{short_window}'] > curr[f'MA{long_window}']:
            return 1
            
        # Death Cross: Short MA crosses below Long MA
        if prev[f'MA{short_window}'] >= prev[f'MA{long_window}'] and \
           curr[f'MA{short_window}'] < curr[f'MA{long_window}']:
            return -1
            
        return 0
    return strategy
