# Algorithmic Trading Position Limiter Skill

## Purpose
This skill applies the threshold-based discrete output limiting method to **dynamic position sizing and risk management** in algorithmic trading systems. It provides asymmetric, nonlinear exposure control: aggressive de-risking when conditions deteriorate, gradual recovery when stable.

## When to Use This Skill
Trigger this skill when the user asks about:
- Dynamic position sizing in algorithmic trading
- Drawdown-based exposure control
- Volatility-adaptive position management
- Risk limiting for trading strategies
- Asymmetric sizing (fast cut, slow recovery)
- Portfolio-level exposure management
- Preventing blow-ups in live trading
- Implementing Kelly fraction adjustments
- Multi-strategy risk allocation

---

## Core Trading Mapping

### Variable Translation

| Mathematical | Trading Context | Typical Values/Units |
|--------------|----------------|---------------------|
| X_ref | Target/neutral level | 0 (break-even), peak equity, target vol |
| X_meas | Current risk metric | Drawdown %, realized vol, PnL, Sharpe |
| Δ | Excess risk/pain | Current deviation from normal |
| Δ_limit | De-risk trigger | -8% dd, 2× vol, VaR breach |
| U | Position size factor | 0.0 (flat) → 1.0 (full size) |
| n · ΔU | De-risk quantum | Cut 25-50% per step |
| r | Recovery rate | +0.05-0.20 per period |
| U_min | Min exposure | Usually 0.0 (can go flat) |
| U_max | Max exposure | 1.0 (normal), 2.0× (levered) |

### Key Trading Principle
**"Cut fast, rebuild slow"** — the asymmetric speed protects capital during adverse conditions while avoiding premature re-risking.

---

## Trading Variants

### 1. Drawdown-Based Limiter (Most Common)

**Use case:** Protect against catastrophic losses, enforce max drawdown limits

**Setup:**
```python
X_ref = 0.0  # or peak equity
X_meas = current_drawdown_pct  # negative when losing
Δ = X_meas - X_ref  # negative = bad
```

**Trigger:** `if Δ < -Δ_limit` (e.g., drawdown exceeds -8%)

**Parameters:**
- Δ_limit: -0.06 to -0.15 (6-15% drawdown tolerance)
- ΔU: 0.25 to 0.50 (cut 25-50% per violation)
- r: 0.05 to 0.15 per day/bar (slow rebuild)
- Hysteresis: 0.03 to 0.06 (3-6% buffer)

**Example:**
```python
limiter = TradingThresholdLimiter(
    delta_limit=-0.08,   # -8% drawdown trigger
    hyst=0.04,           # 4% buffer
    n=1,
    delta_U=0.40,        # cut 40% each time
    r=0.10,              # recover 10% per day when safe
    U_min=0.0,
    U_max=1.0
)

# Per bar/day
current_dd = (current_equity - peak_equity) / peak_equity
scale_factor = limiter.update(X_ref=0.0, X_meas=current_dd)
position_size = base_size * scale_factor
```

---

### 2. Realized Volatility Limiter

**Use case:** Scale down in high-vol regimes, scale up in low-vol

**Setup:**
```python
X_ref = 1.0  # normalized target volatility
X_meas = current_vol / normal_vol  # ratio
Δ = X_meas - X_ref
```

**Trigger:** `if Δ > Δ_limit` (e.g., vol > 2× normal)

**Parameters:**
- Δ_limit: 0.5 to 1.0 (1.5-2× normal vol)
- ΔU: 0.20 to 0.40 (reduce by 20-40%)
- r: 0.08 to 0.20 (recover as vol normalizes)

**Implementation:**
```python
# Measure volatility
short_vol = returns[-5:].std()  # 5-bar realized vol
long_vol = returns[-20:].std()  # 20-bar baseline
vol_ratio = short_vol / long_vol

X_ref = 1.0
X_meas = vol_ratio

scale_factor = limiter.update(X_ref, X_meas)
```

---

### 3. Strategy Health / Signal Quality Limiter

**Use case:** Scale down when strategy performance degrades

**Setup:**
```python
X_ref = 1.0  # target Sharpe or win rate
X_meas = rolling_sharpe  # current health metric
Δ = X_meas - X_ref  # negative when degrading
```

**Trigger:** `if Δ < -Δ_limit` (e.g., Sharpe drops below 0.5)

**Metrics to monitor:**
- Rolling Sharpe ratio
- Hit rate / win rate
- Average profit factor
- Z-score of recent trades
- Signal strength indicators

---

## Enhanced Implementation with Hysteresis

### Why Hysteresis Matters in Trading
Without hysteresis, the limiter can **chatter** — repeatedly switching between de-risk and recovery as the metric oscillates near the threshold. This causes:
- Excessive position changes
- Higher transaction costs
- Psychological whipsaw
- Strategy degradation

**Solution:** Add a buffer zone (deadband) between de-risk and recovery thresholds.

### Python Implementation

```python
import numpy as np
from typing import Optional

class TradingThresholdLimiter:
    """
    Asymmetric position limiter for algorithmic trading.
    Fast de-risk when pain exceeds threshold, slow recovery when safe.
    """
    
    def __init__(self,
                 delta_limit: float = -0.08,      # trigger threshold
                 hyst: float = 0.03,              # hysteresis buffer
                 n: int = 1,                      # reduction steps
                 delta_U: float = 0.30,           # reduction quantum
                 r: float = 0.08,                 # recovery rate per period
                 U_min: float = 0.0,              # min position size
                 U_max: float = 1.0,              # max position size
                 alpha: float = 0.9):             # signal smoothing (0-1)
        """
        Args:
            delta_limit: Threshold for intervention (negative for drawdown)
            hyst: Hysteresis buffer to prevent chatter
            n: Number of discrete reduction steps
            delta_U: Size of each reduction step
            r: Recovery increment per update period
            U_min: Minimum allowed position size (typically 0)
            U_max: Maximum allowed position size (typically 1.0)
            alpha: Exponential smoothing coefficient (1 = no smoothing)
        """
        self.delta_limit = delta_limit
        self.hyst = hyst
        self.n = n
        self.delta_U = delta_U
        self.r = r
        self.U_min = U_min
        self.U_max = U_max
        self.alpha = alpha
        
        # State
        self.U = 0.75  # start partially risked
        self.X_filtered = 0.0
        self.in_restriction = False  # hysteresis state tracker
        
        # Diagnostics
        self.intervention_count = 0
        self.history = {
            'U': [],
            'delta': [],
            'X_filtered': []
        }
    
    def update(self, X_ref: float, X_meas: float) -> float:
        """
        Update position size based on current risk metric.
        
        Args:
            X_ref: Reference/target level (e.g., 0 for drawdown)
            X_meas: Current measured value (e.g., current drawdown %)
        
        Returns:
            Current position size factor (0 to U_max)
        """
        # Smooth the signal
        self.X_filtered = self.alpha * X_meas + (1 - self.alpha) * self.X_filtered
        
        # Compute deviation
        delta = self.X_filtered - X_ref
        
        # Hysteresis thresholds
        lower_thresh = self.delta_limit - self.hyst / 2
        upper_thresh = self.delta_limit + self.hyst / 2
        
        # Decision logic with hysteresis
        if delta < lower_thresh:
            # Pain exceeds lower threshold → aggressive de-risk
            self.U -= self.n * self.delta_U
            self.in_restriction = True
            self.intervention_count += 1
        elif delta >= upper_thresh:
            # Clearly safe → gradual recovery
            self.U += self.r
            self.in_restriction = False
        # else: in deadband, hold current position
        
        # Saturation
        self.U = max(self.U_min, min(self.U, self.U_max))
        
        # Record history
        self.history['U'].append(self.U)
        self.history['delta'].append(delta)
        self.history['X_filtered'].append(self.X_filtered)
        
        return self.U
    
    def reset(self, initial_U: Optional[float] = None):
        """Reset limiter state."""
        self.U = initial_U if initial_U is not None else 0.75
        self.X_filtered = 0.0
        self.in_restriction = False
        self.intervention_count = 0
        self.history = {'U': [], 'delta': [], 'X_filtered': []}
    
    def get_stats(self) -> dict:
        """Get limiter statistics."""
        return {
            'current_U': self.U,
            'interventions': self.intervention_count,
            'in_restriction': self.in_restriction,
            'avg_U': np.mean(self.history['U']) if self.history['U'] else 0,
            'min_U': min(self.history['U']) if self.history['U'] else 0,
            'max_U': max(self.history['U']) if self.history['U'] else 0
        }
```

---

## Parameter Tuning Guide

### Starting Points by Strategy Type

| Strategy Type | Δ_limit | hyst | ΔU | n | r | Notes |
|--------------|---------|------|-----|---|---|-------|
| Aggressive momentum | -0.06 to -0.09 | 0.02-0.04 | 0.4-0.6 | 1-2 | 0.05-0.12 | Fast cut, slow rebuild |
| Swing/position | -0.10 to -0.15 | 0.04-0.07 | 0.25-0.5 | 1 | 0.08-0.20 | More tolerant |
| HFT/intraday | -0.03 to -0.06 | 0.01-0.03 | 0.5-1.0 | 1-3 | 0.10-0.30 | Very quick response |
| Portfolio overlay | -0.12 to -0.20 | 0.05-0.10 | 0.20-0.4 | 1 | 0.05-0.15 | Conservative multi-strat |
| Mean reversion | -0.08 to -0.12 | 0.03-0.06 | 0.30-0.5 | 1 | 0.10-0.25 | Moderate both ways |

### Tuning Process

1. **Backtest with historical worst cases**
   - Find maximum historical drawdown
   - Set Δ_limit at 60-80% of that level
   
2. **Set hysteresis to prevent chatter**
   - Hyst ≈ 30-60% of Δ_limit
   - More volatile strategies need larger hyst
   
3. **Choose reduction quantum**
   - ΔU between 0.25-0.50 for most strategies
   - Larger ΔU = more aggressive de-risk
   
4. **Set recovery rate**
   - r should be slow: 5-20% per period
   - Match to strategy's typical drawdown duration
   
5. **Validate no over-trading**
   - Track intervention frequency
   - Should be rare (< 5% of periods)

---

## Integration Patterns

### Pattern 1: Strategy-Level Limiter

```python
class Strategy:
    def __init__(self):
        self.limiter = TradingThresholdLimiter(
            delta_limit=-0.10,
            hyst=0.04,
            delta_U=0.35,
            r=0.12
        )
        self.peak_equity = 100000
        self.current_equity = 100000
    
    def on_bar(self, bar):
        # Update equity tracking
        self.current_equity = self.calculate_equity()
        self.peak_equity = max(self.peak_equity, self.current_equity)
        
        # Calculate drawdown
        dd = (self.current_equity - self.peak_equity) / self.peak_equity
        
        # Get scale factor
        scale = self.limiter.update(X_ref=0.0, X_meas=dd)
        
        # Generate signals
        signal = self.generate_signal(bar)
        
        # Scale position
        target_size = self.base_size * signal * scale
        
        self.rebalance(target_size)
```

### Pattern 2: Portfolio-Level Overlay

```python
class Portfolio:
    def __init__(self, strategies):
        self.strategies = strategies
        self.portfolio_limiter = TradingThresholdLimiter(
            delta_limit=-0.15,  # More conservative at portfolio level
            hyst=0.06,
            delta_U=0.30,
            r=0.08
        )
    
    def on_bar(self, bar):
        # Calculate portfolio-level metrics
        portfolio_dd = self.calculate_portfolio_drawdown()
        
        # Get portfolio scale factor
        portfolio_scale = self.portfolio_limiter.update(0.0, portfolio_dd)
        
        # Apply to all strategies
        for strategy in self.strategies:
            strategy_signal = strategy.get_signal(bar)
            strategy_size = strategy.base_size * strategy_signal * portfolio_scale
            strategy.set_position(strategy_size)
```

### Pattern 3: Multi-Metric Composite

```python
class CompositeRiskLimiter:
    """Combine multiple risk metrics."""
    
    def __init__(self):
        self.dd_limiter = TradingThresholdLimiter(
            delta_limit=-0.10, hyst=0.04, delta_U=0.4, r=0.1
        )
        self.vol_limiter = TradingThresholdLimiter(
            delta_limit=0.8, hyst=0.3, delta_U=0.3, r=0.15
        )
    
    def update(self, drawdown, vol_ratio):
        dd_scale = self.dd_limiter.update(0.0, drawdown)
        vol_scale = self.vol_limiter.update(1.0, vol_ratio)
        
        # Take minimum (most conservative)
        return min(dd_scale, vol_scale)
```

---

## Backtesting & Validation

### Required Metrics

```python
def analyze_limiter_performance(equity_curve, limiter_history):
    """Analyze limiter effectiveness."""
    
    metrics = {}
    
    # Position metrics
    metrics['avg_exposure'] = np.mean(limiter_history['U'])
    metrics['time_at_full'] = np.mean(np.array(limiter_history['U']) > 0.95)
    metrics['time_at_zero'] = np.mean(np.array(limiter_history['U']) < 0.05)
    
    # Risk metrics
    returns = np.diff(equity_curve) / equity_curve[:-1]
    metrics['sharpe'] = np.mean(returns) / np.std(returns) * np.sqrt(252)
    metrics['max_dd'] = calculate_max_drawdown(equity_curve)
    
    # Intervention metrics
    interventions = np.sum(np.diff(limiter_history['U']) < -0.1)
    metrics['intervention_rate'] = interventions / len(limiter_history['U'])
    
    # Recovery metrics
    recovery_periods = []
    in_dd = False
    dd_start = 0
    for i, dd in enumerate(limiter_history['delta']):
        if dd < -0.05 and not in_dd:
            dd_start = i
            in_dd = True
        elif dd >= 0 and in_dd:
            recovery_periods.append(i - dd_start)
            in_dd = False
    
    metrics['avg_recovery_periods'] = np.mean(recovery_periods) if recovery_periods else 0
    
    return metrics
```

### Visualization

```python
import matplotlib.pyplot as plt

def plot_limiter_behavior(equity, limiter_history, title="Limiter Behavior"):
    """Visualize limiter operation."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Equity curve
    axes[0].plot(equity, label='Equity')
    axes[0].set_ylabel('Equity')
    axes[0].legend()
    axes[0].grid(True)
    
    # Position size
    axes[1].plot(limiter_history['U'], label='Position Size', color='green')
    axes[1].axhline(y=1.0, color='r', linestyle='--', alpha=0.3, label='Max')
    axes[1].axhline(y=0.0, color='r', linestyle='--', alpha=0.3, label='Min')
    axes[1].set_ylabel('Position Size')
    axes[1].legend()
    axes[1].grid(True)
    
    # Deviation from threshold
    axes[2].plot(limiter_history['delta'], label='Deviation', color='orange')
    axes[2].axhline(y=limiter_history.get('delta_limit', -0.08), 
                    color='r', linestyle='--', label='Threshold')
    axes[2].set_xlabel('Time Period')
    axes[2].set_ylabel('Deviation')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
```

---

## Common Pitfalls & Solutions

### Pitfall 1: Over-Trading (Chatter)
**Symptom:** Position size changes every bar  
**Cause:** Hysteresis too small or missing  
**Solution:** Increase hyst to 30-60% of Δ_limit

### Pitfall 2: Stuck at Zero
**Symptom:** Never recovers from drawdown  
**Cause:** Recovery rate r too small  
**Solution:** Increase r or reduce Δ_limit strictness

### Pitfall 3: Late Intervention
**Symptom:** Already in severe drawdown before cutting  
**Cause:** Δ_limit too permissive  
**Solution:** Tighten Δ_limit to 60-80% of historical max DD

### Pitfall 4: Signal Lag
**Symptom:** Reacts too slowly to rapid moves  
**Cause:** Alpha too low (over-smoothing)  
**Solution:** Increase alpha closer to 1.0 for faster strategies

### Pitfall 5: Recovery Whipsaw
**Symptom:** Recovers too fast, gets cut again  
**Cause:** r too large relative to Δ_limit  
**Solution:** Keep r ≤ 0.20 per period, increase hyst

---

## Advanced Features

### Time-Varying Parameters

```python
def adjust_params_by_regime(market_regime):
    """Adapt limiter sensitivity to market conditions."""
    if market_regime == 'high_vol':
        return {
            'delta_limit': -0.06,  # Tighter
            'hyst': 0.04,
            'r': 0.08  # Slower recovery
        }
    elif market_regime == 'low_vol':
        return {
            'delta_limit': -0.12,  # More permissive
            'hyst': 0.06,
            'r': 0.15  # Faster recovery
        }
```

### Multi-Timeframe Integration

```python
# Fast limiter for intraday shocks
fast_limiter = TradingThresholdLimiter(
    delta_limit=-0.05, hyst=0.02, r=0.20
)

# Slow limiter for structural issues
slow_limiter = TradingThresholdLimiter(
    delta_limit=-0.15, hyst=0.06, r=0.08
)

# Take minimum
scale = min(
    fast_limiter.update(0, intraday_dd),
    slow_limiter.update(0, multiday_dd)
)
```

---

## Verification Checklist

Before deploying in live trading:

- [ ] Backtest on historical worst-case periods
- [ ] Verify intervention frequency < 5% of bars
- [ ] Check limiter never prevented profitable trades systemically
- [ ] Validate recovery speed matches strategy characteristics
- [ ] Confirm no chatter (excessive position changes)
- [ ] Test with transaction cost assumptions
- [ ] Validate hysteresis prevents flip-flopping
- [ ] Check edge cases (zero equity, extreme drawdowns)
- [ ] Monitor slippage from discrete sizing changes
- [ ] Compare Sharpe with/without limiter (should improve or neutral)

---

**Version:** 1.0
**Creator:** Mauricio Zambrano
**Domain:** Algorithmic Trading, Risk Management  
**Dependencies:** NumPy, Matplotlib (for analysis)  
**Based on:** Threshold-Based Discrete Output Limiting Method
