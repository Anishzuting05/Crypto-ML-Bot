class RiskManager:
    def __init__(
        self,
        max_position_pct: float = 0.05,
        max_drawdown_pct: float = 0.20,
        stop_loss_pct: float = 0.03,
    ):
        self.max_position_pct = max_position_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.stop_loss_pct = stop_loss_pct

    def size_position(self, equity: float, price: float, predicted_vol: float) -> float:
        if price <= 0 or equity <= 0:
            return 0.0

        target_vol = 0.01
        vol_safe = max(predicted_vol, 0.001)
        vol_scale = target_vol / vol_safe

        allocated_pct = min(self.max_position_pct, self.max_position_pct * vol_scale)
        dollar_amount = equity * allocated_pct
        return float(dollar_amount / price)

    def check_kill_switch(self, current_equity: float, peak_equity: float) -> bool:
        if peak_equity <= 0:
            return False
        drawdown = (peak_equity - current_equity) / peak_equity
        return drawdown >= self.max_drawdown_pct

    def should_stop(self, entry_price: float, current_price: float, side: str = "long") -> bool:
        if entry_price <= 0:
            return False
        if side.lower() == "long":
            loss_pct = (entry_price - current_price) / entry_price
            return loss_pct >= self.stop_loss_pct
        return False
