from src.risk.manager import RiskManager

def test_risk_manager_kill_switch():
    risk_mgr = RiskManager(max_drawdown_pct=0.20)

    # Normal state (10% drawdown) -> Kill switch inactive
    assert not risk_mgr.check_kill_switch(current_equity=9000.0, peak_equity=10000.0)

    # Drawdown >= 20% -> Kill switch active
    assert risk_mgr.check_kill_switch(current_equity=8000.0, peak_equity=10000.0)
    assert risk_mgr.check_kill_switch(current_equity=7000.0, peak_equity=10000.0)

def test_risk_manager_position_sizing():
    risk_mgr = RiskManager(max_position_pct=0.05)

    # High volatility -> Smaller position size
    size_high_vol = risk_mgr.size_position(equity=10000.0, price=100.0, predicted_vol=0.04)

    # Low volatility -> Larger position size (capped at max_position_pct)
    size_low_vol = risk_mgr.size_position(equity=10000.0, price=100.0, predicted_vol=0.005)

    assert size_high_vol < size_low_vol

def test_risk_manager_stop_loss():
    risk_mgr = RiskManager(stop_loss_pct=0.03)

    # 2% loss -> No stop
    assert not risk_mgr.should_stop(entry_price=100.0, current_price=98.0, side="long")

    # 4% loss -> Trigger stop
    assert risk_mgr.should_stop(entry_price=100.0, current_price=96.0, side="long")
