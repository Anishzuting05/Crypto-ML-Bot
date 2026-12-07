from pathlib import Path

def get_partition_path(symbol: str, timeframe: str, year: int, stage: str = "raw") -> Path:
    base_dir = Path(__file__).resolve().parent.parent.parent / "data" / stage
    sym_safe = symbol.replace("/", "").replace("-", "")
    part_dir = base_dir / "exchange=binance" / f"symbol={sym_safe}" / f"timeframe={timeframe}" / f"year={year}"
    part_dir.mkdir(parents=True, exist_ok=True)
    return part_dir / "part.parquet"
