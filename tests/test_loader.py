"""
Unit tests for the LOBSTER data loader.
"""

from pathlib import Path
import numpy as np
import polars as pl
import pytest

from src.data.loader import LOBLoader


@pytest.fixture
def temp_lobster_files(tmp_path: Path) -> tuple[Path, Path]:
    """Generate synthetic LOBSTER orderbook and message CSV files."""
    n_rows = 15
    ob_data = np.zeros((n_rows, 40))
    ob_data[:, 0] = 1000000
    ob_data[:, 1] = 50
    ob_data[:, 2] = 990000
    ob_data[:, 3] = 30

    ob_path = tmp_path / "AAPL_2025-01-01_34200000_57600000_orderbook_10.csv"
    np.savetxt(ob_path, ob_data, delimiter=",", fmt="%d")

    msg_data = []
    for i in range(n_rows):
        msg_data.append([34200.0 + i * 0.1, 1, 1000 + i, 10, 1000000, 1])
    
    msg_path = tmp_path / "AAPL_2025-01-01_34200000_57600000_message_10.csv"
    np.savetxt(msg_path, msg_data, delimiter=",", fmt="%.4f,%d,%d,%d,%d,%d")

    return ob_path, msg_path


def test_load_lobster(temp_lobster_files: tuple[Path, Path]):
    """Test loading LOBSTER format files with price factor scaling."""
    ob_path, msg_path = temp_lobster_files
    df = LOBLoader.load_lobster(
        orderbook_path=ob_path,
        message_path=msg_path,
        num_levels=10,
        price_factor=10000.0,
    )

    assert len(df) == 15
    assert df["ask_price_1"][0] == 100.0
    assert df["bid_price_1"][0] == 99.0
    assert df["mid_price"][0] == 99.5
    assert "timestamp" in df.columns


def test_save_parquet(tmp_path: Path, temp_lobster_files: tuple[Path, Path]):
    """Test saving a loaded LOBSTER DataFrame as Parquet."""
    ob_path, msg_path = temp_lobster_files
    df = LOBLoader.load_lobster(orderbook_path=ob_path, message_path=msg_path, num_levels=10,
                                price_factor=10000.0)
    output_parquet = tmp_path / "lob_data.parquet"

    LOBLoader.save_parquet(df, output_parquet)
    assert output_parquet.exists()

    df_read = pl.read_parquet(output_parquet)
    assert df_read.shape == df.shape
