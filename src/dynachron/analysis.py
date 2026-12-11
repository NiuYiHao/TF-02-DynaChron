import pandas as pd


def run_core_algorithm(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """核心分析逻辑：输入清洗后的表，返回满足显著性阈值的子集"""
    return df[df["p_value"] < threshold].copy()
