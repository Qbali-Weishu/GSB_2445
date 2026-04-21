import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import os

class AttributionAnalyzer:
    """归因分析器 - 实现首次点击和末次点击归因模型"""
    
    def __init__(self, user_paths_df: pd.DataFrame, channel_config_df: pd.DataFrame = None):
        """
        初始化归因分析器
        
        Args:
            user_paths_df: 用户路径数据DataFrame
            channel_config_df: 渠道配置DataFrame（用于ROI计算）
        """
        self.user_paths_df = user_paths_df.copy()
        self.channel_config_df = channel_config_df
        
        # 验证数据结构
        self._validate_data()
        
        # 预处理数据
        self._preprocess_data()
    
    def _validate_data(self):
        """验证输入数据的结构"""
        required_columns = ['user_id', 'touch_index', 'channel', 'converted', 'conversion_value', 'channel_cost']
        
        for col in required_columns:
            if col not in self.user_paths_df.columns:
                raise ValueError(f"缺少必要的列: {col}")
        
        # 确保数据类型正确
        if not pd.api.types.is_bool_dtype(self.user_paths_df['converted']):
            # 尝试转换为布尔类型
            self.user_paths_df['converted'] = self.user_paths_df['converted'].astype(bool)
    
    def _preprocess_data(self):
        """预处理数据，准备归因分析"""
        # 按用户ID分组，获取每个用户的路径信息
        self.user_level_df = self.user_paths_df.groupby('user_id').agg({
            'touch_index': ['min', 'max', 'count'],
            'converted': 'first',
            'conversion_value': 'first',
            'total_path_cost': 'first' if 'total_path_cost' in self.user_paths_df.columns else 'sum'
        }).reset_index()
        
        # 展平多级列名
        self.user_level_df.columns = ['_'.join(col).strip() if col[1] else col[0] for col in self.user_level_df.columns.values]
        self.user_level_df = self.user_level_df.rename(columns={
            'touch_index_min': 'first_touch',
            'touch_index_max': 'last_touch',
            'touch_index_count': 'total_touches',
            'converted_first': 'converted',
            'conversion_value_first': 'conversion_value',
            'total_path_cost_first': 'total_path_cost'
        })
        
        # 为每个用户添加首次点击和末次点击的渠道信息
        # 首次点击渠道
        first_touch_df = self.user_paths_df[self.user_paths_df['touch_index'] == 1][['user_id', 'channel']].rename(columns={'channel': 'first_touch_channel'})
        
        # 末次点击渠道 - 使用更可靠的方法
        # 先按user_id和touch_index降序排序，然后去重保留第一条（即每个用户的最后一次触达）
        last_touch_df = self.user_paths_df.sort_values(
            by=['user_id', 'touch_index'], 
            ascending=[True, False]
        ).drop_duplicates(subset='user_id')[['user_id', 'channel']].rename(columns={'channel': 'last_touch_channel'})
        
        # 合并到用户级别数据
        self.user_level_df = self.user_level_df.merge(first_touch_df, on='user_id', how='left')
        self.user_level_df = self.user_level_df.merge(last_touch_df, on='user_id', how='left')
    
    def first_click_attribution(self) -> pd.DataFrame:
        """
        首次点击归因模型
        将100%的转化价值归因于用户首次接触的渠道
        
        Returns:
            包含首次点击归因结果的DataFrame
        """
        # 只考虑转化的用户
        converted_users = self.user_level_df[self.user_level_df['converted'] == True]
        
        # 按首次点击渠道分组
        first_click_attribution = converted_users.groupby('first_touch_channel').agg({
            'user_id': 'count',  # 转化用户数
            'conversion_value': 'sum',  # 总转化价值
            'total_path_cost': 'sum'  # 总成本（用于ROI计算）
        }).reset_index()
        
        # 计算归因贡献值（首次点击100%）
        first_click_attribution = first_click_attribution.rename(columns={
            'first_touch_channel': 'channel',
            'user_id': 'first_click_conversions',
            'conversion_value': 'first_click_contribution_value',
            'total_path_cost': 'first_click_total_cost'
        })
        
        # 计算总转化价值，用于计算占比
        total_contribution = first_click_attribution['first_click_contribution_value'].sum()
        
        # 计算贡献占比
        first_click_attribution['first_click_contribution_percentage'] = \
            first_click_attribution['first_click_contribution_value'] / total_contribution * 100
        
        return first_click_attribution
    
    def last_click_attribution(self) -> pd.DataFrame:
        """
        末次点击归因模型
        将100%的转化价值归因于用户最后接触的渠道
        
        Returns:
            包含末次点击归因结果的DataFrame
        """
        # 只考虑转化的用户
        converted_users = self.user_level_df[self.user_level_df['converted'] == True]
        
        # 按末次点击渠道分组
        last_click_attribution = converted_users.groupby('last_touch_channel').agg({
            'user_id': 'count',  # 转化用户数
            'conversion_value': 'sum',  # 总转化价值
            'total_path_cost': 'sum'  # 总成本（用于ROI计算）
        }).reset_index()
        
        # 计算归因贡献值（末次点击100%）
        last_click_attribution = last_click_attribution.rename(columns={
            'last_touch_channel': 'channel',
            'user_id': 'last_click_conversions',
            'conversion_value': 'last_click_contribution_value',
            'total_path_cost': 'last_click_total_cost'
        })
        
        # 计算总转化价值，用于计算占比
        total_contribution = last_click_attribution['last_click_contribution_value'].sum()
        
        # 计算贡献占比
        last_click_attribution['last_click_contribution_percentage'] = \
            last_click_attribution['last_click_contribution_value'] / total_contribution * 100
        
        return last_click_attribution
    
    def calculate_roi(self, attribution_results: pd.DataFrame, 
                      click_type: str = 'first_click') -> pd.DataFrame:
        """
        计算ROI（投资回报率）
        
        ROI = (转化价值 - 成本) / 成本 * 100%
        
        Args:
            attribution_results: 归因结果DataFrame
            click_type: 点击类型 ('first_click' 或 'last_click')
            
        Returns:
            包含ROI计算结果的DataFrame
        """
        if click_type not in ['first_click', 'last_click']:
            raise ValueError("click_type 必须是 'first_click' 或 'last_click'")
        
        # 复制结果以避免修改原始数据
        roi_df = attribution_results.copy()
        
        # 定义列名前缀
        prefix = click_type
        
        # 确保必要的列存在
        required_cols = [f'{prefix}_contribution_value', f'{prefix}_total_cost']
        for col in required_cols:
            if col not in roi_df.columns:
                raise ValueError(f"缺少必要的列: {col}")
        
        # 计算净利润
        roi_df[f'{prefix}_net_profit'] = \
            roi_df[f'{prefix}_contribution_value'] - roi_df[f'{prefix}_total_cost']
        
        # 计算ROI
        # 处理零成本的情况（避免除以零）
        roi_df[f'{prefix}_roi'] = roi_df.apply(
            lambda row: (row[f'{prefix}_net_profit'] / row[f'{prefix}_total_cost'] * 100) 
            if row[f'{prefix}_total_cost'] > 0 else 0,
            axis=1
        )
        
        # 计算ROI排名
        roi_df[f'{prefix}_roi_rank'] = roi_df[f'{prefix}_roi'].rank(ascending=False, method='min').astype(int)
        
        return roi_df
    
    def compare_attribution_models(self) -> pd.DataFrame:
        """
        比较首次点击和末次点击归因模型的结果
        
        Returns:
            包含两种模型对比结果的DataFrame
        """
        # 获取两种归因模型的结果
        first_click_df = self.first_click_attribution()
        last_click_df = self.last_click_attribution()
        
        # 计算ROI
        first_click_df = self.calculate_roi(first_click_df, 'first_click')
        last_click_df = self.calculate_roi(last_click_df, 'last_click')
        
        # 合并两种模型的结果
        comparison_df = first_click_df.merge(
            last_click_df, 
            on='channel', 
            how='outer',
            suffixes=('_first', '_last')
        )
        
        # 填充缺失值
        comparison_df = comparison_df.fillna(0)
        
        # 计算贡献差异
        comparison_df['contribution_difference'] = \
            comparison_df['first_click_contribution_value'] - comparison_df['last_click_contribution_value']
        
        comparison_df['contribution_difference_percentage'] = \
            comparison_df['first_click_contribution_percentage'] - comparison_df['last_click_contribution_percentage']
        
        # 识别辅助转化渠道（首次点击贡献高但末次点击被忽略的渠道）
        # 定义：首次点击贡献 > 末次点击贡献，且差异显著
        comparison_df['is_assist_channel'] = (
            (comparison_df['first_click_contribution_value'] > comparison_df['last_click_contribution_value']) &
            (comparison_df['contribution_difference_percentage'] > 5)  # 差异超过5%
        )
        
        # 按渠道名称排序
        comparison_df = comparison_df.sort_values('channel').reset_index(drop=True)
        
        return comparison_df
    
    def get_summary_statistics(self) -> Dict:
        """
        获取归因分析的摘要统计信息
        
        Returns:
            包含摘要统计信息的字典
        """
        comparison_df = self.compare_attribution_models()
        
        # 计算总统计
        total_users = self.user_level_df['user_id'].nunique()
        converted_users = self.user_level_df[self.user_level_df['converted'] == True]['user_id'].nunique()
        conversion_rate = converted_users / total_users * 100
        
        # 辅助转化渠道数量
        assist_channels = comparison_df[comparison_df['is_assist_channel'] == True]['channel'].tolist()
        
        # 各模型的总转化价值
        total_first_click_value = comparison_df['first_click_contribution_value'].sum()
        total_last_click_value = comparison_df['last_click_contribution_value'].sum()
        
        # 平均ROI
        avg_first_click_roi = comparison_df['first_click_roi'].mean()
        avg_last_click_roi = comparison_df['last_click_roi'].mean()
        
        return {
            'total_users': total_users,
            'converted_users': converted_users,
            'conversion_rate': conversion_rate,
            'total_touches': self.user_paths_df['touch_index'].count(),
            'avg_touches_per_user': self.user_level_df['total_touches'].mean(),
            'assist_channels': assist_channels,
            'total_first_click_value': total_first_click_value,
            'total_last_click_value': total_last_click_value,
            'avg_first_click_roi': avg_first_click_roi,
            'avg_last_click_roi': avg_last_click_roi,
            'attribution_comparison': comparison_df
        }

def load_and_analyze_data(user_paths_path: str, channel_config_path: str = None) -> Tuple[Dict, pd.DataFrame]:
    """
    加载数据并执行归因分析
    
    Args:
        user_paths_path: 用户路径数据文件路径
        channel_config_path: 渠道配置文件路径（可选）
        
    Returns:
        包含分析结果的元组 (摘要统计, 归因对比DataFrame)
    """
    # 加载用户路径数据
    print(f"正在加载用户路径数据: {user_paths_path}")
    user_paths_df = pd.read_csv(user_paths_path)
    
    # 加载渠道配置数据（如果提供）
    channel_config_df = None
    if channel_config_path and os.path.exists(channel_config_path):
        print(f"正在加载渠道配置数据: {channel_config_path}")
        channel_config_df = pd.read_csv(channel_config_path)
    
    # 初始化归因分析器
    print("正在执行归因分析...")
    analyzer = AttributionAnalyzer(user_paths_df, channel_config_df)
    
    # 获取分析结果
    summary = analyzer.get_summary_statistics()
    
    # 打印摘要信息
    print("\n" + "="*60)
    print("归因分析摘要")
    print("="*60)
    print(f"总用户数: {summary['total_users']}")
    print(f"转化用户数: {summary['converted_users']}")
    print(f"整体转化率: {summary['conversion_rate']:.2f}%")
    print(f"总触达次数: {summary['total_touches']}")
    print(f"平均每用户触达次数: {summary['avg_touches_per_user']:.2f}")
    print("\n" + "-"*60)
    print("辅助转化渠道（首次点击贡献高但末次点击被忽略）:")
    print("-"*60)
    for channel in summary['assist_channels']:
        print(f"  - {channel}")
    
    print("\n" + "="*60)
    print("归因模型对比")
    print("="*60)
    
    comparison_df = summary['attribution_comparison']
    
    # 显示关键对比信息
    display_columns = [
        'channel',
        'first_click_contribution_value',
        'last_click_contribution_value',
        'contribution_difference',
        'first_click_roi',
        'last_click_roi',
        'is_assist_channel'
    ]
    
    print(comparison_df[display_columns].to_string(index=False))
    
    return summary, comparison_df

if __name__ == "__main__":
    # 示例用法
    user_paths_path = 'data/user_conversion_paths.csv'
    channel_config_path = 'data/channel_config_summary.csv'
    
    if os.path.exists(user_paths_path):
        load_and_analyze_data(user_paths_path, channel_config_path)
    else:
        print(f"数据文件不存在: {user_paths_path}")
        print("请先运行 data_generator.py 生成数据")
