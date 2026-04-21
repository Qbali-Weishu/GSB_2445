import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import os


class AttributionAnalyzer:
    """归因分析器 - 实现首次点击和末次点击归因模型"""
    
    def __init__(self, user_paths_df: pd.DataFrame, 
                 channel_config_df: Optional[pd.DataFrame] = None,
                 assist_channel_threshold: float = 5.0):
        """
        初始化归因分析器
        
        Args:
            user_paths_df: 用户路径数据DataFrame
            channel_config_df: 渠道配置DataFrame（用于ROI计算）
            assist_channel_threshold: 辅助渠道识别阈值（百分点差异，默认5.0）
        """
        self.user_paths_df = user_paths_df.copy()
        self.channel_config_df = channel_config_df
        self.assist_channel_threshold = assist_channel_threshold
        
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
        try:
            # 按用户ID分组，获取每个用户的路径信息
            self.user_level_df = self.user_paths_df.groupby('user_id').agg({
                'touch_index': ['min', 'max', 'count'],
                'converted': 'first',
                'conversion_value': 'first'
            }).reset_index()
            
            # 展平多级列名
            self.user_level_df.columns = ['_'.join(col).strip() if col[1] else col[0] 
                                          for col in self.user_level_df.columns.values]
            self.user_level_df = self.user_level_df.rename(columns={
                'touch_index_min': 'first_touch',
                'touch_index_max': 'last_touch',
                'touch_index_count': 'total_touches',
                'converted_first': 'converted',
                'conversion_value_first': 'conversion_value'
            })
            
            # 获取每个用户的首次点击信息（渠道和成本）
            first_touch_df = self.user_paths_df[
                self.user_paths_df['touch_index'] == 1
            ][['user_id', 'channel', 'channel_cost']].rename(columns={
                'channel': 'first_touch_channel',
                'channel_cost': 'first_touch_cost'
            })
            
            # 获取每个用户的末次点击信息（渠道和成本）
            # 先按user_id和touch_index降序排序，然后去重保留第一条
            last_touch_df = self.user_paths_df.sort_values(
                by=['user_id', 'touch_index'], 
                ascending=[True, False]
            ).drop_duplicates(subset='user_id')[['user_id', 'channel', 'channel_cost']].rename(columns={
                'channel': 'last_touch_channel',
                'channel_cost': 'last_touch_cost'
            })
            
            # 合并到用户级别数据
            self.user_level_df = self.user_level_df.merge(
                first_touch_df, 
                on='user_id', 
                how='left'
            )
            self.user_level_df = self.user_level_df.merge(
                last_touch_df, 
                on='user_id', 
                how='left'
            )
            
        except Exception as e:
            raise RuntimeError(f"数据预处理失败: {str(e)}")
    
    def first_click_attribution(self) -> pd.DataFrame:
        """
        首次点击归因模型
        将100%的转化价值归因于用户首次接触的渠道
        成本只计算首次点击那个触点的成本，不是整条路径的成本
        
        Returns:
            包含首次点击归因结果的DataFrame
        """
        # 只考虑转化的用户
        converted_users = self.user_level_df[self.user_level_df['converted'] == True].copy()
        
        # 按首次点击渠道分组
        first_click_attribution = converted_users.groupby('first_touch_channel').agg({
            'user_id': 'count',  # 转化用户数
            'conversion_value': 'sum',  # 总转化价值
            'first_touch_cost': 'sum'  # 只计算首次点击的成本
        }).reset_index()
        
        # 计算归因贡献值（首次点击100%）
        first_click_attribution = first_click_attribution.rename(columns={
            'first_touch_channel': 'channel',
            'user_id': 'first_click_conversions',
            'conversion_value': 'first_click_contribution_value',
            'first_touch_cost': 'first_click_total_cost'
        })
        
        # 计算总转化价值，用于计算占比
        total_contribution = first_click_attribution['first_click_contribution_value'].sum()
        
        # 计算贡献占比
        if total_contribution > 0:
            first_click_attribution['first_click_contribution_percentage'] = \
                first_click_attribution['first_click_contribution_value'] / total_contribution * 100
        else:
            first_click_attribution['first_click_contribution_percentage'] = 0
        
        return first_click_attribution
    
    def last_click_attribution(self) -> pd.DataFrame:
        """
        末次点击归因模型
        将100%的转化价值归因于用户最后接触的渠道
        成本只计算末次点击那个触点的成本，不是整条路径的成本
        
        Returns:
            包含末次点击归因结果的DataFrame
        """
        # 只考虑转化的用户
        converted_users = self.user_level_df[self.user_level_df['converted'] == True].copy()
        
        # 按末次点击渠道分组
        last_click_attribution = converted_users.groupby('last_touch_channel').agg({
            'user_id': 'count',  # 转化用户数
            'conversion_value': 'sum',  # 总转化价值
            'last_touch_cost': 'sum'  # 只计算末次点击的成本
        }).reset_index()
        
        # 计算归因贡献值（末次点击100%）
        last_click_attribution = last_click_attribution.rename(columns={
            'last_touch_channel': 'channel',
            'user_id': 'last_click_conversions',
            'conversion_value': 'last_click_contribution_value',
            'last_touch_cost': 'last_click_total_cost'
        })
        
        # 计算总转化价值，用于计算占比
        total_contribution = last_click_attribution['last_click_contribution_value'].sum()
        
        # 计算贡献占比
        if total_contribution > 0:
            last_click_attribution['last_click_contribution_percentage'] = \
                last_click_attribution['last_click_contribution_value'] / total_contribution * 100
        else:
            last_click_attribution['last_click_contribution_percentage'] = 0
        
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
    
    def compare_attribution_models(self, assist_channel_threshold: Optional[float] = None) -> pd.DataFrame:
        """
        比较首次点击和末次点击归因模型的结果
        
        Args:
            assist_channel_threshold: 辅助渠道识别阈值（百分点差异），如果不提供则使用初始化时的值
            
        Returns:
            包含两种模型对比结果的DataFrame
        """
        # 使用提供的阈值或默认阈值
        threshold = assist_channel_threshold if assist_channel_threshold is not None else self.assist_channel_threshold
        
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
        
        # 计算百分点差异（注意：是百分点，不是百分比变化）
        # 例如：首次点击占比30%，末次点击占比15%，差异是15个百分点
        comparison_df['contribution_difference_percentage_points'] = \
            comparison_df['first_click_contribution_percentage'] - comparison_df['last_click_contribution_percentage']
        
        # 识别辅助转化渠道（首次点击贡献高但末次点击被忽略的渠道）
        # 定义：首次点击贡献 > 末次点击贡献，且百分点差异超过阈值
        comparison_df['is_assist_channel'] = (
            (comparison_df['first_click_contribution_value'] > comparison_df['last_click_contribution_value']) &
            (comparison_df['contribution_difference_percentage_points'] > threshold)
        )
        
        # 按渠道名称排序
        comparison_df = comparison_df.sort_values('channel').reset_index(drop=True)
        
        return comparison_df
    
    def get_summary_statistics(self, assist_channel_threshold: Optional[float] = None) -> Dict:
        """
        获取归因分析的摘要统计信息
        
        Args:
            assist_channel_threshold: 辅助渠道识别阈值（可选）
            
        Returns:
            包含摘要统计信息的字典
        """
        comparison_df = self.compare_attribution_models(assist_channel_threshold)
        
        # 计算总统计
        total_users = self.user_level_df['user_id'].nunique()
        converted_users = self.user_level_df[self.user_level_df['converted'] == True]['user_id'].nunique()
        conversion_rate = converted_users / total_users * 100 if total_users > 0 else 0
        
        # 辅助转化渠道数量
        assist_channels = comparison_df[comparison_df['is_assist_channel'] == True]['channel'].tolist()
        
        # 各模型的总转化价值
        total_first_click_value = comparison_df['first_click_contribution_value'].sum()
        total_last_click_value = comparison_df['last_click_contribution_value'].sum()
        
        # 平均ROI
        avg_first_click_roi = comparison_df['first_click_roi'].mean() if len(comparison_df) > 0 else 0
        avg_last_click_roi = comparison_df['last_click_roi'].mean() if len(comparison_df) > 0 else 0
        
        # 总触点成本（用于验证）
        total_first_click_cost = comparison_df['first_click_total_cost'].sum()
        total_last_click_cost = comparison_df['last_click_total_cost'].sum()
        
        return {
            'total_users': total_users,
            'converted_users': converted_users,
            'conversion_rate': conversion_rate,
            'total_touches': self.user_paths_df['touch_index'].count(),
            'avg_touches_per_user': self.user_level_df['total_touches'].mean(),
            'assist_channels': assist_channels,
            'assist_channel_threshold': self.assist_channel_threshold,
            'total_first_click_value': total_first_click_value,
            'total_last_click_value': total_last_click_value,
            'total_first_click_cost': total_first_click_cost,
            'total_last_click_cost': total_last_click_cost,
            'avg_first_click_roi': avg_first_click_roi,
            'avg_last_click_roi': avg_last_click_roi,
            'attribution_comparison': comparison_df
        }


def ensure_directory_exists(dir_path: str) -> None:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        dir_path: 目录路径
    """
    try:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
    except Exception as e:
        raise RuntimeError(f"无法创建目录 {dir_path}: {str(e)}")


def load_and_analyze_data(user_paths_path: str, 
                          channel_config_path: Optional[str] = None,
                          assist_channel_threshold: float = 5.0,
                          output_dir: Optional[str] = None) -> Tuple[Dict, pd.DataFrame]:
    """
    加载数据并执行归因分析
    
    Args:
        user_paths_path: 用户路径数据文件路径
        channel_config_path: 渠道配置文件路径（可选）
        assist_channel_threshold: 辅助渠道识别阈值（百分点差异，默认5.0）
        output_dir: 输出目录（用于自动创建）
        
    Returns:
        包含分析结果的元组 (摘要统计, 归因对比DataFrame)
    """
    try:
        # 确保输出目录存在
        if output_dir:
            ensure_directory_exists(output_dir)
        
        # 确保数据目录的父目录存在
        data_dir = os.path.dirname(user_paths_path)
        if data_dir and not os.path.exists(user_paths_path):
            raise FileNotFoundError(f"数据文件不存在: {user_paths_path}")
        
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
        print(f"辅助渠道识别阈值: {assist_channel_threshold} 个百分点")
        analyzer = AttributionAnalyzer(
            user_paths_df, 
            channel_config_df,
            assist_channel_threshold=assist_channel_threshold
        )
        
        # 获取分析结果
        summary = analyzer.get_summary_statistics()
        
        # 打印摘要信息
        print("\n" + "="*70)
        print("归因分析摘要")
        print("="*70)
        print(f"总用户数: {summary['total_users']}")
        print(f"转化用户数: {summary['converted_users']}")
        print(f"整体转化率: {summary['conversion_rate']:.2f}%")
        print(f"总触达次数: {summary['total_touches']}")
        print(f"平均每用户触达次数: {summary['avg_touches_per_user']:.2f}")
        print(f"\n成本验证:")
        print(f"  - 首次点击归因总成本: {summary['total_first_click_cost']:.2f}")
        print(f"  - 末次点击归因总成本: {summary['total_last_click_cost']:.2f}")
        
        print("\n" + "-"*70)
        print(f"辅助转化渠道（首次点击贡献高但末次点击被忽略，阈值: {assist_channel_threshold}个百分点）:")
        print("-"*70)
        
        comparison_df = summary['attribution_comparison']
        
        if summary['assist_channels']:
            for i, channel in enumerate(summary['assist_channels'], 1):
                # 获取该渠道的详细信息
                channel_data = comparison_df[comparison_df['channel'] == channel].iloc[0]
                print(f"\n  {i}. {channel}")
                print(f"     - 首次点击贡献值: {channel_data['first_click_contribution_value']:.0f}")
                print(f"     - 末次点击贡献值: {channel_data['last_click_contribution_value']:.0f}")
                print(f"     - 贡献差异: {channel_data['contribution_difference']:.0f}")
                print(f"     - 百分点差异: {channel_data['contribution_difference_percentage_points']:.1f} 个百分点")
                print(f"     - 首次点击总成本: {channel_data['first_click_total_cost']:.2f}")
                print(f"     - 末次点击总成本: {channel_data['last_click_total_cost']:.2f}")
                print(f"     - 首次点击ROI: {channel_data['first_click_roi']:.1f}%")
                print(f"     - 末次点击ROI: {channel_data['last_click_roi']:.1f}%")
        else:
            print(f"\n  ℹ️ 未识别到明显的辅助转化渠道（差异未超过 {assist_channel_threshold} 个百分点）")
        
        # 总体分析
        print("\n" + "-"*70)
        print("📊 总体统计摘要:")
        print("-"*70)
        print(f"  - 首次点击模型平均ROI: {summary['avg_first_click_roi']:.1f}%")
        print(f"  - 末次点击模型平均ROI: {summary['avg_last_click_roi']:.1f}%")
        
        print("\n" + "="*70)
        print("归因模型对比（关键指标）")
        print("="*70)
        
        # 显示关键对比信息
        display_columns = [
            'channel',
            'first_click_contribution_value',
            'first_click_total_cost',
            'last_click_contribution_value',
            'last_click_total_cost',
            'contribution_difference',
            'contribution_difference_percentage_points',
            'first_click_roi',
            'last_click_roi',
            'is_assist_channel'
        ]
        
        # 确保所有列都存在
        available_columns = [col for col in display_columns if col in comparison_df.columns]
        print(comparison_df[available_columns].to_string(index=False))
        
        return summary, comparison_df
        
    except FileNotFoundError as e:
        print(f"\n❌ 文件错误: {e}")
        raise
    except Exception as e:
        print(f"\n❌ 分析过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    # 示例用法
    print("归因分析模块示例用法")
    print("="*70)
    print("\n此模块需要与数据生成器和可视化模块配合使用。")
    print("示例流程:")
    print("1. 从 data_generator.py 生成数据")
    print("2. 使用 AttributionAnalyzer 进行归因分析")
    print("3. 使用 AttributionVisualizer 生成可视化图表")
