import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import os

class UserPathDataGenerator:
    """用户转化路径数据生成器"""
    
    def __init__(self, random_seed: int = 42):
        """
        初始化数据生成器
        
        Args:
            random_seed: 随机种子，确保结果可复现
        """
        self.random_seed = random_seed
        # 使用独立的随机数生成器，而不是修改全局种子
        self.rng = np.random.RandomState(random_seed)
        
        # 定义10个营销渠道
        self.channels = [
            'Google_Search',
            'Facebook_Ads',
            'Instagram_Ads',
            'YouTube_Ads',
            'Twitter_Ads',
            'Email_Marketing',
            'Content_Marketing',
            'Referral',
            'Direct_Traffic',
            'Display_Ads'
        ]
        
        # 为每个渠道定义基础转化影响和成本
        self.channel_config = {
            'Google_Search': {'base_conversion_impact': 0.35, 'avg_cost': 2.5, 'first_click_weight': 0.25},
            'Facebook_Ads': {'base_conversion_impact': 0.25, 'avg_cost': 1.8, 'first_click_weight': 0.20},
            'Instagram_Ads': {'base_conversion_impact': 0.20, 'avg_cost': 1.5, 'first_click_weight': 0.18},
            'YouTube_Ads': {'base_conversion_impact': 0.15, 'avg_cost': 2.0, 'first_click_weight': 0.15},
            'Twitter_Ads': {'base_conversion_impact': 0.10, 'avg_cost': 1.2, 'first_click_weight': 0.12},
            'Email_Marketing': {'base_conversion_impact': 0.30, 'avg_cost': 0.5, 'first_click_weight': 0.08},
            'Content_Marketing': {'base_conversion_impact': 0.18, 'avg_cost': 0.3, 'first_click_weight': 0.22},
            'Referral': {'base_conversion_impact': 0.40, 'avg_cost': 0.2, 'first_click_weight': 0.10},
            'Direct_Traffic': {'base_conversion_impact': 0.22, 'avg_cost': 0.1, 'first_click_weight': 0.05},
            'Display_Ads': {'base_conversion_impact': 0.12, 'avg_cost': 0.8, 'first_click_weight': 0.15}
        }
    
    def generate_user_paths(self, n_users: int = 10000) -> pd.DataFrame:
        """
        生成用户转化路径数据
        
        Args:
            n_users: 要生成的用户数量
            
        Returns:
            包含用户路径数据的DataFrame
        """
        data = []
        
        for user_id in range(1, n_users + 1):
            # 决定该用户的触达次数（1-5次）
            n_touches = self.rng.randint(1, 6)
            
            # 生成渠道序列，考虑渠道的首次点击偏好
            channel_sequence = self._generate_channel_sequence(n_touches)
            
            # 计算转化概率
            conversion_probability = self._calculate_conversion_probability(channel_sequence)
            
            # 决定是否转化
            converted = self.rng.random() < conversion_probability
            
            # 计算路径总成本
            total_cost = self._calculate_path_cost(channel_sequence)
            
            # 记录每个触点
            for touch_index, channel in enumerate(channel_sequence, 1):
                data.append({
                    'user_id': user_id,
                    'touch_index': touch_index,
                    'channel': channel,
                    'total_touches': n_touches,
                    'converted': converted,
                    'conversion_value': 100 if converted else 0,  # 假设每次转化价值100
                    'channel_cost': self.channel_config[channel]['avg_cost'],
                    'total_path_cost': total_cost
                })
        
        return pd.DataFrame(data)
    
    def _generate_channel_sequence(self, n_touches: int) -> List[str]:
        """
        生成渠道序列，考虑渠道的首次点击偏好
        
        Args:
            n_touches: 触达次数
            
        Returns:
            渠道名称列表
        """
        sequence = []
        
        # 首次点击根据first_click_weight加权选择
        if n_touches >= 1:
            first_channel_weights = [
                self.channel_config[channel]['first_click_weight'] 
                for channel in self.channels
            ]
            # 归一化权重
            total_weight = sum(first_channel_weights)
            normalized_weights = [w / total_weight for w in first_channel_weights]
            
            first_channel = self.rng.choice(
                self.channels, 
                p=normalized_weights
            )
            sequence.append(first_channel)
        
        # 后续点击基于base_conversion_impact加权选择
        for _ in range(n_touches - 1):
            channel_weights = [
                self.channel_config[channel]['base_conversion_impact'] 
                for channel in self.channels
            ]
            # 归一化权重
            total_weight = sum(channel_weights)
            normalized_weights = [w / total_weight for w in channel_weights]
            
            next_channel = self.rng.choice(
                self.channels, 
                p=normalized_weights
            )
            sequence.append(next_channel)
        
        return sequence
    
    def _calculate_conversion_probability(self, channel_sequence: List[str]) -> float:
        """
        基于渠道序列计算转化概率
        
        Args:
            channel_sequence: 渠道序列
            
        Returns:
            转化概率（0-1之间）
        """
        base_probability = 0.05  # 基础转化率
        
        # 首次点击的影响
        if channel_sequence:
            first_channel = channel_sequence[0]
            base_probability += self.channel_config[first_channel]['first_click_weight'] * 0.3
        
        # 末次点击的影响
        if len(channel_sequence) >= 1:
            last_channel = channel_sequence[-1]
            base_probability += self.channel_config[last_channel]['base_conversion_impact'] * 0.4
        
        # 中间触点的影响
        if len(channel_sequence) > 2:
            for channel in channel_sequence[1:-1]:
                base_probability += self.channel_config[channel]['base_conversion_impact'] * 0.15
        
        # 确保概率在合理范围内
        return min(max(base_probability, 0.01), 0.95)
    
    def _calculate_path_cost(self, channel_sequence: List[str]) -> float:
        """
        计算整个用户路径的总成本
        
        Args:
            channel_sequence: 渠道序列
            
        Returns:
            路径总成本
        """
        total_cost = 0.0
        for channel in channel_sequence:
            # 加入一些随机波动，模拟真实成本变化
            base_cost = self.channel_config[channel]['avg_cost']
            actual_cost = self.rng.normal(base_cost, base_cost * 0.2)
            total_cost += max(actual_cost, 0.1)  # 确保成本不为负
        
        return round(total_cost, 2)
    
    def generate_channel_summary(self) -> pd.DataFrame:
        """
        生成渠道配置摘要，用于计算ROI
        
        Returns:
            渠道配置摘要DataFrame
        """
        summary_data = []
        for channel in self.channels:
            config = self.channel_config[channel]
            summary_data.append({
                'channel': channel,
                'base_conversion_impact': config['base_conversion_impact'],
                'avg_cost_per_click': config['avg_cost'],
                'first_click_weight': config['first_click_weight']
            })
        return pd.DataFrame(summary_data)

def generate_demo_data(output_dir: str = 'data', n_users: int = 10000, random_seed: int = 42) -> Tuple[str, str]:
    """
    生成演示数据并保存到文件
    
    Args:
        output_dir: 输出目录
        n_users: 用户数量
        random_seed: 随机种子
        
    Returns:
        生成的文件路径元组 (用户路径数据路径, 渠道配置路径)
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化数据生成器
    generator = UserPathDataGenerator(random_seed=random_seed)
    
    print(f"正在生成 {n_users} 个用户的转化路径数据...")
    
    # 生成用户路径数据
    user_paths_df = generator.generate_user_paths(n_users=n_users)
    
    # 生成渠道配置摘要
    channel_summary_df = generator.generate_channel_summary()
    
    # 保存数据
    user_paths_path = os.path.join(output_dir, 'user_conversion_paths.csv')
    channel_summary_path = os.path.join(output_dir, 'channel_config_summary.csv')
    
    user_paths_df.to_csv(user_paths_path, index=False)
    channel_summary_df.to_csv(channel_summary_path, index=False)
    
    print(f"数据生成完成！")
    print(f"用户路径数据已保存到: {user_paths_path}")
    print(f"渠道配置摘要已保存到: {channel_summary_path}")
    
    # 打印一些统计信息
    print("\n数据统计:")
    print(f"总用户数: {user_paths_df['user_id'].nunique()}")
    print(f"总触达次数: {len(user_paths_df)}")
    print(f"转化用户数: {user_paths_df[user_paths_df['converted'] == True]['user_id'].nunique()}")
    print(f"整体转化率: {user_paths_df[user_paths_df['converted'] == True]['user_id'].nunique() / user_paths_df['user_id'].nunique():.2%}")
    
    # 按渠道统计触达次数
    channel_touches = user_paths_df['channel'].value_counts()
    print("\n各渠道触达次数:")
    for channel, count in channel_touches.items():
        print(f"  {channel}: {count} 次")
    
    return user_paths_path, channel_summary_path

if __name__ == "__main__":
    # 生成演示数据
    generate_demo_data(
        output_dir='data',
        n_users=10000,
        random_seed=42
    )
