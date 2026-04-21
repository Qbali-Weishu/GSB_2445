import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import os
import sys

# 确保可以从同一目录导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from attribution_models import ensure_directory_exists
except ImportError:
    # 如果导入失败，定义一个本地版本
    def ensure_directory_exists(dir_path: str) -> None:
        """确保目录存在，如果不存在则创建"""
        try:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)
        except Exception as e:
            raise RuntimeError(f"无法创建目录 {dir_path}: {str(e)}")


class UserPathDataGenerator:
    """用户转化路径数据生成器"""
    
    def __init__(self, 
                 random_seed: int = 42,
                 conversion_value_min: float = 50.0,
                 conversion_value_max: float = 200.0,
                 base_conversion_rate: float = 0.05):
        """
        初始化数据生成器
        
        Args:
            random_seed: 随机种子，确保结果可复现
            conversion_value_min: 转化价值最小值
            conversion_value_max: 转化价值最大值
            base_conversion_rate: 基础转化率
        """
        self.random_seed = random_seed
        self.conversion_value_min = conversion_value_min
        self.conversion_value_max = conversion_value_max
        self.base_conversion_rate = base_conversion_rate
        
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
        # first_click_weight: 作为首次点击的影响力
        # last_click_boost: 作为末次点击的额外影响力
        # base_impact: 作为中间触点的影响力
        self.channel_config = {
            'Google_Search': {
                'base_impact': 0.35, 
                'avg_cost': 2.5, 
                'first_click_weight': 0.25,
                'last_click_boost': 0.40
            },
            'Facebook_Ads': {
                'base_impact': 0.25, 
                'avg_cost': 1.8, 
                'first_click_weight': 0.20,
                'last_click_boost': 0.35
            },
            'Instagram_Ads': {
                'base_impact': 0.20, 
                'avg_cost': 1.5, 
                'first_click_weight': 0.18,
                'last_click_boost': 0.30
            },
            'YouTube_Ads': {
                'base_impact': 0.15, 
                'avg_cost': 2.0, 
                'first_click_weight': 0.15,
                'last_click_boost': 0.25
            },
            'Twitter_Ads': {
                'base_impact': 0.10, 
                'avg_cost': 1.2, 
                'first_click_weight': 0.12,
                'last_click_boost': 0.20
            },
            'Email_Marketing': {
                'base_impact': 0.30, 
                'avg_cost': 0.5, 
                'first_click_weight': 0.08,
                'last_click_boost': 0.45
            },
            'Content_Marketing': {
                'base_impact': 0.18, 
                'avg_cost': 0.3, 
                'first_click_weight': 0.22,
                'last_click_boost': 0.25
            },
            'Referral': {
                'base_impact': 0.40, 
                'avg_cost': 0.2, 
                'first_click_weight': 0.10,
                'last_click_boost': 0.50
            },
            'Direct_Traffic': {
                'base_impact': 0.22, 
                'avg_cost': 0.1, 
                'first_click_weight': 0.05,
                'last_click_boost': 0.35
            },
            'Display_Ads': {
                'base_impact': 0.12, 
                'avg_cost': 0.8, 
                'first_click_weight': 0.15,
                'last_click_boost': 0.20
            }
        }
    
    def _sigmoid(self, x: float) -> float:
        """
        Sigmoid函数，用于将任意值映射到(0, 1)区间
        用于非线性概率计算
        
        Args:
            x: 输入值
            
        Returns:
            0到1之间的概率值
        """
        return 1.0 / (1.0 + np.exp(-x))
    
    def _calculate_conversion_score(self, channel_sequence: List[str]) -> float:
        """
        计算转化分数（非线性算法）
        
        不再使用线性堆叠，而是使用更合理的归因逻辑：
        1. 首次点击有引入用户的价值
        2. 末次点击有临门一脚的价值
        3. 中间触点有累积效应，但边际效应递减
        
        Args:
            channel_sequence: 渠道序列
            
        Returns:
            转化分数（未经过sigmoid转换的原始分数）
        """
        if not channel_sequence:
            return 0.0
        
        n_touches = len(channel_sequence)
        
        # 基础分数（对应基础转化率）
        # 将base_conversion_rate转换为logit空间的分数
        base_score = np.log(self.base_conversion_rate / (1 - self.base_conversion_rate))
        
        total_score = base_score
        
        # 首次点击的影响
        first_channel = channel_sequence[0]
        first_weight = self.channel_config[first_channel]['first_click_weight']
        # 首次点击的影响力与路径长度相关（路径越长，首次点击越珍贵）
        first_impact = first_weight * (1 + 0.1 * n_touches)
        total_score += first_impact
        
        # 末次点击的影响
        last_channel = channel_sequence[-1]
        last_boost = self.channel_config[last_channel]['last_click_boost']
        # 末次点击的影响力与路径长度相关（路径越长，末次点击越关键）
        last_impact = last_boost * (1 + 0.15 * n_touches)
        total_score += last_impact
        
        # 中间触点的影响（边际效应递减）
        if n_touches > 2:
            for i, channel in enumerate(channel_sequence[1:-1]):
                # 位置权重：越靠近末次点击，影响越大
                position_factor = 0.8 * (i + 1) / (n_touches - 2)
                
                # 边际递减：触点越多，每个额外触点的影响越小
                marginal_diminish = 1.0 / (1 + 0.2 * i)
                
                base_impact = self.channel_config[channel]['base_impact']
                middle_impact = base_impact * position_factor * marginal_diminish
                total_score += middle_impact
        
        # 添加一些随机噪声（模拟现实中的不确定性）
        noise = self.rng.normal(0, 0.1)
        total_score += noise
        
        return total_score
    
    def _calculate_conversion_probability(self, channel_sequence: List[str]) -> float:
        """
        基于渠道序列计算转化概率（非线性算法）
        
        使用sigmoid函数将分数转换为概率，避免线性堆叠的问题
        
        Args:
            channel_sequence: 渠道序列
            
        Returns:
            转化概率（0-1之间）
        """
        if not channel_sequence:
            return self.base_conversion_rate
        
        # 计算原始分数
        score = self._calculate_conversion_score(channel_sequence)
        
        # 使用sigmoid转换为概率
        probability = self._sigmoid(score)
        
        # 确保概率在合理范围内
        return max(min(probability, 0.95), 0.01)
    
    def _generate_conversion_value(self) -> float:
        """
        生成随机的转化价值
        
        Returns:
            介于min和max之间的随机转化价值
        """
        # 使用均匀分布生成转化价值
        value = self.rng.uniform(
            low=self.conversion_value_min,
            high=self.conversion_value_max
        )
        
        # 四舍五入到两位小数
        return round(value, 2)
    
    def _generate_channel_sequence(self, n_touches: int) -> List[str]:
        """
        生成渠道序列，考虑渠道的首次点击偏好
        权重加入正态分布随机波动，模拟真实数据分布
        
        Args:
            n_touches: 触达次数
            
        Returns:
            渠道名称列表
        """
        sequence = []
        
        if n_touches < 1:
            return sequence
        
        # 首次点击根据first_click_weight加权选择（加入正态分布随机波动）
        first_channel_weights = []
        for channel in self.channels:
            base_weight = self.channel_config[channel]['first_click_weight']
            # 加入正态分布随机波动：标准差为基础权重的20%
            # 但限制最小权重为基础权重的50%，最大为基础权重的200%
            noise = self.rng.normal(0, base_weight * 0.2)
            noisy_weight = base_weight + noise
            noisy_weight = max(min(noisy_weight, base_weight * 2.0), base_weight * 0.5)
            first_channel_weights.append(noisy_weight)
        
        # 归一化权重
        total_weight = sum(first_channel_weights)
        normalized_weights = [w / total_weight for w in first_channel_weights]
        
        first_channel = self.rng.choice(
            self.channels, 
            p=normalized_weights
        )
        sequence.append(first_channel)
        
        # 后续点击基于base_impact加权选择（同样加入随机波动）
        for _ in range(n_touches - 1):
            channel_weights = []
            for channel in self.channels:
                base_impact = self.channel_config[channel]['base_impact']
                # 加入正态分布随机波动
                noise = self.rng.normal(0, base_impact * 0.25)  # 稍微大一点的波动
                noisy_impact = base_impact + noise
                noisy_impact = max(min(noisy_impact, base_impact * 2.5), base_impact * 0.3)
                channel_weights.append(noisy_impact)
            
            # 归一化权重
            total_weight = sum(channel_weights)
            normalized_weights = [w / total_weight for w in channel_weights]
            
            next_channel = self.rng.choice(
                self.channels, 
                p=normalized_weights
            )
            sequence.append(next_channel)
        
        return sequence
    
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
            # 使用正态分布，但限制波动范围
            actual_cost = self.rng.normal(base_cost, base_cost * 0.15)
            # 确保成本不为负，且不超过基础成本的2倍
            actual_cost = max(min(actual_cost, base_cost * 2), base_cost * 0.5)
            total_cost += actual_cost
        
        return round(total_cost, 2)
    
    def generate_user_paths(self, n_users: int = 10000) -> pd.DataFrame:
        """
        生成用户转化路径数据
        
        Args:
            n_users: 要生成的用户数量
            
        Returns:
            包含用户路径数据的DataFrame
        """
        try:
            data = []
            
            for user_id in range(1, n_users + 1):
                # 决定该用户的触达次数（1-5次）
                # 使用加权分布：1次触达概率最高，次数越多概率越低
                touch_probabilities = [0.35, 0.30, 0.20, 0.10, 0.05]  # 1-5次的概率
                n_touches = self.rng.choice([1, 2, 3, 4, 5], p=touch_probabilities)
                
                # 生成渠道序列，考虑渠道的首次点击偏好
                channel_sequence = self._generate_channel_sequence(n_touches)
                
                # 计算转化概率（非线性算法）
                conversion_probability = self._calculate_conversion_probability(channel_sequence)
                
                # 决定是否转化
                converted = self.rng.random() < conversion_probability
                
                # 生成随机的转化价值（如果转化的话）
                if converted:
                    conversion_value = self._generate_conversion_value()
                else:
                    conversion_value = 0.0
                
                # 记录每个触点
                for touch_index, channel in enumerate(channel_sequence, 1):
                    # 获取该触点的单独成本
                    channel_cost = self.channel_config[channel]['avg_cost']
                    # 添加一些随机波动
                    channel_cost = self.rng.normal(channel_cost, channel_cost * 0.15)
                    channel_cost = round(max(channel_cost, 0.1), 2)
                    
                    data.append({
                        'user_id': user_id,
                        'touch_index': touch_index,
                        'channel': channel,
                        'total_touches': n_touches,
                        'converted': converted,
                        'conversion_value': conversion_value,
                        'channel_cost': channel_cost
                    })
            
            return pd.DataFrame(data)
            
        except Exception as e:
            raise RuntimeError(f"生成用户路径数据失败: {str(e)}")
    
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
                'base_impact': config['base_impact'],
                'avg_cost_per_click': config['avg_cost'],
                'first_click_weight': config['first_click_weight'],
                'last_click_boost': config['last_click_boost']
            })
        return pd.DataFrame(summary_data)


def generate_demo_data(output_dir: str = 'data', 
                        n_users: int = 10000, 
                        random_seed: int = 42,
                        conversion_value_min: float = 50.0,
                        conversion_value_max: float = 200.0,
                        base_conversion_rate: float = 0.05) -> Tuple[str, str]:
    """
    生成演示数据并保存到文件
    
    Args:
        output_dir: 输出目录
        n_users: 用户数量
        random_seed: 随机种子
        conversion_value_min: 转化价值最小值
        conversion_value_max: 转化价值最大值
        base_conversion_rate: 基础转化率
        
    Returns:
        生成的文件路径元组 (用户路径数据路径, 渠道配置路径)
    """
    try:
        # 确保输出目录存在
        ensure_directory_exists(output_dir)
        
        # 初始化数据生成器
        generator = UserPathDataGenerator(
            random_seed=random_seed,
            conversion_value_min=conversion_value_min,
            conversion_value_max=conversion_value_max,
            base_conversion_rate=base_conversion_rate
        )
        
        print(f"正在生成 {n_users} 个用户的转化路径数据...")
        print(f"配置参数:")
        print(f"  - 随机种子: {random_seed}")
        print(f"  - 转化价值范围: {conversion_value_min} - {conversion_value_max}")
        print(f"  - 基础转化率: {base_conversion_rate:.1%}")
        
        # 生成用户路径数据
        user_paths_df = generator.generate_user_paths(n_users=n_users)
        
        # 生成渠道配置摘要
        channel_summary_df = generator.generate_channel_summary()
        
        # 保存数据
        user_paths_path = os.path.join(output_dir, 'user_conversion_paths.csv')
        channel_summary_path = os.path.join(output_dir, 'channel_config_summary.csv')
        
        user_paths_df.to_csv(user_paths_path, index=False)
        channel_summary_df.to_csv(channel_summary_path, index=False)
        
        print(f"\n数据生成完成！")
        print(f"用户路径数据已保存到: {user_paths_path}")
        print(f"渠道配置摘要已保存到: {channel_summary_path}")
        
        # 打印一些统计信息
        print("\n数据统计:")
        total_users = user_paths_df['user_id'].nunique()
        converted_users = user_paths_df[user_paths_df['converted'] == True]['user_id'].nunique()
        conversion_rate = converted_users / total_users * 100 if total_users > 0 else 0
        
        print(f"总用户数: {total_users}")
        print(f"总触达次数: {len(user_paths_df)}")
        print(f"转化用户数: {converted_users}")
        print(f"整体转化率: {conversion_rate:.2f}%")
        
        # 转化价值统计
        converted_data = user_paths_df[user_paths_df['converted'] == True]
        if len(converted_data) > 0:
            avg_conversion_value = converted_data['conversion_value'].mean()
            min_conversion_value = converted_data['conversion_value'].min()
            max_conversion_value = converted_data['conversion_value'].max()
            print(f"\n转化价值统计:")
            print(f"  - 平均值: {avg_conversion_value:.2f}")
            print(f"  - 最小值: {min_conversion_value:.2f}")
            print(f"  - 最大值: {max_conversion_value:.2f}")
        
        # 按渠道统计触达次数
        channel_touches = user_paths_df['channel'].value_counts()
        print("\n各渠道触达次数:")
        for channel, count in channel_touches.items():
            print(f"  {channel}: {count} 次")
        
        return user_paths_path, channel_summary_path
        
    except FileNotFoundError as e:
        print(f"\n❌ 文件错误: {e}")
        raise
    except Exception as e:
        print(f"\n❌ 生成数据过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    # 生成演示数据
    try:
        generate_demo_data(
            output_dir='data',
            n_users=10000,
            random_seed=42,
            conversion_value_min=50.0,
            conversion_value_max=200.0,
            base_conversion_rate=0.05
        )
    except Exception as e:
        print(f"程序执行失败: {e}")
        sys.exit(1)
