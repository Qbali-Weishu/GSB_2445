import pytest
import pandas as pd
import numpy as np
import os
import sys

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from data_generator import UserPathDataGenerator, generate_demo_data
from attribution_models import AttributionAnalyzer
from visualization import AttributionVisualizer


class TestUserPathDataGenerator:
    """测试用户路径数据生成器"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.generator = UserPathDataGenerator(random_seed=42)
    
    def test_initialization(self):
        """测试初始化"""
        assert len(self.generator.channels) == 10
        assert 'Google_Search' in self.generator.channels
        assert 'Facebook_Ads' in self.generator.channels
        assert len(self.generator.channel_config) == 10
    
    def test_channel_config_structure(self):
        """测试渠道配置结构"""
        for channel, config in self.generator.channel_config.items():
            assert 'base_conversion_impact' in config
            assert 'avg_cost' in config
            assert 'first_click_weight' in config
            assert config['base_conversion_impact'] > 0
            assert config['avg_cost'] > 0
            assert config['first_click_weight'] > 0
    
    def test_generate_user_paths(self):
        """测试生成用户路径数据"""
        n_users = 100
        df = self.generator.generate_user_paths(n_users=n_users)
        
        # 验证基本结构
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= n_users  # 每个用户至少1次触达
        assert df['user_id'].nunique() == n_users
        
        # 验证列名
        required_columns = [
            'user_id', 'touch_index', 'channel', 'total_touches',
            'converted', 'conversion_value', 'channel_cost', 'total_path_cost'
        ]
        for col in required_columns:
            assert col in df.columns, f"缺少列: {col}"
    
    def test_touch_index_validity(self):
        """测试触达索引的有效性"""
        n_users = 50
        df = self.generator.generate_user_paths(n_users=n_users)
        
        # 验证每个用户的触达索引从1开始且连续
        for user_id in df['user_id'].unique():
            user_touches = df[df['user_id'] == user_id]
            touch_indices = sorted(user_touches['touch_index'].tolist())
            assert touch_indices == list(range(1, len(touch_indices) + 1))
    
    def test_conversion_value_consistency(self):
        """测试转化值的一致性"""
        n_users = 100
        df = self.generator.generate_user_paths(n_users=n_users)
        
        # 验证转化值与转化状态一致
        for user_id in df['user_id'].unique():
            user_data = df[df['user_id'] == user_id]
            converted = user_data['converted'].iloc[0]
            conversion_value = user_data['conversion_value'].iloc[0]
            
            if converted:
                assert conversion_value > 0
            else:
                assert conversion_value == 0
    
    def test_generate_channel_summary(self):
        """测试生成渠道配置摘要"""
        summary_df = self.generator.generate_channel_summary()
        
        assert isinstance(summary_df, pd.DataFrame)
        assert len(summary_df) == 10
        
        required_columns = [
            'channel', 'base_conversion_impact', 
            'avg_cost_per_click', 'first_click_weight'
        ]
        for col in required_columns:
            assert col in summary_df.columns


class TestAttributionAnalyzer:
    """测试归因分析器"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        # 创建测试数据
        self.test_data = self._create_test_data()
        self.analyzer = AttributionAnalyzer(self.test_data)
    
    def _create_test_data(self):
        """创建测试用的用户路径数据"""
        data = [
            # 用户1: 路径 A -> B -> C，转化
            {'user_id': 1, 'touch_index': 1, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 1.0, 'total_path_cost': 6.0},
            {'user_id': 1, 'touch_index': 2, 'channel': 'Channel_B', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 2.0, 'total_path_cost': 6.0},
            {'user_id': 1, 'touch_index': 3, 'channel': 'Channel_C', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 3.0, 'total_path_cost': 6.0},
            
            # 用户2: 路径 A -> D，转化
            {'user_id': 2, 'touch_index': 1, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 1.0, 'total_path_cost': 3.0},
            {'user_id': 2, 'touch_index': 2, 'channel': 'Channel_D', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 2.0, 'total_path_cost': 3.0},
            
            # 用户3: 路径 B，未转化
            {'user_id': 3, 'touch_index': 1, 'channel': 'Channel_B', 
             'converted': False, 'conversion_value': 0, 'channel_cost': 2.0, 'total_path_cost': 2.0},
            
            # 用户4: 路径 C -> A，转化
            {'user_id': 4, 'touch_index': 1, 'channel': 'Channel_C', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 3.0, 'total_path_cost': 4.0},
            {'user_id': 4, 'touch_index': 2, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 1.0, 'total_path_cost': 4.0},
        ]
        
        return pd.DataFrame(data)
    
    def test_initialization(self):
        """测试初始化"""
        assert isinstance(self.analyzer.user_paths_df, pd.DataFrame)
        assert isinstance(self.analyzer.user_level_df, pd.DataFrame)
    
    def test_user_level_data_structure(self):
        """测试用户级别数据结构"""
        user_df = self.analyzer.user_level_df
        
        assert len(user_df) == 4  # 4个独特用户
        
        # 验证列
        required_cols = [
            'user_id', 'first_touch', 'last_touch', 'total_touches',
            'converted', 'conversion_value', 'total_path_cost',
            'first_touch_channel', 'last_touch_channel'
        ]
        for col in required_cols:
            assert col in user_df.columns, f"缺少列: {col}"
    
    def test_first_touch_channel_identification(self):
        """测试首次点击渠道识别"""
        user_df = self.analyzer.user_level_df
        
        # 验证每个用户的首次点击渠道
        assert user_df[user_df['user_id'] == 1]['first_touch_channel'].iloc[0] == 'Channel_A'
        assert user_df[user_df['user_id'] == 2]['first_touch_channel'].iloc[0] == 'Channel_A'
        assert user_df[user_df['user_id'] == 3]['first_touch_channel'].iloc[0] == 'Channel_B'
        assert user_df[user_df['user_id'] == 4]['first_touch_channel'].iloc[0] == 'Channel_C'
    
    def test_last_touch_channel_identification(self):
        """测试末次点击渠道识别"""
        user_df = self.analyzer.user_level_df
        
        # 验证每个用户的末次点击渠道
        assert user_df[user_df['user_id'] == 1]['last_touch_channel'].iloc[0] == 'Channel_C'
        assert user_df[user_df['user_id'] == 2]['last_touch_channel'].iloc[0] == 'Channel_D'
        assert user_df[user_df['user_id'] == 3]['last_touch_channel'].iloc[0] == 'Channel_B'
        assert user_df[user_df['user_id'] == 4]['last_touch_channel'].iloc[0] == 'Channel_A'
    
    def test_first_click_attribution(self):
        """测试首次点击归因模型"""
        result = self.analyzer.first_click_attribution()
        
        # 验证结果结构
        assert isinstance(result, pd.DataFrame)
        assert 'channel' in result.columns
        assert 'first_click_conversions' in result.columns
        assert 'first_click_contribution_value' in result.columns
        
        # 验证计算逻辑：只考虑转化用户
        # 转化用户: 1, 2, 4 (共3个)
        # 首次点击渠道分布:
        # Channel_A: 用户1, 用户2 → 2次转化
        # Channel_C: 用户4 → 1次转化
        
        channel_a = result[result['channel'] == 'Channel_A']
        assert len(channel_a) == 1
        assert channel_a['first_click_conversions'].iloc[0] == 2
        assert channel_a['first_click_contribution_value'].iloc[0] == 200  # 2 * 100
        
        channel_c = result[result['channel'] == 'Channel_C']
        assert len(channel_c) == 1
        assert channel_c['first_click_conversions'].iloc[0] == 1
        assert channel_c['first_click_contribution_value'].iloc[0] == 100  # 1 * 100
    
    def test_last_click_attribution(self):
        """测试末次点击归因模型"""
        result = self.analyzer.last_click_attribution()
        
        # 验证结果结构
        assert isinstance(result, pd.DataFrame)
        assert 'channel' in result.columns
        assert 'last_click_conversions' in result.columns
        assert 'last_click_contribution_value' in result.columns
        
        # 验证计算逻辑：只考虑转化用户
        # 转化用户: 1, 2, 4 (共3个)
        # 末次点击渠道分布:
        # Channel_C: 用户1 → 1次转化
        # Channel_D: 用户2 → 1次转化
        # Channel_A: 用户4 → 1次转化
        
        channel_c = result[result['channel'] == 'Channel_C']
        assert len(channel_c) == 1
        assert channel_c['last_click_conversions'].iloc[0] == 1
        assert channel_c['last_click_contribution_value'].iloc[0] == 100  # 1 * 100
        
        channel_d = result[result['channel'] == 'Channel_D']
        assert len(channel_d) == 1
        assert channel_d['last_click_conversions'].iloc[0] == 1
        assert channel_d['last_click_contribution_value'].iloc[0] == 100  # 1 * 100
        
        channel_a = result[result['channel'] == 'Channel_A']
        assert len(channel_a) == 1
        assert channel_a['last_click_conversions'].iloc[0] == 1
        assert channel_a['last_click_contribution_value'].iloc[0] == 100  # 1 * 100
    
    def test_calculate_roi(self):
        """测试ROI计算"""
        # 获取首次点击归因结果
        first_click_df = self.analyzer.first_click_attribution()
        
        # 计算ROI
        roi_df = self.analyzer.calculate_roi(first_click_df, 'first_click')
        
        # 验证ROI列存在
        assert 'first_click_net_profit' in roi_df.columns
        assert 'first_click_roi' in roi_df.columns
        assert 'first_click_roi_rank' in roi_df.columns
        
        # 验证ROI计算逻辑
        # ROI = (转化价值 - 成本) / 成本 * 100%
        for _, row in roi_df.iterrows():
            expected_net_profit = row['first_click_contribution_value'] - row['first_click_total_cost']
            assert row['first_click_net_profit'] == expected_net_profit
            
            if row['first_click_total_cost'] > 0:
                expected_roi = (expected_net_profit / row['first_click_total_cost']) * 100
                assert abs(row['first_click_roi'] - expected_roi) < 0.01  # 允许微小误差
    
    def test_compare_attribution_models(self):
        """测试归因模型对比"""
        comparison_df = self.analyzer.compare_attribution_models()
        
        # 验证结果结构
        assert isinstance(comparison_df, pd.DataFrame)
        assert 'channel' in comparison_df.columns
        assert 'contribution_difference' in comparison_df.columns
        assert 'contribution_difference_percentage' in comparison_df.columns
        assert 'is_assist_channel' in comparison_df.columns
        
        # 验证差异计算
        for _, row in comparison_df.iterrows():
            expected_diff = row['first_click_contribution_value'] - row['last_click_contribution_value']
            assert row['contribution_difference'] == expected_diff
    
    def test_assist_channel_identification(self):
        """测试辅助转化渠道识别"""
        comparison_df = self.analyzer.compare_attribution_models()
        
        # 在我们的测试数据中:
        # Channel_A: 首次点击贡献200, 末次点击贡献100 → 差异100 (可能是辅助渠道)
        # Channel_C: 首次点击贡献100, 末次点击贡献100 → 差异0
        # Channel_D: 首次点击贡献0, 末次点击贡献100 → 差异-100
        
        channel_a = comparison_df[comparison_df['channel'] == 'Channel_A']
        assert len(channel_a) == 1
        assert channel_a['contribution_difference'].iloc[0] > 0
        
        # 验证辅助渠道逻辑：首次点击 > 末次点击 且 差异百分比 > 5%
        if channel_a['contribution_difference_percentage'].iloc[0] > 5:
            assert channel_a['is_assist_channel'].iloc[0] == True
    
    def test_get_summary_statistics(self):
        """测试获取摘要统计"""
        summary = self.analyzer.get_summary_statistics()
        
        # 验证摘要结构
        assert isinstance(summary, dict)
        required_keys = [
            'total_users', 'converted_users', 'conversion_rate',
            'total_touches', 'avg_touches_per_user', 'assist_channels',
            'total_first_click_value', 'total_last_click_value',
            'avg_first_click_roi', 'avg_last_click_roi', 'attribution_comparison'
        ]
        for key in required_keys:
            assert key in summary, f"缺少键: {key}"
        
        # 验证统计值
        assert summary['total_users'] == 4
        assert summary['converted_users'] == 3  # 用户1, 2, 4 转化
        assert summary['total_touches'] == 8  # 总共8次触达


class TestAttributionVisualizer:
    """测试可视化器"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        # 创建测试数据
        self.test_data = self._create_test_data()
        self.analyzer = AttributionAnalyzer(self.test_data)
        self.comparison_df = self.analyzer.compare_attribution_models()
        self.visualizer = AttributionVisualizer(self.comparison_df)
    
    def _create_test_data(self):
        """创建测试用的用户路径数据"""
        # 使用与TestAttributionAnalyzer相同的测试数据
        data = [
            # 用户1: 路径 A -> B -> C，转化
            {'user_id': 1, 'touch_index': 1, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 1.0, 'total_path_cost': 6.0},
            {'user_id': 1, 'touch_index': 2, 'channel': 'Channel_B', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 2.0, 'total_path_cost': 6.0},
            {'user_id': 1, 'touch_index': 3, 'channel': 'Channel_C', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 3.0, 'total_path_cost': 6.0},
            
            # 用户2: 路径 A -> D，转化
            {'user_id': 2, 'touch_index': 1, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 1.0, 'total_path_cost': 3.0},
            {'user_id': 2, 'touch_index': 2, 'channel': 'Channel_D', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 2.0, 'total_path_cost': 3.0},
            
            # 用户3: 路径 B，未转化
            {'user_id': 3, 'touch_index': 1, 'channel': 'Channel_B', 
             'converted': False, 'conversion_value': 0, 'channel_cost': 2.0, 'total_path_cost': 2.0},
            
            # 用户4: 路径 C -> A，转化
            {'user_id': 4, 'touch_index': 1, 'channel': 'Channel_C', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 3.0, 'total_path_cost': 4.0},
            {'user_id': 4, 'touch_index': 2, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100, 'channel_cost': 1.0, 'total_path_cost': 4.0},
        ]
        
        return pd.DataFrame(data)
    
    def test_initialization(self):
        """测试初始化"""
        assert isinstance(self.visualizer.comparison_df, pd.DataFrame)
    
    def test_create_contribution_comparison_chart(self):
        """测试创建贡献对比图"""
        import matplotlib.pyplot as plt
        
        fig = self.visualizer.create_contribution_comparison_chart()
        
        # 验证返回的是Figure对象
        assert isinstance(fig, plt.Figure)
        
        # 验证有正确数量的子图
        assert len(fig.axes) == 1
        
        # 关闭图形以释放内存
        plt.close(fig)
    
    def test_create_contribution_difference_chart(self):
        """测试创建贡献差异图"""
        import matplotlib.pyplot as plt
        
        fig = self.visualizer.create_contribution_difference_chart()
        
        # 验证返回的是Figure对象
        assert isinstance(fig, plt.Figure)
        
        # 关闭图形以释放内存
        plt.close(fig)
    
    def test_create_roi_comparison_chart(self):
        """测试创建ROI对比图"""
        import matplotlib.pyplot as plt
        
        fig = self.visualizer.create_roi_comparison_chart()
        
        # 验证返回的是Figure对象
        assert isinstance(fig, plt.Figure)
        
        # 关闭图形以释放内存
        plt.close(fig)
    
    def test_save_chart_to_file(self, tmp_path):
        """测试保存图表到文件"""
        import matplotlib.pyplot as plt
        
        # 使用临时目录
        save_path = tmp_path / "test_chart.png"
        
        # 创建并保存图表
        fig = self.visualizer.create_contribution_comparison_chart(save_path=str(save_path))
        
        # 验证文件已创建
        assert os.path.exists(save_path)
        
        # 验证文件大小大于0
        assert os.path.getsize(save_path) > 0
        
        # 关闭图形以释放内存
        plt.close(fig)
    
    def test_generate_all_visualizations(self, tmp_path):
        """测试生成所有可视化"""
        import matplotlib.pyplot as plt
        
        # 使用临时目录
        output_dir = tmp_path / "output"
        
        # 生成所有图表
        saved_charts = self.visualizer.generate_all_visualizations(output_dir=str(output_dir))
        
        # 验证返回的是字典
        assert isinstance(saved_charts, dict)
        
        # 验证至少生成了一些图表
        assert len(saved_charts) > 0
        
        # 验证所有保存的文件都存在
        for chart_name, chart_path in saved_charts.items():
            assert os.path.exists(chart_path)
            assert os.path.getsize(chart_path) > 0


class TestIntegration:
    """集成测试"""
    
    def test_full_workflow(self):
        """测试完整工作流"""
        # 1. 生成数据
        generator = UserPathDataGenerator(random_seed=42)
        user_paths_df = generator.generate_user_paths(n_users=50)
        
        # 2. 执行归因分析
        analyzer = AttributionAnalyzer(user_paths_df)
        
        # 3. 获取归因结果
        first_click_df = analyzer.first_click_attribution()
        last_click_df = analyzer.last_click_attribution()
        comparison_df = analyzer.compare_attribution_models()
        summary = analyzer.get_summary_statistics()
        
        # 4. 验证数据一致性
        assert len(first_click_df) > 0
        assert len(last_click_df) > 0
        assert len(comparison_df) > 0
        
        # 5. 验证总贡献值一致（应该相等，因为只是分配方式不同）
        total_first = first_click_df['first_click_contribution_value'].sum()
        total_last = last_click_df['last_click_contribution_value'].sum()
        
        # 由于只考虑转化用户，两者应该相等
        assert total_first == total_last
        
        # 6. 验证摘要统计
        assert summary['total_users'] == 50
        assert summary['converted_users'] > 0  # 至少有一些转化
        assert summary['total_touches'] >= 50  # 每个用户至少1次触达
    
    def test_deterministic_results(self):
        """测试结果的确定性（相同种子产生相同结果）"""
        # 使用相同的种子生成两次数据
        generator1 = UserPathDataGenerator(random_seed=123)
        generator2 = UserPathDataGenerator(random_seed=123)
        
        df1 = generator1.generate_user_paths(n_users=30)
        df2 = generator2.generate_user_paths(n_users=30)
        
        # 验证数据相同
        pd.testing.assert_frame_equal(df1, df2)
        
        # 验证归因分析结果相同
        analyzer1 = AttributionAnalyzer(df1)
        analyzer2 = AttributionAnalyzer(df2)
        
        comparison1 = analyzer1.compare_attribution_models()
        comparison2 = analyzer2.compare_attribution_models()
        
        pd.testing.assert_frame_equal(comparison1, comparison2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
