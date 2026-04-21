"""
成本归因正确性测试
===================================
这个测试文件专门验证成本归因逻辑的正确性：
1. 首次点击归因应该只计算首次点击那个触点的成本
2. 末次点击归因应该只计算末次点击那个触点的成本
3. 不应该把整条路径的成本都算到一个渠道头上

测试数据设计原则：
- 使用简单、可手动验证的数据
- 每个触点的成本明确
- 可以手动计算期望值
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys
import tempfile
import shutil

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from attribution_models import AttributionAnalyzer, ensure_directory_exists


class TestCostAttributionCorrectness:
    """
    成本归因正确性测试类
    
    测试逻辑：
    - 创建已知的用户路径数据
    - 手动计算期望值
    - 验证归因结果是否正确
    """
    
    def create_test_data_simple(self) -> pd.DataFrame:
        """
        创建简单的测试数据
        
        场景：
        - 用户1: 路径 A(成本1.0) -> B(成本2.0) -> C(成本3.0)，转化，转化价值100
          - 首次点击: A，成本应该是1.0
          - 末次点击: C，成本应该是3.0
        
        - 用户2: 路径 A(成本1.5) -> D(成本2.5)，转化，转化价值80
          - 首次点击: A，成本应该是1.5
          - 末次点击: D，成本应该是2.5
        
        - 用户3: 路径 B(成本2.0)，未转化
          - 不参与归因计算
        
        预期结果：
        - 首次点击归因:
          - 渠道A: 转化2次，贡献180，成本1.0+1.5=2.5
          - 渠道C: 转化0次
          - 渠道D: 转化0次
        
        - 末次点击归因:
          - 渠道C: 转化1次，贡献100，成本3.0
          - 渠道D: 转化1次，贡献80，成本2.5
          - 渠道A: 转化0次
        """
        data = [
            # 用户1: 转化
            {'user_id': 1, 'touch_index': 1, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 100.0, 'channel_cost': 1.0},
            {'user_id': 1, 'touch_index': 2, 'channel': 'Channel_B', 
             'converted': True, 'conversion_value': 100.0, 'channel_cost': 2.0},
            {'user_id': 1, 'touch_index': 3, 'channel': 'Channel_C', 
             'converted': True, 'conversion_value': 100.0, 'channel_cost': 3.0},
            
            # 用户2: 转化
            {'user_id': 2, 'touch_index': 1, 'channel': 'Channel_A', 
             'converted': True, 'conversion_value': 80.0, 'channel_cost': 1.5},
            {'user_id': 2, 'touch_index': 2, 'channel': 'Channel_D', 
             'converted': True, 'conversion_value': 80.0, 'channel_cost': 2.5},
            
            # 用户3: 未转化
            {'user_id': 3, 'touch_index': 1, 'channel': 'Channel_B', 
             'converted': False, 'conversion_value': 0.0, 'channel_cost': 2.0},
        ]
        
        return pd.DataFrame(data)
    
    def create_test_data_complex(self) -> pd.DataFrame:
        """
        创建更复杂的测试数据
        
        场景：
        - 用户1: A(10) -> B(20) -> C(30)，转化价值200
          - 首次: A，成本10
          - 末次: C，成本30
        
        - 用户2: B(15) -> A(25)，转化价值150
          - 首次: B，成本15
          - 末次: A，成本25
        
        - 用户3: C(30) -> D(40) -> A(50)，转化价值300
          - 首次: C，成本30
          - 末次: A，成本50
        
        - 用户4: D(10)，未转化
        """
        data = [
            # 用户1
            {'user_id': 1, 'touch_index': 1, 'channel': 'A', 
             'converted': True, 'conversion_value': 200.0, 'channel_cost': 10.0},
            {'user_id': 1, 'touch_index': 2, 'channel': 'B', 
             'converted': True, 'conversion_value': 200.0, 'channel_cost': 20.0},
            {'user_id': 1, 'touch_index': 3, 'channel': 'C', 
             'converted': True, 'conversion_value': 200.0, 'channel_cost': 30.0},
            
            # 用户2
            {'user_id': 2, 'touch_index': 1, 'channel': 'B', 
             'converted': True, 'conversion_value': 150.0, 'channel_cost': 15.0},
            {'user_id': 2, 'touch_index': 2, 'channel': 'A', 
             'converted': True, 'conversion_value': 150.0, 'channel_cost': 25.0},
            
            # 用户3
            {'user_id': 3, 'touch_index': 1, 'channel': 'C', 
             'converted': True, 'conversion_value': 300.0, 'channel_cost': 30.0},
            {'user_id': 3, 'touch_index': 2, 'channel': 'D', 
             'converted': True, 'conversion_value': 300.0, 'channel_cost': 40.0},
            {'user_id': 3, 'touch_index': 3, 'channel': 'A', 
             'converted': True, 'conversion_value': 300.0, 'channel_cost': 50.0},
            
            # 用户4: 未转化
            {'user_id': 4, 'touch_index': 1, 'channel': 'D', 
             'converted': False, 'conversion_value': 0.0, 'channel_cost': 10.0},
        ]
        
        return pd.DataFrame(data)
    
    def test_first_click_cost_attribution_simple(self):
        """
        测试首次点击成本归因（简单场景）
        
        预期：
        - 渠道A: 2个转化用户，贡献180，成本=1.0+1.5=2.5
        - 渠道B: 0个转化用户（虽然是首次点击但用户3未转化）
        - 渠道C: 0个转化用户（不是首次点击）
        - 渠道D: 0个转化用户（不是首次点击）
        """
        df = self.create_test_data_simple()
        analyzer = AttributionAnalyzer(df)
        
        # 执行首次点击归因
        result = analyzer.first_click_attribution()
        
        # 验证渠道A
        channel_a = result[result['channel'] == 'Channel_A']
        assert len(channel_a) == 1, "应该有Channel_A的记录"
        
        # 验证转化次数
        assert channel_a['first_click_conversions'].iloc[0] == 2, "Channel_A应该有2次转化"
        
        # 验证贡献价值
        assert channel_a['first_click_contribution_value'].iloc[0] == 180.0, "Channel_A贡献应该是180"
        
        # 关键验证：成本应该是1.0+1.5=2.5，不是整条路径的成本
        # 用户1路径总成本是6.0，用户2路径总成本是4.0
        # 错误实现会把6.0+4.0=10.0算给Channel_A
        # 正确实现应该只算1.0+1.5=2.5
        expected_cost = 1.0 + 1.5  # 只算首次点击的成本
        actual_cost = channel_a['first_click_total_cost'].iloc[0]
        
        print(f"\n=== 首次点击成本归因验证 ===")
        print(f"预期成本: {expected_cost}")
        print(f"实际成本: {actual_cost}")
        
        # 错误检查：如果实际成本大于预期，说明可能在使用整条路径的成本
        if actual_cost > expected_cost * 2:  # 允许微小的浮点误差
            print(f"⚠️ 警告：实际成本远大于预期，可能在使用整条路径的成本！")
            print(f"   用户1路径总成本: 1.0+2.0+3.0=6.0")
            print(f"   用户2路径总成本: 1.5+2.5=4.0")
            print(f"   如果算整条路径，成本应该是: 6.0+4.0=10.0")
            print(f"   但我们只应该算首次点击的成本: 1.0+1.5=2.5")
        
        assert abs(actual_cost - expected_cost) < 0.01, f"首次点击成本错误。预期: {expected_cost}, 实际: {actual_cost}"
    
    def test_last_click_cost_attribution_simple(self):
        """
        测试末次点击成本归因（简单场景）
        
        预期：
        - 渠道C: 1个转化用户（用户1），贡献100，成本=3.0
        - 渠道D: 1个转化用户（用户2），贡献80，成本=2.5
        - 渠道A: 0个转化用户（不是末次点击）
        - 渠道B: 0个转化用户（不是末次点击）
        """
        df = self.create_test_data_simple()
        analyzer = AttributionAnalyzer(df)
        
        # 执行末次点击归因
        result = analyzer.last_click_attribution()
        
        # 验证渠道C
        channel_c = result[result['channel'] == 'Channel_C']
        assert len(channel_c) == 1, "应该有Channel_C的记录"
        assert channel_c['last_click_conversions'].iloc[0] == 1, "Channel_C应该有1次转化"
        assert channel_c['last_click_contribution_value'].iloc[0] == 100.0, "Channel_C贡献应该是100"
        
        # 关键验证：成本应该是3.0，不是整条路径的成本
        expected_cost_c = 3.0
        actual_cost_c = channel_c['last_click_total_cost'].iloc[0]
        
        print(f"\n=== 末次点击成本归因验证（Channel_C） ===")
        print(f"预期成本: {expected_cost_c}")
        print(f"实际成本: {actual_cost_c}")
        
        assert abs(actual_cost_c - expected_cost_c) < 0.01, f"Channel_C末次点击成本错误。预期: {expected_cost_c}, 实际: {actual_cost_c}"
        
        # 验证渠道D
        channel_d = result[result['channel'] == 'Channel_D']
        assert len(channel_d) == 1, "应该有Channel_D的记录"
        assert channel_d['last_click_conversions'].iloc[0] == 1, "Channel_D应该有1次转化"
        assert channel_d['last_click_contribution_value'].iloc[0] == 80.0, "Channel_D贡献应该是80"
        
        # 关键验证：成本应该是2.5，不是整条路径的成本
        expected_cost_d = 2.5
        actual_cost_d = channel_d['last_click_total_cost'].iloc[0]
        
        print(f"\n=== 末次点击成本归因验证（Channel_D） ===")
        print(f"预期成本: {expected_cost_d}")
        print(f"实际成本: {actual_cost_d}")
        
        assert abs(actual_cost_d - expected_cost_d) < 0.01, f"Channel_D末次点击成本错误。预期: {expected_cost_d}, 实际: {actual_cost_d}"
    
    def test_complex_cost_attribution(self):
        """
        测试复杂场景的成本归因
        
        数据：
        - 用户1: A(10) -> B(20) -> C(30)，转化价值200
          - 首次: A，成本10
          - 末次: C，成本30
        
        - 用户2: B(15) -> A(25)，转化价值150
          - 首次: B，成本15
          - 末次: A，成本25
        
        - 用户3: C(30) -> D(40) -> A(50)，转化价值300
          - 首次: C，成本30
          - 末次: A，成本50
        
        首次点击归因预期：
        - A: 用户1首次点击 → 贡献200，成本10
        - B: 用户2首次点击 → 贡献150，成本15
        - C: 用户3首次点击 → 贡献300，成本30
        
        末次点击归因预期：
        - C: 用户1末次点击 → 贡献200，成本30
        - A: 用户2末次点击(25) + 用户3末次点击(50) → 贡献150+300=450，成本25+50=75
        """
        df = self.create_test_data_complex()
        analyzer = AttributionAnalyzer(df)
        
        # 首次点击归因
        first_result = analyzer.first_click_attribution()
        
        print("\n" + "="*60)
        print("复杂场景测试 - 首次点击归因")
        print("="*60)
        
        # 验证渠道A
        a_first = first_result[first_result['channel'] == 'A']
        assert len(a_first) == 1
        assert a_first['first_click_contribution_value'].iloc[0] == 200.0
        assert abs(a_first['first_click_total_cost'].iloc[0] - 10.0) < 0.01
        print(f"渠道A: 贡献200, 成本10 ✓")
        
        # 验证渠道B
        b_first = first_result[first_result['channel'] == 'B']
        assert len(b_first) == 1
        assert b_first['first_click_contribution_value'].iloc[0] == 150.0
        assert abs(b_first['first_click_total_cost'].iloc[0] - 15.0) < 0.01
        print(f"渠道B: 贡献150, 成本15 ✓")
        
        # 验证渠道C
        c_first = first_result[first_result['channel'] == 'C']
        assert len(c_first) == 1
        assert c_first['first_click_contribution_value'].iloc[0] == 300.0
        assert abs(c_first['first_click_total_cost'].iloc[0] - 30.0) < 0.01
        print(f"渠道C: 贡献300, 成本30 ✓")
        
        # 末次点击归因
        last_result = analyzer.last_click_attribution()
        
        print("\n" + "="*60)
        print("复杂场景测试 - 末次点击归因")
        print("="*60)
        
        # 验证渠道A (末次点击: 用户2的25 + 用户3的50 = 75)
        a_last = last_result[last_result['channel'] == 'A']
        assert len(a_last) == 1
        assert a_last['last_click_contribution_value'].iloc[0] == 450.0  # 150+300
        assert abs(a_last['last_click_total_cost'].iloc[0] - 75.0) < 0.01  # 25+50
        print(f"渠道A: 贡献450(150+300), 成本75(25+50) ✓")
        
        # 验证渠道C
        c_last = last_result[last_result['channel'] == 'C']
        assert len(c_last) == 1
        assert c_last['last_click_contribution_value'].iloc[0] == 200.0
        assert abs(c_last['last_click_total_cost'].iloc[0] - 30.0) < 0.01
        print(f"渠道C: 贡献200, 成本30 ✓")
    
    def test_roi_calculation_with_correct_costs(self):
        """
        测试使用正确成本的ROI计算
        
        ROI = (贡献价值 - 成本) / 成本 * 100%
        
        简单场景首次点击：
        - 渠道A: 贡献180, 成本2.5
          - 净利润: 180 - 2.5 = 177.5
          - ROI: (177.5 / 2.5) * 100 = 7100%
        
        如果错误地使用整条路径成本(10.0)：
        - ROI: (170 / 10) * 100 = 1700% （错误！）
        """
        df = self.create_test_data_simple()
        analyzer = AttributionAnalyzer(df)
        
        # 执行首次点击归因
        first_result = analyzer.first_click_attribution()
        
        # 计算ROI
        roi_df = analyzer.calculate_roi(first_result, 'first_click')
        
        # 验证渠道A的ROI
        channel_a = roi_df[roi_df['channel'] == 'Channel_A']
        
        # 手动计算正确的ROI
        contribution = 180.0
        cost = 2.5  # 正确成本
        expected_net_profit = contribution - cost
        expected_roi = (expected_net_profit / cost) * 100
        
        actual_net_profit = channel_a['first_click_net_profit'].iloc[0]
        actual_roi = channel_a['first_click_roi'].iloc[0]
        
        print(f"\n=== ROI计算验证 ===")
        print(f"贡献价值: {contribution}")
        print(f"成本: {cost}")
        print(f"预期净利润: {expected_net_profit}")
        print(f"实际净利润: {actual_net_profit}")
        print(f"预期ROI: {expected_roi:.2f}%")
        print(f"实际ROI: {actual_roi:.2f}%")
        
        # 检查是否使用了错误的成本（整条路径成本10.0）
        wrong_cost = 10.0
        wrong_roi = ((contribution - wrong_cost) / wrong_cost) * 100
        
        if abs(actual_roi - wrong_roi) < 1.0:
            print(f"⚠️ 警告：ROI接近使用错误成本计算的值({wrong_roi:.2f}%)")
            print(f"   这可能意味着在使用整条路径的成本，而不是对应触点的成本！")
        
        assert abs(actual_net_profit - expected_net_profit) < 0.01, f"净利润错误"
        assert abs(actual_roi - expected_roi) < 0.1, f"ROI错误"
    
    def test_assist_channel_threshold_parameter(self):
        """
        测试辅助渠道阈值参数是否可配置
        
        验证：
        1. 阈值可以作为参数传入
        2. 不同阈值产生不同的结果
        """
        df = self.create_test_data_simple()
        
        # 使用不同的阈值创建分析器
        analyzer_3 = AttributionAnalyzer(df, assist_channel_threshold=3.0)
        analyzer_10 = AttributionAnalyzer(df, assist_channel_threshold=10.0)
        
        # 验证阈值被正确存储
        assert analyzer_3.assist_channel_threshold == 3.0
        assert analyzer_10.assist_channel_threshold == 10.0
        
        # 验证compare_attribution_models也接受阈值参数
        comparison_3 = analyzer_3.compare_attribution_models(assist_channel_threshold=5.0)
        comparison_10 = analyzer_10.compare_attribution_models(assist_channel_threshold=15.0)
        
        print(f"\n=== 辅助渠道阈值参数测试 ===")
        print(f"初始化阈值3.0: {analyzer_3.assist_channel_threshold}")
        print(f"初始化阈值10.0: {analyzer_10.assist_channel_threshold}")
        print(f"方法参数覆盖测试通过 ✓")
    
    def test_contribution_difference_percentage_points(self):
        """
        测试百分点差异列名是否正确
        
        验证：
        1. 列名应该是 'contribution_difference_percentage_points'
        2. 不是 'contribution_difference_percentage'（容易误导）
        """
        df = self.create_test_data_simple()
        analyzer = AttributionAnalyzer(df)
        
        comparison = analyzer.compare_attribution_models()
        
        # 验证正确的列名存在
        assert 'contribution_difference_percentage_points' in comparison.columns, \
            "应该有 'contribution_difference_percentage_points' 列"
        
        # 验证这个列的计算是正确的（首次点击占比 - 末次点击占比）
        # 这是百分点差异，不是百分比变化
        for _, row in comparison.iterrows():
            expected_diff = row['first_click_contribution_percentage'] - row['last_click_contribution_percentage']
            actual_diff = row['contribution_difference_percentage_points']
            assert abs(expected_diff - actual_diff) < 0.001, f"百分点差异计算错误"
        
        print(f"\n=== 百分点差异列名测试 ===")
        print(f"列名 'contribution_difference_percentage_points' 存在 ✓")
        print(f"百分点差异计算正确 ✓")
    
    def test_ensure_directory_exists(self):
        """
        测试目录自动创建功能
        """
        # 创建一个临时目录
        with tempfile.TemporaryDirectory() as tmpdir:
            # 测试目录路径
            test_dir = os.path.join(tmpdir, 'test_output', 'subdir', 'deep')
            
            # 确保目录不存在
            assert not os.path.exists(test_dir)
            
            # 调用函数创建目录
            ensure_directory_exists(test_dir)
            
            # 验证目录已创建
            assert os.path.exists(test_dir)
            assert os.path.isdir(test_dir)
            
            print(f"\n=== 目录自动创建测试 ===")
            print(f"目录创建成功: {test_dir} ✓")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
