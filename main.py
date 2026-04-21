#!/usr/bin/env python3
"""
用户转化路径归因分析系统
===================================
本系统实现了首次点击归因和末次点击归因两种模型，
能够计算各渠道的转化贡献值和ROI，并生成可视化图表
帮助识别辅助转化渠道。

作者: GSB Team
日期: 2026-04-21
"""

import os
import sys
from typing import Dict, Tuple

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_generator import generate_demo_data, UserPathDataGenerator
from attribution_models import AttributionAnalyzer, load_and_analyze_data
from visualization import AttributionVisualizer, visualize_attribution_results


def run_full_analysis(n_users: int = 10000, 
                       random_seed: int = 42,
                       output_dir: str = 'output',
                       data_dir: str = 'data') -> Dict:
    """
    运行完整的归因分析流程
    
    Args:
        n_users: 要生成的用户数量
        random_seed: 随机种子
        output_dir: 输出目录（保存图表）
        data_dir: 数据目录（保存生成的数据）
        
    Returns:
        包含所有分析结果的字典
    """
    print("="*70)
    print("用户转化路径归因分析系统")
    print("="*70)
    print(f"\n配置参数:")
    print(f"  - 用户数量: {n_users}")
    print(f"  - 随机种子: {random_seed}")
    print(f"  - 数据目录: {data_dir}")
    print(f"  - 输出目录: {output_dir}")
    
    # 步骤1: 生成演示数据
    print("\n" + "-"*70)
    print("步骤1: 生成用户转化路径数据")
    print("-"*70)
    
    user_paths_path, channel_config_path = generate_demo_data(
        output_dir=data_dir,
        n_users=n_users,
        random_seed=random_seed
    )
    
    # 步骤2: 执行归因分析
    print("\n" + "-"*70)
    print("步骤2: 执行归因分析")
    print("-"*70)
    
    summary_stats, comparison_df = load_and_analyze_data(
        user_paths_path=user_paths_path,
        channel_config_path=channel_config_path
    )
    
    # 步骤3: 生成可视化图表
    print("\n" + "-"*70)
    print("步骤3: 生成可视化图表")
    print("-"*70)
    
    saved_charts = visualize_attribution_results(
        comparison_df=comparison_df,
        summary_stats=summary_stats,
        output_dir=output_dir
    )
    
    # 步骤4: 输出最终分析结论
    print("\n" + "="*70)
    print("分析结论")
    print("="*70)
    
    # 识别辅助转化渠道
    assist_channels = summary_stats.get('assist_channels', [])
    
    if assist_channels:
        print("\n🔍 已识别到以下辅助转化渠道（首次点击贡献高但末次点击被忽略）:")
        for i, channel in enumerate(assist_channels, 1):
            # 获取该渠道的详细信息
            channel_data = comparison_df[comparison_df['channel'] == channel].iloc[0]
            print(f"\n  {i}. {channel}")
            print(f"     - 首次点击贡献值: {channel_data['first_click_contribution_value']:.0f}")
            print(f"     - 末次点击贡献值: {channel_data['last_click_contribution_value']:.0f}")
            print(f"     - 贡献差异: {channel_data['contribution_difference']:.0f}")
            print(f"     - 百分点差异: {channel_data['contribution_difference_percentage_points']:.1f} 个百分点")
            print(f"     - 首次点击ROI: {channel_data['first_click_roi']:.1f}%")
            print(f"     - 末次点击ROI: {channel_data['last_click_roi']:.1f}%")
    else:
        threshold = summary_stats.get('assist_channel_threshold', 5.0)
        print(f"\nℹ️ 未识别到明显的辅助转化渠道（差异未超过{threshold}个百分点）")
    
    # 总体分析
    print("\n" + "-"*70)
    print("📊 总体统计摘要:")
    print("-"*70)
    print(f"  - 总用户数: {summary_stats['total_users']}")
    print(f"  - 转化用户数: {summary_stats['converted_users']}")
    print(f"  - 整体转化率: {summary_stats['conversion_rate']:.2f}%")
    print(f"  - 总触达次数: {summary_stats['total_touches']}")
    print(f"  - 平均每用户触达次数: {summary_stats['avg_touches_per_user']:.2f}")
    print(f"  - 首次点击模型平均ROI: {summary_stats['avg_first_click_roi']:.1f}%")
    print(f"  - 末次点击模型平均ROI: {summary_stats['avg_last_click_roi']:.1f}%")
    
    # 保存详细结果
    results_csv_path = os.path.join(output_dir, 'attribution_results.csv')
    comparison_df.to_csv(results_csv_path, index=False)
    print(f"\n💾 详细归因结果已保存到: {results_csv_path}")
    
    # 整理所有结果
    all_results = {
        'summary_stats': summary_stats,
        'comparison_df': comparison_df,
        'saved_charts': saved_charts,
        'results_csv_path': results_csv_path,
        'user_paths_path': user_paths_path,
        'channel_config_path': channel_config_path
    }
    
    print("\n" + "="*70)
    print("✅ 分析完成！")
    print("="*70)
    
    return all_results


def quick_start():
    """
    快速启动演示
    使用默认参数运行完整分析
    """
    return run_full_analysis(
        n_users=10000,
        random_seed=42,
        output_dir='output',
        data_dir='data'
    )


def interactive_mode():
    """
    交互式模式
    允许用户自定义参数
    """
    print("\n" + "="*70)
    print("交互式分析模式")
    print("="*70)
    
    # 获取用户输入
    try:
        n_users_input = input("\n请输入要生成的用户数量（默认: 10000）: ").strip()
        n_users = int(n_users_input) if n_users_input else 10000
        
        random_seed_input = input("请输入随机种子（默认: 42）: ").strip()
        random_seed = int(random_seed_input) if random_seed_input else 42
        
        output_dir = input("请输入输出目录（默认: output）: ").strip() or 'output'
        data_dir = input("请输入数据目录（默认: data）: ").strip() or 'data'
        
        # 运行分析
        return run_full_analysis(
            n_users=n_users,
            random_seed=random_seed,
            output_dir=output_dir,
            data_dir=data_dir
        )
        
    except ValueError as e:
        print(f"\n❌ 输入错误: {e}")
        print("使用默认参数运行...")
        return quick_start()


def print_help():
    """
    打印帮助信息
    """
    help_text = """
用户转化路径归因分析系统 - 使用说明
=======================================

功能描述:
-----------
本系统用于分析用户转化路径数据，实现两种归因模型：
1. 首次点击归因 - 将100%转化价值归因于用户首次接触的渠道
2. 末次点击归因 - 将100%转化价值归因于用户最后接触的渠道

核心功能:
-----------
1. 数据生成: 生成包含10个渠道、多触点的用户路径模拟数据
2. 归因分析: 计算各渠道在两种模型下的转化贡献值
3. ROI计算: 计算各渠道的投资回报率
4. 可视化: 生成对比条形图，直观展示两种模型的差异
5. 辅助渠道识别: 识别首次点击贡献高但末次点击被忽略的渠道

使用方法:
-----------
1. 快速启动（默认参数）:
   python main.py

2. 交互式模式（自定义参数）:
   python main.py --interactive
   或
   python main.py -i

3. 仅生成数据:
   python src/data_generator.py

4. 运行测试:
   pytest tests/ -v

输出文件:
-----------
- data/user_conversion_paths.csv: 用户转化路径原始数据
- data/channel_config_summary.csv: 渠道配置摘要
- output/contribution_comparison_chart.png: 贡献对比图
- output/contribution_difference_chart.png: 贡献差异图
- output/roi_comparison_chart.png: ROI对比图
- output/assist_channel_analysis_chart.png: 辅助渠道分析图
- output/attribution_results.csv: 详细归因结果

渠道说明:
-----------
系统包含10个营销渠道:
1. Google_Search (谷歌搜索)
2. Facebook_Ads (脸书广告)
3. Instagram_Ads (Instagram广告)
4. YouTube_Ads (YouTube广告)
5. Twitter_Ads (推特广告)
6. Email_Marketing (邮件营销)
7. Content_Marketing (内容营销)
8. Referral (推荐流量)
9. Direct_Traffic (直接流量)
10. Display_Ads (展示广告)

辅助转化渠道定义:
------------------
- 首次点击贡献值 > 末次点击贡献值
- 贡献差异百分比 > 5%
- 这些渠道在用户转化路径中起到了重要的引导作用，
  但在末次点击归因模型中被忽略了
"""
    print(help_text)


def main():
    """
    主函数
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='用户转化路径归因分析系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False
    )
    
    parser.add_argument(
        '-h', '--help',
        action='store_true',
        help='显示详细帮助信息'
    )
    
    parser.add_argument(
        '-i', '--interactive',
        action='store_true',
        help='使用交互式模式，允许自定义参数'
    )
    
    parser.add_argument(
        '--users',
        type=int,
        default=10000,
        help='要生成的用户数量（默认: 10000）'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子（默认: 42）'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output',
        help='输出目录（默认: output）'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        default='data',
        help='数据目录（默认: data）'
    )
    
    args = parser.parse_args()
    
    # 显示帮助信息
    if args.help:
        print_help()
        return
    
    # 交互式模式
    if args.interactive:
        interactive_mode()
        return
    
    # 默认模式（使用命令行参数）
    run_full_analysis(
        n_users=args.users,
        random_seed=args.seed,
        output_dir=args.output,
        data_dir=args.data
    )


if __name__ == "__main__":
    main()
